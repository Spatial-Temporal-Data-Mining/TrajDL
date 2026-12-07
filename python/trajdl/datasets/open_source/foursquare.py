# Copyright 2024 All authors of TrajDL
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.

"""Raw readers for the public Foursquare TSMC2014 / TIST2015 check-in dumps.

This module is the hub layer's faithful-format-conversion boundary: it only
normalizes dtypes and (for TIST2015, whose check-in file carries no coordinates)
joins the published POI table onto the check-in rows. It applies no
dataset-specific filtering or rule of any kind; algorithm-level preprocessing
(e.g. the TALE paper rules) lives in each algorithm's benchmark layer.
"""

import os
import tempfile
from collections.abc import Iterator

import polars as pl

RAW_TSMC2014_COLUMNS = [
    "user_id",
    "poi_id",
    "category_id",
    "category_name",
    "lat",
    "lng",
    "tz_offset_min",
    "utc_time",
]

RAW_TSMC2014_DTYPES = {
    "user_id": pl.Int64,
    "poi_id": pl.Utf8,
    "category_id": pl.Utf8,
    "category_name": pl.Utf8,
    "lat": pl.Float64,
    "lng": pl.Float64,
    "tz_offset_min": pl.Int32,
    "utc_time": pl.Utf8,
}

RAW_TIST2015_CHECKIN_COLUMNS = ["user_id", "poi_id", "utc_time", "tz_offset_min"]

RAW_TIST2015_CHECKIN_DTYPES = {
    "user_id": pl.Int64,
    "poi_id": pl.Utf8,
    "utc_time": pl.Utf8,
    "tz_offset_min": pl.Int64,
}

RAW_TIST2015_POI_COLUMNS = ["poi_id", "lat", "lng", "category_name", "country"]

RAW_TIST2015_POI_DTYPES = {
    "poi_id": pl.Utf8,
    "lat": pl.Float64,
    "lng": pl.Float64,
    "category_name": pl.Utf8,
    "country": pl.Utf8,
}

UTC_FORMAT = "%a %b %d %H:%M:%S %z %Y"


def reencode_latin1(path: str) -> str:
    """Write a UTF-8 re-encoding of the latin-1 bytes of *path* next to it.

    The public dumps carry their free-text columns in latin-1; polars reads
    UTF-8, so the bytes are re-encoded verbatim (latin-1 maps every byte to
    one code point, so chunk boundaries need no special care). The caller
    owns and must delete the returned temp file.
    """
    fd, tmp_path = tempfile.mkstemp(
        dir=os.path.dirname(path) or ".",
        prefix=os.path.basename(path) + ".",
        suffix=".utf8.tmp",
    )
    os.close(fd)
    with open(path, "rb") as src, open(tmp_path, "wb", buffering=1 << 22) as dst:
        while chunk := src.read(1 << 24):
            dst.write(chunk.decode("latin-1").encode("utf-8"))
    return tmp_path


def _read_tsv(path: str, columns: dict, *, encoding: str = "utf8") -> pl.DataFrame:
    """Header-less tab-separated read with the pinned column names and dtypes."""
    schema = pl.Schema(columns)
    try:
        return pl.read_csv(
            path,
            separator="\t",
            has_header=False,
            schema=schema,
            encoding=encoding,
        )
    except pl.exceptions.NoDataError:
        # zero-byte dump: the retired reader returned 0 rows with the pinned
        # columns; the polars reader raises instead, so pin the empty frame
        # here (no columns to probe — parity with the retired behaviour).
        return pl.DataFrame(schema=schema)


def _scan_tsv(path: str, columns: dict) -> pl.LazyFrame:
    """Streaming counterpart of :func:`_read_tsv` with the same parse contract.

    A full-file :func:`_read_tsv` materializes the whole corpus in RAM; the
    TIST2015 cache build streams instead (memory envelope), so the two
    readers must agree losslessly on what a raw byte sequence becomes.  Every
    parse knob is mirrored one for one — header-less tab separation, the
    default quoting behaviour, the pinned per-column dtypes and the UTF-8
    read (the streaming CSV engine only speaks utf8/utf8-lossy, so the
    caller feeds it an already-lossless ``reencode_latin1`` product rather
    than the raw latin-1 dump; the lossy option is not an option).
    """
    return pl.scan_csv(
        path,
        separator="\t",
        has_header=False,
        schema=pl.Schema(columns),
    )


def tist_poi_dimension(utf8_pois_path: str) -> pl.DataFrame:
    """The TIST2015 POI dimension: unique on ``poi_id``, first occurrence wins.

    Small enough to stay resident for a streamed cache build (3.7 M rows,
    ~300 MB of Arrow buffers against the pinned hub zip); row selection is
    bit-identical to the ``unique`` the whole-frame reader performs, so the
    per-batch joins downstream reproduce its left-join output exactly.  The
    path must already be a ``reencode_latin1`` product (same as the eager
    reader's POI arm).
    """
    df = _read_tsv(
        utf8_pois_path,
        dict(zip(RAW_TIST2015_POI_COLUMNS, RAW_TIST2015_POI_DTYPES.values())),
    )
    return df.unique(subset="poi_id", keep="first", maintain_order=True)


def tist_checkin_batches(
    utf8_checkins_path: str, batch_rows: int
) -> Iterator[pl.DataFrame]:
    """Yield the TIST2015 check-in table in batches of at most ``batch_rows``.

    Batches follow the check-in file order exactly (the streaming engine
    preserves row order), which is what lets a per-batch join against
    :func:`tist_poi_dimension` be stitched back into the whole-corpus frame
    row for row.  The path must already be a ``reencode_latin1`` product
    (same as the eager reader's check-in arm).  A zero-byte dump yields no
    batches — the streaming reader raises where :func:`_read_tsv` pins an
    empty frame, and the empty stream reproduces the same 0-row parity.
    """
    scan = _scan_tsv(
        utf8_checkins_path,
        dict(zip(RAW_TIST2015_CHECKIN_COLUMNS, RAW_TIST2015_CHECKIN_DTYPES.values())),
    )
    yield from _batches_or_empty(scan, batch_rows)


def _batches_or_empty(scan: pl.LazyFrame, batch_rows: int) -> Iterator[pl.DataFrame]:
    """Drain ``scan.collect_batches`` with the zero-byte dump parity.

    The streaming CSV reader raises ``NoDataError`` ("empty CSV") at start-up
    on a zero-byte dump; that one state converts to the empty batch stream.
    It must not mask anything later: if rows had already been emitted, the
    exception is re-raised instead of silently truncating the corpus.
    """
    emitted = False
    try:
        for batch in scan.collect_batches(chunk_size=batch_rows):
            emitted = True
            yield batch
    except pl.exceptions.NoDataError:
        if emitted:
            raise


def read_tsmc2014_txt(txt_path: str) -> pl.DataFrame:
    """Read one TSMC2014 city dump, preserving every row verbatim.

    ``utc_time`` stays a raw string: the hub layer performs no interpretation;
    timestamp parsing (strict vs coerce-and-drop) is algorithm-level semantics.
    """
    tmp_path = reencode_latin1(txt_path)
    try:
        return _read_tsv(
            tmp_path, dict(zip(RAW_TSMC2014_COLUMNS, RAW_TSMC2014_DTYPES.values()))
        )
    finally:
        os.remove(tmp_path)


def read_tist2015(pois_path: str, checkins_path: str) -> pl.DataFrame:
    """Read the TIST2015 dumps and join POI attributes onto check-ins.

    All check-in rows are preserved verbatim (``utc_time`` stays a raw string;
    check-ins whose poi_id is absent from the POI table keep null attributes).
    Both dumps go through the lossless latin-1 re-encoding. The check-in arm
    used to be read UTF-8-lossy (undecodable bytes → U+FFFD) because a lossless
    switch was feared to move the table's mmh3 content pin; the concern was
    settled by measuring the shipped corpus byte-by-byte: all
    33,263,633 check-in rows are pure ASCII (0 non-ASCII bytes, hence 0
    U+FFFD), so the two arms are content-identical on this corpus and the
    lossy escape hatch is gone (owner ruling 2026-12-03).
    """
    tmp_pois = reencode_latin1(pois_path)
    try:
        pois = _read_tsv(
            tmp_pois,
            dict(zip(RAW_TIST2015_POI_COLUMNS, RAW_TIST2015_POI_DTYPES.values())),
        )
    finally:
        os.remove(tmp_pois)
    tmp_checkins = reencode_latin1(checkins_path)
    try:
        checkins = _read_tsv(
            tmp_checkins,
            dict(
                zip(RAW_TIST2015_CHECKIN_COLUMNS, RAW_TIST2015_CHECKIN_DTYPES.values())
            ),
        )
    finally:
        os.remove(tmp_checkins)
    return checkins.join(
        pois.unique(subset="poi_id", keep="first", maintain_order=True),
        on="poi_id",
        how="left",
        # The cached table must list rows in exactly the order the author's
        # check-in file does, so pin that order explicitly. Polars may reorder
        # join output in a future version unless told which side's order to
        # keep; without this, a routine upgrade could silently reshuffle every
        # rebuilt cache and fire a false content-mismatch alarm.
        maintain_order="left",
    )
