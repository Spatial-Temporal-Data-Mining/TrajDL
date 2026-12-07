# Copyright 2024 All authors of TrajDL
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#    http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.

"""Foursquare check-in dataset configurations (TSMC2014 + TIST2015).

The raw city check-in families of the public TSMC2014 / TIST2015 corpora:
NYC/TKY share the TSMC2014 zip, JKT/IST consume the TIST2015 global dump
(one shared raw cache). Split from ``conf.py`` (release
pre-rule: one module per dataset family); ``conf.py`` re-exports the four
public city classes for import compatibility.
"""

import logging
import os
import tempfile
from dataclasses import dataclass
from typing import ClassVar, Final

import orjson
import polars as pl
import pyarrow as pa
import pyarrow.parquet as pq

from ...config import CACHE_DATASET_DIR
from .conf_base import (
    OpenSourceDataset,
    fsync_dir,
    fsync_file,
    parquet_write_options,
    pin_zero_null_flags,
)
from .foursquare import (
    RAW_TIST2015_CHECKIN_DTYPES,
    RAW_TIST2015_POI_DTYPES,
    read_tsmc2014_txt,
    reencode_latin1,
    tist_checkin_batches,
    tist_poi_dimension,
)
from .hub import HubFile
from .names import (
    FOURSQUARE_IST,
    FOURSQUARE_JKT,
    FOURSQUARE_NYC,
    FOURSQUARE_TKY,
    TIST2015_SHARED_CACHE_DIR,
)
from .utils import remove_path, unzip_file

logger = logging.getLogger(__name__)

#: Environment knob for the streamed TIST2015 cache build's batch size (rows
#: per streamed chunk = upper bound per written row group after the house
#: 50 MB row-group target splits it).  Exposed so the acceptance sweep can
#: probe batch-size sensitivity without code edits; every value must produce
#: the byte-order-identical, pin-identical artifact (the digest is a function
#: of logical content, not of chunking).
BATCH_ROWS_ENV: Final[str] = "TRAJDL_TIST2015_BATCH_ROWS"

#: Default streamed batch size, measured on the shipped hub corpus (sweep
#: over 250 k / 500 k / 1 M / 4 M rows): the knee of the wall-clock /
#: peak-group-RSS trade, comfortably inside the 12 GiB whole-group memory
#: envelope.
DEFAULT_BATCH_ROWS: Final[int] = 1_000_000

#: The cached check-in table's columns, in the golden artifact's order (the
#: check-in columns in file order, then the POI-join columns in POI-file order).
TIST2015_CHECKINS_COLUMNS: Final[tuple[str, ...]] = (
    "user_id",
    "poi_id",
    "utc_time",
    "tz_offset_min",
    "lat",
    "lng",
    "category_name",
    "country",
)


def tist2015_batch_rows() -> int:
    """Resolved streamed-build batch size (see :data:`BATCH_ROWS_ENV`)."""
    raw = os.environ.get(BATCH_ROWS_ENV, "").strip()
    if not raw:
        return DEFAULT_BATCH_ROWS
    value = int(raw)
    if value <= 0:
        raise ValueError(f"{BATCH_ROWS_ENV} must be a positive row count, got {raw!r}")
    return value


def _checkins_arrow_schema() -> pa.Schema:
    """Write schema of the streamed check-ins table, derived not re-forked.

    The field types come from the reader's pinned dtype tables through the
    very same polars-to-Arrow conversion the whole-frame face used (an empty
    frame through ``to_arrow()``), and every field is pinned non-nullable —
    the schema :func:`pin_zero_null_flags` produced for the zero-null whole
    table, applied batch-wise by the streaming build (the null check itself
    runs per batch before each write, so a corpus that grows a null still
    dies at the writer instead of silently drifting).
    """
    dtypes = {**RAW_TIST2015_CHECKIN_DTYPES, **RAW_TIST2015_POI_DTYPES}
    assert tuple(dtypes) == TIST2015_CHECKINS_COLUMNS, (
        "the streamed writer's column order drifted from the golden "
        f"artifact order {TIST2015_CHECKINS_COLUMNS}: reader dtype tables "
        f"gave {tuple(dtypes)}"
    )
    empty = pl.DataFrame(
        {name: pl.Series(name, [], dtype=dtype) for name, dtype in dtypes.items()}
    )
    schema = empty.to_arrow().schema
    return pa.schema(
        [pa.field(f.name, f.type, nullable=False) for f in schema],
        metadata=schema.metadata,
    )


def _stream_checkins_to_parquet(
    utf8_pois_path: str,
    utf8_checkins_path: str,
    out_path: str,
    batch_rows: int,
) -> dict:
    """Build the whole-corpus check-ins Parquet streamed, batch by batch.

    One pass streams the (latin-1 re-encoded) check-in dump in batches of at
    most *batch_rows* rows — file order preserved — left-joining each batch
    onto the resident POI dimension.  A left join is row-local (each output
    row depends only on its own input row and the immutable dimension), so
    stitching per-batch join outputs reproduces the whole-frame
    :func:`read_tist2015` frame row for row, order included.  Every batch
    goes through the zero-null schema contract before it is written, so the
    streamed artifact carries the same non-nullable schema as the
    whole-frame face.
    """
    dim = tist_poi_dimension(utf8_pois_path)
    schema = _checkins_arrow_schema()
    writer: pq.ParquetWriter | None = None
    write_kwargs: dict = {}
    row_group_size: int | None = None
    rows = batches = 0
    try:
        for batch in tist_checkin_batches(utf8_checkins_path, batch_rows):
            joined = batch.join(
                dim,
                on="poi_id",
                how="left",
                # same order pin as the whole-frame reader: the cached table must
                # list rows in exactly the author's check-in file order.
                maintain_order="left",
            )
            nulls = {
                name: joined.get_column(name).null_count()
                for name in TIST2015_CHECKINS_COLUMNS
            }
            bad = {name: n for name, n in nulls.items() if n}
            if bad:
                raise ValueError(
                    "foursquare_tist2015 checkins: streamed batch carries nulls "
                    f"{bad}, but this cache declares every column a zero-null "
                    "non-nullable column; refusing to write a cache that "
                    "violates its own schema contract"
                )
            arrow = joined.to_arrow().cast(schema)
            if writer is None:
                write_kwargs = parquet_write_options(arrow)
                row_group_size = write_kwargs.pop("row_group_size")
                writer = pq.ParquetWriter(out_path, schema, **write_kwargs)
            writer.write_table(arrow, row_group_size=row_group_size)
            rows += arrow.num_rows
            batches += 1
    except BaseException:
        # a contract failure mid-stream must not leak the open writer — the
        # staging directory is unwound by the caller, but the fd closes here.
        if writer is not None:
            writer.close()
        raise
    if writer is None:
        # zero-row dump: publish the valid empty file, same as the whole-frame
        # face writing an empty table through pq.write_table.
        empty = pa.table(
            {f.name: pa.array([], type=f.type) for f in schema}, schema=schema
        )
        write_kwargs = parquet_write_options(empty)
        write_kwargs.pop("row_group_size")
        writer = pq.ParquetWriter(out_path, schema, **write_kwargs)
    writer.close()
    num_row_groups = pq.ParquetFile(out_path).metadata.num_row_groups
    return {
        "rows": rows,
        "batches": batches,
        "row_groups": num_row_groups,
        "columns": len(schema),
        "batch_rows": batch_rows,
    }


@dataclass
class _TSMC2014Dataset(OpenSourceDataset):
    """Raw base for the Foursquare TSMC2014 city datasets (NYC / TKY share one zip).

    The cache is a faithful conversion of the public city dump (dtype
    normalization only). Dataset-specific preprocessing — e.g. the TALE paper
    filter rules — lives in each algorithm's benchmark layer.

    Nullability contract (ruling D2, measured on the full cached
    tables of the shipped hub corpus): all eight columns of both cities
    (NYC 227,428 rows, TKY 573,703 rows) measure zero nulls and are pinned
    non-nullable by :func:`pin_zero_null_flags`.
    """

    TABLES: ClassVar[tuple[str, ...]] = ("checkins",)
    city: str = ""
    dataset_name: str = ""
    mmh3_tables: ClassVar[dict[str, str]] = {}
    size: int = 25546284
    sha256_original: str = (
        "cbe3fdab373d24b09b5fc53509c8958c77ff72b6c1a68589ce337d4f9a80235b"
    )
    hf: HubFile = HubFile(
        repo_id="Davidham3/FourSquare_NYC_TKY",
        filename="dataset_tsmc2014.zip",
        revision="96cd1044291c207b5056b6e01012df6a96b7b5fd",
    )
    ms: HubFile = HubFile(
        repo_id="Davidham3/FourSquare_NYC_TKY",
        filename="dataset_tsmc2014.zip",
        revision="7dedc995f0ab3abfe3271e86f6f84e8f8d8a7698",
    )

    def cache(self) -> None:
        """Cache the raw check-in table of one city as Parquet (no filtering)."""
        with tempfile.TemporaryDirectory() as tmp_folder:
            unzip_file(self.path, tmp_folder)
            txt_path = os.path.join(
                tmp_folder, "dataset_tsmc2014", f"dataset_TSMC2014_{self.city}.txt"
            )
            df = read_tsmc2014_txt(txt_path)
            checkins = pin_zero_null_flags(
                df.to_arrow(),
                [
                    "user_id",
                    "poi_id",
                    "category_id",
                    "category_name",
                    "lat",
                    "lng",
                    "tz_offset_min",
                    "utc_time",
                ],
                where=f"foursquare_{self.city.lower()} checkins",
            )
            self._write_cache({"checkins": checkins})


@dataclass
class FoursquareNYCDataset(_TSMC2014Dataset):
    """Raw Foursquare NYC check-ins (faithful TSMC2014 conversion)."""

    city: str = "NYC"
    dataset_name: str = FOURSQUARE_NYC
    mmh3_tables: ClassVar[dict[str, str]] = {
        "checkins": "9a35cebb10fd0473f17f8feb449a9bb9",
    }


@dataclass
class FoursquareTKYDataset(_TSMC2014Dataset):
    """Raw Foursquare TKY check-ins (faithful TSMC2014 conversion)."""

    city: str = "TKY"
    dataset_name: str = FOURSQUARE_TKY
    mmh3_tables: ClassVar[dict[str, str]] = {
        "checkins": "8b278dcc1b1cdec968346433cb898768",
    }


@dataclass
class _TIST2015Dataset(OpenSourceDataset):
    """Raw base for the Foursquare TIST2015 city datasets (jkt / ist share one zip).

    The cache is a faithful conversion of the public dumps: every check-in row
    (``utc_time`` kept as the raw string — the hub layer performs no timestamp
    interpretation) enriched with the published POI attributes; check-ins
    whose poi_id is absent from the POI table keep null attributes. Both
    cities share one cache because the underlying dump is global; the
    city-circle selection is algorithm-level logic and lives in the benchmark
    layer.

    Both dumps are decoded losslessly (latin-1 re-encoding). The check-in arm
    used to be UTF-8-lossy; ruling D2 measured the shipped corpus
    byte-by-byte — all 33,263,633 rows are pure ASCII — so the lossless switch
    is content-identical and the lossy arm is gone (see
    :func:`read_tist2015`).

    Nullability contract (ruling D2): on the shipped hub corpus
    the POI join resolves every check-in, so all eight columns — including the
    join-supplied ``lat`` / ``lng`` / ``category_name`` / ``country`` —
    measure zero nulls and are pinned non-nullable; a future corpus that
    grows unresolved POI attributes dies at the cache writer instead of
    silently drifting.  The streaming build enforces that contract per batch
    (see :meth:`cache`), which is the same table-wide check expressed on a
    corpus that is never materialized at once.

    Memory envelope (follow-up to the WorldTrace fast-cache slice): the
    whole-frame face peaked at ~14 GiB of group RSS for this one 33 M-row
    build — over the 12 GiB whole-group budget the build machines' memory
    guard reaps at — so :meth:`cache` streams instead of materializing.
    """

    TABLES: ClassVar[tuple[str, ...]] = ("checkins",)
    city: str = ""
    dataset_name: str = ""
    mmh3_tables: ClassVar[dict[str, str]] = {
        "checkins": "54d59ce3321df6ab42e2cbc462409505",
    }
    size: int = 775746915
    sha256_original: str = (
        "a2b2a0495aa9db369bc0cd596dddd412f36640b08bae5b3166402133cab4767b"
    )
    hf: HubFile = HubFile(
        repo_id="Davidham3/FourSquare_Global",
        filename="dataset_TIST2015.zip",
        revision="c83e08d467b0482a955d3addeb4814c80ccb4cca",
    )
    ms: HubFile = HubFile(
        repo_id="Davidham3/FourSquare_Global",
        filename="dataset_TIST2015.zip",
        revision="526c1eb8d665a6dd576f4936bd3d8ca8b176e149",
    )

    def __post_init__(self):
        super().__post_init__()
        # the two cities consume the same global dump -> share one raw cache
        shared_dir = os.path.join(CACHE_DATASET_DIR, TIST2015_SHARED_CACHE_DIR)
        self._cache_dir = shared_dir

    def cache(self) -> None:
        """Cache the raw POI-enriched global check-in table as Parquet (streamed).

        The build never holds the corpus in memory: the check-in dump is
        streamed in batches (see :data:`BATCH_ROWS_ENV`), each batch is
        left-joined onto the resident POI dimension, passes the zero-null /
        non-nullable schema contract, and is appended to the Parquet file
        through a single :class:`pyarrow.parquet.ParquetWriter`.  Row groups
        follow the house 50 MB target via :func:`parquet_write_options`; the
        set is staged and published atomically exactly like
        :meth:`_write_cache` does for whole-table builds.

        Historical note: this face used to materialize the whole 33 M-row
        joined frame (frame + join temporaries + ``to_arrow()`` copy) and
        peaked at ~14 GiB of group RSS — the only hub-cache build above the
        machine memory guard's reap line.  The streamed face reproduces that
        face's artifact byte-order- and schema-identically on the shipped
        corpus: the whole-table mmh3 digest re-equals the shipped pin, and a
        streamed row-group-by-row-group full-table equality against the live
        golden artifact (schema verbatim, all 33,263,633 rows in file order)
        holds.
        """
        batch_rows = tist2015_batch_rows()
        with tempfile.TemporaryDirectory() as tmp_folder:
            unzip_file(self.path, tmp_folder)
            # lossless latin-1 pre-pass exactly as the whole-frame reader
            # does (the streaming CSV engine only speaks utf8/utf8-lossy);
            # the products live inside tmp_folder and vanish with it.
            utf8_pois = reencode_latin1(
                os.path.join(tmp_folder, "dataset_TIST2015_POIs.txt")
            )
            utf8_checkins = reencode_latin1(
                os.path.join(tmp_folder, "dataset_TIST2015_Checkins.txt")
            )
            parent = os.path.dirname(self._cache_dir) or "."
            os.makedirs(parent, exist_ok=True)
            with self._build_lock():
                staging = self._staging_dir()
                remove_path(staging)  # leftovers from an earlier crash of this build
                try:
                    os.makedirs(staging)
                    out_path = os.path.join(
                        staging, os.path.basename(self.table_path("checkins"))
                    )
                    stats = _stream_checkins_to_parquet(
                        utf8_pois, utf8_checkins, out_path, batch_rows
                    )
                    fsync_file(out_path)
                    logger.info(
                        f"[Building cache] {self.dataset_name}/checkins: "
                        f"{stats['rows']} rows from {stats['batches']} streamed "
                        f"batch(es) of <= {stats['batch_rows']} rows "
                        f"({stats['row_groups']} row group(s))"
                    )
                    meta = {
                        "dataset_name": self.dataset_name,
                        "format_version": 1,
                        "tables": {
                            "checkins": {
                                "num_rows": stats["rows"],
                                "num_columns": stats["columns"],
                            }
                        },
                    }
                    sidecar = os.path.join(staging, os.path.basename(self.meta_path))
                    with open(sidecar, "wb") as f:
                        f.write(orjson.dumps(meta, option=orjson.OPT_SORT_KEYS))
                    fsync_file(sidecar)
                    fsync_dir(staging)
                    self._publish_cache_dir(staging)
                except Exception:
                    remove_path(staging)
                    raise
        logger.info(
            f"cached tables -> {self._cache_dir} " f"(checkins: {stats['rows']} rows)"
        )


@dataclass
class FoursquareJKTDataset(_TIST2015Dataset):
    """Foursquare Jakarta check-ins (raw global dump, shared TIST2015 cache)."""

    dataset_name: str = FOURSQUARE_JKT
    city: str = "jkt"


@dataclass
class FoursquareISTDataset(_TIST2015Dataset):
    """Foursquare Istanbul check-ins (raw global dump, shared TIST2015 cache)."""

    dataset_name: str = FOURSQUARE_IST
    city: str = "ist"
