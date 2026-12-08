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

"""Hub-layer tests: the Foursquare caches are faithful raw conversions.

Filtering / rule application must NOT happen here; those behaviors are
covered by the algorithm-layer tests (py_tests/benchmark/test_tale_reproduction.py).
"""

import os
import zipfile

import polars as pl
import pyarrow.parquet as pq
import pytest
from trajdl.datasets.open_source.conf import (
    FoursquareISTDataset,
    FoursquareJKTDataset,
    FoursquareNYCDataset,
)
from trajdl.datasets.open_source.foursquare import (
    RAW_TSMC2014_COLUMNS,
    read_tist2015,
    read_tsmc2014_txt,
)


def _checkin_line(user: int, poi: str, cat_name: str, ts: str) -> str:
    return f"{user}\t{poi}\t4bf58dd8d48988d1\t{cat_name}\t40.7\t-74.0\t-240\t{ts}"


def _utc(base_day: int, hour: int, minute: int = 0, second: int = 0) -> str:
    return f"Wed Apr {base_day:02d} {hour:02d}:{minute:02d}:{second:02d} +0000 2012"


def _write_txt(path, lines) -> None:
    with open(path, "w", encoding="latin-1") as f:
        f.write("\n".join(lines) + "\n")


def test_read_tsmc2014_txt_preserves_all_rows(tmp_path):
    # deliberately includes rows that algorithm-level rules would remove:
    # a 9-checkin user (fails U>=10), a 4-user poi (fails P>=5), a latin-1
    # category name, and an unparseable timestamp
    lines = [
        _checkin_line(1, "poiA", "Café", _utc(3, 1)),
        _checkin_line(99, "poiA", "Regular Place", _utc(3, 2)),
        _checkin_line(2, "poiC", "Low Traffic", _utc(3, 3)),
        _checkin_line(3, "poiA", "Not a date", "Not a date"),
    ]
    txt = tmp_path / "dataset_TSMC2014_NYC.txt"
    _write_txt(txt, lines)

    df = read_tsmc2014_txt(str(txt))

    assert len(df) == 4  # zero filtering
    assert list(df.columns) == RAW_TSMC2014_COLUMNS
    assert "Café" in set(df["category_name"])
    assert df["user_id"].dtype == pl.Int64
    assert df["tz_offset_min"].dtype == pl.Int32
    # utc_time stays a raw string: no interpretation at the hub layer
    assert df["utc_time"].to_list()[-1] == "Not a date"


def test_read_tsmc2014_txt_zero_byte_file_is_empty_frame(tmp_path):
    """Zero-byte dump parity: 0 rows with the pinned schema (retired pandas
    ``read_csv(header=None, names=...)`` returned the same empty frame; the
    polars reader raises NoDataError, which ``_read_tsv`` converts).
    """
    from trajdl.datasets.open_source.foursquare import RAW_TSMC2014_DTYPES

    txt = tmp_path / "dataset_TSMC2014_NYC.txt"
    txt.write_bytes(b"")

    df = read_tsmc2014_txt(str(txt))

    assert len(df) == 0
    assert list(df.columns) == RAW_TSMC2014_COLUMNS
    assert df.schema == pl.Schema(
        dict(zip(RAW_TSMC2014_COLUMNS, RAW_TSMC2014_DTYPES.values()))
    )


def _tist_poi_lines() -> list:
    return [
        "poiA\t40.7\t-74.0\tCafé\tID",
        "poiB\t40.8\t-74.0\tBar\tID",
    ]


def _tist_checkin_line(user: int, poi: str, utc: str, tz: int = 420) -> str:
    return f"{user}\t{poi}\t{utc}\t{tz}"


def test_read_tist2015_enriches_and_preserves_all_rows(tmp_path):
    pois_txt = tmp_path / "dataset_TIST2015_POIs.txt"
    checkins_txt = tmp_path / "dataset_TIST2015_Checkins.txt"
    _write_txt(pois_txt, _tist_poi_lines())
    _write_txt(
        checkins_txt,
        [
            _tist_checkin_line(1, "poiA", _utc(3, 1)),
            _tist_checkin_line(2, "poiUnknown", _utc(3, 2)),  # absent from POI table
            _tist_checkin_line(3, "poiB", "Not a date"),
        ],
    )

    df = read_tist2015(str(pois_txt), str(checkins_txt))

    assert len(df) == 3  # zero filtering
    assert list(df.columns) == [
        "user_id",
        "poi_id",
        "utc_time",
        "tz_offset_min",
        "lat",
        "lng",
        "category_name",
        "country",
    ]
    # POI attributes joined; unmatched poi keeps null attributes
    assert df.filter(pl.col("poi_id") == "poiA")["category_name"].item() == "Café"
    unknown_lat = df.filter(pl.col("poi_id") == "poiUnknown")["lat"]
    assert unknown_lat.null_count() == unknown_lat.len()
    assert df["utc_time"].to_list()[-1] == "Not a date"


def test_read_tist2015_output_row_order_follows_checkin_file(tmp_path):
    """Row-order contract: joined rows come out in exactly the check-in
    file's order, whatever order the POI file happens to be in.  The POI
    side is shuffled under several seeds; the join must not leak that
    ordering into the output (a future polars reordering of join output
    would otherwise reshuffle every rebuilt cache and trip a false
    content-mismatch alarm).
    """
    import random

    # duplicate poi_ids on the left with a deliberately scrambled order
    left_order = ["poiB", "poiA", "poiC", "poiB", "poiA", "poiB", "poiZ"]
    # poiZ is absent from the POI table: exercises the left-join null arm
    pois = _tist_poi_lines() + [
        "poiC\t40.9\t-74.0\tMuseum\tID",
        "poiUnused\t41.0\t-74.0\tPark\tID",
    ]
    checkins_txt = tmp_path / "dataset_TIST2015_Checkins.txt"
    _write_txt(
        checkins_txt,
        [
            _tist_checkin_line(user, poi, _utc(3, user))
            for user, poi in enumerate(left_order, start=1)
        ],
    )

    for seed in range(5):
        shuffled = list(pois)
        random.Random(seed).shuffle(shuffled)
        pois_txt = tmp_path / f"dataset_TIST2015_POIs_{seed}.txt"
        _write_txt(pois_txt, shuffled)

        df = read_tist2015(str(pois_txt), str(checkins_txt))

        assert df["poi_id"].to_list() == left_order  # exact row order
        assert df["user_id"].to_list() == list(range(1, len(left_order) + 1))
        # attributes still land on the right rows after the shuffle
        assert df["category_name"].to_list() == [
            "Bar",
            "Café",
            "Museum",
            "Bar",
            "Café",
            "Bar",
            None,
        ]


def test_tsmc2014_cache_writes_raw_parquet(tmp_path):
    lines = [
        _checkin_line(1, "poiA", "Café", _utc(3, 1)),
        _checkin_line(99, "poiA", "Regular Place", _utc(3, 2)),  # fails U>=10
    ]
    zip_path = tmp_path / "dataset_tsmc2014.zip"
    with zipfile.ZipFile(zip_path, "w") as zf:
        zf.writestr(
            "dataset_tsmc2014/dataset_TSMC2014_NYC.txt", "\n".join(lines) + "\n"
        )

    ds = FoursquareNYCDataset()
    ds._path = str(zip_path)
    ds._cache_dir = str(tmp_path / f"cache_{ds.dataset_name}")
    ds.cache()

    df = pq.read_table(ds.table_path("checkins")).to_pandas()
    assert len(df) == 2  # zero filtering at the hub layer
    assert list(df.columns) == RAW_TSMC2014_COLUMNS


def test_tist2015_cities_share_one_raw_cache():
    jkt = FoursquareJKTDataset()
    ist = FoursquareISTDataset()
    assert jkt._cache_dir == ist._cache_dir
    assert jkt.meta_path == ist.meta_path


# --- streamed TIST2015 cache build (memory-envelope rewrite) ---------------
#
# The cache face streams the corpus instead of materializing it (the
# whole-frame face peaked at ~14 GiB group RSS on the shipped 33 M-row dump).
# The teeth below pin what the rewrite must never break: the streamed
# artifact is the whole-frame reader's frame (values, schema, row order),
# batch boundaries are invisible in the content digest, and a corpus that
# violates the zero-null contract still dies at the writer.


def _tist_zip(tmp_path, pois, checkins) -> str:
    zip_path = tmp_path / "dataset_TIST2015.zip"
    with zipfile.ZipFile(zip_path, "w") as zf:
        # raw dumps are latin-1 in the wild (the reader's pre-pass assumes
        # exactly that), so the zip members carry latin-1 bytes, not the
        # str default's utf-8.
        zf.writestr(
            "dataset_TIST2015_POIs.txt", ("\n".join(pois) + "\n").encode("latin-1")
        )
        zf.writestr(
            "dataset_TIST2015_Checkins.txt",
            ("\n".join(checkins) + "\n").encode("latin-1"),
        )
    return str(zip_path)


def _tist_fixture(tmp_path, n: int = 6):
    """Deterministic resolved-only dump: duplicate poi_ids in the dimension
    (first wins), duplicate poi_ids in the check-ins (row-order ties), a
    latin-1 category name, and scrambled POI-file order vs the check-ins.
    """
    pois = [
        "poiB\t41.0\t-75.0\tSecond Bar Row\tID",  # duplicate id: first wins
        "poiA\t40.7\t-74.0\tCafé\tID",
        "poiB\t40.8\t-74.0\tBar\tID",
    ]
    rotation = ["poiB", "poiA", "poiB"]
    checkins = [
        _tist_checkin_line(user, rotation[user % 3], _utc(3, user % 24), tz=user)
        for user in range(1, n + 1)
    ]
    return pois, checkins


def _tist_dataset(tmp_path, zip_path, tag: str) -> FoursquareISTDataset:
    ds = FoursquareISTDataset()
    ds._path = zip_path
    ds._cache_dir = str(tmp_path / f"cache_tist_{tag}")
    return ds


def test_tist2015_cache_streamed_matches_whole_frame_reader(tmp_path):
    """The streamed artifact IS the whole-frame reader's frame: values, row
    order and the non-nullable schema the whole-frame face published.
    """
    pois, checkins = _tist_fixture(tmp_path)
    ds = _tist_dataset(tmp_path, _tist_zip(tmp_path, pois, checkins), "face")
    ds.cache()

    out = pq.read_table(ds.table_path("checkins"))
    expected = read_tist2015(
        _extract(tmp_path, "dataset_TIST2015_POIs.txt"),
        _extract(tmp_path, "dataset_TIST2015_Checkins.txt"),
    )
    # same values and order as the eager reader (cast: the reader keeps the
    # join's nullable fields, the cache publishes them non-nullable)
    assert out.equals(expected.to_arrow().cast(out.schema))
    assert all(not f.nullable for f in out.schema)
    # dimension first-wins survives the streaming face: poiB resolves to the
    # FIRST poiB row (41.0), not the later 40.8; latin-1 text is intact
    assert out["lat"].to_pylist() == [40.7, 41.0, 41.0, 40.7, 41.0, 41.0]
    assert out["category_name"].to_pylist().count("Café") == 2


def _extract(tmp_path, entry: str) -> str:
    import zipfile as zf

    with zf.ZipFile(tmp_path / "dataset_TIST2015.zip") as z:
        z.extract(entry, tmp_path)
    return str(tmp_path / entry)


def test_tist2015_cache_digest_invariant_across_batch_sizes(tmp_path, monkeypatch):
    """Batch boundaries must not touch the content digest: 1-row batches,
    ragged batches and one whole-corpus batch all hash identically and are
    row-for-row equal (this is the property that keeps the shipped mmh3 pin
    batch-size-independent on the real corpus).
    """
    from trajdl.datasets.open_source.conf_foursquare import BATCH_ROWS_ENV
    from trajdl.datasets.open_source.hasher import Hasher

    pois, checkins = _tist_fixture(tmp_path, n=10)
    zip_path = _tist_zip(tmp_path, pois, checkins)

    digests, tables = [], []
    for tag, batch_rows in (("one", "1"), ("ragged", "3"), ("all", "10000")):
        monkeypatch.setenv(BATCH_ROWS_ENV, batch_rows)
        ds = _tist_dataset(tmp_path, zip_path, tag)
        ds.cache()
        table = pq.read_table(ds.table_path("checkins"))
        tables.append(table)
        digests.append(Hasher(hasher_type="mmh3").digest_arrow_stable(table))

    assert digests[0] == digests[1] == digests[2]
    assert tables[0].equals(tables[1]) and tables[1].equals(tables[2])
    assert tables[0].num_rows == 10


def test_tist2015_cache_refuses_unresolved_poi_attributes(tmp_path):
    """Null-POI arm of the streamed build: a check-in whose poi_id is absent
    from the POI table violates the zero-null contract — the build raises and
    publishes nothing (the live cache position stays untouched).
    """
    pois, checkins = _tist_fixture(tmp_path)
    checkins.append(_tist_checkin_line(99, "poiUnknown", _utc(3, 9)))
    ds = _tist_dataset(tmp_path, _tist_zip(tmp_path, pois, checkins), "nullpoi")

    with pytest.raises(ValueError, match="zero-null"):
        ds.cache()
    assert not os.path.isdir(ds._cache_dir)


def test_tist2015_cache_zero_byte_dump_is_empty_table(tmp_path):
    """Zero-byte check-in dump parity: the cache is a valid 0-row Parquet
    with the pinned schema (the eager reader turned NoDataError into an
    empty frame; the streamer yields no batches).
    """
    zip_path = tmp_path / "dataset_TIST2015.zip"
    with zipfile.ZipFile(zip_path, "w") as zf:
        zf.writestr("dataset_TIST2015_POIs.txt", "\n".join(_tist_poi_lines()) + "\n")
        zf.writestr("dataset_TIST2015_Checkins.txt", "")
    ds = _tist_dataset(tmp_path, str(zip_path), "empty")
    ds.cache()

    out = pq.read_table(ds.table_path("checkins"))
    assert out.num_rows == 0
    assert out.schema.names == [
        "user_id",
        "poi_id",
        "utc_time",
        "tz_offset_min",
        "lat",
        "lng",
        "category_name",
        "country",
    ]
