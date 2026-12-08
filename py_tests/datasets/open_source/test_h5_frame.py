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

"""PyTables direct reader for pandas-HDFStore fixed frames (UniTE hub h5)."""

import ast
import os
from dataclasses import dataclass
from pathlib import Path
from typing import ClassVar

import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq
import pytest
import tables
import trajdl.datasets.open_source.h5_frame as h5_frame
from trajdl.datasets.open_source.conf import (
    UniteChengduDataset,
    UniteXianDataset,
)
from trajdl.datasets.open_source.conf_base import pin_zero_null_flags
from trajdl.datasets.open_source.conf_unite import (
    points_to_trip_rows,
    trip_rows_to_points,
)
from trajdl.datasets.open_source.h5_frame import read_fixed_frame_store
from trajdl.datasets.open_source.hasher import Hasher
from trajdl.datasets.open_source.hub import HubFile


def _join_lists(v):
    return ",".join(map(str, v)) if isinstance(v, list) else v


def _old_pandas_path(path, key):
    """The pre-PyTables cache() conversion: HDFStore -> list join -> from_pandas."""
    pd = pytest.importorskip("pandas")
    with pd.HDFStore(path, mode="r") as store:
        df = store[key]
    for col in df.columns:
        if df[col].dtype == object:
            df[col] = df[col].map(_join_lists)
    return pa.Table.from_pandas(df, preserve_index=False).replace_schema_metadata(None)


def test_read_fixed_frame_matches_from_pandas(tmp_path):
    pd = pytest.importorskip("pandas")
    p = tmp_path / "frame.h5"
    trips = pd.DataFrame(
        {
            # column order interleaves dtypes so that axis0 order != block order
            "name": np.array(["a", "bc", None, "中文"], dtype=object),
            "trip": np.array([3, 1, 4, 1], dtype=np.int64),
            "time": np.array(
                ["2018-10-01T00:00:00", "NaT", "2018-10-02T12:34:56.789", "1970-01-01"],
                dtype="datetime64[ns]",
            ),
            "level": np.array(
                ["primary", ["trunk", "motorway"], "x", []], dtype=object
            ),
            "lng": np.array([104.1, np.nan, -0.0, 1e300], dtype=np.float64),
        }
    )
    # object-dtype Series keep level and road_name in one 2-D object block,
    # the layout of the UniTE hub files (road_info block2_values = [level, road_name])
    road_info = pd.DataFrame(
        {
            "road": np.array([0, 1, 2], dtype=np.int64),
            "level": pd.Series([["a", "b"], "c", None], dtype=object),
            "length": np.array([1.5, 2.5, np.nan], dtype=np.float64),
            "road_name": pd.Series(["路一", "", "路三"], dtype=object),
        }
    )
    trips.to_hdf(p, key="trips", format="fixed")
    road_info.to_hdf(p, key="road_info", format="fixed")
    with tables.open_file(p) as h5:
        object_blocks = [
            n for n in h5.get_node("/road_info") if isinstance(n, tables.VLArray)
        ]
        assert [b[0].shape for b in object_blocks] == [(3, 2)]

    got = read_fixed_frame_store(p)

    assert set(got) == {"trips", "road_info"}
    # non-list columns reproduce pa.Table.from_pandas exactly (the pandas
    # anchor path); list-carrying object columns take the zero-null pinned
    # mapping instead of the retired comma join, so they are asserted below
    # against their hand-written expectation.
    for key in ("trips", "road_info"):
        expected = _old_pandas_path(p, key)
        table = got[key].replace_schema_metadata(None)
        assert table.column_names == expected.column_names
        plain = [c for c in expected.column_names if c != "level"]
        assert table.select(plain).schema == expected.select(plain).schema
        assert table.select(plain).equals(expected.select(plain))
    assert got["trips"].column_names == ["name", "trip", "time", "level", "lng"]
    assert got["trips"].column("level").type == pa.large_list(
        pa.field("element", pa.large_string())
    )
    assert got["trips"].column("level").to_pylist() == [
        ["primary"],
        ["trunk", "motorway"],
        ["x"],
        [],
    ]
    assert got["trips"].column("time").type == pa.timestamp("ns")
    assert got["trips"].column("time").null_count == 1
    assert got["trips"].column("lng").null_count == 1
    assert got["trips"].column("name").null_count == 1
    assert got["road_info"].column("level").type == pa.large_list(
        pa.field("element", pa.large_string())
    )
    assert got["road_info"].column("level").to_pylist() == [["a", "b"], ["c"], None]
    assert got["road_info"].column("road_name").type == pa.large_string()


def test_object_column_rejects_unpinned_value_kinds(tmp_path):
    """Debt ⑤ tooth: an object column with a non-str / non-list[str] value
    (here a list of ints, which the retired comma join silently stringified)
    dies with ValueError instead of shipping an inferred dtype.
    """
    pd = pytest.importorskip("pandas")
    p = tmp_path / "bad.h5"
    pd.DataFrame({"level": pd.Series([["a"], [1, 2]], dtype=object)}).to_hdf(
        p, key="t", format="fixed"
    )
    with pytest.raises(ValueError, match="neither a string"):
        read_fixed_frame_store(p)


def test_read_fixed_frame_accepts_str_path(tmp_path):
    pd = pytest.importorskip("pandas")
    p = tmp_path / "frame.h5"
    pd.DataFrame({"x": np.arange(3, dtype=np.int64)}).to_hdf(p, key="t", format="fixed")
    got = read_fixed_frame_store(str(p))
    assert got["t"].column("x").to_pylist() == [0, 1, 2]


def test_read_fixed_frame_rejects_table_format(tmp_path):
    pd = pytest.importorskip("pandas")
    p = tmp_path / "frame.h5"
    pd.DataFrame({"x": np.arange(3, dtype=np.int64)}).to_hdf(p, key="t", format="table")
    with pytest.raises(ValueError, match="fixed"):
        read_fixed_frame_store(p)


def test_h5_frame_has_no_pandas_import():
    tree = ast.parse(Path(h5_frame.__file__).read_text(encoding="utf-8"))
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            names = [alias.name for alias in node.names]
        elif isinstance(node, ast.ImportFrom):
            names = [node.module or ""]
        else:
            continue
        assert not any(n == "pandas" or n.startswith("pandas.") for n in names), names


def test_unite_cache_writes_pytables_frames(
    tmp_path, monkeypatch, unite_h_dataset_base
):
    """cache() goes through read_fixed_frame_store, never through pandas HDFStore."""
    pd = pytest.importorskip("pandas")
    p = tmp_path / "city.h5"
    # trips must satisfy the point-grain input contract of cache() (ruling #11):
    # trip + seq_i + lng/lat, non-null, seq_i strictly ascending within a trip
    trips = pd.DataFrame(
        {
            "trip": np.array([0, 0, 1], dtype=np.int64),
            "seq_i": np.array([0, 1, 0], dtype=np.int64),
            "lng": np.array([104.0, 104.1, 104.2]),
            "lat": np.array([30.5, 30.6, 30.7]),
        }
    )
    road_info = pd.DataFrame({"level": pd.Series([["a", "b"], "c", "d"], dtype=object)})
    trips.to_hdf(p, key="trips", format="fixed")
    road_info.to_hdf(p, key="road_info", format="fixed")

    @dataclass
    class _TinyUnite(unite_h_dataset_base):
        TABLES: ClassVar[tuple[str, ...]] = ("trips", "road_info")
        mmh3_tables: ClassVar[dict[str, str]] = {
            "trips": "0" * 32,
            "road_info": "0" * 32,
        }
        dataset_name: str = "tiny_unite"
        size: int = 0
        sha256_original: str = ""
        hf: HubFile = HubFile(repo_id="x/y", filename="city.h5", revision="0" * 40)
        ms: HubFile = HubFile(repo_id="x/y", filename="city.h5", revision="0" * 40)

    def _no_hdfstore(*args, **kwargs):
        raise AssertionError("cache() must not use pandas.HDFStore")

    monkeypatch.setattr(pd, "HDFStore", _no_hdfstore)
    ds = _TinyUnite()
    ds.set_path(str(p))
    ds._cache_dir = str(tmp_path / "cache")
    ds.cache()

    # one row per trip (ruling #11): points grouped by run, seq_i replaced by the list index
    trips_tbl = pq.read_table(ds.table_path("trips"))
    assert trips_tbl.column("trip").to_pylist() == [0, 1]
    assert trips_tbl.column("seq").to_pylist() == [
        [[104.0, 30.5], [104.1, 30.6]],
        [[104.2, 30.7]],
    ]
    level = pq.read_table(ds.table_path("road_info")).column("level")
    assert level.type == pa.large_list(
        pa.field("item", pa.large_string(), nullable=False)
    )
    assert level.to_pylist() == [["a", "b"], ["c"], ["d"]]


@pytest.mark.slow
@pytest.mark.parametrize(
    "ds_cls", [UniteChengduDataset, UniteXianDataset], ids=["chengdu", "xian"]
)
def test_unite_cache_full_table_equal(ds_cls):
    """Full-table fidelity against the existing (pandas-built) cache; never rewrites it.

    The reference cache's ``trips`` table is compared shape-adaptively: against
    the pre-reshape point-grain artifact (shared cache until its rebuild
    window) the flatten face must match row by row with ``seq_i`` dropped;
    against the reshaped artifact the trip-grain table must match directly.
    The digest pin is always checked on the trip-grain face built here.
    """
    ds = ds_cls()
    missing = [
        p for p in [ds.path, *map(ds.table_path, ds.TABLES)] if not os.path.isfile(p)
    ]
    if missing:
        pytest.skip(f"raw h5 or reference cache missing: {missing}")

    got = read_fixed_frame_store(ds.path)
    got["trips"] = points_to_trip_rows(got["trips"])
    # build the exact table face cache() would write (zero-null flags included)
    got = {
        name: pin_zero_null_flags(t, t.column_names, where=f"test {name}")
        for name, t in got.items()
    }

    assert set(got) == set(ds.TABLES)
    hasher = Hasher(hasher_type="mmh3")
    for name in ds.TABLES:
        old = pq.read_table(ds.table_path(name)).replace_schema_metadata(None)
        new = got[name].replace_schema_metadata(None)
        if name == "trips" and "seq_i" in old.schema.names:
            # legacy point-grain reference: compare the flatten face
            flat = trip_rows_to_points(new)
            kept = [c for c in old.schema.names if c != "seq_i"]
            assert flat.select(kept).equals(old.select(kept)), name
        elif name == "road_info" and pa.types.is_string(old.schema.field("level").type):
            # legacy comma-join reference (pre debt ③): compare level through
            # the documented normalization, everything else value-for-value
            others = [c for c in old.schema.names if c != "level"]
            assert new.select(others).equals(
                old.select(others).cast(new.select(others).schema)
            ), name
            for ov, nv in zip(
                old.column("level").to_pylist(), new.column("level").to_pylist()
            ):
                if ov is None:
                    assert nv is None
                else:
                    assert nv == (ov.split(",") if "," in ov else [ov]), (ov, nv)
        else:
            # values must match exactly; the reference may still carry the
            # pre-#12 nullable flags, so align the schema before comparing
            # (cast fails loudly if a "non-nullable" column had hidden nulls)
            assert new.equals(old.cast(new.schema)), (name, new.schema, old.schema)
        assert hasher.digest_arrow_stable(got[name]) == ds.mmh3_tables[name], name
