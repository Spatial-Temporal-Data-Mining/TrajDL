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

import numpy as np
import pyarrow as pa
import pytest
from trajdl import CoordinateSystem
from trajdl.datasets.arrow.locseq import LocSeqDataset
from trajdl.datasets.arrow.schema import LOC_SEQ_ARROW_SCHEMA, TRAJ_ARROW_SCHEMA
from trajdl.datasets.arrow.traj import TrajectoryDataset

# Distinct, non-round coordinates: bit-for-bit equality is meaningful.
_X = [104.06123456789012, 104.07000000000001, 104.0812345, 108.9401, 108.95123456789]
_Y = [30.6712345678901, 30.68, 30.690000000000005, 34.3412, 34.35987654321]


def _points():  # two groups a (3 points), b (2 points), contiguous per group
    return pa.table(
        {
            "k": [1, 1, 1, 0, 0],
            "x": _X,
            "y": _Y,
            "t": pa.array([10, 10, 20, 5, 9], pa.int64()),
            "d": [7, 7, 7, 8, 8],
            "r": [3, 4, 4, 9, 1],
        }
    )


def _traj(points, **kwargs):
    return TrajectoryDataset.init_from_points(
        points,
        seq_key="k",
        x="x",
        y="y",
        coord_system=CoordinateSystem.Wgs84,
        **kwargs,
    )


def _locseq(points, **kwargs):
    return LocSeqDataset.init_from_points(points, seq_key="k", loc="r", **kwargs)


def _flat_coords(ds: TrajectoryDataset) -> np.ndarray:
    return ds.seq.combine_chunks().flatten().flatten().to_numpy(zero_copy_only=False)


def test_traj_init_from_points_basic():
    ds = _traj(_points(), ts="t", entity_id="d")
    assert len(ds) == 2  # row order = first-appearance order: k=1 first
    assert ds.entity_id.to_pylist() == ["7", "8"]
    assert ds.start_ts.to_pylist() == [10, 5]
    assert ds.ts_seq.to_pylist() == [[10, 10, 20], [5, 9]]
    assert ds.coord_system == CoordinateSystem.Wgs84
    assert ds.core_table.schema.equals(TRAJ_ARROW_SCHEMA)

    assert [len(s) for s in ds.seq.to_pylist()] == [3, 2]
    expected = np.column_stack([_X, _Y]).reshape(-1)
    assert np.array_equal(_flat_coords(ds).view(np.uint64), expected.view(np.uint64))

    # The Rust view reads the produced table directly.
    view = ds.get_view(1)
    assert len(view) == 2
    assert view.entity_id == "8"


def test_traj_init_from_points_casts_coordinates_to_float64():
    points = _points()
    points = points.set_column(1, "x", pa.array([1, 2, 3, 4, 5], pa.int32()))
    points = points.set_column(2, "y", pa.array(_Y, pa.float32()))
    ds = _traj(points, ts="t", entity_id="d")
    assert ds.core_table.schema.equals(TRAJ_ARROW_SCHEMA)
    expected = np.column_stack(
        [np.arange(1, 6, dtype=np.float64), np.array(_Y, np.float32).astype(np.float64)]
    ).reshape(-1)
    assert np.array_equal(_flat_coords(ds), expected)


def test_init_from_points_chunked_input():
    table = _points()
    chunked = pa.concat_tables([table.slice(0, 2), table.slice(2)])
    assert chunked.column("k").num_chunks == 2
    ds = _traj(chunked, ts="t", entity_id="d")
    assert ds.ts_seq.to_pylist() == [[10, 10, 20], [5, 9]]
    expected = np.column_stack([_X, _Y]).reshape(-1)
    assert np.array_equal(_flat_coords(ds).view(np.uint64), expected.view(np.uint64))


def test_init_from_points_keeps_same_second_duplicates(tmp_path):
    for name, ds, cls in [
        ("traj", _traj(_points(), ts="t", entity_id="d"), TrajectoryDataset),
        ("locseq", _locseq(_points(), ts="t", entity_id="d"), LocSeqDataset),
    ]:
        assert ds.ts_seq.to_pylist()[0] == [10, 10, 20]
        ds.save(tmp_path / name)
        loaded = cls.load(tmp_path / name)
        assert loaded.ts_seq.to_pylist() == ds.ts_seq.to_pylist()
        assert loaded.seq.to_pylist() == ds.seq.to_pylist()
        assert loaded.coord_system == ds.coord_system


@pytest.mark.parametrize("unit,scale", [("ns", 10**9), ("us", 10**6), ("ms", 10**3)])
@pytest.mark.parametrize("tz", [None, "Asia/Shanghai"])
def test_init_from_points_timestamp_column(unit, scale, tz):
    # Sub-second parts, including a negative (pre-1970) sub-second value that
    # must floor to -2 (truncation toward zero would give -1).
    raw = [
        10 * scale + scale // 2,
        10 * scale + scale - 1,
        20 * scale,
        -1 * scale - scale // 4,
        -scale // 3,
    ]
    points = _points().set_column(3, "t", pa.array(raw, pa.timestamp(unit, tz=tz)))
    expected = [[10, 10, 20], [-2, -1]]
    for ds in (
        _traj(points, ts="t", entity_id="d"),
        _locseq(points, ts="t", entity_id="d"),
    ):
        assert ds.ts_seq.to_pylist() == expected
        assert ds.start_ts.to_pylist() == [10, -2]
        assert ds.core_table.schema.equals(ds.schema())


def test_init_from_points_timestamp_seconds_unit():
    points = _points().set_column(
        3, "t", pa.array([10, 10, 20, -5, 9], pa.timestamp("s"))
    )
    ds = _traj(points, ts="t", entity_id="d")
    assert ds.ts_seq.to_pylist() == [[10, 10, 20], [-5, 9]]


def test_locseq_init_from_points():
    ds = _locseq(_points(), ts="t", entity_id="d")
    assert len(ds) == 2
    assert ds.seq.to_pylist() == [["3", "4", "4"], ["9", "1"]]
    assert ds.entity_id.to_pylist() == ["7", "8"]
    assert ds.start_ts.to_pylist() == [10, 5]
    assert ds.ts_seq.to_pylist() == [[10, 10, 20], [5, 9]]
    assert ds.core_table.schema.equals(LOC_SEQ_ARROW_SCHEMA)
    assert ds.coord_system is None
    view = ds.get_view(0)
    assert len(view) == 3


def test_init_from_points_optional_columns_null():
    for ds, schema in [
        (_traj(_points()), TRAJ_ARROW_SCHEMA),
        (_locseq(_points()), LOC_SEQ_ARROW_SCHEMA),
    ]:
        assert len(ds) == 2
        assert ds.ts_seq.to_pylist() == [None, None]
        assert ds.start_ts.to_pylist() == [None, None]
        assert ds.entity_id.to_pylist() == [None, None]
        assert ds.core_table.schema.equals(schema)
        assert [len(s) for s in ds.seq.to_pylist()] == [3, 2]


def test_init_from_points_rejects_non_contiguous():
    points = pa.table(
        {"k": [1, 0, 1], "x": [1.0, 2.0, 3.0], "y": [4.0, 5.0, 6.0], "r": [1, 2, 3]}
    )
    with pytest.raises(ValueError, match="contiguous"):
        _traj(points)
    with pytest.raises(ValueError, match="contiguous"):
        _locseq(points)


def test_init_from_points_string_seq_key():
    points = _points().set_column(0, "k", pa.array(["b", "b", "b", "a", "a"]))
    ds = _locseq(points, ts="t", entity_id="d")
    assert ds.seq.to_pylist() == [["3", "4", "4"], ["9", "1"]]


def test_init_from_points_rejects_null_key():
    points = _points().set_column(0, "k", pa.array([1, 1, None, 0, 0], pa.int64()))
    with pytest.raises(ValueError, match="null"):
        _traj(points)
    with pytest.raises(ValueError, match="null"):
        _locseq(points)


def test_init_from_points_rejects_missing_column():
    with pytest.raises(ValueError, match="missing_ts"):
        _traj(_points(), ts="missing_ts")


def test_init_from_points_empty(tmp_path):
    empty = _points().slice(0, 0)
    for name, ds, cls in [
        ("traj", _traj(empty, ts="t", entity_id="d"), TrajectoryDataset),
        ("locseq", _locseq(empty, ts="t", entity_id="d"), LocSeqDataset),
        ("traj_none", _traj(empty), TrajectoryDataset),
        ("locseq_none", _locseq(empty), LocSeqDataset),
    ]:
        assert len(ds) == 0
        assert ds.core_table.schema.equals(cls.schema())
        ds.save(tmp_path / name)
        loaded = cls.load(tmp_path / name)
        assert len(loaded) == 0
        assert loaded.core_table.schema.equals(cls.schema())
