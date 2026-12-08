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

"""Dataset-level grid functions: ``fit_boundary`` and ``locate_dataset``."""

import subprocess
import sys

import numpy as np
import pyarrow as pa
import pytest
from trajdl import (
    Coordinate,
    CoordinateSystem,
    RectangleBoundary,
    UniformDegreeGridSystem,
)
from trajdl.datasets import LocSeqDataset, TrajectoryDataset
from trajdl.datasets.arrow.schema import LOC_SEQ_ARROW_SCHEMA, TRAJ_ARROW_SCHEMA
from trajdl.grid import fit_boundary, locate_dataset

MIN_X, MIN_Y, MAX_X, MAX_Y = 104.04211, 30.65283, 104.12907, 30.72649
DELTA = 0.0015
GRID_BOUNDARY = RectangleBoundary(
    Coordinate.Wgs84(MIN_X, MIN_Y), Coordinate.Wgs84(MAX_X, MAX_Y)
)


@pytest.fixture
def grid() -> UniformDegreeGridSystem:
    return UniformDegreeGridSystem(GRID_BOUNDARY, DELTA)


def _random_points_table(
    n_groups: int = 12, seed: int = 0, margin: float = 0.01
) -> pa.Table:
    """Long points table: groups of 1..20 points over a box slightly larger
    than the grid boundary (so some points exercise the edge clipping).
    """
    rng = np.random.default_rng(seed)
    sizes = rng.integers(1, 21, n_groups)
    n = int(sizes.sum())
    return pa.table(
        {
            "k": np.repeat(np.arange(n_groups), sizes),
            "x": rng.uniform(MIN_X - margin, MAX_X + margin, n),
            "y": rng.uniform(MIN_Y - margin, MAX_Y + margin, n),
            "t": rng.integers(1_500_000_000, 1_600_000_000, n),
            "d": np.repeat(rng.integers(0, 5, n_groups), sizes),
        }
    )


def _traj_ds(points: pa.Table, coord_system=CoordinateSystem.Wgs84):
    return TrajectoryDataset.init_from_points(
        points,
        seq_key="k",
        x="x",
        y="y",
        ts="t",
        entity_id="d",
        coord_system=coord_system,
    )


def _sliced(ds: TrajectoryDataset, offset: int, length: int) -> TrajectoryDataset:
    """Zero-copy row slice: the ``seq`` chunk keeps a non-zero array offset."""
    return TrajectoryDataset(
        table=ds.core_table.slice(offset, length), coord_system=ds.coord_system
    )


def _with_empty_row(ds: TrajectoryDataset, at: int) -> TrajectoryDataset:
    """Insert a 0-point trajectory at row ``at``."""
    empty = pa.Table.from_pylist(
        [{"seq": [], "entity_id": "empty", "start_ts": None, "ts_seq": []}],
        schema=TRAJ_ARROW_SCHEMA,
    )
    table = ds.core_table
    combined = pa.concat_tables(
        [table.slice(0, at), empty, table.slice(at)]
    ).combine_chunks()
    return TrajectoryDataset(table=combined, coord_system=ds.coord_system)


def _expected_symbols(grid, ds: TrajectoryDataset) -> list:
    return [
        [grid.coord_to_grid_symbol(Coordinate.Wgs84(x, y)) for x, y in row]
        for row in ds.seq.to_pylist()
    ]


def _assert_located(grid, ds: TrajectoryDataset, loc: LocSeqDataset) -> None:
    assert isinstance(loc, LocSeqDataset)
    assert loc.core_table.schema.equals(LOC_SEQ_ARROW_SCHEMA)
    assert len(loc) == len(ds)
    assert loc.seq.to_pylist() == _expected_symbols(grid, ds)
    assert loc.entity_id.equals(ds.entity_id)
    assert loc.start_ts.equals(ds.start_ts)
    assert loc.ts_seq.equals(ds.ts_seq)


# ---------------------------------------------------------------- fit_boundary


def test_fit_boundary_equals_numpy_min_max():
    points = _random_points_table(seed=1)
    b = fit_boundary(_traj_ds(points))
    xs = points.column("x").to_numpy()
    ys = points.column("y").to_numpy()
    assert isinstance(b, RectangleBoundary)
    assert b.min_x == xs.min()
    assert b.max_x == xs.max()
    assert b.min_y == ys.min()
    assert b.max_y == ys.max()


def test_fit_boundary_ignores_empty_rows_and_respects_slices():
    ds = _with_empty_row(_traj_ds(_random_points_table(seed=2)), at=3)
    sliced = _sliced(ds, 2, 4)
    coords = np.array(
        [c for row in sliced.seq.to_pylist() for c in row], dtype=np.float64
    )
    b = fit_boundary(sliced)
    assert (b.min_x, b.min_y, b.max_x, b.max_y) == (
        coords[:, 0].min(),
        coords[:, 1].min(),
        coords[:, 0].max(),
        coords[:, 1].max(),
    )


def test_fit_boundary_web_mercator_keeps_coordinate_system():
    points = pa.table(
        {
            "k": [0, 0, 1],
            "x": [11581736.5, 11590000.25, 11585000.0],
            "y": [3591000.75, 3599999.5, 3580000.125],
        }
    )
    ds = TrajectoryDataset.init_from_points(
        points, seq_key="k", x="x", y="y", coord_system=CoordinateSystem.WebMercator
    )
    b = fit_boundary(ds)
    expected = RectangleBoundary(
        Coordinate.WebMercator(11581736.5, 3580000.125),
        Coordinate.WebMercator(11590000.25, 3599999.5),
    )
    assert b == expected


@pytest.mark.parametrize("kind", ["zero_rows", "zero_points"])
def test_fit_boundary_rejects_empty(kind):
    ds = _traj_ds(_random_points_table(seed=3))
    if kind == "zero_rows":
        ds = _sliced(ds, 0, 0)
    else:
        ds = _with_empty_row(_sliced(ds, 0, 0), at=0)
        assert len(ds) == 1
    with pytest.raises(ValueError, match="no points"):
        fit_boundary(ds)


def test_fit_boundary_rejects_missing_coord_system():
    # A coord-less dataset is only constructible in the LocSeq family
    # (TrajectoryDataset construction requires an explicit coord_system);
    # the grid guard still rejects it because it has no coordinate semantics.
    ds = _traj_ds(_random_points_table(seed=4))
    with pytest.raises(ValueError, match="coord_system"):
        fit_boundary(LocSeqDataset(table=ds.core_table, unsafe=True))


# -------------------------------------------------------------- locate_dataset


def test_locate_dataset_matches_per_coord_symbol(grid):
    ds = _with_empty_row(_traj_ds(_random_points_table(seed=5)), at=4)
    loc = locate_dataset(grid, ds)
    _assert_located(grid, ds, loc)
    assert loc.seq.to_pylist()[4] == []
    assert loc.coord_system is None


def test_locate_dataset_on_sliced_dataset(grid):
    ds = _with_empty_row(_traj_ds(_random_points_table(seed=6)), at=2)
    sliced = _sliced(ds, 1, 5)
    assert sliced.seq.chunk(0).offset == 1
    _assert_located(grid, sliced, locate_dataset(grid, sliced))
    # A single-row view as produced by __getitem__.
    one = ds[3]
    _assert_located(grid, one, locate_dataset(grid, one))


def test_locate_dataset_multi_chunk(grid):
    ds = _traj_ds(_random_points_table(seed=7))
    table = pa.concat_tables([ds.core_table.slice(0, 5), ds.core_table.slice(5)])
    assert table.column("seq").num_chunks == 2
    chunked = TrajectoryDataset(table=table, coord_system=ds.coord_system)
    _assert_located(grid, chunked, locate_dataset(grid, chunked))


def test_locate_dataset_rejects_web_mercator(grid):
    ds = _traj_ds(_random_points_table(seed=8)).to_web_mercator()
    assert ds.coord_system == CoordinateSystem.WebMercator
    with pytest.raises(ValueError, match="WGS84"):
        locate_dataset(grid, ds)


def test_locate_dataset_rejects_missing_coord_system(grid):
    # Same as the fit_boundary guard test: only a LocSeqDataset can have
    # coord_system None, and locate_dataset (WGS84-only) rejects it.
    ds = _traj_ds(_random_points_table(seed=9))
    with pytest.raises(ValueError, match="WGS84"):
        locate_dataset(grid, LocSeqDataset(table=ds.core_table, unsafe=True))


def test_locate_dataset_empty(grid):
    ds = _traj_ds(_random_points_table(seed=10))
    loc = locate_dataset(grid, _sliced(ds, 0, 0))
    assert isinstance(loc, LocSeqDataset)
    assert len(loc) == 0
    assert loc.core_table.schema.equals(LOC_SEQ_ARROW_SCHEMA)


def test_grid_exports():
    import trajdl.grid as grid_mod

    assert grid_mod.__all__ == [
        "SimpleGridSystem",
        "UniformDegreeGridSystem",
        "fit_boundary",
        "locate_dataset",
    ]


_IMPORT_CYCLE_ORDERS = [
    ("trajdl.grid", "trajdl.datasets"),
    ("trajdl.datasets", "trajdl.grid"),
]


@pytest.fixture(scope="module")
def import_cycle_reports(tmp_path_factory):
    """两种 import 顺序 = 两个全新解释器（sys.modules 缓存下顺序不可在同进程
    复用，被审对象就是顺序本身），但并发冷启动：墙钟从两次串行导入压到约
    一次。stderr 落盘文件，各 parametrize 测试按自己的顺序点名失败。
    """
    tmp = tmp_path_factory.mktemp("grid_import_cycle")
    err_files = {
        order: open(tmp / f"import_cycle_{i}.stderr.txt", "w+", encoding="utf-8")
        for i, order in enumerate(_IMPORT_CYCLE_ORDERS)
    }
    try:
        procs = {
            order: subprocess.Popen(
                [
                    sys.executable,
                    "-c",
                    "; ".join(f"import {m}" for m in order)
                    + "; trajdl.grid.locate_dataset",
                ],
                stdout=subprocess.DEVNULL,
                stderr=err_files[order],
                text=True,
            )
            for order in _IMPORT_CYCLE_ORDERS
        }
        reports = {}
        for order, proc in procs.items():
            try:
                proc.wait(timeout=600)
            except subprocess.TimeoutExpired:
                proc.kill()
                proc.wait()
                pytest.fail(f"import order {order} stalled past 600s")
            err_files[order].seek(0)
            reports[order] = (proc.returncode, err_files[order].read())
        return reports
    finally:
        for f in err_files.values():
            f.close()


@pytest.mark.parametrize(
    "order", _IMPORT_CYCLE_ORDERS, ids=["->".join(o) for o in _IMPORT_CYCLE_ORDERS]
)
@pytest.mark.subprocess
def test_no_import_cycle(order, import_cycle_reports):
    returncode, stderr = import_cycle_reports[order]
    assert returncode == 0, (
        f"fresh interpreter for import order {' -> '.join(order)} "
        f"exited {returncode}\n{stderr}"
    )
