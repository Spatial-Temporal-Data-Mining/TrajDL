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

"""``UniformDegreeGridSystem`` Python surface: construction, clip semantics, numpy batch path."""

import pickle
import threading

import numpy as np
import pytest
from trajdl import (
    Coordinate,
    CoordinateSystem,
    GridCoord,
    RectangleBoundary,
    Trajectory,
    UniformDegreeGridSystem,
)
from trajdl.datasets import TrajectoryDataset

MIN_X, MIN_Y, MAX_X, MAX_Y = 104.04211, 30.65283, 104.12907, 30.72649
B = RectangleBoundary(Coordinate.Wgs84(MIN_X, MIN_Y), Coordinate.Wgs84(MAX_X, MAX_Y))
DELTA = 0.0015


@pytest.fixture
def grid() -> UniformDegreeGridSystem:
    return UniformDegreeGridSystem(B, DELTA)


def _random_points(n: int, seed: int = 0) -> np.ndarray:
    """Random points over a box larger than the boundary, plus the four corners."""
    rng = np.random.default_rng(seed)
    pts = np.column_stack(
        [
            rng.uniform(MIN_X - 0.02, MAX_X + 0.02, n),
            rng.uniform(MIN_Y - 0.02, MAX_Y + 0.02, n),
        ]
    )
    corners = np.array(
        [[MIN_X, MIN_Y], [MAX_X, MIN_Y], [MIN_X, MAX_Y], [MAX_X, MAX_Y]],
        dtype=np.float64,
    )
    pts[:4] = corners
    return pts


def test_construct_from_boundary(grid):
    assert (grid.num_x_grids, grid.num_y_grids, len(grid)) == (58, 50, 2900)
    assert grid.boundary.min_x == MIN_X and grid.boundary.max_y == MAX_Y
    assert grid.boundary == B
    assert grid.delta == DELTA
    assert (grid.min_x, grid.max_x, grid.min_y, grid.max_y) == (
        MIN_X,
        MAX_X,
        MIN_Y,
        MAX_Y,
    )
    assert "delta=0.0015" in repr(grid)


@pytest.mark.parametrize("delta", [0.0, -0.1, float("nan"), float("inf")])
def test_invalid_delta_raises_value_error(delta):
    with pytest.raises(ValueError, match="delta must be a positive finite number"):
        UniformDegreeGridSystem(B, delta)


def test_degenerate_boundary_raises_value_error():
    flat = RectangleBoundary(
        Coordinate.Wgs84(MIN_X, MIN_Y), Coordinate.Wgs84(MAX_X, MIN_Y)
    )
    with pytest.raises(ValueError, match="invalid bounds"):
        UniformDegreeGridSystem(flat, DELTA)


def test_non_finite_boundary_raises_value_error():
    nan_box = RectangleBoundary(
        Coordinate.Wgs84(float("nan"), MIN_Y), Coordinate.Wgs84(MAX_X, MAX_Y)
    )
    with pytest.raises(ValueError, match="bounds must be finite"):
        UniformDegreeGridSystem(nan_box, DELTA)


def test_web_mercator_rejected(grid):
    merc = RectangleBoundary(
        Coordinate.WebMercator(0.0, 0.0), Coordinate.WebMercator(1000.0, 1000.0)
    )
    with pytest.raises(ValueError):
        UniformDegreeGridSystem(merc, 100.0)

    coord = Coordinate.WebMercator(11_582_000.0, 3_590_000.0)
    for method in (
        grid.in_boundary,
        grid.locate_in_grid,
        grid.coord_to_grid_symbol,
        grid.transform_coord_into_grid_coord,
    ):
        with pytest.raises(ValueError):
            method(coord)

    traj = Trajectory.from_list(
        [[11_582_000.0, 3_590_000.0]], CoordinateSystem.WebMercator
    )
    for method in (
        grid.in_boundary_seq,
        grid.locate_in_grid_seq,
        grid.transform_coord_into_grid_coord_seq,
    ):
        with pytest.raises(ValueError):
            method(traj)


def test_boundary_and_clip_semantics(grid):
    max_corner = Coordinate.Wgs84(MAX_X, MAX_Y)
    assert grid.in_boundary(max_corner)  # closed interval
    assert not B.in_boundary(max_corner)  # RectangleBoundary is half-open
    assert grid.locate_in_grid(max_corner) == 2899
    assert grid.locate_in_grid(Coordinate.Wgs84(MIN_X, MIN_Y)) == 0
    assert not grid.in_boundary(Coordinate.Wgs84(104.2, 30.7))
    assert grid.locate_in_grid(Coordinate.Wgs84(104.2, 30.7)) == grid.locate_in_grid(
        Coordinate.Wgs84(MAX_X, 30.7)
    )
    assert grid.locate_in_grid(Coordinate.Wgs84(103.0, 30.0)) == 0


def test_batch_matches_scalar(grid):
    pts = _random_points(1000)
    got = grid.locate_in_grid_batch(pts)
    assert got.dtype == np.int64
    assert got.shape == (1000,)
    expected = [grid.locate_in_grid(Coordinate.Wgs84(x, y)) for x, y in pts]
    assert got.tolist() == expected
    assert got[:4].tolist() == [0, 57, 2842, 2899]

    # non-contiguous views: reversed columns and strided rows
    swapped = np.ascontiguousarray(pts[:, ::-1])[:, ::-1]
    assert not swapped.flags["C_CONTIGUOUS"]
    assert np.array_equal(grid.locate_in_grid_batch(swapped), got)
    assert np.array_equal(grid.locate_in_grid_batch(pts[::3]), got[::3])
    fortran = np.asfortranarray(pts)
    assert np.array_equal(grid.locate_in_grid_batch(fortran), got)

    empty = grid.locate_in_grid_batch(np.empty((0, 2), dtype=np.float64))
    assert empty.dtype == np.int64 and empty.shape == (0,)


def test_batch_rejects_bad_input(grid):
    with pytest.raises(ValueError, match=r"shape \(N, 2\)"):
        grid.locate_in_grid_batch(np.zeros((3, 3), dtype=np.float64))
    with pytest.raises(TypeError):
        grid.locate_in_grid_batch(np.zeros((3, 2), dtype=np.float32))
    with pytest.raises(TypeError):
        grid.locate_in_grid_batch(np.zeros(4, dtype=np.float64))


def test_batch_gil_release_elementwise_pin(grid):
    """GIL release pin: batch results are element-wise identical to the scalar
    path on a deterministic fixture, and stable across repeated calls (no hidden state).
    """
    pts = _random_points(5000, seed=3)
    expected = [grid.locate_in_grid(Coordinate.Wgs84(x, y)) for x, y in pts]
    first = grid.locate_in_grid_batch(pts)
    assert first.tolist() == expected
    # fixed checksum of the fixture (seed=3): any change in the values must be deliberate
    assert int(first.sum()) == 7_200_268
    assert np.array_equal(grid.locate_in_grid_batch(pts), first)


def test_batch_concurrent_threads_same_grid(grid):
    """Smoke: N Python threads call ``locate_in_grid_batch`` concurrently on
    the same grid (and the same array); the GIL is released during the compute, so this
    exercises the real parallel path and checks every result against the pinned reference.
    """
    pts = _random_points(2000, seed=4)
    expected = grid.locate_in_grid_batch(pts)
    results = [None] * 8
    errors = []

    def worker(idx: int) -> None:
        try:
            # odd threads share the pinned array, even threads use their own copy
            data = pts if idx % 2 == 0 else pts.copy()
            results[idx] = grid.locate_in_grid_batch(data)
        except Exception as exc:  # pragma: no cover - failure path only
            errors.append(exc)

    threads = [threading.Thread(target=worker, args=(i,)) for i in range(8)]
    for t in threads:
        t.start()
    for t in threads:
        t.join()
    assert not errors
    for res in results:
        assert res is not None
        assert res.tolist() == expected.tolist()


def test_symbol_roundtrip(grid):
    for x, y in _random_points(200, seed=1):
        coord = Coordinate.Wgs84(x, y)
        gc = grid.transform_coord_into_grid_coord(coord)
        sym = grid.coord_to_grid_symbol(coord)
        assert sym == f"G_{gc.grid_x}_{gc.grid_y}"
        assert tuple(grid.to_grid_coordinate(sym)) == tuple(gc)
        assert grid.locate_in_grid(coord) == gc.grid_y * 58 + gc.grid_x
        assert grid.locate_by_grid_coordinate(gc) == grid.locate_in_grid(coord)
        assert grid.grid_symbol_to_centroid_coord(
            sym
        ) == grid.grid_coord_to_centroid_point(gc)

    # the centroid of a cell locates back into that cell
    sym = "G_3_7"
    assert grid.coord_to_grid_symbol(grid.grid_symbol_to_centroid_coord(sym)) == sym
    assert grid.grid_symbols_to_centroid_coords([sym, "G_0_0"]) == [
        grid.grid_symbol_to_centroid_coord(sym),
        grid.grid_symbol_to_centroid_coord("G_0_0"),
    ]

    for bad in ["G_58_0", "G_0_50", "G_-1_0", "G_1", "1_2", "G_a_b", ""]:
        with pytest.raises(ValueError):
            grid.to_grid_coordinate(bad)
        with pytest.raises(ValueError):
            grid.grid_symbol_to_centroid_coord(bad)
    with pytest.raises(ValueError):
        grid.grid_symbols_to_centroid_coords(["G_0_0", "G_58_0"])


def test_in_boundary_by_grid_coordinate(grid):
    assert grid.in_boundary_by_grid_coordinate(GridCoord(0, 0))
    assert grid.in_boundary_by_grid_coordinate(GridCoord(57, 49))
    assert not grid.in_boundary_by_grid_coordinate(GridCoord(58, 0))
    assert not grid.in_boundary_by_grid_coordinate(GridCoord(0, -1))


def test_seq_methods_accept_all_seq_types(grid):
    pts = _random_points(50, seed=2)
    as_list = pts.tolist()
    traj = Trajectory.from_list(as_list, CoordinateSystem.Wgs84)
    view = TrajectoryDataset.init_from_seqs([traj]).get_view(0)

    coords = [Coordinate.Wgs84(x, y) for x, y in as_list]
    expected_in = [grid.in_boundary(c) for c in coords]
    expected_ids = [grid.locate_in_grid(c) for c in coords]
    expected_gc = [tuple(grid.transform_coord_into_grid_coord(c)) for c in coords]
    assert any(expected_in) and not all(expected_in)

    for seq in (traj, view, as_list):
        assert grid.in_boundary_seq(seq) == expected_in
        assert grid.locate_in_grid_seq(seq) == expected_ids
        assert [
            tuple(gc) for gc in grid.transform_coord_into_grid_coord_seq(seq)
        ] == expected_gc

    assert grid.locate_in_grid_seq([]) == []


def test_seq_rejects_malformed_list(grid):
    with pytest.raises(ValueError):
        grid.locate_in_grid_seq([[MIN_X, MIN_Y], [MIN_X]])
    with pytest.raises(ValueError):
        grid.in_boundary_seq("not a sequence")


def test_enumerate_grid_symbols(grid):
    pairs = grid.enumerate_grid_symbols()
    assert len(pairs) == len(grid)
    assert [cid for _, cid in pairs] == list(range(len(grid)))
    assert pairs[1] == ("G_1_0", 1)
    assert pairs[58] == ("G_0_1", 58)
    assert pairs[-1] == ("G_57_49", 2899)


def test_pickle_roundtrip(grid):
    loaded = pickle.loads(pickle.dumps(grid))
    assert isinstance(loaded, UniformDegreeGridSystem)
    assert loaded.boundary == grid.boundary
    assert loaded.delta == grid.delta
    assert len(loaded) == len(grid)
    pts = _random_points(500, seed=3)
    assert np.array_equal(
        loaded.locate_in_grid_batch(pts), grid.locate_in_grid_batch(pts)
    )
