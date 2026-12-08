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

"""Contract shared by ``SimpleGridSystem`` and ``UniformDegreeGridSystem``.

Both grids expose the same member names and shapes; one parametrized suite pins the common
members so the two cannot drift apart.

The one documented divergence is the argument of ``to_grid_coordinate``: it takes the location
string each grid's own pipeline emits — ``str(cell_id)`` for ``SimpleGridSystem`` and the grid
symbol ``"G_{grid_x}_{grid_y}"`` for ``UniformDegreeGridSystem``. The fixture supplies that
encoder alongside the grid.
"""

import pickle

import numpy as np
import pytest
from trajdl import (
    Coordinate,
    CoordinateSystem,
    RectangleBoundary,
    SimpleGridSystem,
    Trajectory,
    UniformDegreeGridSystem,
)

MIN_X, MIN_Y, MAX_X, MAX_Y = 104.04211, 30.65283, 104.12907, 30.72649
STEP = 0.0015


@pytest.fixture(params=["simple", "uniform"])
def grid_and_loc(request):
    boundary = RectangleBoundary(
        Coordinate.Wgs84(MIN_X, MIN_Y), Coordinate.Wgs84(MAX_X, MAX_Y)
    )
    if request.param == "simple":
        grid = SimpleGridSystem(boundary, step_x=STEP, step_y=STEP)
        return grid, lambda g, coord: str(g.locate_in_grid(coord))
    grid = UniformDegreeGridSystem(boundary, STEP)
    return grid, lambda g, coord: g.coord_to_grid_symbol(coord)


def _interior_coords(n: int = 200, seed: int = 0) -> list:
    rng = np.random.default_rng(seed)
    xs = rng.uniform(MIN_X + 1e-6, MAX_X - 1e-6, n)
    ys = rng.uniform(MIN_Y + 1e-6, MAX_Y - 1e-6, n)
    return [Coordinate.Wgs84(float(x), float(y)) for x, y in zip(xs, ys)]


def test_boundary_roundtrip(grid_and_loc):
    grid, _ = grid_and_loc
    assert grid.boundary.to_list() == [MIN_X, MIN_Y, MAX_X, MAX_Y]
    assert (grid.min_x, grid.min_y, grid.max_x, grid.max_y) == (
        MIN_X,
        MIN_Y,
        MAX_X,
        MAX_Y,
    )


def test_len_is_product_of_axes(grid_and_loc):
    grid, _ = grid_and_loc
    assert len(grid) == grid.num_x_grids * grid.num_y_grids
    assert (grid.num_x_grids, grid.num_y_grids) == (58, 50)


def test_coordinate_methods_agree(grid_and_loc):
    grid, loc_of = grid_and_loc
    for coord in _interior_coords():
        assert grid.in_boundary(coord)
        gc = grid.transform_coord_into_grid_coord(coord)
        cell_id = grid.locate_in_grid(coord)
        assert grid.coord_to_grid_symbol(coord) == f"G_{gc.grid_x}_{gc.grid_y}"
        assert grid.locate_by_grid_coordinate(gc) == cell_id
        assert grid.in_boundary_by_grid_coordinate(gc)
        assert tuple(grid.to_grid_coordinate(loc_of(grid, coord))) == tuple(gc)


def test_seq_methods_match_pointwise(grid_and_loc):
    grid, _ = grid_and_loc
    coords = _interior_coords(50, seed=1) + [
        Coordinate.Wgs84(MIN_X - 0.01, MIN_Y),
        Coordinate.Wgs84(MAX_X + 0.01, MAX_Y + 0.01),
    ]
    points = [[c.x, c.y] for c in coords]
    traj = Trajectory.from_list(points, CoordinateSystem.Wgs84)
    for seq in (traj, points):
        assert grid.in_boundary_seq(seq) == [grid.in_boundary(c) for c in coords]
        assert grid.locate_in_grid_seq(seq) == [grid.locate_in_grid(c) for c in coords]


def test_enumerate_grid_symbols(grid_and_loc):
    grid, _ = grid_and_loc
    pairs = grid.enumerate_grid_symbols()
    assert len(pairs) == len(grid)
    assert [cell_id for _, cell_id in pairs] == list(range(len(grid)))
    assert len({sym for sym, _ in pairs}) == len(grid)


def test_pickle_roundtrip(grid_and_loc):
    grid, _ = grid_and_loc
    loaded = pickle.loads(pickle.dumps(grid))
    assert type(loaded) is type(grid)
    assert loaded.boundary == grid.boundary
    assert len(loaded) == len(grid)
    coords = _interior_coords(50, seed=2)
    assert [loaded.locate_in_grid(c) for c in coords] == [
        grid.locate_in_grid(c) for c in coords
    ]
