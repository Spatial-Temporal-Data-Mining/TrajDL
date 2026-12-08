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

import re

import numpy as np
import pytest
from tqdm import tqdm
from trajdl import (
    Coordinate,
    CoordinateSystem,
    GridCoord,
    RectangleBoundary,
    SimpleGridSystem,
    Trajectory,
)


def _iter_cells(grid: SimpleGridSystem):
    for y_idx in range(grid.num_y_grids):
        for x_idx in range(grid.num_x_grids):
            min_x = grid.min_x + x_idx * grid.step_x
            min_y = grid.min_y + y_idx * grid.step_y
            max_x = min(grid.max_x, min_x + grid.step_x)
            max_y = min(grid.max_y, min_y + grid.step_y)
            yield (
                RectangleBoundary(
                    min_point=Coordinate.Wgs84(min_x, min_y),
                    max_point=Coordinate.Wgs84(max_x, max_y),
                ),
                grid.locate_in_grid(
                    Coordinate.Wgs84((max_x + min_x) / 2, (max_y + min_y) / 2)
                ),
            )


@pytest.fixture(scope="session", autouse=True)
def test_boundary() -> RectangleBoundary:
    rng = np.random.default_rng(seed=42)
    min_x = -8.690261
    min_y = 41.140092
    max_x = -8.549155
    max_y = 41.185969

    boundary = RectangleBoundary(
        Coordinate.Wgs84(min_x, min_y), Coordinate.Wgs84(max_x, max_y)
    )
    assert np.isclose(boundary.min_x, min_x)
    assert np.isclose(boundary.min_y, min_y)
    assert np.isclose(boundary.max_x, max_x)
    assert np.isclose(boundary.max_y, max_y)

    assert boundary.to_list() == [min_x, min_y, max_x, max_y]
    assert (
        RectangleBoundary.from_list([min_x, min_y, max_x, max_y]).to_list()
        == boundary.to_list()
    )

    err_msg = "Expected a list of 4 f64 values: [min_lng, min_lat, max_lng, max_lat]"
    with pytest.raises(ValueError, match=re.escape(err_msg)):
        RectangleBoundary.from_list([1, 2, 3])

    for _ in range(100):
        length = 100
        x_arr = rng.uniform(low=min_x - 0.1, high=max_x + 0.1, size=(length, 1))
        y_arr = rng.uniform(low=min_y - 0.1, high=max_y + 0.1, size=(length, 1))
        seq = Trajectory.from_numpy(
            np.concatenate([x_arr, y_arr], axis=1), CoordinateSystem.Wgs84
        )
        r2 = boundary.in_boundary_seq(seq)

        for x, y, r in zip(
            x_arr.squeeze(axis=1).tolist(), y_arr.squeeze(axis=1).tolist(), r2
        ):
            # TODO: 坐标系适配
            assert boundary.in_boundary(Coordinate.Wgs84(x, y)) == r

    return boundary


def test_simple_grid_system(traj_samples, test_boundary):
    step_x = 0.1 / 111.320 / 0.99974
    step_y = 0.1 / 110.574
    grid = SimpleGridSystem(
        test_boundary,
        step_x=step_x,
        step_y=step_y,
    )
    assert len(grid) == 158 * 51
    assert grid.num_x_grids == 158
    assert grid.num_y_grids == 51
    assert grid.locate_in_grid(Coordinate.Wgs84(-8.690261, 41.140092)) == 0
    assert not grid.in_boundary(Coordinate.Wgs84(-8.549155, 41.185969))
    assert grid.locate_in_grid(Coordinate.Wgs84(-8.549156, 41.185968)) == 158 * 51 - 1

    assert grid.locate_by_grid_coordinate(GridCoord(grid_x=157, grid_y=50)) == 8057
    assert grid.in_boundary_by_grid_coordinate(GridCoord(grid_x=157, grid_y=50))
    assert not grid.in_boundary_by_grid_coordinate(GridCoord(grid_x=157, grid_y=51))

    for sub_bound, _ in _iter_cells(grid):
        assert grid.in_boundary(Coordinate.Wgs84(sub_bound.min_x, sub_bound.min_y))
        assert grid.in_boundary(
            Coordinate.Wgs84(sub_bound.min_x, sub_bound.max_y - 1e-7)
        )
        assert grid.in_boundary(
            Coordinate.Wgs84(sub_bound.max_x - 1e-7, sub_bound.max_y - 1e-7)
        )
        assert grid.in_boundary(
            Coordinate.Wgs84(sub_bound.max_x - 1e-7, sub_bound.min_y)
        )

    with pytest.raises(ValueError):
        grid.to_grid_coordinate(str(158 * 51))

    assert grid.to_grid_coordinate(str(158 * 51 - 1)).grid_x == 157
    assert grid.to_grid_coordinate(str(158 * 51 - 1)).grid_y == 50
    assert grid.to_grid_coordinate(str(158 * 50)).grid_x == 0
    assert grid.to_grid_coordinate(str(158 * 50)).grid_y == 50

    with pytest.raises(ValueError):
        grid.to_grid_coordinate("abc")

    # Test GridCoord unpack via __iter__
    grid_coord = grid.to_grid_coordinate(str(158 * 51 - 1))
    gx, gy = grid_coord  # unpack should work with __iter__
    assert gx == 157
    assert gy == 50

    seq = Trajectory.from_list(
        [[-8.690261, 41.140092], [-8.690260, 41.140093], [-8.690262, 41.140091]],
        CoordinateSystem.Wgs84,
    )
    assert grid.in_boundary_seq(seq) == [True, True, False]


def test_grid_boundary_check_speed(traj_samples, test_boundary):
    step_x = 0.1 / 111.320 / 0.99974
    step_y = 0.1 / 110.574
    grid = SimpleGridSystem(
        test_boundary,
        step_x=step_x,
        step_y=step_y,
    )
    # TODO: 增加迭代器适配
    for seq in tqdm(traj_samples, desc="test in_boundary"):
        in_bound_list = [
            grid.in_boundary(Coordinate.Wgs84(lng, lat)) for lng, lat in seq.seq
        ]
        in_bound_np = grid.in_boundary_seq(seq)
        assert in_bound_list == in_bound_np


def test_grid_locate_check_speed(traj_samples, test_boundary):
    step_x = 0.1 / 111.320 / 0.99974
    step_y = 0.1 / 110.574
    grid = SimpleGridSystem(
        test_boundary,
        step_x=step_x,
        step_y=step_y,
    )
    # TODO: 坐标系适配
    for seq in tqdm(traj_samples, desc="test locate_in_grid"):
        locate_list = [
            grid.locate_in_grid(Coordinate.Wgs84(lng, lat)) for lng, lat in seq.seq
        ]
        locate_np = grid.locate_in_grid_seq(seq)
        assert locate_list == locate_np


def test_adjacent_cell_pairs_4x3():
    grid = SimpleGridSystem(
        boundary=RectangleBoundary(
            min_point=Coordinate.Wgs84(0.0, 0.0),
            max_point=Coordinate.Wgs84(4.0, 3.0),
        ),
        step_x=1.0,
        step_y=1.0,
    )
    pairs = grid.adjacent_cell_pairs()
    # 4 cols x 3 rows: vertical=4*2=8, horizontal=3*3=9, diag+1+1=3*2=6, diag+1-1=3*2=6 → 29
    assert len(pairs) == 29
    assert all(a != b for a, b in pairs)
    assert len(set(pairs)) == 29  # no duplicates


def test_adjacent_cell_pairs_1xN():
    grid = SimpleGridSystem(
        boundary=RectangleBoundary(
            min_point=Coordinate.Wgs84(0.0, 0.0),
            max_point=Coordinate.Wgs84(1.0, 5.0),
        ),
        step_x=1.0,
        step_y=1.0,
    )
    pairs = grid.adjacent_cell_pairs()
    # 1 col x 5 rows: vertical=1*4=4, horizontal=0, diag=0 → 4
    assert len(pairs) == 4


def test_adjacent_cell_pairs_column_major():
    boundary = RectangleBoundary(
        min_point=Coordinate.Wgs84(0.0, 0.0),
        max_point=Coordinate.Wgs84(3.0, 2.0),
    )
    grid = SimpleGridSystem(
        boundary=boundary, step_x=1.0, step_y=1.0, column_major=True
    )
    pairs = grid.adjacent_cell_pairs()
    # Same geometry as row-major 3x2, same count; ids differ
    grid_rm = SimpleGridSystem(boundary=boundary, step_x=1.0, step_y=1.0)
    assert len(pairs) == len(grid_rm.adjacent_cell_pairs())


def test_from_km_porto():
    # Porto bbox from gmvsae benchmark samples.py (scripts/benchmark/gmvsae/
    # scripts/samples.py: min_point=wgs84(-8.690261, 41.140092),
    # max_point=wgs84(-8.549155, 41.185969)); 0.1km x 0.1km cells → 158 x 51
    b = SimpleGridSystem(
        boundary=RectangleBoundary(
            min_point=Coordinate.Wgs84(-8.690261, 41.140092),
            max_point=Coordinate.Wgs84(-8.549155, 41.185969),
        ),
        step_x=0.01,
        step_y=0.01,
    ).boundary
    grid = SimpleGridSystem.from_km(b, 0.1, 0.1)
    assert grid.num_x_grids == 158
    assert grid.num_y_grids == 51


def test_from_km_integer_span():
    # Construct a boundary where span/step is exactly integer
    # step_y = 0.1/110.574; choose span_y = 10 * step_y
    step_y = 0.1 / 110.574
    b = SimpleGridSystem(
        boundary=RectangleBoundary(
            min_point=Coordinate.Wgs84(0.0, 0.0),
            max_point=Coordinate.Wgs84(1.0, 10 * step_y),
        ),
        step_x=0.01,
        step_y=0.01,
    ).boundary
    grid = SimpleGridSystem.from_km(b, 0.1, 0.1)
    assert grid.num_y_grids == 11  # floor(10)+1 = 11, ceil(10) = 10 → must be 11
