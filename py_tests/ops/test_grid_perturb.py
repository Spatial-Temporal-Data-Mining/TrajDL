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

"""Tests for the grid-cell perturbation op ``perturb_locseq``."""

import pytest
from trajdl import Coordinate, LocSeq, RectangleBoundary
from trajdl.grid import SimpleGridSystem
from trajdl.ops import perturb_locseq, seed_augmentation_rng


def _grid():
    # 5x5 grid: cells G_0_0 .. G_4_4
    return SimpleGridSystem(
        boundary=RectangleBoundary(
            min_point=Coordinate.Wgs84(0.0, 0.0),
            max_point=Coordinate.Wgs84(5.0, 5.0),
        ),
        step_x=1.0,
        step_y=1.0,
    )


def _seq():
    return LocSeq.from_list(
        [
            "G_0_0",
            "G_1_0",
            "G_2_0",
            "G_3_0",
            "G_4_0",
            "G_0_1",
            "G_1_1",
            "G_2_1",
            "G_3_1",
            "G_4_1",
        ]
    )


def test_prob_zero_identity():
    seed_augmentation_rng(42)
    seq = _seq()
    result = perturb_locseq(seq, _grid(), level=2, prob=0.0, keep_endpoints=True)
    assert result.seq == seq.seq


def test_endpoints_preserved():
    seed_augmentation_rng(42)
    seq = _seq()
    result = perturb_locseq(seq, _grid(), level=2, prob=1.0, keep_endpoints=True)
    assert result[0] == seq[0]
    assert result[-1] == seq[-1]


def test_all_in_bounds():
    seed_augmentation_rng(42)
    grid = _grid()
    result = perturb_locseq(_seq(), grid, level=3, prob=1.0, keep_endpoints=False)
    assert len(result) == 10
    for symbol in result.seq:
        assert symbol is not None
        prefix, x, y = symbol.split("_")
        assert prefix == "G"
        assert 0 <= int(x) < grid.num_x_grids
        assert 0 <= int(y) < grid.num_y_grids


def test_determinism():
    seed_augmentation_rng(7)
    a = perturb_locseq(_seq(), _grid(), level=2, prob=0.5, keep_endpoints=True)
    seed_augmentation_rng(7)
    b = perturb_locseq(_seq(), _grid(), level=2, prob=0.5, keep_endpoints=True)
    assert a.seq == b.seq


def test_none_passthrough():
    seed_augmentation_rng(42)
    seq = LocSeq.from_list(["G_0_0", None, "G_2_2", None, "G_4_4"])
    result = perturb_locseq(seq, _grid(), level=1, prob=1.0, keep_endpoints=False)
    assert result[1] is None
    assert result[3] is None


def test_prob_one_perturbs_interior():
    seed_augmentation_rng(42)
    seq = _seq()
    result = perturb_locseq(seq, _grid(), level=1, prob=1.0, keep_endpoints=True)
    # interior cells all draw an offset; at least one must move to a
    # different in-bounds cell (level=1 keeps most moves in bounds)
    assert any(a != b for a, b in zip(result.seq[1:-1], seq.seq[1:-1]))


def test_invalid_prob_raises():
    seq = _seq()
    with pytest.raises(Exception):
        perturb_locseq(seq, _grid(), level=1, prob=1.5, keep_endpoints=True)
    with pytest.raises(Exception):
        perturb_locseq(seq, _grid(), level=1, prob=-0.1, keep_endpoints=True)


def test_invalid_level_raises():
    seq = _seq()
    with pytest.raises(Exception):
        perturb_locseq(seq, _grid(), level=0, prob=0.5, keep_endpoints=True)


def test_empty_and_short_seqs():
    seed_augmentation_rng(42)
    grid = _grid()
    empty = LocSeq.from_list([])
    assert perturb_locseq(empty, grid, level=1, prob=1.0, keep_endpoints=True).seq == []
    single = LocSeq.from_list(["G_2_2"])
    assert (
        perturb_locseq(single, grid, level=1, prob=1.0, keep_endpoints=True).seq
        == single.seq
    )
    pair = LocSeq.from_list(["G_2_2", "G_3_3"])
    assert (
        perturb_locseq(pair, grid, level=1, prob=1.0, keep_endpoints=True).seq
        == pair.seq
    )
