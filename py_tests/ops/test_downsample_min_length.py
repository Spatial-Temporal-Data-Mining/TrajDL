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

"""Tests for the ``min_length`` retry parameter of ``downsampling``.

Note: ``Trajectory.to_numpy()`` returns ``(coords, coord_system)``, so
equality assertions compare the coordinate arrays (``[0]``) — comparing
the raw tuples with ``np.array_equal`` is always False for object arrays.
"""

import numpy as np
import pytest
from trajdl import CoordinateSystem, Trajectory
from trajdl.ops import downsampling, seed_augmentation_rng


def _traj(n=20):
    coords = np.stack([np.linspace(-8.6, -8.5, n), np.linspace(41.1, 41.2, n)], axis=1)
    return Trajectory.from_numpy(coords, CoordinateSystem.Wgs84)


def test_min_length_guarantee():
    seed_augmentation_rng(42)
    result = downsampling(_traj(20), 0.7, False, False, min_length=10)
    assert len(result) >= 10


def test_min_length_zero_is_current_behavior():
    seed_augmentation_rng(42)
    a = downsampling(_traj(20), 0.7, False, False)
    seed_augmentation_rng(42)
    b = downsampling(_traj(20), 0.7, False, False, min_length=0)
    assert np.array_equal(a.to_numpy()[0], b.to_numpy()[0])


def test_min_length_impossible_raises():
    seed_augmentation_rng(42)
    with pytest.raises(Exception):
        downsampling(_traj(20), 1.0, False, False, min_length=10)


def test_min_length_determinism():
    seed_augmentation_rng(7)
    a = downsampling(_traj(30), 0.5, False, False, min_length=15)
    seed_augmentation_rng(7)
    b = downsampling(_traj(30), 0.5, False, False, min_length=15)
    assert np.array_equal(a.to_numpy()[0], b.to_numpy()[0])
