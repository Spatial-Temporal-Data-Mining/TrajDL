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

import math

import pytest
from trajdl.ops import consecutive_deltas, haversine_km


def test_haversine_known():
    # Porto → Lisbon: ~275 km (approximate)
    d = haversine_km(-8.61, 41.15, -9.14, 38.72)
    assert 270 < d < 280


def test_haversine_zero():
    assert haversine_km(10.0, 20.0, 10.0, 20.0) == 0.0


def test_haversine_vs_polars_reference():
    # Reference: the polars haversine in stlstm/scripts/samples.py
    R = 6371.0
    lng1, lat1, lng2, lat2 = -8.6, 41.1, -8.5, 41.2
    p1, p2 = math.radians(lat1), math.radians(lat2)
    dp = p2 - p1
    dl = math.radians(lng2 - lng1)
    a = math.sin(dp / 2) ** 2 + math.cos(p1) * math.cos(p2) * math.sin(dl / 2) ** 2
    ref = 2 * R * math.asin(math.sqrt(a))
    assert abs(haversine_km(lng1, lat1, lng2, lat2) - ref) < 1e-9


def test_haversine_custom_radius():
    default = haversine_km(-8.6, 41.1, -8.5, 41.2)
    doubled = haversine_km(-8.6, 41.1, -8.5, 41.2, radius_km=2 * 6371.0)
    assert abs(doubled - 2 * default) < 1e-9


def test_consecutive_deltas_basic():
    coords = [(-8.6, 41.1), (-8.59, 41.11), (-8.58, 41.12)]
    ts = [1000, 1015, 1030]
    dists, dts = consecutive_deltas(coords, ts)
    assert len(dists) == 3
    assert dists[0] == 0.0  # zero_first
    assert dts[0] == 0.0
    assert dts[1] == 15.0
    assert dts[2] == 15.0
    assert dists[1] > 0


def test_consecutive_deltas_no_zero():
    coords = [(-8.6, 41.1), (-8.59, 41.11)]
    ts = [1000, 1015]
    dists, dts = consecutive_deltas(coords, ts, zero_first=False)
    assert dists[0] > 0
    assert dts[0] == 15.0


def test_consecutive_deltas_matches_haversine():
    coords = [(-8.6, 41.1), (-8.59, 41.11), (-8.58, 41.12)]
    ts = [1000, 1015, 1030]
    dists, _ = consecutive_deltas(coords, ts)
    for i in range(1, len(coords)):
        ref = haversine_km(*coords[i - 1], *coords[i])
        assert abs(dists[i] - ref) < 1e-12


def test_consecutive_deltas_empty():
    dists, dts = consecutive_deltas([], [])
    assert dists == []
    assert dts == []
    dists, dts = consecutive_deltas([], [], zero_first=False)
    assert dists == []
    assert dts == []


def test_consecutive_deltas_single_point():
    dists, dts = consecutive_deltas([(-8.6, 41.1)], [1000])
    assert dists == [0.0]
    assert dts == [0.0]
    dists, dts = consecutive_deltas([(-8.6, 41.1)], [1000], zero_first=False)
    assert dists == []
    assert dts == []


def test_consecutive_deltas_length_mismatch():
    with pytest.raises(ValueError):
        consecutive_deltas([(-8.6, 41.1), (-8.59, 41.11)], [1000])
