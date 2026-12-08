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

import random

import numpy as np
from trajdl import Coordinate

from .utils import gps_to_web_mercator, web_mercator_to_gps


def test_coord():
    for _ in range(1000):
        lng, lat = random.uniform(-180, 180), random.uniform(-90, 90)
        coord = Coordinate.Wgs84(lng, lat)
        assert np.allclose(lng, coord.lng)
        assert np.allclose(lat, coord.lat)


def test_web_coord():
    for _ in range(1000):
        x, y = random.uniform(-20037508.342789244, 20037508.342789244), random.uniform(
            103672149.75803147, -103672149.75439242
        )
        coord = Coordinate.WebMercator(x, y)
        assert np.allclose(x, coord.x)
        assert np.allclose(y, coord.y)


def test_convert_gps_to_webmercator():
    for _ in range(1000):
        lng, lat = random.uniform(-180, 180), random.uniform(-90, 90)
        web_coord = Coordinate.Wgs84(lng, lat).to_web_mercator()
        web_coord_py = gps_to_web_mercator(lng, lat)
        assert np.allclose(web_coord_py[0], web_coord.x)
        assert np.allclose(web_coord_py[1], web_coord.y)


def test_convert_webmercator_to_gps():
    for _ in range(1000):
        x, y = random.uniform(-20037508.342789244, 20037508.342789244), random.uniform(
            103672149.75803147, -103672149.75439242
        )
        coord = Coordinate.WebMercator(x, y).to_wgs84()
        coord_py = web_mercator_to_gps(x, y)
        assert np.allclose(coord_py[0], coord.lng)
        assert np.allclose(coord_py[1], coord.lat)


def test_wgs84_unpack():
    # Test Coordinate.Wgs84 unpack via __iter__
    for _ in range(1000):
        lng, lat = random.uniform(-180, 180), random.uniform(-90, 90)
        coord = Coordinate.Wgs84(lng, lat)
        a, b = coord  # unpack should work with __iter__
        assert np.allclose(a, lng)
        assert np.allclose(b, lat)


def test_web_mercator_unpack():
    # Test Coordinate.WebMercator unpack via __iter__
    for _ in range(1000):
        x, y = random.uniform(-20037508.342789244, 20037508.342789244), random.uniform(
            103672149.75803147, -103672149.75439242
        )
        coord = Coordinate.WebMercator(x, y)
        a, b = coord  # unpack should work with __iter__
        assert np.allclose(a, x)
        assert np.allclose(b, y)


def test_unpack_iter_list():
    # Test that __iter__ allows list conversion
    lng, lat = 116.397, 39.916
    coord = Coordinate.Wgs84(lng, lat)
    values = list(coord)
    assert len(values) == 2
    assert np.allclose(values[0], lng)
    assert np.allclose(values[1], lat)
