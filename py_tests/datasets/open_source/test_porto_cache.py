# Copyright 2026 All authors of TrajDL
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

"""Porto cache-face reader: pair-order contract, batching, digest pin.

``read_porto_trips`` is the batched read behind ``PortoDataset.cache()``.
These teeth drive one small synthetic ``train.csv``-shaped file through the
real transformation expression of that face and pin:

* the stored ``POLYLINE`` element order — every pair is ``[longitude,
  latitude]`` (longitude first), matching the documented contract;
* batch-boundary invariance — the streamed ``chunk_size`` never moves a value
  or a row (row order = raw CSV order);
* a whole-frame mmh3 digest pin — any future reader migration that shifts
  content (dtypes, nulls, decoded pairs) turns red here;
* no ``DeprecationWarning`` from the polars batch API used by the face.
"""

import csv
import warnings

import pytest
from trajdl.datasets.open_source.conf_porto import read_porto_trips
from trajdl.datasets.open_source.hasher import Hasher

# Real train.csv header (all nine columns, in file order).
HEADER = [
    "TRIP_ID",
    "CALL_TYPE",
    "ORIGIN_CALL",
    "ORIGIN_STAND",
    "TAXI_ID",
    "TIMESTAMP",
    "DAY_TYPE",
    "MISSING_DATA",
    "POLYLINE",
]

# Longitude-first pairs (Porto sits near lon ~= -8.6, lat ~= 41.1), plus a
# missing-data trip whose empty polyline must land as null — mirroring the
# corpus's own shapes.
ROWS = [
    [
        "1001",
        "B",
        "",
        "7",
        "20000596",
        "1372637303",
        "A",
        "False",
        "[[-8.639847,41.159826],[-8.640351,41.159871]]",
    ],
    ["1002", "C", "", "", "", "", "A", "True", ""],
    [
        "1003",
        "A",
        "12",
        "",
        "20000597",
        "1372637403",
        "U",
        "False",
        "[[0.5,1.5],[2.25,3.75]]",
    ],
    ["1004", "B", "3", "", "20000598", "1372637503", "A", "False", "[[-9.5,40.25]]"],
]

# mmh3 stable digest of the 4-row frame below (schema + row count + null
# counts + sampled rows); harvested from the shipped reader on polars 1.40.1.
TRIPS_DIGEST = "6c61c13a32a0189e6aac9e87a99dd647"


def _write_train_csv(tmp_path):
    path = tmp_path / "train.csv"
    with open(path, "w", newline="") as f:
        writer = csv.writer(f)
        writer.writerow(HEADER)
        writer.writerows(ROWS)
    return str(path)


@pytest.fixture()
def train_csv(tmp_path):
    return _write_train_csv(tmp_path)


def test_polyline_pairs_are_longitude_first(train_csv):
    trips = read_porto_trips(train_csv, chunk_size=2)
    polylines = trips["POLYLINE"].to_list()

    # Element 0 is the longitude, element 1 the latitude — the raw JSON pair
    # order, carried through verbatim by the cache face.
    assert polylines[0] == [[-8.639847, 41.159826], [-8.640351, 41.159871]]
    assert [pair[0] for pair in polylines[0]] == [-8.639847, -8.640351]
    assert [pair[1] for pair in polylines[0]] == [41.159826, 41.159871]
    assert polylines[2] == [[0.5, 1.5], [2.25, 3.75]]
    assert polylines[3] == [[-9.5, 40.25]]
    # the missing-data trip keeps a null polyline (no invented coordinates)
    assert polylines[1] is None


def test_row_order_and_other_columns_follow_csv_order(train_csv):
    trips = read_porto_trips(train_csv, chunk_size=2)
    assert trips["TRIP_ID"].to_list() == ["1001", "1002", "1003", "1004"]
    assert trips["MISSING_DATA"].to_list() == [False, True, False, False]
    assert trips["ORIGIN_CALL"].to_list() == [None, None, 12, 3]


def test_batch_boundaries_never_move_content(train_csv):
    # one row per batch vs the shipped default chunking: same frame.
    assert read_porto_trips(train_csv, chunk_size=1).equals(read_porto_trips(train_csv))


def test_digest_pin(train_csv):
    trips = read_porto_trips(train_csv, chunk_size=1).to_arrow()
    assert trips.num_rows == len(ROWS)  # liveness: the frame is materialized
    digest = Hasher("mmh3").digest_arrow_stable(trips)
    assert digest == TRIPS_DIGEST, (
        "read_porto_trips output drifted from the pinned digest — the "
        "migration must keep schema, row order, nulls and decoded pairs"
    )


def test_reader_emits_no_deprecation_warning(train_csv):
    with warnings.catch_warnings():
        warnings.simplefilter("error", DeprecationWarning)
        read_porto_trips(train_csv, chunk_size=2)
