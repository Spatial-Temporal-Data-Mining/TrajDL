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

"""TrajMamba input feature layout contract (consistent with the authors' source ``TrajMamba/data.py``).

Each trajectory point expands into 8 numeric feature columns (produced by the
benchmark-layer preprocessing):

===== ======== ==========================
Col   Name     Meaning
===== ======== ==========================
0     lng      longitude (before WebMercator)

1     lat      latitude
2     ts       epoch seconds (rebased against BASE_TIME to avoid fp32 precision loss)
3     dt       seconds since the first point of the trajectory
4     road     road-segment id (``nn.Embedding`` index)
5     speed    distance to the previous point / time difference (0 at the last point)
6     acc      rate of change of speed (0 at the last point)
7     angle    heading angle (0 at the last point)
===== ======== ==========================

The model consumes the column groups sliced by :data:`FEATURE_COL_GROUPS`; the padding value is 0.
"""

from datetime import datetime, timedelta, timezone

# 作者 trips 表的列名契约（TrajMamba/data.py 同名常量）
TRAJ_ID_COL = "trip"
X_COL = "lng"
Y_COL = "lat"
T_COL = "timestamp"
DT_COL = "delta_t"
ROAD_COL = "road"
V_COL = "speed"
ACC_COL = "acc"
ANGLE_COL = "courseAngle"

FEATURE_COL_GROUPS = {
    "spatial": [0, 1],
    "temporal": [2, 3],
    "road": 4,
    "high_order_features": [5, 6, 7],
}
SPATIAL_COLS = FEATURE_COL_GROUPS["spatial"]
TEMPORAL_COLS = FEATURE_COL_GROUPS["temporal"]
HIGH_ORDER_COLS = FEATURE_COL_GROUPS["high_order_features"]
NUM_FEATURES = 8
FEATURE_PAD = 0
MIN_TRIP_LEN = 5
MAX_TRIP_LEN = 120

# Timestamp origin rebasing: avoid precision loss when timestamps are cast to
# torch.float32 together with the other features ([13] calendar-ops ruling).
# All calendar arithmetic in this module is UTC-pinned: the wall-clock time is
# converted to epoch seconds exactly as the pre-migration naive datetime
# did (naive wall clock read as UTC), so the result never depends on
# the machine timezone.
BASE_TIME = datetime(2018, 9, 29, 0, 0, 0, tzinfo=timezone.utc)


def get_last_monday(start_time: datetime) -> float:
    """Epoch seconds of midnight (UTC) of the week anchor preceding ``start_time``.

    Kept name and ``(weekday() + 1) % 7`` back-offset of the authors' original
    implementation — the formula resolves to the most recent Sunday's midnight
    (a Sunday input resolves to its own midnight), which the port preserves
    verbatim; the golden lock in py_tests pins it.
    """
    # Authors' back-offset, kept verbatim (do not "correct" to weekday()).
    days_to_monday = (start_time.weekday() + 1) % 7
    last_monday = start_time - timedelta(days=days_to_monday)
    last_monday_at_midnight = last_monday.replace(
        hour=0, minute=0, second=0, microsecond=0
    )
    return last_monday_at_midnight.timestamp()
