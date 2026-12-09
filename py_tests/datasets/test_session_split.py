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

from datetime import datetime, timedelta

import polars as pl
from trajdl.datasets.split import split_sessions_by_user, to_sessions


def _df():
    """User A: 12 check-ins, gap pattern creates 2 sessions.
    User B: 3 check-ins (below min_session_len=5 -> dropped).
    """
    base = datetime(2020, 1, 1)
    rows = []
    # User A: 6 points at 1h intervals, then 80h gap, then 6 more
    for i in range(6):
        rows.append(("A", f"loc{i}", base + timedelta(hours=i)))
    for i in range(6):
        rows.append(("A", f"loc{i + 6}", base + timedelta(hours=80 + i)))
    # User B: 3 points
    for i in range(3):
        rows.append(("B", f"loc{i}", base + timedelta(hours=i)))
    return pl.DataFrame(
        rows, schema=["user_id", "loc_id", "check_in_time"], orient="row"
    )


def test_gap_splits():
    result = to_sessions(
        _df(), gap_hours=72.0, min_session_len=5, min_sessions_per_user=1
    )
    a_sessions = result.filter(pl.col("user_id") == "A")
    assert a_sessions.height == 2
    assert a_sessions["loc_seq"].list.len().to_list() == [6, 6]


def test_min_session_len_filters():
    result = to_sessions(
        _df(), gap_hours=72.0, min_session_len=5, min_sessions_per_user=1
    )
    assert result.filter(pl.col("user_id") == "B").height == 0


def test_min_sessions_per_user():
    result = to_sessions(
        _df(), gap_hours=72.0, min_session_len=5, min_sessions_per_user=3
    )
    # User A has 2 sessions < 3 -> dropped
    assert result.height == 0


def test_max_session_len():
    base = datetime(2020, 1, 1)
    rows = [("A", f"loc{i}", base + timedelta(minutes=30 * i)) for i in range(15)]
    df = pl.DataFrame(rows, schema=["user_id", "loc_id", "check_in_time"], orient="row")
    result = to_sessions(df, gap_hours=72.0, max_session_len=10, min_session_len=1)
    # >10 triggers new session: first 11, then 4
    assert result["loc_seq"].list.len().to_list() == [11, 4]


def test_min_gap_drops():
    base = datetime(2020, 1, 1)
    rows = [
        ("A", "loc0", base),
        ("A", "loc1", base + timedelta(minutes=5)),
        ("A", "loc2", base + timedelta(minutes=20)),
        ("A", "loc3", base + timedelta(minutes=30)),
        ("A", "loc4", base + timedelta(minutes=40)),
        ("A", "loc5", base + timedelta(minutes=50)),
    ]
    df = pl.DataFrame(rows, schema=["user_id", "loc_id", "check_in_time"], orient="row")
    result = to_sessions(df, gap_hours=72.0, min_gap_minutes=10.0, min_session_len=1)
    # Drop check-ins <= 10min apart (gap measured from the previous point's
    # ts, dropped points still advance it): loc1 dropped (5min from loc0);
    # loc2 kept (15min from loc1's dropped ts); loc3-loc5 each exactly 10min
    # from the previous (dropped) ts -> dropped.
    assert result["loc_seq"].to_list()[0] == ["loc0", "loc2"]


def test_min_gap_zero_keeps_same_second_points():
    """Regression pin (post-p8-verify bisect): with the default
    ``min_gap_minutes=0.0`` the filter is fully disabled — same-second
    check-ins survive. The ``<=`` boundary introduced by 5b53944 made the
    default drop same-second points, silently rewriting TALE author-protocol
    sessions (published acc@1 0.066164 -> 0.057967). Explicit positive
    values keep the DeepMove ``<=`` semantics (see test_min_gap_drops).
    """
    base = datetime(2020, 1, 1)
    rows = [
        ("A", "loc0", base),
        ("A", "loc1", base),  # same second as loc0
        ("A", "loc2", base + timedelta(minutes=1)),
        ("A", "loc3", base + timedelta(minutes=1)),  # same second as loc2
    ]
    df = pl.DataFrame(rows, schema=["user_id", "loc_id", "check_in_time"], orient="row")
    result = to_sessions(df, gap_hours=72.0, min_session_len=1)
    assert result["loc_seq"].to_list()[0] == ["loc0", "loc1", "loc2", "loc3"]


def test_split_sessions_by_user():
    result = to_sessions(
        _df(), gap_hours=72.0, min_session_len=5, min_sessions_per_user=1
    )
    splits = split_sessions_by_user(result, ratios=(0.5, 0.5))
    assert len(splits) == 2
    assert sum(s.height for s in splits) == result.height
    # Per-user temporal split: user A's 2 sessions are chunked 1/1, so both
    # splits contain user A (first session in split 0, second in split 1).
    assert all(s.filter(pl.col("user_id") == "A").height == 1 for s in splits)
    assert splits[0]["session_id"].to_list() == [0]
    assert splits[1]["session_id"].to_list() == [1]
    assert splits[0].columns == result.columns


def test_split_sessions_by_user_multi_user():
    # User A: 4 sessions, user B: 6 sessions; ratios (0.5, 0.5) chunk each
    # user's own sessions temporally (A: 2/2, B: 3/3).
    sessions = pl.DataFrame(
        {
            "user_id": ["A"] * 4 + ["B"] * 6,
            "session_id": list(range(4)) + list(range(6)),
        }
    )
    splits = split_sessions_by_user(sessions, ratios=(0.5, 0.5))
    assert len(splits) == 2
    for split, expected in zip(
        splits, [{"A": [0, 1], "B": [0, 1, 2]}, {"A": [2, 3], "B": [3, 4, 5]}]
    ):
        for user, session_ids in expected.items():
            got = split.filter(pl.col("user_id") == user)["session_id"].to_list()
            assert got == session_ids


def test_to_session_prefixes_unchanged():
    """Existing TALE callers must not break."""
    from trajdl.datasets.split import to_session_prefixes

    base = datetime(2020, 1, 1)
    rows = [("A", f"loc{i}", base + timedelta(hours=i)) for i in range(8)]
    df = pl.DataFrame(rows, schema=["user_id", "loc_id", "check_in_time"], orient="row")
    result = to_session_prefixes(df, gap_hours=12.0)
    assert result.height > 0  # prefixes emitted


def test_keep_locs_skips_without_advancing_last_ts():
    base = datetime(2020, 1, 1)
    rows = [
        ("A", "keep0", base),
        ("A", "drop", base + timedelta(hours=80)),
        ("A", "keep1", base + timedelta(hours=81)),
    ]
    df = pl.DataFrame(rows, schema=["user_id", "loc_id", "check_in_time"], orient="row")
    # 'drop' is skipped entirely (last_ts not advanced), so keep0 -> keep1
    # gap is 81h > 72h -> two sessions; with min_session_len=1 both survive.
    result = to_sessions(
        df, gap_hours=72.0, keep_locs={"keep0", "keep1"}, min_session_len=1
    )
    assert result["loc_seq"].to_list() == [["keep0"], ["keep1"]]


def test_integer_ts_and_custom_keys():
    df = pl.DataFrame(
        {
            "uid": ["A", "A", "A"],
            "poi": ["x", "y", "z"],
            "t": [0, 3600, 200000],
        }
    )
    result = to_sessions(df, user_key="uid", loc_key="poi", ts_key="t", gap_hours=12.0)
    assert result.columns == ["user_id", "session_id", "loc_seq", "ts_seq"]
    assert result["session_id"].to_list() == [0, 1]
    assert result["loc_seq"].to_list() == [["x", "y"], ["z"]]
    assert result["ts_seq"].to_list() == [[0, 3600], [200000]]
