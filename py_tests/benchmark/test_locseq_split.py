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

import polars as pl
from trajdl.datasets.split import (
    split_checkins_by_global_day,
    to_session_prefixes,
    to_user_sequences,
)


def _checkin_df() -> pl.DataFrame:
    rows = [
        # user 1: one checkin on each of days 0-4 (5-day global range)
        (1, "a", 0),
        (1, "b", 86400),
        (1, "c", 2 * 86400),
        (1, "d", 3 * 86400),
        (1, "e", 4 * 86400),
        # user 2: two checkins on day 0, one on day 2
        (2, "a", 100),
        (2, "b", 200),
        (2, "c", 2 * 86400 + 100),
    ]
    return (
        pl.DataFrame(
            rows,
            schema={"user_id": pl.Int64, "loc_id": pl.Utf8, "ts": pl.Int64},
            orient="row",
        )
        .with_columns(pl.from_epoch("ts", time_unit="s").alias("check_in_time"))
        .select("user_id", "check_in_time", "loc_id")
    )


def test_split_checkins_by_global_day_boundaries():
    # 5 days * 0.6 -> train days [0, 3); 0.8 -> val [3, 4); test [4, 5)
    train_df, val_df, test_df = split_checkins_by_global_day(_checkin_df())

    assert train_df["ts"].to_list() == [0, 86400, 2 * 86400, 100, 200, 2 * 86400 + 100]
    assert val_df["ts"].to_list() == [3 * 86400]
    assert test_df["ts"].to_list() == [4 * 86400]

    for df in (train_df, val_df, test_df):
        assert df.equals(df.sort("user_id", "ts"))


def test_split_checkins_by_global_day_shares_boundaries_across_users():
    # user 2 has no val-day checkins at all: the split is by global day index,
    # not per-user day ranks (unlike split_locseq_by_day)
    train_df, val_df, _ = split_checkins_by_global_day(_checkin_df())
    assert set(train_df.filter(pl.col("user_id") == 2)["ts"].to_list()) == {
        100,
        200,
        2 * 86400 + 100,
    }
    assert val_df.filter(pl.col("user_id") == 2).height == 0


def test_to_user_sequences():
    train_df, _, _ = split_checkins_by_global_day(_checkin_df())
    seq_df = to_user_sequences(train_df)

    assert seq_df.height == 2
    assert seq_df["loc_seq"].to_list() == [
        ["a", "b", "c"],
        ["a", "b", "c"],
    ]
    assert seq_df["ts_seq"].to_list() == [
        [0, 86400, 2 * 86400],
        [100, 200, 2 * 86400 + 100],
    ]


def test_to_session_prefixes():
    # sessions split at gaps strictly greater than 12h
    df = pl.DataFrame(
        {
            "user_id": [1, 1, 1, 2, 2, 3, 3, 3],
            "loc_id": ["a", "b", "c", "x", "y", "p", "q", "r"],
            "ts": [0, 43200, 86400, 0, 43201, 0, 100, 200],
        },
        schema={"user_id": pl.Int64, "loc_id": pl.Utf8, "ts": pl.Int64},
    )

    prefixes = to_session_prefixes(df)

    # user 1: gaps are exactly 12h (not > 12h) -> one session [a,b,c]
    # user 2: gap 43201 > 43200 -> two singleton sessions -> no prefixes
    # user 3: one session [p,q,r] -> prefixes [p,q] and [p,q,r]
    assert sorted(map(tuple, prefixes["loc_seq"].to_list())) == [
        ("a", "b"),
        ("a", "b", "c"),
        ("p", "q"),
        ("p", "q", "r"),
    ]
    loc_ts = dict(
        zip(map(tuple, prefixes["loc_seq"].to_list()), prefixes["ts_seq"].to_list())
    )
    assert loc_ts[("p", "q")] == [0, 100]
    assert loc_ts[("p", "q", "r")] == [0, 100, 200]
    assert loc_ts[("a", "b")] == [0, 43200]
