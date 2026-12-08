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

"""Order-determinism teeth for the stlstm benchmark sample preparation.

The emitted train/val/test files must come out in exactly the same row order
on every run: a user checking in twice within the same second must never be
able to swap rows between two runs of the same data. These tests feed
fixtures with deliberate same-second duplicates through the preparation
functions under several input shuffles and assert one exact expected order
every time.
"""

import calendar
import importlib.util
import math
from datetime import datetime, timedelta
from pathlib import Path

import polars as pl
import pytest

REPO_ROOT = Path(__file__).resolve().parents[2]
SAMPLES_PATH = REPO_ROOT / "scripts" / "benchmark" / "stlstm" / "scripts" / "samples.py"


@pytest.fixture(scope="module")
def stlstm_samples():
    """The benchmark module loaded by path (samples.py is a script, not a
    package module).
    """
    spec = importlib.util.spec_from_file_location(
        "stlstm_benchmark_samples", SAMPLES_PATH
    )
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


BASE_TIME = datetime(2020, 1, 1, 0, 0, 0)


def _t(seconds: int) -> datetime:
    return BASE_TIME + timedelta(seconds=seconds)


def _haversine_km(lat1, lng1, lat2, lng2):
    """Same great-circle formula the preparation uses (radius 6371 km)."""
    p1, p2 = math.radians(lat1), math.radians(lat2)
    dlat, dlng = math.radians(lat2 - lat1), math.radians(lng2 - lng1)
    a = math.sin(dlat / 2) ** 2 + math.cos(p1) * math.cos(p2) * math.sin(dlng / 2) ** 2
    return 2 * math.asin(math.sqrt(a)) * 6371


@pytest.fixture()
def tied_checkins() -> pl.DataFrame:
    """Check-ins with same-second duplicates in two shapes.

    * user ``u1``: five check-ins on one day, two of them in the same second
      at different places (loc "b" and "c"). The two tied rows are listed in
      reversed loc order so the correct output order cannot be "input order".
    * user ``u2``: five check-ins on one day starting with two fully
      identical rows, plus a two-row day that the session length filter drops.
    """
    return pl.DataFrame(
        {
            "user_id": ["u1"] * 5 + ["u2"] * 5 + ["u2"] * 2,
            "check_in_time": [
                _t(0),
                _t(10),
                _t(10),
                _t(20),
                _t(30),  # u1: tied second (c, b)
                _t(0),
                _t(0),
                _t(5),
                _t(10),
                _t(15),  # u2 day 1: identical pair
                _t(100),
                _t(110),  # u2 day 2: dropped (too short)
            ],
            "lat": [10.0, 11.0, 10.5, 12.0, 13.0, 1.0, 1.0, 2.0, 3.0, 4.0, 9.0, 9.5],
            "lng": [20.0, 20.0, 20.0, 20.0, 20.0, 2.0, 2.0, 3.0, 4.0, 5.0, 9.0, 9.5],
            "loc_id": [
                "a",
                "c",
                "b",
                "d",
                "e",  # u1: "c" listed before tied "b"
                "x",
                "x",
                "y",
                "z",
                "w",  # u2: identical duplicate pair
                "m",
                "n",
            ],
        }
    )


def _expected_tied_order() -> list[tuple[str, int, str]]:
    """Exact expected (user_id, second, loc_id) rows after preparation.

    Same-second rows resolve by location id ascending, so u1's tied rows must
    come out "b" then "c" even though the input lists "c" first.
    """
    return [
        ("u1", 0, "a"),
        ("u1", 10, "b"),
        ("u1", 10, "c"),
        ("u1", 20, "d"),
        ("u1", 30, "e"),
        ("u2", 0, "x"),
        ("u2", 0, "x"),
        ("u2", 5, "y"),
        ("u2", 10, "z"),
        ("u2", 15, "w"),
        ("u2", 100, "m"),
        ("u2", 110, "n"),
    ]


@pytest.mark.parametrize("seed", [0, 1, 2, 3, 4])
def test_detail_row_order_is_fully_determined(stlstm_samples, tied_checkins, seed):
    """Row-by-row output order of the per-day detail step is fixed by the
    data alone: shuffling the input rows under different seeds must not move
    any output row, including the same-second duplicates.
    """
    shuffled = tied_checkins.sample(fraction=1.0, shuffle=True, seed=seed)
    detail = stlstm_samples.build_detail_df(shuffled)
    got = [
        (r["user_id"], (r["check_in_time"] - BASE_TIME).seconds, r["loc_id"])
        for r in detail.iter_rows(named=True)
    ]
    assert got == _expected_tied_order(), f"seed={seed}"


@pytest.mark.parametrize("seed", [0, 1, 2, 3, 4])
def test_detail_delta_columns_follow_pinned_order(stlstm_samples, tied_checkins, seed):
    """The delta columns (which depend on row order) land on exactly the
    expected rows for the tied pairs, under every input shuffle.
    """
    shuffled = tied_checkins.sample(fraction=1.0, shuffle=True, seed=seed)
    detail = stlstm_samples.build_detail_df(shuffled)
    u1 = detail.filter(pl.col("user_id") == "u1")
    # First row of the day zeroes both deltas; then the tied pair follows "b",
    # whose second row shares its second (ts_delta 0) and its place distance.
    assert u1["ts_delta"].to_list() == [0, 10, 0, 10, 10]
    dis = u1["dis_delta"].to_list()
    assert dis[0] == 0.0
    expected_b_to_c = _haversine_km(10.5, 20.0, 11.0, 20.0)
    assert dis[2] == pytest.approx(expected_b_to_c, abs=1e-9)
    # Misaligning the tied pair would instead put the a->b or c->d distance
    # here; those differ from b->c by kilometres, so 1e-6 is a safe margin.
    assert dis[1] == pytest.approx(_haversine_km(10.0, 20.0, 10.5, 20.0), abs=1e-6)


@pytest.mark.parametrize("seed", [0, 1, 2, 3, 4])
def test_session_sequences_aligned_and_deterministic(
    stlstm_samples, tied_checkins, seed
):
    """The three per-session sequences (locations, time deltas, distances)
    come out in the exact pinned order, aligned position by position, even
    when the day contains same-second check-ins and even after shuffling.
    """
    shuffled = tied_checkins.sample(fraction=1.0, shuffle=True, seed=seed)
    sessions = stlstm_samples.build_sessions(stlstm_samples.build_detail_df(shuffled))
    u1 = sessions.filter(pl.col("user_id") == "u1")
    assert u1.height == 1  # the short u2 day is filtered out
    assert u1["loc_seq"].to_list()[0] == ["a", "b", "c", "d", "e"]
    assert u1["ts_delta"].to_list()[0] == [0, 10, 0, 10, 10]
    dis = u1["dis_delta"].to_list()[0]
    assert dis[0] == 0.0
    assert dis[2] == pytest.approx(_haversine_km(10.5, 20.0, 11.0, 20.0), abs=1e-9)
    # polars converts naive datetimes treating them as UTC:
    assert u1["start_ts"].to_list()[0] == pytest.approx(
        calendar.timegm(BASE_TIME.timetuple()), abs=1e-6
    )


def _synthetic_sessions() -> pl.DataFrame:
    """Ten sessions for each of two users, with no same start times inside a
    user but the two users sharing start times (so only (user, start) is a
    unique key, exactly as the real pipeline guarantees).
    """
    rows = []
    for user in ("u1", "u2"):
        for k in range(10):
            rows.append(
                {
                    "user_id": user,
                    "loc_seq": [f"{user}_p{k}_{i}" for i in range(4)],
                    "ts_delta": [0, k, k + 1, k + 2],
                    "dis_delta": [0.0, float(k), float(k + 1), float(k + 2)],
                    "start_ts": 1_000_000.0 + k * 86_400.0,
                }
            )
    return pl.DataFrame(rows)


def _expected_splits(sessions: pl.DataFrame):
    """Reference 6:2:2 split in plain python: per user, sessions numbered by
    start time, rank <= 60% train, <= 80% validation, else test.
    """
    out = {"train": [], "val": [], "test": []}
    for user in ("u1", "u2"):
        user_rows = sorted(
            (r for r in sessions.iter_rows(named=True) if r["user_id"] == user),
            key=lambda r: r["start_ts"],
        )
        n = len(user_rows)
        for rank, r in enumerate(user_rows):
            if rank <= n * 0.6:
                out["train"].append(r)
            elif rank <= n * 0.8:
                out["val"].append(r)
            else:
                out["test"].append(r)
    return out


def _assert_frame_matches(frame: pl.DataFrame, expected: list[dict], label: str):
    got = frame.select("user_id", "loc_seq", "ts_delta", "dis_delta", "start_ts")
    assert got.height == len(expected), label
    # Output row order must be exactly (user_id, start_ts) ascending.
    assert got["user_id"].to_list() == sorted(got["user_id"].to_list()), label
    for user in got["user_id"].unique().to_list():
        st = got.filter(pl.col("user_id") == user)["start_ts"].to_list()
        assert st == sorted(st), f"{label} user={user}"
    for i, exp in enumerate(
        sorted(expected, key=lambda r: (r["user_id"], r["start_ts"]))
    ):
        assert got.row(i) == (
            exp["user_id"],
            exp["loc_seq"],
            exp["ts_delta"],
            exp["dis_delta"],
            exp["start_ts"],
        ), f"{label} row {i}"


@pytest.mark.parametrize("seed", [0, 1, 2, 3, 4])
def test_split_output_order_is_total_and_deterministic(stlstm_samples, seed):
    """The train/val/test frames are ordered and selected by the data alone:
    the same sessions handed over in shuffled order, including two users with
    equal start times, must produce one identical set of frames every time.
    """
    sessions = _synthetic_sessions().sample(fraction=1.0, shuffle=True, seed=seed)
    train_df, val_df, test_df = stlstm_samples.split_sessions(sessions)
    expected = _expected_splits(_synthetic_sessions())
    _assert_frame_matches(train_df, expected["train"], f"train seed={seed}")
    _assert_frame_matches(val_df, expected["val"], f"val seed={seed}")
    _assert_frame_matches(test_df, expected["test"], f"test seed={seed}")
    assert train_df.height + val_df.height + test_df.height == sessions.height


def test_split_frames_identical_across_runs(stlstm_samples):
    """Two runs of the split over differently shuffled inputs return
    byte-equal frames (frame-level equality, all columns).
    """
    a = stlstm_samples.split_sessions(
        _synthetic_sessions().sample(fraction=1.0, shuffle=True, seed=7)
    )
    b = stlstm_samples.split_sessions(
        _synthetic_sessions().sample(fraction=1.0, shuffle=True, seed=8)
    )
    for fa, fb, label in zip(a, b, ("train", "val", "test")):
        assert fa.equals(fb), label
