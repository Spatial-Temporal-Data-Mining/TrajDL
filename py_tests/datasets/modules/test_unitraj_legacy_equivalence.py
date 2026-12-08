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

"""Equivalence lock for the numpy rewrite of ``LegacyUnitrajDataset.resample_trajectory``.

The product module's implementation was migrated off the DataFrame library
(polars in between, pure numpy since the polars-free-runtime ruling); this test
keeps the retired reference implementation (verbatim below, allowed
here ONLY as the independent equivalence anchor — it is not the tested path)
and locks, for both resampling branches and every sampling-interval tier:

* identical per-row output (coordinates, bin times, intervals; NaN rows of
  empty bins included);
* identical RNG consumption — the python and numpy generator states after
  one call must match bit-for-bit, which is what makes the downstream
  masking of ``__getitem__`` (untouched, shared code) deterministic under the
  fixture protocol of ``gen_dataset_parity_fixtures.py``.
"""

import random
from datetime import datetime, timedelta

import numpy as np
import pandas as pd
import pytest
from trajdl.datasets.modules.unitraj_legacy import (
    MAX_POINTS,
    MIN_POINTS,
    MIN_SAMPLING_RATIO,
    LegacyUnitrajDataset,
    logarithmic_sampling_ratio,
)


class _ReferenceResampler:
    """Verbatim copy of the legacy pandas resample_trajectory (anchor only)."""

    def __init__(self, data):
        self.data = data
        self.sampling_ratios = [
            logarithmic_sampling_ratio(length)
            for length in np.arange(MIN_POINTS, MAX_POINTS + 1, 1)
        ]

    def resample_trajectory(self, idx):
        sample = self.data.iloc[idx]
        full_df = pd.DataFrame(
            {
                "time": sample["time"],
                "longitude": [point[1] for point in sample["trajectory"]],
                "latitude": [point[0] for point in sample["trajectory"]],
            }
        )
        trajectory_length = len(full_df)

        if random.random() < 0.3 and trajectory_length >= 360:
            # interval consistent resampling
            if trajectory_length > 540:
                sampling_interval = random.randint(8, 15)
            elif trajectory_length > 360:
                sampling_interval = random.randint(6, 10)
            elif trajectory_length >= 240:
                sampling_interval = random.randint(3, 6)

            full_df["time"] = pd.to_datetime(full_df["time"])
            full_df.set_index("time", inplace=True)

            resampled_df = (
                full_df.resample(f"{sampling_interval}s").mean().reset_index()
            )

            resampled_df["interval"] = (
                resampled_df["time"]
                .diff()
                .dt.total_seconds()
                .fillna(0)
                .astype("float32")
            )
        else:
            # dynamic resampling with logarithmic ratio
            sampling_ratio = (
                1.0
                if trajectory_length <= MIN_POINTS
                else (
                    MIN_SAMPLING_RATIO
                    if trajectory_length >= MAX_POINTS
                    else self.sampling_ratios[trajectory_length - MIN_POINTS]
                )
            )

            num_sampled_points = int(trajectory_length * sampling_ratio)
            resampled_indices = np.random.choice(
                full_df.index, size=num_sampled_points, replace=False
            )
            resampled_df = full_df.loc[resampled_indices].sort_index().reset_index()
            resampled_df["interval"] = (
                resampled_df["time"]
                .diff()
                .dt.total_seconds()
                .fillna(0)
                .astype("float32")
            )

        return resampled_df


def _make_data(base=datetime(2019, 1, 1, 8, 0, 0)):
    """Synthetic worldtrace-shaped rows covering both branches and all tiers.

    Trajectory rows: length tiers (240-360 / >360 / >540 / <360), regular and
    irregular cadences, and large time gaps that force empty resample bins.
    ``base`` is the first timestamp of every row — the tests sweep it across
    different calendar days so the resample grid anchor (midnight of the first
    timestamp) is exercised at varied phase offsets.
    """

    def row(times, lons, lats):
        return {
            "time": times,
            "trajectory": list(zip(lats, lons)),  # (lat, lng) pairs per author format
        }

    def cadence(n, step_s, gap_at=None, gap_s=0):
        times, lons, lats = [], [], []
        t = base
        for i in range(n):
            times.append(t)
            lons.append(108.0 + i * 1e-4)
            lats.append(34.0 + i * 1e-4)
            t += timedelta(seconds=step_s)
            if gap_at is not None and i == gap_at:
                t += timedelta(seconds=gap_s)
        return times, lons, lats

    rows = []
    # 360 points @ 2 s with a 97 s mid gap: tier randint(3, 6) + empty bins
    # (the 360 boundary also exercises the >=240 tier of the branch condition)
    rows.append(row(*cadence(360, 2, gap_at=140, gap_s=97)))
    # 400 points @ 7 s with a mid gap: tier randint(6, 10)
    rows.append(row(*cadence(400, 7, gap_at=200, gap_s=211)))
    # 620 points with irregular cadence and two big gaps: tier randint(8, 15)
    times, lons, lats = [], [], []
    t = base
    for i in range(620):
        times.append(t)
        lons.append(108.5 + i * 1e-4)
        lats.append(34.5 + i * 1e-4)
        t += timedelta(seconds=1 + (i * 7919) % 17)
        if i in (200, 400):
            t += timedelta(seconds=1013)
    rows.append(row(times, lons, lats))
    # 500 points @ 5 s: >=360 interval branch and dynamic branch both reachable
    rows.append(row(*cadence(500, 5)))
    # 120 points @ 11 s: always the dynamic branch
    rows.append(row(*cadence(120, 11)))
    # two more >540 rows with different phase offsets (odd first-timestamp
    # seconds) so the interval-branch grid anchors differ from the 620 row's
    rows.append(row(*cadence(575, 7, gap_at=101, gap_s=7)))
    rows.append(row(*cadence(640, 6, gap_at=77, gap_s=997)))
    # 380 points @ 3 s: short-span interval row (tier randint(6, 10))
    rows.append(row(*cadence(380, 3, gap_at=300, gap_s=59)))
    return pd.DataFrame(rows)


def _states():
    return random.getstate(), np.random.get_state()


def _assert_states_equal(a, b):
    py_a, np_a = a
    py_b, np_b = b
    assert py_a == py_b
    assert np_a[0] == np_b[0]
    assert np.array_equal(np_a[1], np_b[1])
    assert np_a[2:] == np_b[2:]


def _branch_of(seed, length):
    random.seed(seed)
    p = random.random()
    return "interval" if (p < 0.3 and length >= 360) else "dynamic"


#: Calendar days swept by the equivalence lock.  The resample grid anchors at
#: midnight of each row's FIRST timestamp, so the base date changes the phase
#: of every bin edge modulo the sampling interval; several odd-second bases are
#: required so that no interval/value combination passes by date coincidence.
_BASE_DATES = [
    datetime(2019, 1, 1, 8, 0, 0),
    datetime(2019, 1, 2, 8, 0, 13),
    datetime(2019, 3, 15, 23, 59, 58),
]

#: Intervals that must actually be sampled by the interval branch at least
#: once across the sweep (phase-critical choices for the midnight anchor).
_REQUIRED_INTERVALS = {7, 11, 13, 14}


@pytest.mark.parametrize("base", _BASE_DATES, ids=lambda b: b.isoformat())
def test_resample_equivalence_and_rng_states(base, monkeypatch):
    data = _make_data(base)
    lengths = [len(t) for t in data["time"]]
    product = LegacyUnitrajDataset(data)
    reference = _ReferenceResampler(data)

    # record the sampling_interval values the interval branch actually draws
    # (the shared ``random`` module is the only randint consumer in this loop —
    # the reference and the product draw the identical value per seeded call)
    drawn_intervals = set()
    real_randint = random.randint

    def _spy_randint(a, b):
        value = real_randint(a, b)
        drawn_intervals.add(value)
        return value

    monkeypatch.setattr(random, "randint", _spy_randint)

    branch_hits = {"interval": 0, "dynamic": 0}
    saw_nan_bin_rows = False
    # 96 seeds is the deterministic point at which the interval branch has
    # drawn every tier value incl. the phase-critical {7, 11, 13, 14}
    for seed in range(96):
        for idx, length in enumerate(lengths):
            branch = _branch_of(seed, length)
            branch_hits[branch] += 1

            random.seed(seed)
            np.random.seed(seed)
            got = product.resample_trajectory(idx)
            got_states = _states()

            random.seed(seed)
            np.random.seed(seed)
            want = reference.resample_trajectory(idx)
            want_states = _states()

            assert len(got["time"]) == len(want), (base, seed, idx, branch)
            saw_nan_bin_rows |= bool(np.isnan(got["latitude"]).any())

            for column in ("longitude", "latitude", "interval"):
                np.testing.assert_array_equal(
                    got[column],
                    want[column].to_numpy(),
                    err_msg=f"col {column} (base={base}, seed={seed}, idx={idx}, branch={branch})",
                )
            got_epoch = got["time"]
            want_epoch = (
                pd.Series(want["time"])
                .astype("datetime64[ns]")
                .to_numpy()
                .astype("int64")
                // 10**9
            )
            np.testing.assert_array_equal(
                got_epoch,
                want_epoch,
                err_msg=f"bin times (base={base}, seed={seed}, idx={idx}, branch={branch})",
            )
            assert got["interval"].dtype == np.float32
            _assert_states_equal(got_states, want_states)

    # non-vacuity: both resampling branches must have been exercised
    assert branch_hits["interval"] > 0 and branch_hits["dynamic"] > 0
    # and the empty-bin grid must actually have produced NaN coordinate rows
    assert saw_nan_bin_rows
    # the phase-critical intervals must have been exposed by the sweep
    assert _REQUIRED_INTERVALS <= drawn_intervals, (base, sorted(drawn_intervals))


def test_getitem_end_to_end_shapes():
    data = _make_data()
    product = LegacyUnitrajDataset(data, max_len=200)
    random.seed(2029)
    np.random.seed(2029)
    item = product[2]
    assert item["trajectory"].shape == (2, 200)  # transposed (channels, max_len)
    assert item["attention_mask"].shape == (200,)
    assert item["intervals"].shape == (200,)
    assert item["indices"].numel() == 100
