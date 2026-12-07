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

"""Tie-boundary tests for the TrajMamba tiers of ``trajdl.metrics.rank``.

Wave-6 batch-B Task 1 commit 3.  The TrajMamba tier ranks through double
``argsort`` (C9: never folded into the closed form), so the fixtures below
either avoid ties (where the argsort rank is exactly the 1-indexed count of
strictly better scores -- a hand-traceable reference) or average over a whole
tie block across replicated rows (order-invariant, still exact).  The
byte-level rerun evidence for the migration itself is the cloud-run comparison of
the emitted ``"metrics"`` block.
"""

import numpy as np
from trajdl.metrics.rank import (
    mean_rank_scores_argsort_trajmamba,
    search_metrics,
    top_n_accuracy,
)

# ── mean_rank_scores_argsort_trajmamba ───────────────────────────────────────


def test_mean_rank_scores_argsort_hand_traced_no_ties():
    scores = np.array(
        [
            [0.30, 0.10, 0.90, 0.50],  # desc: c2,c3,c0,c1
            [1.00, 0.25, 0.75, 0.00],  # desc: c0,c2,c1,c3
        ],
        dtype=np.float32,
    )
    targets = np.array([2, 3])
    # hand-traced: row 0 target c2 is best -> rank 1; row 1 target c3 is worst -> rank 4
    got = mean_rank_scores_argsort_trajmamba(scores, targets)
    assert got == 2.5
    # per-row reference via the strict-better count (exact because no ties)
    per_row = [int((row > row[t]).sum()) + 1 for row, t in zip(scores, targets)]
    assert per_row == [1, 4]
    assert got == float(np.mean(per_row))


def test_mean_rank_scores_argsort_int_targets_and_single_row():
    scores = np.array([[0.2, 0.4, 0.6]])
    assert mean_rank_scores_argsort_trajmamba(scores, np.array([0])) == 3.0
    assert mean_rank_scores_argsort_trajmamba(scores, np.array([1])) == 2.0
    assert mean_rank_scores_argsort_trajmamba(scores, np.array([2])) == 1.0


# ── top_n_accuracy ───────────────────────────────────────────────────────────


def test_top_n_accuracy_membership_boundaries():
    preds = np.array(
        [
            [0.9, 0.1, 0.5, 0.3],  # desc: 0,2,1,3
            [0.1, 0.9, 0.2, 0.6],  # desc: 1,3,0,2
        ],
        dtype=np.float32,
    )
    truths = np.array([2, 1])
    # n=1: row0 top {0} misses truth 2, row1 top {1} hits truth 1
    assert top_n_accuracy(truths, preds, 1) == 0.5
    # n=2: row0 top {0,2} hits, row1 top {1,3} hits
    assert top_n_accuracy(truths, preds, 2) == 1.0
    assert top_n_accuracy(truths, preds, 4) == 1.0
    # denominator is truths.shape[0] exactly as at the site
    stacked = np.vstack([preds, preds[0]])
    assert top_n_accuracy(np.array([2, 1, 0]), stacked, 2) == 1.0


# ── search_metrics ───────────────────────────────────────────────────────────


def test_search_metrics_keys_and_values():
    pres = np.array(
        [
            [0.30, 0.10, 0.90, 0.50],
            [1.00, 0.25, 0.75, 0.00],
        ],
        dtype=np.float32,
    )
    labels = np.array([2, 3])
    got = search_metrics(pres, labels)
    assert list(got) == ["acc@1", "acc@5", "mean_rank"]  # source key order
    assert got["acc@1"] == 0.5  # row0 best col is the target, row1 is not
    assert got["acc@5"] == 1.0  # n clamped by row width 4 -> everything is top-5
    assert got["mean_rank"] == 2.5


# ── tie semantics: argsort assigns distinct slots inside a tie block ────────


def test_tied_targets_get_distinct_sort_slots_not_one_count():
    """C9 boundary: a tied target ranks through the sort, not through a count.

    With ``m`` columns tied at the targets' score, the pessimistic ``<=``
    count would rank every tied target identically, while the registered
    argsort path gives the tied columns *distinct* slots inside the tie
    block.  Replicating the row and targeting one tied column per replicate
    covers the whole block in one mean, which is order-invariant and hence
    exact: it pins the argsort semantics and would break loudly if this tier
    were ever folded into a counting closed form.
    """
    # tie block {c1, c2} at 0.9 with nothing strictly better -> slots {1, 2}
    row_a = np.array([[0.5, 0.9, 0.9, 0.1]], dtype=np.float32)
    got_a = mean_rank_scores_argsort_trajmamba(
        np.vstack([row_a, row_a]), np.array([1, 2])
    )
    assert got_a == 1.5
    # one column (0.95) strictly better -> the tie block occupies slots {2, 3}
    row_b = np.array([[0.9, 0.7, 0.9, 0.95, 0.1]], dtype=np.float32)
    got_b = mean_rank_scores_argsort_trajmamba(
        np.vstack([row_b, row_b]), np.array([0, 2])
    )
    assert got_b == 2.5
    # pessimistic counting would have ranked the tied targets 2 (mean 2.0)
    # and 3 (mean 3.0) -- the paths provably diverge and are never merged
    pessimistic_a = float((row_a > row_a[0, 1]).sum() + (row_a == row_a[0, 1]).sum())
    pessimistic_b = float((row_b > row_b[0, 0]).sum() + (row_b == row_b[0, 0]).sum())
    assert (pessimistic_a, pessimistic_b) == (2.0, 3.0)
    assert got_a != pessimistic_a and got_b != pessimistic_b
