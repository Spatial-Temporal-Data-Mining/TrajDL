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

"""Tie-boundary tests for the BLUE tiers of ``trajdl.metrics.rank``.

Wave-6 batch-B Task 1 commit 4.  ``mr_blue`` ranks by the pessimistic
``>=`` count over dot-product score rows (the BLUE call site's matrix is
``query @ [label; database].T``, ground truth on the diagonal); ``hit_ratio``
is the HR@k membership core over the call site's descending-score index
matrix.  All expected values below are hand-counted; the byte-level rerun
evidence for the migration itself is the cloud-run comparison of the ``MR:`` /
``HR:`` stdout anchors.
"""

import numpy as np
import torch
from trajdl.metrics.rank import hit_ratio, mr_blue, rank_from_distances

# ── mr_blue ──────────────────────────────────────────────────────────────────


def test_mr_blue_ties_match_hand_counted_pessimistic_ge():
    sims = np.array(
        [
            [0.5, 0.9, 0.9, 0.1],  # gt=0.5 -> #(>=0.5) = 3 (both 0.9s count)
            [0.3, 0.8, 0.1, 0.8],  # gt=0.8 -> #(>=0.8) = 2 (tied 0.8 counts)
            [0.2, 0.2, 0.4, 0.9],  # gt=0.4 -> #(>=0.4) = 2
            [0.6, 0.6, 0.6, 0.0],  # gt=0.0 -> #(>=0.0) = 4
        ],
        dtype=np.float32,
    )
    assert mr_blue(sims) == 2.75  # (3 + 2 + 2 + 4) / 4


def test_mr_blue_rounds_to_five_decimals():
    # exact-integer similarities; hand-traced ranks are [1, 1, 3]
    sims = np.array(
        [
            [1.0, 0.0, 0.0],  # gt=1 -> #(>=1) = 1
            [0.0, 1.0, 0.0],  # gt=1 -> #(>=1) = 1
            [1.0, 1.0, 0.0],  # gt=0 -> #(>=0) = 3 (everything counts)
        ],
        dtype=np.float32,
    )
    assert mr_blue(sims) == round(5 / 3, 5)  # 1.66667, the round-5 reporting


def test_mr_blue_matches_pessimistic_le_closed_form_without_ties():
    """Cross-check (documentation of the equivalence, not a merge)."""
    rng = np.random.default_rng(23)
    sims = rng.normal(size=(8, 8)).astype(np.float32)
    dists = torch.from_numpy(-sims.astype(np.float64))  # distance view
    gt = torch.from_numpy(-np.diag(sims).astype(np.float64))
    closed = rank_from_distances(
        dists, gt, tie_mode="pessimistic_le", zero_indexed=False
    )
    want = round(float(closed.mean().item()), 5)
    assert mr_blue(sims) == want


# ── hit_ratio ────────────────────────────────────────────────────────────────


def test_hit_ratio_hand_counted_membership():
    pred = np.array(
        [
            [3, 0, 2, 1],
            [1, 2, 0, 3],
        ]
    )
    truth = [0, 1]
    got = hit_ratio(truth, pred, [1, 2, 4])
    # k=1: row0 top {3} misses 0, row1 top {1} hits 1 -> 0.5
    # k=2: row0 {3,0} hits, row1 {1,2} hits          -> 1.0
    # k=4: full row always contains the truth         -> 1.0
    assert got == {1: 0.5, 2: 1.0, 4: 1.0}


def test_hit_ratio_rounds_to_five_decimals():
    pred = np.array([[0, 1], [1, 0], [2, 0]])
    truth = [0, 0, 0]
    # k=1: row0 top {0} hits; row1 top {1} misses; row2 top {2} misses
    # -> round(1/3, 5) = 0.33333
    assert hit_ratio(truth, pred, [1]) == {1: 0.33333}


def test_hit_ratio_empty_ks_returns_empty_dict():
    assert hit_ratio([0], np.array([[0, 1]]), []) == {}
