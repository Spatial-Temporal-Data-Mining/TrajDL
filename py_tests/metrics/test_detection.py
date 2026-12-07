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

"""Tests for trajdl.metrics.detection.

trajdl.metrics.detection.auc_score is an author mirror of the GMVSAE
benchmark metric, so the fallback tests below pin its exact behaviour:
bit-for-bit agreement with the sklearn reference path it mirrors, exactly
equal floating point results on hand-computed samples (np.array_equal,
never a tolerance), degenerate label patterns, the author's label
inversion, and a verbatim lock on the mirrored function body.

Hand-computed contract used below: precision_recall_curve is fed
(1 - y_true, 1 - y_score), so the curve's positive class is the original
normal class and it ranks samples by descending 1 - y_score.  The curve is
returned in ascending-threshold order (from "all samples predicted" to the
top-ranked sample only) followed by a trailing (recall=0, precision=1)
sentinel, and every hand-written expectation below is a dyadic rational so
no floating point rounding order can disturb the bit-exact assertion.
"""

import ast
import inspect
import textwrap

import numpy as np
import pytest
from sklearn.metrics import auc, precision_recall_curve
from trajdl.metrics import auc_score as auc_score_from_package
from trajdl.metrics.detection import auc_score

# The GMVSAE author implementation as it lived in
# scripts/benchmark/gmvsae/scripts/evaluate.py before the wave-6 extraction
# (the sole source of truth, commit 90d6450).  test_author_body_is_verbatim
# locks the registered mirror against this text.
AUTHOR_ORIGINAL_SRC = textwrap.dedent("""\
    def auc_score(y_true, y_score):
        # shape of precision and recall is (N - 1,)
        # 这里用1减去，说明0是正常序列，1是异常序列，precision_recall_curve默认的pos_label是1
        precision, recall, _ = precision_recall_curve(1 - y_true, 1 - y_score)
        # float
        return auc(recall, precision)
    """)


def _body_without_docstring_src(src: str) -> str:
    """Return *src* with the def line and docstring of its sole function removed.

    Comments and statements are kept exactly as written (including their
    indentation) so that the comparison is a verbatim one.
    """
    tree = ast.parse(src)
    fn = tree.body[0]
    lines = src.splitlines()
    doc = fn.body[0]
    if (
        isinstance(doc, ast.Expr)
        and isinstance(doc.value, ast.Constant)
        and isinstance(doc.value.value, str)
    ):
        del lines[doc.lineno - 1 : doc.end_lineno]
    del lines[:1]  # the def line
    return "\n".join(lines)


def test_registered_identity():
    # the package-level re-export must be the same object as the module-level one
    assert auc_score_from_package is auc_score


def test_author_body_is_verbatim():
    got = _body_without_docstring_src(inspect.getsource(auc_score))
    expected = _body_without_docstring_src(AUTHOR_ORIGINAL_SRC)
    assert got == expected


def test_matches_sklearn_reference_bitwise():
    # the mirrored core must equal the very sklearn call sequence it mirrors,
    # with zero floating point deviation, on pseudo-random label patterns
    rng = np.random.default_rng(20261020)
    for size in (16, 100, 1000):
        for _ in range(10):
            y_true = rng.integers(0, 2, size=size)
            y_score = rng.random(size=size)
            precision, recall, _ = precision_recall_curve(1 - y_true, 1 - y_score)
            expected = auc(recall, precision)
            got = auc_score(y_true, y_score)
            # np.array_equal on 0-d arrays: exact float equality, no tolerance
            assert np.array_equal(np.array(got), np.array(expected))


def test_hand_computed_good_ranking_is_one():
    # y_true = (0, 0, 1, 1): the curve's positives are the normals idx0/idx1.
    # Scores (1, 2, 3, 4) -- the good direction for an outlier score -- rank
    # the normals first after the inversion, so precision stays at 1 while
    # recall falls from 1 to 0 across the thresholds and the area is exactly
    # 1: every trapezoid is a rectangle of height 1.
    y_true = np.array([0, 0, 1, 1])
    assert np.array_equal(
        np.array(auc_score(y_true, np.array([1, 2, 3, 4]))), np.array(1.0)
    )


def test_hand_computed_bad_ranking_is_quarter():
    # Mirror counterpart: y_true = (0, 1) with scores (2, 1) puts the
    # normal's score above the outlier's (what an un-inverted positive-class
    # detector emits).  After the inversion the curve runs in
    # ascending-threshold order (recall, precision) = (1, 1/2), (0, 0),
    # then the (0, 1) sentinel: only the first segment carries width, a
    # trapezoid of width 1 with heights 1/2 and 0, so the area is
    # exactly 1/4.
    y_true = np.array([0, 1])
    scores = np.array([2, 1])
    assert np.array_equal(np.array(auc_score(y_true, scores)), np.array(0.25))


def test_hand_computed_all_ties():
    # every score is tied: the curve is the pair (recall, precision) =
    # (1, 1/2) followed by the (0, 1) sentinel -- one trapezoid of width 1
    # with heights 1/2 and 1, so the area is exactly 3/4.
    y_true = np.array([0, 1, 0, 1])
    scores = np.full(4, 0.5)
    assert np.array_equal(np.array(auc_score(y_true, scores)), np.array(0.75))


def test_hand_computed_partial_ties():
    # y_true = (0, 1, 0, 1): the positives are idx0/idx2, but no threshold
    # separates a positive from the tie block (5, 5, 5), so the curve runs
    # (1, 1/2), (0, 0), (0, 1): only the first trapezoid carries width,
    # 1 * (1/2 + 0) / 2 = 1/4.
    y_true = np.array([0, 1, 0, 1])
    scores = np.array([5, 5, 5, 1])
    assert np.array_equal(np.array(auc_score(y_true, scores)), np.array(0.25))


def test_all_outliers_degenerate():
    # all labels are outliers: after the inversion the curve has no positive
    # class, so recall is pinned to 1 for every threshold (sklearn warns
    # about this) until the trailing (0, 1) sentinel: a single trapezoid of
    # width 1 with heights 0 and 1, so the area is exactly 1/2.
    y_true = np.ones(5, dtype=int)
    scores = np.array([0.1, 0.9, 0.5, 0.7, 0.3])
    with pytest.warns(UserWarning, match="No positive class found"):
        got = auc_score(y_true, scores)
    assert np.array_equal(np.array(got), np.array(0.5))


def test_all_normal_degenerate():
    # all labels are normal: after the inversion every sample is positive,
    # every threshold keeps precision at 1 while recall falls from 1 to 0,
    # so the area is exactly 1.
    y_true = np.zeros(5, dtype=int)
    scores = np.array([0.1, 0.9, 0.5, 0.7, 0.3])
    assert np.array_equal(np.array(auc_score(y_true, scores)), np.array(1.0))


def test_perfect_separation_and_inversion_polarity():
    # Perfect ranking under the outlier convention: outliers (1) strictly
    # above normals (0).  Precision stays at 1 for every threshold, so the
    # mirrored AUPR is exactly 1.  Replacing the scores with their reverse
    # (what an un-inverted positive-class detector would emit) breaks the
    # mirror: the reversed curve's trapezoid sum lands at the exact 17/45
    # plus one float rounding step, which is still far below 1 -- asserted
    # as an order relation so the test stays free of ulp assumptions.
    y_true = np.array([0, 1, 0, 1, 0])
    good = np.array([0.1, 0.9, 0.2, 0.8, 0.3])
    assert np.array_equal(np.array(auc_score(y_true, good)), np.array(1.0))
    assert auc_score(y_true, 1.0 - good) < 1.0
