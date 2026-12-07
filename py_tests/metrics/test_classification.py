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

"""Tie/boundary tests for the classification family of ``trajdl.metrics``.

Wave-6 batch-B Task 2.  ``classification_metrics`` is the TrajMamba tier
(verbatim from ``scripts/benchmark/trajmamba/scripts/train.py`` L54-L63),
``multi_cls_evaluation`` the BLUE tier (verbatim from
``python/trajdl/algorithms/blue/lightning.py`` L100-L109) and
``multi_class_f1`` the axis organizer (label set x average x zero_division)
that both tiers sit on.  All expected values below are hand-computed; the
byte-level rerun evidence for the migration itself is the cloud-platform gate (trajmamba
metrics-block byte cmp, BLUE structure + band gate).
"""

import ast
import importlib
import pathlib

import numpy as np
import pytest
from sklearn.metrics import f1_score
from trajdl.metrics.classification import (
    classification_metrics,
    multi_class_f1,
    multi_cls_evaluation,
)

# The TrajMamba fixture: five 6-class score rows, labels [0, 1, 2, 0, 1].
# Hand-traced behaviour (see the tests for the arithmetic):
#   row 0: argmax 0 -> hit; rank of label 0 is 1            (acc@1/@5/@10 hit)
#   row 1: argmax 0 -> miss; label 1 (0.7) ranks 2nd        (acc@5 hit)
#   row 2: argmax 3 -> miss; label 2 (0.4) ranks 6th        (falls out of acc@5,
#                                                           inside acc@10 = full row)
#   row 3: argmax on the 0.5 == 0.5 tie -> first index 0    (hit, argmax tie rule)
#   row 4: argmax 1 -> hit                                  (acc@5 hit)
PRES = np.array(
    [
        [0.9, 0.1, 0.2, 0.3, 0.4, 0.05],
        [0.8, 0.7, 0.1, 0.2, 0.3, 0.4],
        [0.6, 0.5, 0.4, 0.9, 0.8, 0.7],
        [0.5, 0.5, 0.1, 0.2, 0.3, 0.4],
        [0.2, 0.9, 0.3, 0.4, 0.5, 0.6],
    ]
)
LABELS = np.array([0, 1, 2, 0, 1])
# descending-score order of each row, hand-sorted (ties keep source order,
# the order np.argsort(-x) reproduces for these rows)
DESC_ORDER = np.array(
    [
        [0, 4, 3, 2, 1, 5],
        [0, 1, 5, 4, 3, 2],
        [3, 4, 5, 0, 1, 2],
        [0, 1, 5, 4, 3, 2],
        [1, 5, 4, 3, 2, 0],
    ]
)


def _tp_fp_fn_per_class_f1(truths, preds, classes, zero_division=0):
    """Hand rule for sklearn's per-class F1 (TP/FP/FN counts, undefined -> zero_division)."""
    tp = np.array([np.sum((preds == c) & (truths == c)) for c in classes], float)
    fp = np.array([np.sum((preds == c) & (truths != c)) for c in classes], float)
    fn = np.array([np.sum((preds != c) & (truths == c)) for c in classes], float)
    prec = np.where(tp + fp, tp / np.where(tp + fp, tp + fp, 1.0), zero_division)
    rec = np.where(tp + fn, tp / np.where(tp + fn, tp + fn, 1.0), zero_division)
    denom = prec + rec
    return np.where(denom, 2 * prec * rec / np.where(denom, denom, 1.0), zero_division)


# ── classification_metrics（TrajMamba tier）──────────────────────────────────


def test_classification_metrics_keys_order_and_perfect_scores():
    labels = np.array([0, 1, 2, 3])
    pres = np.eye(4)  # 4 columns < 5 and < 10: the cutoff clamps to the full row
    got = classification_metrics(labels, pres)
    # dict key order is the printed/journaled surface: acc@1, acc@5, acc@10, macro_f1
    assert list(got) == ["acc@1", "acc@5", "acc@10", "macro_f1"]
    assert got == {"acc@1": 1.0, "acc@5": 1.0, "acc@10": 1.0, "macro_f1": 1.0}


def test_classification_metrics_hand_counted_misses_and_acc_cutoff():
    assert np.array_equal(PRES.argmax(-1), np.array([0, 0, 3, 0, 1]))
    # the membership matrix the acc@k tier consumes, hand-sorted
    assert np.array_equal(np.argsort(-PRES, axis=1), DESC_ORDER)
    got = classification_metrics(LABELS, PRES)
    # acc@1: rows 0/3/4 hit -> 3/5;  rows 1 (0.0) and 3 (1/5) decide acc@5
    # acc@10: n=10 > 6 columns -> argsort row clamps to full row -> all hit
    assert got == {
        "acc@1": 0.6,
        "acc@5": 0.8,
        "acc@10": 1.0,
        "macro_f1": got["macro_f1"],  # pinned against the mirror below
    }


def test_classification_metrics_macro_f1_matches_tp_fp_fn_mirror():
    preds = PRES.argmax(-1)
    # implicit label set = union of truths {0,1,2} and predictions {0,1,3}:
    # the phantom class 3 (predicted but never true) occupies a slot with f1 0
    # -- exactly the label-set-selection half of the organizer axis.
    per_class = _tp_fp_fn_per_class_f1(LABELS, preds, classes=(0, 1, 2, 3))
    assert np.array_equal(per_class, np.array([0.8, 2 / 3, 0.0, 0.0]))
    macro = float(per_class.mean())  # (0.8 + 2/3 + 0 + 0) / 4 = 11/30
    assert classification_metrics(LABELS, PRES)["macro_f1"] == macro
    assert macro == f1_score(LABELS, preds, average="macro", zero_division=0)


# ── multi_class_f1（axis organizer）──────────────────────────────────────────


def test_multi_class_f1_organizer_matches_both_tier_formulas():
    truths = np.array([0, 0, 1])
    preds = np.array([0, 2, 1])  # class 2 predicted-only, label set = union
    # TrajMamba tier point: implicit labels x macro x zero_division=0
    org = multi_class_f1(truths, preds, average="macro", labels=None, zero_division=0)
    assert org == f1_score(truths, preds, average="macro", zero_division=0)
    # per-class hand rule: c0 p=1 r=1/2 f1=2/3; c1 p=1 r=1 f1=1; c2 p=0 f1=0
    per_class = _tp_fp_fn_per_class_f1(truths, preds, classes=(0, 1, 2))
    assert np.array_equal(per_class, np.array([2 / 3, 1.0, 0.0]))
    assert org == float(per_class.mean())
    # BLUE tier point: explicit labels=range(n) x micro/macro (the tier itself
    # leaves zero_division at the sklearn default; numerics -- see next test)
    micro = multi_class_f1(truths, preds, average="micro", labels=[0, 1, 2])
    # micro hand rule: tp=2 fp=1 fn=1 -> p=r=2/3 -> f1=2/3 (== 11-bit-truncated
    # 0.6666666666666666; compared against the sklearn reference, not a literal)
    assert micro == f1_score(truths, preds, average="micro", labels=[0, 1, 2])
    assert round(micro, 5) == 0.66667
    assert multi_class_f1(truths, preds, average="macro", labels=[0, 1, 2]) == org


def test_multi_class_f1_zero_division_default_is_numerically_zero():
    # class 0 absent from BOTH sides: the BLUE tier leaves zero_division at the
    # sklearn default 'warn'; numerics must match the organizer's explicit 0.
    truths, preds = [1, 1], [1, 1]
    # explicit label set: (class1 f1=1 + class0 undefined->0) / 2 = 0.5
    assert multi_class_f1(truths, preds, average="macro", labels=[0, 1]) == 0.5
    assert multi_class_f1(truths, preds, average="micro", labels=[0, 1]) == 1.0
    # implicit-label-set end (the TrajMamba tier): only the observed class
    # exists, so macro is taken over one defined class -- the axis value the
    # two tiers genuinely disagree about
    assert (
        multi_class_f1(truths, preds, average="macro", labels=None, zero_division=0)
        == 1.0
    )


def test_multi_class_f1_rejects_unregistered_axis_values():
    with pytest.raises(ValueError, match="average"):
        multi_class_f1([0, 1], [0, 1], average="weighted")
    with pytest.raises(ValueError, match="average"):
        multi_class_f1([0, 1], [0, 1], average="binary")
    with pytest.raises(ValueError, match="zero_division"):
        multi_class_f1([0, 1], [0, 1], average="macro", zero_division=2)


# ── multi_cls_evaluation（BLUE tier）─────────────────────────────────────────


def test_multi_cls_evaluation_hand_counted_chunks():
    # chunked input = the eval loop's per-batch lists (vstack/concat is the tier)
    preds = [
        np.array([[0.9, 0.05, 0.05], [0.1, 0.8, 0.1]]),
        np.array([[0.2, 0.3, 0.5]]),
    ]
    truths = [np.array([0, 1]), np.array([2])]
    got = multi_cls_evaluation(preds, truths, n_classes=3)
    # all argmaxes correct -> every class f1 = 1
    assert list(got) == ["Mi-F1", "Ma-F1"]  # key order is the stdout anchor
    assert got == {"Mi-F1": 1.0, "Ma-F1": 1.0}

    preds = [np.array([[0.9, 0.05, 0.05], [0.1, 0.8, 0.1]])]
    truths = [np.array([0, 2])]
    got = multi_cls_evaluation(preds, truths, n_classes=3)
    # c0 f1=1; c1 absent from both sides -> undefined -> 0 (explicit label set
    # keeps its slot); c2 f1=1;  micro = 1/2 correct -> 0.5; macro = 1/3 -> round-5
    assert got == {"Mi-F1": 0.5, "Ma-F1": 0.33333}


def test_multi_cls_evaluation_absent_class_slot_and_round5():
    # truths [0,0,1] vs argmaxes [0,2,1] (row-wise scores below)
    preds = [
        np.array([[0.9, 0.0, 0.1], [0.0, 0.1, 0.8]]),
        np.array([[0.4, 0.6, 0.0]]),
    ]
    truths = [np.array([0, 0]), np.array([1])]  # argmaxes: 0, 2, 1
    got = multi_cls_evaluation(preds, truths, n_classes=3)
    # c0: tp=1 fp=0 fn=1 -> p=1 r=1/2 -> f1=2/3
    # c1: tp=1 fp=0 fn=0 -> f1=1
    # c2: predicted-only -> p=0, recall undefined -> f1=0
    # micro: tp=2 fp=1 fn=1 -> p=r=2/3 -> round-5 0.66667
    # macro: (2/3 + 1 + 0) / 3 = 5/9 -> round-5 0.55556
    per_class = _tp_fp_fn_per_class_f1(
        np.array([0, 0, 1]), np.array([0, 2, 1]), (0, 1, 2)
    )
    assert np.array_equal(per_class, np.array([2 / 3, 1.0, 0.0]))
    assert got == {"Mi-F1": 0.66667, "Ma-F1": 0.55556}


def test_multi_cls_evaluation_argmax_first_max_wins_ties():
    # exact-tie rows: np.argmax (part of the mirrored body) takes the FIRST
    # maximal index, so both truths below are missed and every class scores 0
    preds = [np.array([[0.5, 0.5], [0.5, 0.5]])]
    truths = [np.array([1, 1])]
    got = multi_cls_evaluation(preds, truths, n_classes=2)
    assert got == {"Mi-F1": 0.0, "Ma-F1": 0.0}


def test_multi_cls_evaluation_prints_the_frozen_stdout_shape():
    # run.sh / blue_golden_seed.sh anchor on `Test  results: {'Mi-F1': ..., 'Ma-F1': ...}`
    # -- the dict repr (key order included) is the structure the BLUE gate compares
    preds = [np.array([[0.9, 0.05, 0.05], [0.1, 0.8, 0.1]])]
    truths = [np.array([0, 2])]
    line = f"Test  results: {multi_cls_evaluation(preds, truths, n_classes=3)}"
    assert line == "Test  results: {'Mi-F1': 0.5, 'Ma-F1': 0.33333}"


# ── C10 边界：classification 与 loc_pred 互不 import ─────────────────────────


def test_classification_family_never_imports_loc_pred():
    for name in ("classification", "loc_pred"):
        module = importlib.import_module(f"trajdl.metrics.{name}")
        tree = ast.parse(pathlib.Path(module.__file__).read_text(encoding="utf-8"))
        imported = []
        for node in ast.walk(tree):
            if isinstance(node, ast.ImportFrom) and node.module:
                imported.append(node.module)
            elif isinstance(node, ast.Import):
                imported.extend(alias.name for alias in node.names)
        cross = "loc_pred" if name == "classification" else "classification"
        offenders = [m for m in imported if cross in m]
        assert (
            not offenders
        ), f"trajdl.metrics.{name} crosses the C10 boundary via {offenders}"
