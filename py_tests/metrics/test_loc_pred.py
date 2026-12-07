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

import pytest
import torch
from trajdl.metrics.loc_pred import macro_classify_metrics, next_loc_metrics

HAND_TRACED_LOGITS = torch.tensor(
    [
        [0.1, 0.9, 0.5, 0.3, 0.2, 0.0],
        [0.9, 0.1, 0.8, 0.3, 0.2, 0.0],
        [0.0, 0.2, 0.1, 0.3, 0.5, 0.4],
    ]
)
HAND_TRACED_LABELS = torch.tensor([1, 1, 4])


def test_next_loc_metrics_hand_computed():
    # hand-traced: preds [1, 2, 4] vs labels [1, 1, 4]
    m = next_loc_metrics(HAND_TRACED_LOGITS, HAND_TRACED_LABELS)

    assert m["acc1"] == pytest.approx(2 / 3)
    # every label is inside the top-5 of a 6-way softmax
    assert m["acc5"] == pytest.approx(1.0)
    # ranks of the labels: 1, 5 (0.9>0.8>0.3>0.2 beat 0.1), 1
    assert m["mrr"] == pytest.approx((1.0 + 0.2 + 1.0) / 3)
    # per-class F1: class1=2/3, class2=0 (P=R=0), class4=1 -> 5/9
    assert m["macro_f1"] == pytest.approx(5 / 9)


def test_next_loc_metrics_default_keys_unchanged():
    m = next_loc_metrics(HAND_TRACED_LOGITS, HAND_TRACED_LABELS)
    assert set(m.keys()) == {"acc1", "acc5", "mrr", "macro_f1"}


def test_next_loc_metrics_author_top_n_list():
    # 作者 next_loc.py 的 CLASSIFY_TOP_N_LIST；label ranks 为 1 / 5 / 1
    m = next_loc_metrics(
        HAND_TRACED_LOGITS, HAND_TRACED_LABELS, top_n=(1, 2, 3, 4, 5, 10, 20)
    )

    assert set(m.keys()) == {
        "acc1",
        "acc2",
        "acc3",
        "acc4",
        "acc5",
        "acc10",
        "acc20",
        "mrr",
        "macro_f1",
    }
    assert m["acc2"] == pytest.approx(2 / 3)
    assert m["acc3"] == pytest.approx(2 / 3)
    assert m["acc4"] == pytest.approx(2 / 3)
    assert m["acc5"] == pytest.approx(1.0)
    # cutoffs larger than the vocab size are clamped to V
    assert m["acc10"] == pytest.approx(1.0)
    assert m["acc20"] == pytest.approx(1.0)


def test_next_loc_metrics_label_outside_top5():
    logits = torch.tensor([[3.0, 1.0, 2.0, 4.0, 5.0, 0.5]])
    labels = torch.tensor([5])

    m = next_loc_metrics(logits, labels)

    assert m["acc1"] == pytest.approx(0.0)
    assert m["acc5"] == pytest.approx(0.0)
    # five scores strictly beat 0.5 -> rank 6
    assert m["mrr"] == pytest.approx(1 / 6)


def test_next_loc_metrics_ties_favor_label():
    logits = torch.tensor([[1.0, 1.0, 1.0]])
    labels = torch.tensor([1])

    m = next_loc_metrics(logits, labels)

    assert m["acc1"] == pytest.approx(0.0)
    assert m["mrr"] == pytest.approx(1.0)


def test_next_loc_metrics_empty_input():
    assert next_loc_metrics(torch.zeros(0, 4), torch.zeros(0, dtype=torch.long)) == {}


def test_macro_classify_metrics_hand_computed():
    # preds [1, 0, 4] vs labels [1, 1, 4]; classes in union: {0, 1, 4}
    y_true = [1, 1, 4]
    y_pred = [1, 0, 4]

    m = macro_classify_metrics(y_true, y_pred)

    # class0: P=0/1=0, R=0/0 -> zero-division 0, F1=0
    # class1: P=1, R=1/2, F1=2/3; class4: P=R=F1=1
    assert m["macro_precision"] == pytest.approx(2 / 3)
    assert m["macro_recall"] == pytest.approx(0.5)
    assert m["macro_f1"] == pytest.approx(5 / 9)
