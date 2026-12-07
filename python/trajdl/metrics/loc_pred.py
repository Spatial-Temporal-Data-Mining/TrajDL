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

from collections.abc import Sequence

import torch
from sklearn.metrics import (  # type: ignore[import-untyped]
    f1_score,
    precision_score,
    recall_score,
)


def next_loc_metrics(
    logits: torch.Tensor, labels: torch.LongTensor, top_n: Sequence[int] = (1, 5)
) -> dict[str, float]:
    """Compute standard next-location prediction metrics.

    Parameters
    ----------
    logits : torch.Tensor
        Prediction scores of shape (N, V) or (N, L, V) for multi-step
        prediction.
    labels : torch.LongTensor
        Ground-truth location ids of shape (N,) or (N, L), aligned with
        ``logits`` on the leading dims.
    top_n : Sequence[int]
        Cutoffs for accuracy@N. Each entry ``n`` yields an ``acc{n}`` key.

    Returns
    -------
    dict[str, float]
        A dict with one ``acc{n}`` key per entry of ``top_n`` (defaults to
        ``acc1`` / ``acc5``), plus ``mrr`` and ``macro_f1``, each a fraction
        in [0, 1]. Returns an empty dict when N == 0. Ranks used by ``mrr``
        count strictly greater scores, so ties are broken in favor of the
        label.

    Notes
    -----
    Two generations of acc@k coexist on purpose (wave-6 decision C10): the
    benchmark-tier :func:`trajdl.metrics.classification.classification_metrics`
    reproduces the TrajMamba author formula (numpy argsort membership on
    scores, key style ``acc@n``, macro-F1 with ``zero_division=0``), while
    this evaluation-track function computes ``acc{n}`` with ``torch.topk``
    over logits (tie order by topk internals) and a macro-F1 on the
    data-derived label set.  The tie and label semantics differ, so the two
    are never merged and the two modules never import each other.
    """
    if logits.shape[0] == 0:
        return {}

    preds = logits.argmax(dim=-1)
    label_ranks = (logits > logits.gather(-1, labels.unsqueeze(-1))).sum(dim=-1) + 1

    metrics: dict[str, float] = {}
    for n in top_n:
        topn = torch.topk(logits, k=min(n, logits.size(-1)), dim=-1).indices
        metrics[f"acc{n}"] = (
            (topn == labels.unsqueeze(-1)).any(dim=-1).float().mean().item()
        )
    metrics["mrr"] = (1.0 / label_ranks.float()).mean().item()
    metrics["macro_f1"] = f1_score(
        labels.reshape(-1).cpu().numpy(),
        preds.reshape(-1).cpu().numpy(),
        average="macro",
    )
    return metrics


def macro_classify_metrics(y_true, y_pred) -> dict[str, float]:
    """Macro-averaged precision / recall / F1 over the full evaluation set.

    Matches the ``cal_classify_metric`` convention of the TALE author code:
    all three are computed globally from the argmax predictions of the
    complete test set, not averaged per batch.
    """
    return {
        "macro_precision": precision_score(y_true, y_pred, average="macro"),
        "macro_recall": recall_score(y_true, y_pred, average="macro"),
        "macro_f1": f1_score(y_true, y_pred, average="macro"),
    }
