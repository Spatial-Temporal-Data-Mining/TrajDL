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

"""Classification-family metric cores extracted as-is from the benchmark sites.

Wave-6 batch-B Task 2 (design decision C10, "keep as a parameter or a
tier").  This module is a *registry* of the hard-label /
destination-classification math that previously lived inside the per-algorithm
sites.  It is an as-is extraction, **not** a semantic unification:

* every family function body was transplanted verbatim -- the signature and
  the import plumbing are the only allowed edits (migration discipline);
* where the families disagree (label-set selection, averaging method,
  undefined-class policy, argmax/tie internals, reporting rounding) the
  disagreement is promoted to a parameter axis of the generic organizer
  :func:`multi_class_f1`; the axis values are only ever the combinations that
  actually occur at the recorded source sites;
* the acc@k tiers are **not** re-implemented here: the TrajMamba membership
  tier is registered in :mod:`trajdl.metrics.rank` (wave-6 batch-B Task 1,
  same verbatim body), and this module imports it -- the one definition the
  TrajMamba family has anywhere in the repo.

Line numbers of the source sites refer to the files as tracked in this
repository.

Family registry
---------------

.. list-table::
   :header-rows: 1
   :widths: auto

   * - Core
     - Source site (file:lines)
     - Live tier
   * - :func:`multi_class_f1` (axis organizer)
     - reserved for future tiers: axes recorded at the two sites below
     - ``labels x average x zero_division`` restricted to the combinations
       the two tiers below span
   * - :func:`classification_metrics`
     - ``scripts/benchmark/trajmamba/scripts/train.py`` L54-L63
     - dict assembly acc@1 / acc@5 / acc@10 / macro_f1 of one score matrix:
       acc@1 = ``sklearn.accuracy_score`` on argmax, acc@5/acc@10 = the
       rank-module ``top_n_accuracy`` tier (numpy argsort membership, tie
       order = sort stability), macro_f1 = implicit label set,
       ``zero_division=0``
   * - :func:`multi_cls_evaluation`
     - ``python/trajdl/algorithms/blue/lightning.py`` L100-L109 (author
       ``downstream/downstream_utils.py``)
     - Mi-F1 / Ma-F1 of chunked score rows: vstack + argmax, both averages
       on the *explicit* label set ``range(n_classes)``, ``round(..., 5)``
       reporting rounding part of the ``Test  results:`` stdout surface

Parameter axes (label-set selection x averaging method)
-------------------------------------------------------
The axis surface the two tiers span (TrajMamba tier vs BLUE tier):

* label-set selection: implicit -- classes = union of truths and argmax
  predictions, sklearn default -- versus explicit ``labels=range(n_classes)``,
  where classes absent from both sides still score and undefined ones take
  the sklearn ``zero_division`` default;
* averaging method: ``macro`` only versus ``micro`` + ``macro``;
* undefined-class policy: ``zero_division=0`` (explicit) versus the sklearn
  default ``'warn'`` (numerically also 0);
* argmax / tie internals: ``pres.argmax(-1)`` / argsort membership versus
  ``np.argmax`` (first maximal index wins ties);
* reporting rounding: raw floats versus ``round(..., 5)`` (stdout/golden
  anchor).

The two generations of acc@k coexist on purpose (decision C10).  The
evaluation-track :func:`trajdl.metrics.loc_pred.next_loc_metrics` computes
``acc{n}`` with ``torch.topk`` over logits (tie order by topk internals, key
style ``acc1``/``acc5``) and a data-derived-label-set ``macro_f1`` without
``zero_division``, while this module reproduces the TrajMamba author formula
(numpy argsort membership on scores, key style ``acc@n``, explicit
``zero_division=0``) and the BLUE author formula (explicit label set,
round-5).  They are never merged: the tie/label semantics differ, merging
would change numbers.  ``metrics.classification`` and ``metrics.loc_pred``
therefore never import each other (C10).
"""

import numpy as np
from sklearn.metrics import f1_score

from .rank import top_n_accuracy

__all__ = [
    "classification_metrics",
    "multi_class_f1",
    "multi_cls_evaluation",
]

# Parameter axes.  Values are restricted to the tiers recorded at the source
# sites in the registry; anything else would be an invented semantic (design
# section 2, anti-goal "parameter dump"), hence the explicit ValueError guards.
F1_AVERAGES = ("micro", "macro")
F1_ZERO_DIVISIONS = (0, 1)


def multi_class_f1(truths, preds, *, average: str, labels=None, zero_division: int = 0):
    """F1 of argmax-label rows over the organizer's parameter axes.

    This is the *organizing* axis surface of the classification family: it
    exposes the label-set-selection x averaging-method combinations the
    recorded live tiers span, plus the undefined-class policy, without
    merging any family into it (the family functions keep their own verbatim
    paths -- migration discipline).  ``labels=None`` is the implicit label
    set (classes derived from the data, the TrajMamba tier); a concrete
    sequence is the explicit label set (the BLUE tier,
    ``list(range(n_classes))``).  Only the axis combinations that actually
    occur at the recorded sites are admissible; anything else raises.

    Parameters
    ----------
    truths : array-like of shape (n_samples,)
        Ground-truth integer class ids.
    preds : array-like of shape (n_samples,)
        Predicted integer class ids (argmax labels already taken).
    average : {"micro", "macro"}
        Averaging method axis.
    labels : sequence of int or None
        Label-set-selection axis; ``None`` keeps sklearn's data-derived set.
    zero_division : {0, 1}
        Value used when precision or recall is undefined.  The BLUE tier
        leaves the sklearn default ``'warn'`` in place (numerically also 0);
        the organizer spells out the numeric end of that default.

    Returns
    -------
    float
        The F1 score.
    """
    if average not in F1_AVERAGES:
        raise ValueError(f"unknown average {average!r}; expected one of {F1_AVERAGES}")
    if zero_division not in F1_ZERO_DIVISIONS:
        raise ValueError(
            f"unknown zero_division {zero_division!r}; expected one of {F1_ZERO_DIVISIONS}"
        )
    return f1_score(
        truths, preds, average=average, labels=labels, zero_division=zero_division
    )


def classification_metrics(labels, pres):
    """TrajMamba destination-classification dict: acc@1 / acc@5 / acc@10 / macro_f1.

    Verbatim extraction from ``scripts/benchmark/trajmamba/scripts/train.py``
    L54-L63; the local ``sklearn`` import is the only edit (import plumbing).
    ``top_n_accuracy`` resolves to the registered
    tier in :mod:`trajdl.metrics.rank` (batch-B Task 1) -- the same author
    ``utils.py`` formula, one definition for the repo.  The dict literal
    keeps the source key order because the call site prints and journals it.

    Tier position on the organizer's axes: implicit label set, macro average,
    ``zero_division=0``.  Its acc@k is the numpy-argsort membership tier and
    deliberately coexists with the evaluation-track
    :func:`trajdl.metrics.loc_pred.next_loc_metrics` ``acc{n}`` (torch.topk
    internals, different tie/label semantics; never merged, C10).
    """
    from sklearn.metrics import accuracy_score, f1_score

    pres_index = pres.argmax(-1)
    return {
        "acc@1": accuracy_score(labels, pres_index),
        "acc@5": top_n_accuracy(labels, pres, 5),
        "acc@10": top_n_accuracy(labels, pres, 10),
        "macro_f1": f1_score(labels, pres_index, average="macro", zero_division=0),
    }


def multi_cls_evaluation(preds, truths, n_classes: int) -> dict[str, float]:
    """BLUE downstream classification dict: Mi-F1 / Ma-F1 of chunked score rows.

    Verbatim extraction from ``python/trajdl/algorithms/blue/lightning.py``
    L100-L109, itself the bit-aligned mirror of the
    authors' ``downstream/downstream_utils.py::multi_cls_evaluation``.  Input
    contract is the evaluation loop's chunk lists (per-batch score/label
    arrays, ``log_softmax`` rows at the call site); vstack/concatenate/argmax
    are part of the mirrored body.  Both averages run on the *explicit*
    label set ``range(n_classes)`` -- classes absent from truths and
    predictions alike still occupy a slot -- and the ``round(..., 5)``
    reporting rounding is part of the ``Test  results:`` stdout anchor surface
    (the printed key order ``Mi-F1`` before ``Ma-F1`` is the structure the
    BLUE gate compares).
    """
    preds = np.vstack(preds)
    truths = np.concatenate(truths)
    preds_label = np.argmax(preds, axis=-1)
    micro_f1 = f1_score(
        truths, preds_label, average="micro", labels=np.arange(n_classes).tolist()
    )
    macro_f1 = f1_score(
        truths, preds_label, average="macro", labels=np.arange(n_classes).tolist()
    )
    return {"Mi-F1": round(micro_f1, 5), "Ma-F1": round(macro_f1, 5)}
