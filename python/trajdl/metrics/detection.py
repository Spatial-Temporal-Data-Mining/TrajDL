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

"""
This module hosts the detection-side metric of the GMVSAE reproduction.

AUTHOR-MIRROR SEMANTICS -- DO NOT USE AS A REFERENCE FOR NEW IMPLEMENTATIONS.
``auc_score`` was extracted verbatim from the GMVSAE benchmark script
(``scripts/benchmark/gmvsae/scripts/evaluate.py``) so that the reproduction
keeps reproducing the authors' numbers bit for bit.  Its quirks are therefore
deliberate and frozen:

* the metric is the area under the Precision-Recall curve integrated with the
  trapezoidal rule (``sklearn.metrics.auc``), *not* the ROC AUC;
* the inputs are inverted before the curve is built (``1 - y_true``,
  ``1 - y_score``), because in the GMVSAE pipeline ``0`` marks a normal
  sequence and ``1`` marks an outlier, while
  ``sklearn.metrics.precision_recall_curve`` treats ``1`` as the positive
  label;
* the full benchmark metric is the arithmetic mean of this per-sample-set
  ``auc_score`` over the origin-destination pairs that contain at least one
  normal sample; that per-OD loop is evaluation orchestration and, by the
  wave-6 ruling C14, stays inside the benchmark script -- only this AUC
  computation core is registered here.

New code that needs a detection or ranking metric should choose a
purpose-built, spec-driven implementation instead of reusing or imitating
this mirror.
"""

from sklearn.metrics import auc, precision_recall_curve


def auc_score(y_true, y_score):
    """
    Compute the Area Under the Precision-Recall Curve with GMVSAE author semantics.

    ``y_true`` and ``y_score`` are inverted (``1 - x``) before the curve is
    built: in the GMVSAE pipeline ``0`` marks a normal sequence and ``1``
    marks an outlier, while ``precision_recall_curve`` uses ``1`` as its
    positive label.  The curve is then integrated with the trapezoidal rule.
    The surrounding per-origin-destination averaging of the benchmark metric
    is orchestration and stays in the calling script (wave-6 ruling C14).

    .. warning::
        Author-mirror semantics.  Do not use this function as a reference
        when implementing new metrics.

    Parameters
    ----------
    y_true : array-like of shape (n_samples,)
        Ground-truth labels using the GMVSAE convention: ``0`` for a normal
        sequence, ``1`` for an outlier.
    y_score : array-like of shape (n_samples,)
        Outlier scores following the same convention (larger means more
        outlier-like).

    Returns
    -------
    float
        The area under the Precision-Recall curve.
    """
    # shape of precision and recall is (N - 1,)
    # 这里用1减去，说明0是正常序列，1是异常序列，precision_recall_curve默认的pos_label是1
    precision, recall, _ = precision_recall_curve(1 - y_true, 1 - y_score)
    # float
    return auc(recall, precision)
