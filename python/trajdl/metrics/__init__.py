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
This module provides several evaluation metrics, including Accuracy (ACC), Accuracy at K (ACC_K), and Macro F1 score.

Since wave-6 batch-B the package also hosts the retrieval family
(:mod:`trajdl.metrics.rank`): the mean-rank / hit-ratio metric math of the
benchmark evaluation scripts, registered per algorithm as-is (tie convention,
index base, precision and score direction stay explicit tiers instead of being
unified).

Since wave-6 batch-B Task 2 the package also hosts the classification family
(:mod:`trajdl.metrics.classification`): the hard-label metric math of the
BLUE / TrajMamba benchmark sites, registered per algorithm as-is (label-set
selection, averaging method and the two coexisting acc@k generations stay
explicit tiers instead of being unified).

These metrics can be updated in an incremental manner.
"""

from .detection import auc_score

# The classification tiers are reachable via their module
# (:mod:`trajdl.metrics.classification`, batch-B Task 2 registration), kept
# out of this package namespace to match the rank precedent (batch-B Task 1):
# re-exporting here without ``__all__`` entries would fail the F401 gate.
__all__ = ["auc_score"]
