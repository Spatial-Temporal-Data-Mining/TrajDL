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

"""Evaluation modules: similarity retrieval + the downstream-task framework on the UniTE basis (D6 three-layer abstraction).

Importing this package also imports :mod:`trajdl.evaluation.adapters`, which
registers the 7 built-in encoder adapters in :data:`EMBEDDING_SOURCES`.
"""

from .adapters import (
    CtleEncoder,
    GmvsaeEncoder,
    T2vecEncoder,
    TaleEncoder,
    TrajclEncoder,
    TransferTrajEncoder,
    UnitrajEncoder,
)
from .downstream import (
    DownstreamAdapter,
    EmbeddingBatch,
    EmbeddingSource,
    FinetuneHead,
    FullTrajectory,
    ProbingHead,
    RetrievalHead,
    TruncateLastK,
    classification_metrics,
    regression_metrics,
    retrieval_hit_rate,
)
from .encoders import (
    EMBEDDING_SOURCES,
    UniTEEncoderAdapter,
    register_embedding_source,
)
from .similarity import (
    DistanceMetric,
    RetrievalResult,
    SimilarityRetrievalEvaluator,
)
from .tasks import (
    DegenerateCorpusError,
    TokenTaskSamples,
    build_classification,
    build_destination,
    build_search_indices,
    build_search_inputs,
    build_task_samples,
    build_tte,
    factorize_label_symbols,
    load_token_and_ts,
    load_token_seqs,
    samples_to_embedding_batch,
)
from .utils import compute_gt_indices_from_labels

__all__ = [
    "CtleEncoder",
    "DistanceMetric",
    "DownstreamAdapter",
    "EMBEDDING_SOURCES",
    "EmbeddingBatch",
    "EmbeddingSource",
    "FinetuneHead",
    "FullTrajectory",
    "GmvsaeEncoder",
    "ProbingHead",
    "RetrievalHead",
    "RetrievalResult",
    "SimilarityRetrievalEvaluator",
    "T2vecEncoder",
    "TaleEncoder",
    "TokenTaskSamples",
    "TrajclEncoder",
    "TransferTrajEncoder",
    "TruncateLastK",
    "UniTEEncoderAdapter",
    "UnitrajEncoder",
    "build_classification",
    "build_destination",
    "build_search_indices",
    "build_search_inputs",
    "build_task_samples",
    "build_tte",
    "classification_metrics",
    "compute_gt_indices_from_labels",
    "DegenerateCorpusError",
    "factorize_label_symbols",
    "load_token_and_ts",
    "load_token_seqs",
    "regression_metrics",
    "register_embedding_source",
    "retrieval_hit_rate",
    "samples_to_embedding_batch",
]
