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

"""Trajectory similarity retrieval evaluator.

Retrieval-evaluation kernel owned by the evaluation layer. The retrieval
evaluation scripts of T2VEC / TrajCL / TrjSR share it through different
zero_indexed settings. Note: this core does NOT "unify" the evaluation
semantics of the three algorithms -- it neither replicates nor merges
their upstream native evaluators; it provides a matrix implementation of
the mean-rank metric whose equivalence to each native rank convention was
derived for the no-exact-ties case, and aligns each script's bookkeeping
baseline via zero_indexed.

Boundary note (wave-6 ruling: two kernels coexist by design): this core
and the rank-metric semantic family planned for trajdl.metrics (being
built in Wave6 batch B) are two generations of kernels side by side.
This core stays dedicated to retrieval evaluation on the evaluation-layer
matrix track; this wave neither delegates it to nor merges it into the
metrics-side rank family, and the semantic differences between the two
sides are disclosed in their respective docstrings.

Key design decisions:
- Distance metric: L1 (Manhattan) and L2 (Euclidean), L1 by default.
- Rank semantics: strictly_less by default (rank = count(dist < gt_dist));
  a last_among_ties tier (ties take the last position) is reachable
  through the evaluate(tie_mode=...) keyword for future callers.
- zero_indexed controls the output baseline: True -> rank=0 is best,
  False -> rank=1 is best.
"""

import logging
from dataclasses import dataclass
from enum import Enum

import numpy as np
import torch

logger = logging.getLogger(__name__)


class DistanceMetric(Enum):
    """Supported distance metric options."""

    L1 = "l1"
    L2 = "l2"


# Tie semantics tiers accepted by evaluate() / _compute_ranks. Spelling
# mirrors the established tier names (see docs/evaluation/rank_metrics.md);
# this evaluation-track kernel intentionally keeps its own two-tier tuple
# and never imports the trajdl.metrics.rank TIE_MODES family (the two
# kernels coexist by design -- see the boundary note above).
_TIE_MODES = ("strictly_less", "last_among_ties")


@dataclass
class RetrievalResult:
    """Result of a single evaluation run.

    Attributes
    ----------
    mean_rank : float
        The mean rank over all queries.
    db_size : int
        The DB size used by this evaluation run.
    num_query : int
        The number of queries that actually took part in the evaluation (queries whose GT is out of range are skipped).
    ranks : Optional[np.ndarray]
        The per-query rank array, for percentile analysis etc.
    """

    mean_rank: float
    db_size: int
    num_query: int
    ranks: np.ndarray | None = None


class SimilarityRetrievalEvaluator:
    """Trajectory similarity retrieval evaluator.

    Computes the mean-rank metric from query and db embeddings.

    Rank semantics (tie_mode tier, strictly_less by default): rank =
    count(dist < gt_dist), i.e. tied entries do not occupy ranks. All
    existing evaluation scripts keep the default tier; last_among_ties
    (ties take the last position) is selectable through the
    evaluate(tie_mode=...) keyword, is reserved for future callers, and
    changes no existing caller's numeric behaviour.

    The zero_indexed parameter selects the output index baseline:

    - zero_indexed=True (default): rank=0 means the GT is the nearest.
    - zero_indexed=False: rank=1 means the GT is the nearest.
      (The two baselines only align different evaluation scripts'
      bookkeeping conventions; they do not "unify" the algorithms'
      native evaluation semantics -- see the boundary note in the
      module docstring.)

    Parameters
    ----------
    distance_metric : DistanceMetric
        Distance metric, L1 by default.
    zero_indexed : bool
        Whether rank output is 0-indexed, True by default.
    device : str
        Compute device, "cuda" by default; falls back to CPU when
        unavailable.
    dtype : torch.dtype
        Precision for distance computation, torch.float32 by default.

    Examples
    --------
    >>> evaluator = SimilarityRetrievalEvaluator(
    ...     distance_metric=DistanceMetric.L1,
    ...     zero_indexed=True,
    ... )
    >>> results = evaluator.evaluate(query_emb, db_emb, gt_indices)
    """

    def __init__(
        self,
        distance_metric: DistanceMetric = DistanceMetric.L1,
        zero_indexed: bool = True,
        device: str = "cuda",
        dtype: torch.dtype = torch.float32,
    ):
        self.distance_metric = distance_metric
        self.zero_indexed = zero_indexed
        self.dtype = dtype

        if device == "cuda" and not torch.cuda.is_available():
            logger.warning("CUDA not available, falling back to CPU for evaluation.")
            self.device = torch.device("cpu")
        else:
            self.device = torch.device(device)

    def evaluate(
        self,
        query_embeddings: np.ndarray | torch.Tensor,
        db_embeddings: np.ndarray | torch.Tensor,
        gt_indices: np.ndarray,
        db_sizes: list[int] | None = None,
        return_ranks: bool = True,
        tie_mode: str = "strictly_less",
    ) -> list[RetrievalResult]:
        """Compute the mean-rank metric.

        Parameters
        ----------
        query_embeddings : (N, D) array or tensor
            Query embedding matrix.
        db_embeddings : (M, D) array or tensor
            Database embedding matrix.
        gt_indices : (N,) int array
            gt_indices[i] = j means the ground truth of query[i] is db[j].
        db_sizes : Optional[List[int]]
            List of DB sizes to evaluate. If None, the full M is used.
            For each db_size, only db_embeddings[:db_size] is used, and only
            queries with gt_indices[i] < db_size are evaluated.
        return_ranks : bool
            Whether to keep the per-query ranks array in RetrievalResult, default True.
        tie_mode : str
            Tie semantics tier forwarded to the rank computation,
            "strictly_less" by default (locks the current behaviour):

            - "strictly_less": rank = count(dist < gt_dist); tied entries
              do not occupy ranks, so a tied GT takes the smallest rank.
            - "last_among_ties": ties take the last position, i.e.
              rank = count(dist < gt_dist) + count(dist == gt_dist)
              minus 1 when zero_indexed (0 is best) and unshifted when
              one-indexed (1 is best), so a tied GT takes the largest
              rank.

        Returns
        -------
        List[RetrievalResult]
            One result per db_size.
        """
        if tie_mode not in _TIE_MODES:
            raise ValueError(
                f"Unknown tie_mode={tie_mode!r}, expected one of {_TIE_MODES}."
            )
        query_tensor = self._to_tensor(query_embeddings)
        db_tensor = self._to_tensor(db_embeddings)
        gt_indices_array = np.asarray(gt_indices, dtype=np.int64)

        total_db_size = db_tensor.shape[0]

        if db_sizes is None:
            db_sizes = [total_db_size]

        results: list[RetrievalResult] = []

        for db_size in db_sizes:
            if db_size > total_db_size:
                logger.warning(
                    "Requested db_size=%d exceeds total DB size=%d, " "clamping to %d.",
                    db_size,
                    total_db_size,
                    total_db_size,
                )
                db_size = total_db_size

            valid_mask = gt_indices_array < db_size
            valid_query_indices = np.where(valid_mask)[0]
            valid_gt_indices = gt_indices_array[valid_mask]

            if len(valid_query_indices) == 0:
                logger.warning(
                    "No valid queries for db_size=%d (all GT indices >= db_size). "
                    "Skipping.",
                    db_size,
                )
                results.append(
                    RetrievalResult(
                        mean_rank=float("nan"),
                        db_size=db_size,
                        num_query=0,
                        ranks=None,
                    )
                )
                continue

            query_subset = query_tensor[valid_query_indices]
            db_subset = db_tensor[:db_size]

            dist_matrix = self._compute_distance_matrix(query_subset, db_subset)

            gt_dists = dist_matrix[
                torch.arange(len(valid_query_indices), device=self.device),
                torch.from_numpy(valid_gt_indices).to(self.device),
            ]

            ranks = self._compute_ranks(dist_matrix, gt_dists, tie_mode=tie_mode)
            ranks_numpy = ranks.cpu().numpy()

            mean_rank = float(ranks_numpy.mean())

            results.append(
                RetrievalResult(
                    mean_rank=mean_rank,
                    db_size=db_size,
                    num_query=len(valid_query_indices),
                    ranks=ranks_numpy if return_ranks else None,
                )
            )

        return results

    def _to_tensor(self, data: np.ndarray | torch.Tensor) -> torch.Tensor:
        """Convert the input to a Tensor on the configured device and dtype."""
        if isinstance(data, np.ndarray):
            tensor = torch.from_numpy(data)
        else:
            tensor = data
        return tensor.to(device=self.device, dtype=self.dtype)

    def _compute_distance_matrix(
        self,
        query: torch.Tensor,
        db: torch.Tensor,
    ) -> torch.Tensor:
        """Compute the (N, M) distance matrix."""
        p = 1.0 if self.distance_metric == DistanceMetric.L1 else 2.0
        return torch.cdist(query, db, p=p)

    def _compute_ranks(
        self,
        dist_matrix: torch.Tensor,
        gt_dists: torch.Tensor,
        tie_mode: str = "strictly_less",
    ) -> torch.Tensor:
        """Compute ranks; tie semantics are selected by tie_mode.

        - strictly_less (default, locks the current behaviour):
          rank[i] = number of distances in dist_matrix[i] strictly less
          than gt_dists[i]; tied entries do not occupy ranks.
        - last_among_ties (ties take the last position):
          with zero_indexed=True, rank = count(dist < gt) + count(dist == gt) - 1;
          with zero_indexed=False, rank = count(dist < gt) + count(dist == gt).
          The two outputs equal TrjSR's native last-tie and TrajCL's
          native le semantics respectively (ties included). Reachable
          from callers via evaluate(tie_mode=...); no existing caller in
          the evaluation pipeline selects this tier.

        Parameters
        ----------
        dist_matrix : (N, M) tensor
            Distances from each query to every db entry.
        gt_dists : (N,) tensor
            Distance from each query to its ground truth.
        tie_mode : str
            Tie semantics tier, "strictly_less" (default) or
            "last_among_ties".

        Returns
        -------
        ranks : (N,) tensor
            With zero_indexed=True, rank=0 means the GT is the nearest
            neighbour; with zero_indexed=False, rank=1 does. The
            last-position conversion happens on the tie-semantics count
            before the baseline shift, identically for both tiers.
        """
        if tie_mode not in _TIE_MODES:
            raise ValueError(
                f"Unknown tie_mode={tie_mode!r}, "
                "expected 'strictly_less' or 'last_among_ties'."
            )
        if tie_mode == "last_among_ties":
            ranks = (dist_matrix <= gt_dists.unsqueeze(-1)).sum(dim=-1) - 1
        else:
            ranks = (dist_matrix < gt_dists.unsqueeze(-1)).sum(dim=-1)
        if not self.zero_indexed:
            ranks = ranks + 1
        return ranks
