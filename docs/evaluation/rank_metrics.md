# Rank and Hit Ratio Metrics

Retrieval-based downstream evaluation revolves around two complementary statistical bases:

- **Mean Rank (MR)**: the rank at which each probe hits its target in the database, averaged over probes;
- **Hit Ratio (HR@K)**: the share of probes whose target ranks within the top K.

Different benchmark implementations disagree in **how they handle tied scores**, the **distance metric**, and the **rank index base**.
Since Wave-6 these bases are registered uniformly under [trajdl.metrics.rank](../api/trajdl/trajdl.metrics.rank),
explicitly recorded by one **axis registry**; each benchmark's dispatch layer calls the core implementation with the axis values it chose.

## The axis registry

| Axis | Values | Semantics |
| --- | --- | --- |
| `distance_metric` | `l1` / `l2` | metric label of the distance matrix (the comparison math itself is metric-independent; the metric is fixed by the call that produced the distance matrix, e.g. `torch.cdist(..., p=1)` or `sklearn.euclidean_distances`) |
| `tie_mode` | `strictly_less` | rank = #{d < gt}: tied targets take the minimal rank |
| `tie_mode` | `last_among_ties` | rank = #{d < gt} + #{d == gt} − 1: tied targets take the maximal rank (0-idx) |
| `tie_mode` | `pessimistic_le` | rank = #{d <= gt}: the same tie convention as `last_among_ties`, on the 1-idx natural base |
| `zero_indexed` | `True` / `False` | index base of the output ranks |

Each benchmark implementation sits on a combination point of the axis registry; **differences between combination points are basis differences, not accuracy differences**,
so no forced normalization is done—only the algorithm core is shared. The combination points registered per script in this batch:

| Implementation | `tie_mode` | Distance/score | dtype | Rank base | Source |
| --- | --- | --- | --- | --- | --- |
| `mean_rank_trjsr` | `last_among_ties` | L1 distance (`torch.cdist p=1`) | float64 | 0-idx | `scripts/benchmark/trjsr/scripts/evaluate.py` |
| `mean_rank_trajcl` | `pessimistic_le` | L1 distance (`torch.cdist p=1`) | follows the persisted embedding dtype | 1-idx | `scripts/benchmark/trajcl/scripts/evaluate.py` |
| `mean_rank_scores_argsort_trajmamba` / `top_n_accuracy` / `search_metrics` | double argsort (the tie order depends on sort stability, **never folded into the closed form**) | dot-product scores | float32 | 1-idx (natural +1) | `python/trajdl/metrics/rank.py` (verbatim kernel extracted from the retired TrajMamba benchmark driver) |
| `mr_blue` | `pessimistic_le` (the `>=` count over similarity: larger score = nearer) | dot-product scores (`query @ [label; db].T`) | float32 | 1-idx, round-5 | `scripts/benchmark/blue/scripts/similarity_eval.py` |
| `hit_ratio` | HR@k: `truth[i]` ∈ `pred[i, :k]` (the top-k index matrix is built by the caller-side descending argsort and belongs to the dispatch layer) | dot-product scores | float32 | n/a, round-5 | same as above |
| `mean_rank_t2vec` | `strictly_less` (in the implementation the dual form `(gt > dis).sum`, i.e. the strictly-greater count) | L2 distance (the distance matrix is built script-side by `sklearn.euclidean_distances`, which belongs to the orchestration surface, so it is kept in the script; the rank counting kernel is in the library) | comparison inherits the distance matrix's dtype; the mean is a float64 over int64 counts | 0-idx | `scripts/benchmark/t2vec/scripts/evaluate.py` |

Three verifiable conversion invariants (fixed by unit tests):

```text
pessimistic_le(1-idx) == last_among_ties(0-idx) + 1
strictly_less(0-idx) + 1 == strictly_less(1-idx)
count(gt > d) == M − count(d >= gt)        # the exact complement relation of t2vec's dual counting form; M = number of db rows
```

## The organizer and the tiers

`rank_from_distances` is an **open organizer** (the axis-registry entry point), not a closed form:
each as-is tier keeps the item-by-item semantics of its own source, and the organizer dispatches over axis combinations.
When a new benchmark is onboarded, **add an axis value or add a tier**; folding an existing tier into a single closed form is forbidden.
The argsort paths (trajmamba / BLUE's scoring side) do not take part in the closed-form folding and are kept as the authors wrote them.

This module and `trajdl.evaluation.similarity` (the general retrieval core `SimilarityRetrievalEvaluator._compute_ranks`) never reference and never fold into each other:
the former serves the faithful replication of benchmark bases, the latter serves the unified evaluation framework's general retrieval core.

## Usage

```python
import torch
from trajdl.metrics.rank import rank_from_distances

dists = torch.cdist(probes, db, p=1)  # (Q, N)
gt_dists = dists.gather(1, target_idx[:, None])[:, 0]
# TrjSR basis: L1 distance, tied targets take the maximal rank, 0-idx
ranks = rank_from_distances(
    dists,
    gt_dists,
    distance_metric="l1",
    tie_mode="last_among_ties",
    zero_indexed=True,
)
```

The Hit Ratio family (HR@K / top-n accuracy) requires the target indices (`target_indices`)
or the query–database chunks (`query_ids`/`gallery_ids`) to be passed explicitly, and tied ranks are handled per the bases above;
this family's index conversion on the benchmark-script side stays in the dispatch layer and will be registered in a later commit.
