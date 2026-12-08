# Metric Semantic Algebra (the Four-Semantics Table)

The same name—"mean rank / acc@k / F1"—lands on different combination points of **four semantic dimensions** across the implementations used by the 13 benchmarks.
This page is the **cross-family master table** of these four dimensions; the **canonical text of each cell's basis lives in the source docstring**,
and this page only cross-references each site—it never hand-copies semantics. Wherever this page and a docstring disagree, the docstring wins; please report the page for correction.

## The four axes

| Axis | Value domain | Single source of truth for the enumeration |
| --- | --- | --- |
| **tie** | `strictly_less` / `last_among_ties` / `pessimistic_le`; the argsort path sets no tier (the order among ties = the sorting implementation itself) | `TIE_MODES` ([trajdl.metrics.rank](../api/trajdl/trajdl.metrics.rank)); the `tie_mode` parameter of `_compute_ranks` ([trajdl.evaluation.similarity](../api/trajdl/trajdl.evaluation.similarity)) |
| **index base (0-idx / 1-idx)** | `zero_indexed=True` / `False`; every counting rule has its **natural base**, and the axis only shifts—it never changes the tie convention | the `zero_indexed` axis documentation of `rank_from_distances` |
| **precision (float64 / float32 / follows the upstream dtype)** | the dtype with which the distance or score matrix participates in comparisons; and the stdout anchor surface to which reported rounding (e.g. round-5) belongs | the dtype section of each family's function docstring |
| **score/distance kernel** | L1 distance / L2 distance / dot-product score / argsort sorting path (never folded into a closed form) | `DISTANCE_METRICS`; the "source site" section of each family's docstring |

## Family cross-reference matrix

Families are listed as rows by their **dispatch layer's actual call body** (not the organizer)—the organizer folds no family.
The link at the end of each row is that basis's canonical docstring.

| Family (site) | Tie | Index base | Precision | Score/distance kernel | Canonical anchor |
| --- | --- | --- | --- | --- | --- |
| **t2vec** benchmark track | `strictly_less`: in the implementation it takes the dual form `(gt > dis).sum(axis=1)` (ties take the minimal rank) | 0-idx | comparison inherits the distance matrix's dtype (float32 embeddings in the implementation, via sklearn); the mean is a numpy float64 over int64 counts | L2 distance (the matrix is built script-side by `sklearn.euclidean_distances`, which belongs to the orchestration surface, so it is kept in the script) | [mean_rank_t2vec](../api/trajdl/trajdl.metrics.rank#trajdl.metrics.rank.mean_rank_t2vec) |
| **TrjSR** | `last_among_ties`: `#(d<gt) + #(d==gt) − 1` | 0-idx | float64 (`torch.cdist p=1`; the float32 tie-drift guard comment moved with the body) | L1 distance | [mean_rank_trjsr](../api/trajdl/trajdl.metrics.rank#trajdl.metrics.rank.mean_rank_trjsr) |
| **TrajCL** | `pessimistic_le`: the `#(d<=gt)` count | 1-idx | follows the persisted embedding dtype, no cast at the call site | L1 distance (`torch.cdist p=1`) | [mean_rank_trajcl](../api/trajdl/trajdl.metrics.rank#trajdl.metrics.rank.mean_rank_trajcl) |
| **TrajMamba** (rank) | double `argsort`: the order among ties = the sorting implementation itself, **never folded into a closed form** | 1-idx (natural `+1`) | float32 | dot-product scores (larger = nearer) | [mean_rank_scores_argsort_trajmamba](../api/trajdl/trajdl.metrics.rank#trajdl.metrics.rank.mean_rank_scores_argsort_trajmamba) |
| **TrajMamba** (top-n) | `argsort(-preds)[:, :n]` membership check (tie order = sort stability) | n/a (membership check, no rank output) | float32 (follows the scores) | dot-product scores; denominator = `truths.shape[0]` | [top_n_accuracy](../api/trajdl/trajdl.metrics.rank#trajdl.metrics.rank.top_n_accuracy) |
| **BLUE** (MR) | the similarity dual of `pessimistic_le`: the `>=` count (larger score = nearer) | 1-idx natural base; reported round-5 (the golden stdout surface) | float32 (as stored) | dot-product scores (`query @ [label; database].T`, the descending argsort stays caller-side) | [mr_blue](../api/trajdl/trajdl.metrics.rank#trajdl.metrics.rank.mr_blue) |
| **BLUE** (HR) | the tie order is decided by the caller-side `np.argsort(...)[:, ::-1]` descending index matrix; `round(hit/n, 5)` | n/a (membership check) | float32 | dot-product scores; the input is an **index matrix**, not a score matrix (not merged with TrajMamba `top_n_accuracy`) | [hit_ratio](../api/trajdl/trajdl.metrics.rank#trajdl.metrics.rank.hit_ratio) |
| **organizer** (rank closed forms, with no implementation of its own) | an **open organizer** with all three tiers, admitting only the axis combinations observed in the field | the `zero_indexed` shift axis | the comparison math is metric-independent (the metric is fixed by the call that produced the matrix) | `distance_metric` is a record/guard axis | [rank_from_distances](../api/trajdl/trajdl.metrics.rank#trajdl.metrics.rank.rank_from_distances) |
| **classification** (two acc@k generations coexisting) | the two acc@k generations **never merge and never import each other** (the import boundary is pinned by a unit test) | n/a | the two generations report on different surfaces (see the table below) | see the two rows of the table below | [trajdl.metrics.classification](../api/trajdl/trajdl.metrics.classification) |
| **gmvsae** PR-AUC (author mirror) | n/a (curve integration, no rank semantics) | n/a | the sklearn float chain | trapezoidal integration of the PR curve; the input is first inverted as `1 − x` (the GMVSAE convention `0`=normal / `1`=anomalous) | [auc_score](../api/trajdl/trajdl.metrics.detection#trajdl.metrics.detection.auc_score) |
| **evaluation-layer similarity kernel** (two kernel generations coexisting) | `strictly_less` by default, locking the current behavior; the `last_among_ties` tier is reserved (0-idx `count(≤)−1` ≡ TrjSR last-tie, 1-idx `count(≤)` ≡ TrajCL le) | `zero_indexed` (True: rank=0 is nearest; False: rank=1 is nearest) | the `dtype` parameter, float32 by default | L1 / L2 (`torch.cdist`, L1 by default) | [SimilarityRetrievalEvaluator](../api/trajdl/trajdl.evaluation.similarity#trajdl.evaluation.similarity.SimilarityRetrievalEvaluator) |

## The two acc@k generations coexisting

The classification family has two acc@k bases coexisting in the codebase, each registered as-is; **their tie and label semantics differ, and merging them would change the numbers**
(the differences are documented in both functions' own docstrings, and a unit test pins the import boundary—
see `py_tests/metrics/test_classification.py::test_classification_family_never_imports_loc_pred`):

| Generation | Key naming style | acc@k internals (where the tie semantics live) | macro-F1 basis | Consumers | Canonical anchor |
| --- | --- | --- | --- | --- | --- |
| evaluation track (unified evaluation framework) | `acc1` / `acc5` (`acc{n}`) | `torch.topk` over logits, tie order decided inside topk | implicit label set, default `zero_division` | unified evaluation framework | [next_loc_metrics](../api/trajdl/trajdl.metrics.loc_pred#trajdl.metrics.loc_pred.next_loc_metrics) |
| benchmark track (TrajMamba author style) | `acc@1` / `acc@5` / `acc@10` | numpy `argsort(-pres)` membership check (tie order = sort stability); acc@1 = `accuracy_score` on `argmax` | implicit label set + explicit `zero_division=0` | TrajMamba train/test driver | [classification_metrics](../api/trajdl/trajdl.metrics.classification#trajdl.metrics.classification.classification_metrics) |

Also coexisting inside the same family is the BLUE downstream-classification tier (`multi_cls_evaluation`, see the
[trajdl.metrics.classification](../api/trajdl/trajdl.metrics.classification) module page):
an **explicit** label set `range(n_classes)`, dual micro+macro averaging, and `round(..., 5)` (the `Test  results:`
stdout anchor surface)—its axis differences from the TrajMamba tier (label-set selection × averaging × `zero_division`)
are registered on the axes of the `multi_class_f1` organizer; the per-axis detail tables of both axis registries live on the
[classification metrics page](./classification_metrics).

## The gmvsae author-mirror note

[auc_score](../api/trajdl/trajdl.metrics.detection)
is a **verbatim mirror** of the GMVSAE author basis (the PR-AUC + input-inversion quirks are deliberate and frozen):
**do not use it as a reference for new implementations**—new code needing detection/ranking metrics should choose a target-driven implementation and must neither reuse nor imitate this mirror;
the per-OD averaging outer loop is evaluation orchestration and stays in the benchmark script. The file-level and function-level warnings are on the
[detection module page](../api/trajdl/trajdl.metrics.detection).

## Conversion invariants and the no-folding discipline

Three verifiable conversion invariants (pinned by `py_tests/metrics/test_rank.py` over the tie-heavy matrix—not asserted verbally):

```text
pessimistic_le(1-idx) == last_among_ties(0-idx) + 1
strictly_less(0-idx) + 1 == strictly_less(1-idx)
count(gt > d) == M − count(d >= gt)        # the exact complement relation of t2vec's dual counting form; M = number of db rows
```

- The argsort paths (TrajMamba's double sorting, BLUE's scoring side) **do not take part in closed-form folding** and are kept as the authors wrote them:
  bit-exact agreement is the gate, algebraic elegance is not.
- Differences between combination points are **basis differences, not accuracy differences**: no forced normalization, only the algorithm core is shared;
  onboarding a new benchmark = adding an axis value or adding a tier—folding an existing tier into a single closed form is forbidden.
- The "no hand-written metrics" gate guarantees
  the `scripts/benchmark/<algo>/scripts/` surface grows no new hand-written metric-semantics kernels; the legal exit =
  import the metric library + a threshold comparison, with argsort exempt only for pure dispatch purposes (the purpose-chain criterion: a call may consume or compare existing metric outputs, never re-derive metric semantics in the script).

## Consistency-check anchors

- Every cell of this page = an index into the corresponding docstring; the canonical basis lives in the source, and this page never overrides it.
- The **never-reference-each-other** relation of the two kernel generations: the rank family ↔ the evaluation-layer similarity kernel,
  `metrics.classification` ↔ `metrics.loc_pred`—both disclosed in docstrings and pinned by unit tests.
- Single-family axis-registry detail tables: [rank metrics page](./rank_metrics), [classification metrics page](./classification_metrics).
