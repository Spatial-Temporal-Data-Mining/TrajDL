# Classification Metrics

Downstream classification-style evaluation (destination / region classification) is built on hard-label counting, and each of the two benchmarks keeps its own author basis:

- **TrajMamba** (the ``destination_prediction`` section): acc@1 / acc@5 / acc@10 + macro-F1;
- **BLUE** (the ``Test  results:`` line): Mi-F1 / Ma-F1.

The two differ in **label-set selection** and **averaging**, so merging them outright would change the numbers.
Since Wave-6 these bases are registered uniformly under [trajdl.metrics.classification](../api/trajdl/trajdl.metrics.classification),
explicitly recorded by one **axis registry**; each benchmark's dispatch layer calls the core implementation with the axis values it chose.

## The axis registry

| Axis | Values | Semantics |
| --- | --- | --- |
| `labels` (label-set selection) | `None` (implicit) | class set = union of the ground truth and the predictions; a "ghost class" that appears only in the predictions still occupies a macro slot (TrajMamba tier) |
| `labels` (label-set selection) | explicit sequence | ``range(n_classes)`` defines the full class set; classes with no samples on either side take the `zero_division` value (BLUE tier) |
| `average` (averaging) | `micro` / `macro` | only the values actually observed in the field are registered; unregistered values such as `weighted` / `binary` raise `ValueError` outright |
| `zero_division` | `0` / `1` | value used when precision/recall is undefined; the TrajMamba tier passes `0` explicitly, while the BLUE tier keeps the sklearn default `'warn'` (numerically also `0`) |

Each benchmark implementation sits on a combination point of the axis registry; **differences between combination points are basis differences, not accuracy differences**,
so no forced normalization is done—only the algorithm core is shared. The combination points registered per implementation in this batch:

| Implementation | Label set | Averaging | Key internals | Source |
| --- | --- | --- | --- | --- |
| `classification_metrics` | implicit (data-derived) | macro (`zero_division=0`) | `pres.argmax(-1)`; acc@5/@10 reuse the numpy-argsort membership-check tier of [trajdl.metrics.rank.top_n_accuracy](./rank_metrics) | `python/trajdl/metrics/classification.py` (verbatim kernel extracted from the retired TrajMamba benchmark driver) |
| `multi_cls_evaluation` | explicit `range(n_classes)` | micro + macro | chunked inputs are vstack/concatenate-d and then `np.argmax` (ties take the first maximal index); `round(..., 5)` belongs to the `Test  results:` stdout anchor surface | `python/trajdl/algorithms/blue/lightning.py` (author's `downstream/downstream_utils.py`) |

## The organizer and the tiers

`multi_class_f1` is an **open organizer** (the axis-registry entry point), not a closed form:
each as-is tier keeps the item-by-item semantics of its own source, and the organizer dispatches over axis combinations, admitting only the recorded combinations.
When a new benchmark is onboarded, **add an axis value or add a tier**; folding an existing tier into a single implementation is forbidden.

## The two acc@k generations coexisting

| Generation | Key naming style | acc@k internals | macro-F1 basis | Consumers |
| --- | --- | --- | --- | --- |
| evaluation track `trajdl.metrics.loc_pred.next_loc_metrics` | `acc1` / `acc5` | `torch.topk` (tie order decided inside topk) | implicit label set, default `zero_division` | unified evaluation framework |
| benchmark track `trajdl.metrics.classification.classification_metrics` | `acc@1` / `acc@5` / `acc@10` | numpy `argsort(-pres)` membership check (tie order = sort stability) | implicit label set + explicit `zero_division=0` | TrajMamba train/test driver |

The two generations **never merge and never import each other**: their tie and label semantics differ, and merging them would change the numbers.
The differences are documented in both functions' docstrings, and a unit test pins the import boundary.

## Usage

```python
import numpy as np
from trajdl.metrics.classification import (
    classification_metrics,   # TrajMamba tier: acc@1/acc@5/acc@10 + macro_f1
    multi_cls_evaluation,     # BLUE tier: Mi-F1 / Ma-F1 (chunked score-row input)
    multi_class_f1,           # organizer: label set x averaging (x zero_division)
)

# TrajMamba tier (scores matrix + integer labels)
labels = np.array([0, 1, 2, 0, 1])
pres = np.random.default_rng(0).normal(size=(5, 43))
metrics = classification_metrics(labels, pres)

# BLUE tier (feed the evaluation loop's chunked artifacts directly)
preds_chunks = [np.array([[0.9, 0.05, 0.05], [0.1, 0.8, 0.1]])]
truth_chunks = [np.array([0, 2])]
print(f"Test  results: {multi_cls_evaluation(preds_chunks, truth_chunks, 3)}")

# organizer: explicit label set x macro (the BLUE tier's axis point)
f1 = multi_class_f1([0, 0, 1], [0, 2, 1], average="macro", labels=[0, 1, 2])
```
