# Evaluation

`TrajDL` provides a unified downstream evaluation framework: it plugs **any trajectory representation** (the output of a pre-trained encoder) into the same set of downstream tasks and the same metric system, enabling fair effectiveness comparisons across algorithms. The framework is unaware of concrete algorithms — onboarding the 6th algorithm (UniTraj) required zero changes to the runner.

# The three-layer abstraction

```
EmbeddingSource (the only protocol boundary on the model side)
        │  encode(EmbeddingBatch) → Tensor (N, D)
        ▼
   EmbeddingBatch (ragged row-aligned carrier)
        │
        ▼
DownstreamAdapter (an evaluation instance = head + input policy + metric set)
```

## EmbeddingSource: the model-side protocol

`EmbeddingSource` is the **only protocol boundary** on the model side: a carrier goes in, an `(N, D)` embedding (a Tensor on the model's device) comes out. Integrators must implement this protocol structurally (matching signatures, assertable with `isinstance`):

```python
from trajdl.evaluation import EmbeddingBatch, EmbeddingSource

class MyEncoder:
    def encode(self, batch: EmbeddingBatch) -> torch.Tensor:
        ...  # encode in your model's own way, return (N, D)
```

## EmbeddingBatch: the ragged row-aligned carrier

`EmbeddingBatch` is the input carrier of one encode call—row-aligned, with fields allowed to be absent:

- `tokens`: token sequences (a tuple of lists), the output of the grid/road tokenizer
- `coords`: coordinate sequences (a tuple of `np.ndarray`), GPS or grid-center coordinates
- `timestamps`: timestamp sequences (a tuple of lists)

Padding and pooling are the **adapter's responsibility** (different models handle variable-length inputs differently); the framework's output is a uniform `to_numpy`.

## DownstreamAdapter: the evaluation instance

One downstream evaluation instance = `head` + `input_policy` + `metrics_ks` + `run_mode` metadata:

```python
from trajdl.evaluation import (
    DownstreamAdapter, ProbingHead, RetrievalHead,
    FullTrajectory, TruncateLastK,
)

dest = DownstreamAdapter(
    name="destination_prediction",
    head=ProbingHead("classification"),
    input_policy=TruncateLastK(k=1),  # drop the last 1 point before encoding (the Destination basis)
)
metrics = dest.run(train_emb, train_labels, eval_emb, eval_labels)
```

`run()` applies to `ProbingHead` (fit the probe on train, produce metrics on eval); `run_retrieval()` applies to `RetrievalHead` (the Search task).

# Downstream tasks and metrics

The open-city downstream protocol (data: UniTE-released chengdu/xian corpora) defines 4 downstream tasks (two cities × two branches: chengdu/xian × grid/road):

| Task | head | Input policy | Metrics |
|-------|------|---------|------|
| classification | `ProbingHead` | FullTrajectory | acc@{1,5,10} + macro-F1 |
| destination | `ProbingHead` | TruncateLastK(1) | acc@{1,5,10} + macro-F1 |
| tte (travel time) | `ProbingHead` | FullTrajectory | MAE / RMSE / MAPE |
| search (similarity retrieval) | `RetrievalHead` | FullTrajectory | hit@k (L2 metric) |

# CLI usage (open-city downstream 4 tasks)

The evaluation entry point is `scripts/benchmark/common/scripts/evaluate.py`. Samples are materialized by `samples.py` (`--converted-dir` points to its artifact root, containing the three tables `{train,valid,test}`):

```bash
python scripts/benchmark/common/scripts/evaluate.py \
    --adapter ctle --ckpt /path/to/ctle_best.ckpt \
    --converted-dir output/chengdu --branch grid \
    --task destination --device cuda \
    --output-json output/chengdu/eval_destination.json
```

| Option | Description |
|------|------|
| `--adapter` | registered encoder name: `t2vec` / `ctle` / `gmvsae` / `tale` / `trajcl` / `transfertraj` / `unitraj` |
| `--ckpt` | checkpoint path of the encoder; `unitraj` also accepts `random` (random-initialization control) |
| `--converted-dir` | `samples.py` artifact root (containing `{train,valid,test}`) |
| `--branch` | `grid` (the chengdu grid branch) or `road` (the road-network branch) |
| `--task` | `classification` / `destination` / `tte` / `search` |
| `--device` | auto-detected by default; an explicit `cpu` forces determinism |

Some adapters need extra asset options: `--tokenizer` (the tokenizer.json of tale/trajcl), `--cell-embeddings` (the cell_embeddings.pt of trajcl), `--assets-dir` (the poi/road embedding asset directory of transfertraj), `--embedding-dim` (the embedding dimension of tale).

Metrics are written as JSON to `--output-json` and simultaneously printed to stdout (with the grep-able `[UNIT-EVAL]` prefix).

# Onboarding a new encoder

The built-in adapters ship in `trajdl.evaluation.adapters`; register your own with `register_embedding_source`—declaring is registering:

```python
@register_embedding_source("my_algo")
class MyAlgoAdapter(UniTEEncoderAdapter):
    @classmethod
    def from_args(cls, args) -> "MyAlgoAdapter":
        ...  # parse the checkpoint and other assets from the CLI args

    def _encode(self, batch: EmbeddingBatch) -> torch.Tensor:
        ...  # call the model to encode, return (N, D)
```

After registration `evaluate.py --adapter my_algo` is immediately usable, and all 4 tasks × two cities × two branches take effect automatically. The `UniTEEncoderAdapter` base class already encapsulates the common logic—carrier row alignment, chunked encoding, the `to_numpy` exit—so an adapter only needs to care about "how to call my model".

+++

## Similarity retrieval evaluator

To evaluate a trajectory-similarity representation on its own, outside the 4-task protocol, use `SimilarityRetrievalEvaluator` (`trajdl.evaluation.similarity`) directly: given query/db embeddings and the ground-truth ordering, it supports multiple distance metrics (`DistanceMetric`) and produces a `RetrievalResult` (mean rank, the per-query `ranks` array, etc.; the result itself carries no hit@k, but it can be derived from `ranks` directly—note that `zero_indexed` determines the rank base).
