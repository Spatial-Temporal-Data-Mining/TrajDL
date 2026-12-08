---
jupytext:
  text_representation:
    extension: .md
    format_name: myst
    format_version: 0.13
    jupytext_version: 1.16.6
kernelspec:
  display_name: Python 3 (ipykernel)
  language: python
  name: python3
---

# CTLE

In this document, we will implement the CTLE algorithm with `TrajDL`. We introduce the following content in code form:

* Loading and preprocessing the Gowalla trajectory data
* Converting the raw check-in records into session-level `LocSeqDataset` splits
* Building the Tokenizer
* Training and inference of the CTLE model: pre-training with the dual masked-language-model + masked-hour objectives, then fine-tuning the ERPP next-location predictor

```{note}
CTLE's paper experiments run on the authors' Mobile-PEK signaling data, which is not redistributed via any hub. This page therefore demonstrates the pipeline on the `Gowalla` check-in dataset — the hub-data exploration branch of the benchmark pipeline (see `scripts/benchmark/ctle/README.md`); the paper-protocol numbers and the Mobile-PEK basis are documented in [CTLE](../available_algorithms/ctle.md).
```

## Loading and preprocessing the Gowalla trajectory data

The [Gowalla dataset](../data/open_source_dataset.md) is a check-in dataset built on a location-based social network: every record of the raw dataset is a user's check-in at a location ID with a timestamp; see [Open Source Datasets](../data/open_source_dataset.md) for the detailed introduction. Here we load it with `TrajDL`'s `GowallaDataset` interface.

```{code-cell} ipython3
from trajdl.datasets.open_source import GowallaDataset

gowalla = GowallaDataset()

checkins = gowalla.load(return_as="pl").sort(["user_id", "check_in_time"])
checkins.head(5)
```

Following the benchmark preprocessing (`scripts/benchmark/ctle/scripts/samples.py`, `gowalla` branch), the check-in records are aggregated into per-`(user, day)` sessions: a session never crosses a day boundary, only sessions that visit at least 3 locations are kept, and only users with at least 100 such active days are kept.

```{code-cell} ipython3
import polars as pl

sessions = (
    checkins.with_columns(pl.col("check_in_time").dt.strftime("%Y%m%d").alias("ds"))
    # Convert the timestamps to Unix seconds
    .with_columns((pl.col("check_in_time").dt.timestamp() // 1_000_000).alias("ts"))
    .group_by("user_id", "ds")
    .agg(
        pl.col("loc_id").sort_by("check_in_time"),
        pl.col("ts").sort_by("check_in_time"),
    )
    .filter(pl.col("loc_id").list.len() >= 3)
)

sessions = (
    sessions.with_columns(pl.col("ds").count().over("user_id").alias("num_trajs"))
    .filter(pl.col("num_trajs") >= 100)
    .sort(["user_id", "ds"])
)
print(f"sessions: {sessions.height}, users: {sessions['user_id'].n_unique()}")
sessions.head(5)
```

The benchmark splits each user's sessions in day order with a train:validation:test ratio of 80:10:10. For the demo we additionally keep only the first 8 users (the demo-surface analog of the benchmark's `USE_SMALL_DATASET` knob) and cap the split sizes, so the whole page executes inside a documentation build:

```{code-cell} ipython3
NUM_USERS, NUM_TRAIN, NUM_VAL = 8, 2000, 500
demo_users = sessions["user_id"].unique().sort()[:NUM_USERS]
sessions = sessions.filter(pl.col("user_id").is_in(demo_users.to_list()))

train_ratio, train_val_ratio = 0.8, 0.9
sessions = sessions.with_columns(
    pl.int_range(pl.len()).over("user_id", order_by="ds").alias("rank"),
    pl.len().over("user_id").alias("num_sessions"),
).with_columns(
    pl.when(pl.col("rank") <= (pl.col("num_sessions") * train_ratio).ceil())
    .then(pl.lit(0))  # train
    .when(pl.col("rank") <= (pl.col("num_sessions") * train_val_ratio).ceil())
    .then(pl.lit(1))  # validation
    .otherwise(pl.lit(2))  # test
    .alias("type")
)
print(sessions.group_by("type").len().sort("type"))
```

```{tip}
`TrajDL` also provides an extensible `OpenSourceDataset` interface so that users can configure and load their own open-source datasets.
```

## Building the LocSeqDataset and the Tokenizer

The finetune samples are the history + the last `pre_len = 3` check-ins of each session, so a session used downstream must contain at least `pre_len + 1` locations; the pre-training corpus keeps every session of the train/val days. Each split is persisted to disk as a standard `LocSeqDataset` under `output/ctle_demo/`, exactly like the benchmark's `_save_split()` helper:

```{code-cell} ipython3
from trajdl import LocSeq
from trajdl.datasets import LocSeqDataset

PRE_LEN = 3
finetune_min = PRE_LEN + 1

splits = {}
for name, type_id in [
    ("pretrain_train_ds", 0),
    ("pretrain_val_ds", 1),
    ("train_ds", 0),
    ("val_ds", 1),
    ("test_ds", 2),
]:
    sub = sessions.filter(pl.col("type") == type_id).select("loc_id", "ts")
    if name in ("train_ds", "val_ds", "test_ds"):
        sub = sub.filter(pl.col("loc_id").list.len() >= finetune_min)
    sub = sub.limit(NUM_TRAIN if name == "pretrain_train_ds" else NUM_VAL)
    seqs = [
        LocSeq.from_list(seq=loc_ids, ts_seq=ts_values)
        for loc_ids, ts_values in zip(sub["loc_id"].to_list(), sub["ts"].to_list())
    ]
    # force=True keeps the cell re-runnable when the demo artifacts already exist
    LocSeqDataset.init_from_seqs(seqs).save(f"output/ctle_demo/{name}", force=True)
    splits[name] = sub
    print(f"{name}: {len(seqs)}")
```

Every Gowalla check-in location already carries a unique ID, so no `GridSystem` discretization is needed; the `LocSeqTokenizer` builds the vocabulary directly from the session corpus. Like the benchmark, the tokenizer is fitted over the pre-training corpus and the test split, and the demo drops the benchmark's `min_count=15` frequency cut because the demo corpus is orders of magnitude smaller than the full Gowalla dataset:

```{code-cell} ipython3
from trajdl.tokenizers.locseq import LocSeqTokenizer

tokenizer = LocSeqTokenizer.fit(
    splits=[
        [LocSeq.from_list(seq=locs) for locs in splits[name]["loc_id"].to_list()]
        for name in ("pretrain_train_ds", "pretrain_val_ds", "test_ds")
    ],
    min_count=1,
)
print("num vocab: ", len(tokenizer))
tokenizer.save_pretrained("output/ctle_demo/tokenizer.json")
```

## Training and inference

`TrajDL`'s CTLE training is written on the `Lightning` framework: the model module `CTLETrainingFramework` covers both stages of the paper's recipe — `mode="pretrain"` trains the context-aware location embedding with the masked-language-model + masked-hour objectives, and `mode="train"` loads that pre-trained encoder and trains the injected ERPP next-location predictor end-to-end. The hyper-parameters below mirror the Gowalla cells of `scripts/benchmark/ctle/configs/` (`base.yaml` + `city_gowalla_<stage>.yaml` + `<stage>.yaml`); only the scale knobs (demo split sizes, batch size, `max_epochs=1`) are reduced for the page.

### Pre-training

The `CTLEDataModule` tokenizes the location sequences and draws a fresh random mask over the non-pad positions of every batch at the collate stage (`mask_prob=0.2`, matching the benchmark configuration; the mask is regenerated on every batch fetch).

```{note}
The demo uses a batch size of 32 instead of the template-style tiny batches: because the mask is drawn per batch, a very small batch of short Gowalla sessions can contain no masked token at all, and the mean reduction of an empty selection evaluates to `NaN`. A batch size of 32 makes that event negligible while keeping the demo lightweight.
```

```{code-cell} ipython3
import lightning as L

L.seed_everything(42)  # the benchmark configs pin seed_everything: 42

from trajdl.datasets.modules.ctle import CTLEDataModule

pretrain_module = CTLEDataModule(
    tokenizer=tokenizer,
    train_ds_path="output/ctle_demo/pretrain_train_ds",
    val_ds_path="output/ctle_demo/pretrain_val_ds",
    train_batch_size=32,
    val_batch_size=32,
    num_cpus=0,
    mask_prob=0.2,
)
```

Build the pre-training model: a 4-layer Transformer encoder over the context-aware location embedding with temporal encoding (`embedding_type="tp"`), the same architecture values as the benchmark configuration:

```{code-cell} ipython3
from trajdl.algorithms.ctle import CTLETrainingFramework

pretrain_model = CTLETrainingFramework(
    mode="pretrain",
    tokenizer=tokenizer,
    embedding_type="tp",
    embedding_dim=128,
    max_len=100,
    num_layers=4,
    n_heads=8,
    hidden_size=512,
    learning_rate=1e-4,
)
```

One epoch of pre-training is enough to demonstrate the flow; the checkpoint filename template `{epoch}-{val_loss}` mirrors the benchmark's `ModelCheckpoint` callback because the fine-tuning stage later recovers the best checkpoint from that metric field:

```{code-cell} ipython3
from lightning.pytorch.callbacks import ModelCheckpoint

trainer = L.Trainer(
    max_epochs=1,
    logger=False,
    enable_checkpointing=True,
    enable_progress_bar=False,
    default_root_dir="output/ctle_demo/pretrain",
    callbacks=[
        ModelCheckpoint(
            save_top_k=1,
            monitor="val_loss",
            mode="min",
            filename="model-{epoch:03d}-{val_loss:.6f}",
        )
    ],
)
trainer.fit(pretrain_model, pretrain_module)
```

### Fine-tuning the next-location predictor

The downstream stage swaps the data module for the generic `NextLocPredDataModule`, which splits every session into a history part and the last `pre_len=3` locations as prediction targets, and injects the pre-trained `ctle_emb` encoder into the `ErppNextLocPredictor` (the author protocol trains all parameters jointly, `ctle_detach=false`). The `pretrained_ckpt_folder` argument points at the checkpoint directory produced above — the same handoff `scripts/benchmark/ctle/run.sh` performs between its `pretrain.sh` and `train.sh` steps:

```{code-cell} ipython3
import glob

ckpt_folder = sorted(glob.glob("output/ctle_demo/pretrain/**/checkpoints", recursive=True))[-1]
print(ckpt_folder)

from trajdl.algorithms.loc_pred.erpp import ErppNextLocPredictor
from trajdl.datasets.modules.loc_pred import NextLocPredDataModule

finetune_module = NextLocPredDataModule(
    tokenizer=tokenizer,
    train_ds_path="output/ctle_demo/train_ds",
    val_ds_path="output/ctle_demo/val_ds",
    pre_len=PRE_LEN,
    train_batch_size=32,
    val_batch_size=32,
    num_cpus=0,
)

model = CTLETrainingFramework(
    mode="train",
    tokenizer=tokenizer,
    embedding_type="tp",
    embedding_dim=128,
    max_len=100,
    num_layers=4,
    n_heads=8,
    hidden_size=512,
    ctle_detach=False,
    pretrained_ckpt_folder=ckpt_folder,
    predictor=ErppNextLocPredictor(
        embedding_dim=128,
        lstm_hidden_size=512,
        fc_hidden_size=512,
        num_layers=2,
        dropout=0.1,
        tokenizer=tokenizer,
    ),
    learning_rate=1e-4,
)
```

```{code-cell} ipython3
finetune_trainer = L.Trainer(
    max_epochs=1,
    logger=False,
    enable_checkpointing=True,
    enable_progress_bar=False,
    default_root_dir="output/ctle_demo/train",
    callbacks=[
        ModelCheckpoint(
            save_top_k=1,
            monitor="val_acc1",
            mode="max",
            filename="model-{epoch:03d}-{val_acc1:.6f}",
        )
    ],
)
finetune_trainer.fit(model, finetune_module)
```

### Inference

`downstream_logits` is the downstream inference entry point: given a collated `NextLocPredSample` it returns the next-location logits for the `pre_len` target positions of each sequence:

```{code-cell} ipython3
import torch

model.eval()
val_batch = next(iter(finetune_module.val_dataloader()))

with torch.inference_mode():
    logits = model.downstream_logits(val_batch)

print("logits shape (batch, pre_len, vocab):", tuple(logits.shape))
print("predicted tokens:", logits.argmax(-1)[0].tolist())
print("target tokens:   ", val_batch.trg_seq[0].tolist())
```

```{note}
1. One epoch on the small demo splits only demonstrates the execution flow — the accuracy figures are meaningless at this scale.
2. For the full reproduction — the author-protocol `pek` branch, the 200-epoch pre-training with early stopping, and the independent `eval.py` pass that reports acc@1 / acc@5 / MRR / Macro-F1 on the test split — follow `scripts/benchmark/ctle/README.md` (one command: `DATASET=pek bash scripts/benchmark/ctle/run.sh`); the number basis is documented in [CTLE](../available_algorithms/ctle.md) and in the [Evaluation](../evaluation/index.md) chapter.
```

```{tip}
1. Introduced how to use the `TrajDL` `API` to build the session-level `LocSeqDataset` splits and the `LocSeqTokenizer` for CTLE on Gowalla.
2. Ran both stages of CTLE — masked-language-model + masked-hour pre-training, then joint fine-tuning of the injected ERPP predictor — and its downstream inference on top of `TrajDL`.
```
