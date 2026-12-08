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

# TALE

In this document, we will implement the TALE algorithm with `TrajDL`. We introduce the following content in code form:

* Loading and preprocessing the Foursquare IST check-in data
* Building the pre-training corpus, the downstream next-location splits, the Tokenizer, and the time-sliced Huffman forest
* Training and inference of the TALE model: pre-training the time-aware location embedding with the hierarchical-softmax objective, then fine-tuning it together with the injected ERPP next-location predictor

```{note}
The TALE authors distribute pre-processed per-city corpus files, which are not redistributed via any hub; the hub carries the raw public Foursquare dumps instead. `TrajDL` packages the authors' paper preprocessing rules as `reproduce_author_checkins`, which derives the author-basis check-in rows from the raw table — exact for the TSMC2014 cities (NYC/TKY) and statistical for the TIST2015 cities (JKT/IST, whose author city boundary cannot be uniquely recovered). The paper-protocol numbers and their basis are documented in [TALE](../available_algorithms/tale.md).
```

## Loading and preprocessing the Foursquare IST data

The [Foursquare IST dataset](../data/open_source_dataset.md) (TIST2015) is a check-in dataset: every record of the raw dataset is a user's check-in at a venue (`poi_id`) with a UTC timestamp and the user's timezone offset; see [Open Source Datasets](../data/open_source_dataset.md) for the detailed introduction. Here we load it with `TrajDL`'s `FoursquareISTDataset` interface. The documentation build executes the code cells on this page with an `n_rows`-truncated load so the build fits memory-capped environments; the descriptions in the prose refer to the full table, while the counts printed by the executed cells describe the truncated prefix. The raw table is the shared TIST2015 global dump; the Istanbul row set and the authors' filter rules (POI visited by at least 5 distinct users, then users with at least 10 remaining check-ins) are applied by `reproduce_author_checkins`:

```{code-cell} ipython3
import polars as pl
from trajdl.datasets.open_source import FoursquareISTDataset
from trajdl.datasets.open_source.tale_reproduction import reproduce_author_checkins

raw = FoursquareISTDataset().load(return_as="pl", n_rows=4_000_000)
raw.head(3)
```

```{code-cell} ipython3
df = reproduce_author_checkins(raw, "ist")
df = df.select(
    pl.col("user_id"),
    pl.col("local_time").alias("check_in_time"),
    pl.col("poi_id").alias("loc_id"),
)
print(
    f"reproduced check-ins: {df.height}, "
    f"users: {df['user_id'].n_unique()}, pois: {df['loc_id'].n_unique()}"
)
df.head(5)
```

The author protocol (`scripts/benchmark/tale/scripts/samples.py`) then builds the splits with `TrajDL`'s public splitting helpers (`trajdl.datasets.split`):

* train/val/test: the global per-day 60/20/20 split (`split_checkins_by_global_day`) — all users share the same boundary days, unlike per-user splits
* pre-training corpus: one full sequence per user within the train/val days (`to_user_sequences`, the authors' `gen_full_sequence`)
* downstream next-location samples: every growing prefix of each 12-hour session (`to_session_prefixes`, the authors' `gen_split_session`); combined with `pre_len=1` each row's target is exactly the next check-in after the prefix

For the demo we additionally keep only the first 60 users in `user_id` order (the demo-surface analog of the benchmark's `USE_SMALL_DATASET` knob) and cap the split sizes, so the whole page executes inside a documentation build:

```{code-cell} ipython3
from trajdl.datasets.split import (
    split_checkins_by_global_day,
    to_session_prefixes,
    to_user_sequences,
)

NUM_USERS, NUM_TRAIN, NUM_VAL = 60, 2000, 500
demo_users = df["user_id"].unique().sort()[:NUM_USERS]
df = df.filter(pl.col("user_id").is_in(demo_users.to_list()))
print(f"demo check-ins: {df.height}, users: {df['user_id'].n_unique()}")

train_df, val_df, test_df = split_checkins_by_global_day(df)
splits = {
    "pretrain_train_ds": to_user_sequences(train_df),
    "pretrain_val_ds": to_user_sequences(val_df),
    "train_ds": to_session_prefixes(train_df).limit(NUM_TRAIN),
    "val_ds": to_session_prefixes(val_df).limit(NUM_VAL),
    "test_ds": to_session_prefixes(test_df).limit(NUM_VAL),
}
```

```{tip}
`TrajDL` also provides an extensible `OpenSourceDataset` interface so that users can configure and load their own open-source datasets.
```

## Building the LocSeqDataset and the Tokenizer

Each split is persisted to disk as a standard `LocSeqDataset` under `output/tale_demo/`, exactly like the benchmark's preprocessing step, keeping the real timestamps in `ts_seq` because both the Huffman forest and the time-aware embedding consume them:

```{code-cell} ipython3
from trajdl import LocSeq
from trajdl.datasets import LocSeqDataset

for name, split_df in splits.items():
    seqs = [
        LocSeq.from_list(seq=locs, ts_seq=tss)
        for locs, tss in zip(split_df["loc_seq"].to_list(), split_df["ts_seq"].to_list())
    ]
    # force=True keeps the cell re-runnable when the demo artifacts already exist
    LocSeqDataset.init_from_seqs(seqs).save(f"output/tale_demo/{name}", force=True)
    print(f"{name}: {len(seqs)}")
```

Every check-in venue already carries a unique ID, so no `GridSystem` discretization is needed. Like the benchmark, the vocabulary is the full POI set (the authors' `num_loc` basis, i.e. `min_count=0` with all five splits participating in the fit):

```{code-cell} ipython3
from trajdl.tokenizers.locseq import LocSeqTokenizer

all_seqs = [
    LocSeq.from_list(seq=locs, ts_seq=tss)
    for split_df in splits.values()
    for locs, tss in zip(split_df["loc_seq"].to_list(), split_df["ts_seq"].to_list())
]
tokenizer = LocSeqTokenizer.fit(splits=[all_seqs], min_count=0)
print("num vocab: ", len(tokenizer))
tokenizer.save_pretrained("output/tale_demo/tokenizer.json")
```

### Building the time-sliced Huffman forest

TALE's pre-training objective is a time-aware hierarchical softmax: the day is cut into time slices (`slice_len=240` minutes, `influ_len=0`, the values the authors pass to `run.py` as `tale_slice` / `tale_influ`), and each slice carries its own Huffman tree over the locations observed in it, so a location's embedding is looked up through a time-conditioned path of inner nodes. The cell below mirrors the offline step `scripts/benchmark/tale/scripts/build_huffman.py` — encode the pre-training corpus with the same tokenizer, then build and persist the `SliceHuffmanForest`:

```{code-cell} ipython3
from trajdl.algorithms.embeddings.tale import SliceHuffmanForest

corpus = LocSeqDataset.load("output/tale_demo/pretrain_train_ds")
sentences = [tokenizer.encode_locseq(corpus.seq[i], return_as="py") for i in range(len(corpus))]
timestamps = [corpus.ts_seq[i].as_py() for i in range(len(corpus))]

forest = SliceHuffmanForest(sentences, timestamps, slice_len=240, influ_len=0)
print(f"num slots: {forest.num_slots}, num inner nodes: {forest.num_inner_nodes}")

forest.save("output/tale_demo/forest.npz")
```

## Training and inference

`TrajDL`'s TALE training is written on the `Lightning` framework: the model module `TaleTrainingFramework` covers both stages of the paper's recipe — `mode="pretrain"` trains the time-aware hierarchical-softmax embedding from `TaleDataModule` batches (one flat (context, slot) row per time slot of one center visit), and `mode="train"` loads that pre-trained token embedding and fine-tunes it together with the injected next-location predictor. The hyper-parameters below mirror the Foursquare-IST cells of `scripts/benchmark/tale/configs/` (`base.yaml` + `pretrain.yaml` / `finetune.yaml` + the `city_foursquare_ist_*.yaml` overlays); only the scale knobs (demo split sizes, `max_epochs`) are reduced for the page.

### Pre-training

The `TaleDataModule` materializes the whole corpus into flat (context, slot) rows once — batching is row-level, so `train_batch_size=64` counts rows, matching the authors' flat-pair training loop. The cell below shows the first pre-training batch:

```{code-cell} ipython3
import lightning as L

L.seed_everything(42)  # the benchmark configs pin seed_everything: 42

from trajdl.datasets.modules.tale import TaleDataModule

pretrain_module = TaleDataModule(
    tokenizer=tokenizer,
    train_ds_path="output/tale_demo/pretrain_train_ds",
    val_ds_path="output/tale_demo/pretrain_val_ds",
    forest_path="output/tale_demo/forest.npz",
    window_size=2,
    indi_context=False,
    train_batch_size=64,
    val_batch_size=64,
    num_cpus=0,
)
pretrain_module.setup("fit")
print(f"flat pair rows — train: {len(pretrain_module.train_pairs)}, val: {len(pretrain_module.val_pairs)}")

pt_batch = next(iter(pretrain_module.train_dataloader()))
print("context (batch, 2*window):", tuple(pt_batch.pos_u.shape))
print("positive-path nodes:", tuple(pt_batch.pos_w.shape), "| negative-path nodes:", tuple(pt_batch.neg_w.shape))
```

Build the pre-training model and run two epochs — the benchmark trains for 10 epochs with `EarlyStopping(patience=3)` on the validation loss, and the page stops at two epochs purely for the documentation build budget. The checkpoint filename template `{epoch}-{val_loss}` mirrors the benchmark's `ModelCheckpoint` callback because the fine-tuning stage later recovers the best checkpoint from that metric field:

```{code-cell} ipython3
from lightning.pytorch.callbacks import ModelCheckpoint
from trajdl.algorithms.tale import TaleTrainingFramework

pretrain_model = TaleTrainingFramework(
    tokenizer=tokenizer,
    embedding_dim=128,
    forest_path="output/tale_demo/forest.npz",
    mode="pretrain",
    optimizer_type="adam",
    learning_rate=1e-3,
)

pretrain_trainer = L.Trainer(
    max_epochs=2,
    logger=False,
    enable_checkpointing=True,
    enable_progress_bar=False,
    default_root_dir="output/tale_demo/pretrain",
    callbacks=[
        ModelCheckpoint(
            save_top_k=1,
            monitor="val_loss",
            mode="min",
            filename="model-{epoch:03d}-{val_loss:.6f}",
        )
    ],
)
pretrain_trainer.fit(pretrain_model, pretrain_module)
```

### Fine-tuning the next-location predictor

The downstream stage swaps the data module for the generic `NextLocPredDataModule` configured with `pre_len=1` (the authors' protocol predicts exactly the next check-in), and injects the pre-trained token embedding into the `ErppNextLocPredictor` — the default TrajDL downstream protocol of the benchmark configuration (2-layer LSTM, hidden 512 = 4× the embedding size, learning rate 1e-4, fine-tuned jointly with the embedding). The `pretrained_ckpt_folder` argument points at the checkpoint directory produced above — the same handoff `scripts/benchmark/tale/run.sh` performs between its `pretrain.sh` and `train.sh` steps:

```{code-cell} ipython3
import glob

ckpt_folder = sorted(glob.glob("output/tale_demo/pretrain/**/checkpoints", recursive=True))[-1]
print(ckpt_folder)

from trajdl.algorithms.loc_pred.erpp import ErppNextLocPredictor
from trajdl.datasets.modules.loc_pred import NextLocPredDataModule

finetune_module = NextLocPredDataModule(
    tokenizer=tokenizer,
    train_ds_path="output/tale_demo/train_ds",
    val_ds_path="output/tale_demo/val_ds",
    pre_len=1,
    train_batch_size=64,
    val_batch_size=64,
    num_cpus=0,
)

model = TaleTrainingFramework(
    tokenizer=tokenizer,
    embedding_dim=128,
    forest_path="output/tale_demo/forest.npz",
    mode="train",
    pretrained_ckpt_folder=ckpt_folder,
    predictor=ErppNextLocPredictor(
        embedding_dim=128,
        lstm_hidden_size=512,
        fc_hidden_size=512,
        num_layers=2,
        dropout=0.1,
        tokenizer=tokenizer,
    ),
    optimizer_type="adam",
    learning_rate=1e-4,
)
```

```{note}
The benchmark runs the fine-tuning stage with `max_epochs=1000` plus `EarlyStopping(patience=10)` on the validation loss; the page stops at two epochs purely for the documentation build budget.
```

```{code-cell} ipython3
finetune_trainer = L.Trainer(
    max_epochs=2,
    logger=False,
    enable_checkpointing=True,
    enable_progress_bar=False,
    default_root_dir="output/tale_demo/train",
    gradient_clip_val=0.1,
    callbacks=[
        ModelCheckpoint(
            save_top_k=1,
            monitor="val_loss",
            mode="min",
            filename="model-{epoch:03d}-{val_loss:.6f}",
        )
    ],
)
finetune_trainer.fit(model, finetune_module)
```

### Inference

In train mode the model's `forward` is the downstream inference entry point: given a collated `NextLocPredSample` it returns the next-location logits for the `pre_len` target positions of each sequence:

```{code-cell} ipython3
import torch

model.eval()
val_batch = next(iter(finetune_module.val_dataloader()))

with torch.inference_mode():
    logits = model(val_batch)

print("logits shape (batch, pre_len, vocab):", tuple(logits.shape))
print("predicted tokens:", logits.argmax(-1).flatten()[:5].tolist())
print("target tokens:   ", val_batch.trg_seq.flatten()[:5].tolist())
```

```{note}
1. Two epochs on the small demo splits only demonstrate the execution flow — the accuracy figures (including the `val_acc1` printed per epoch) are meaningless at this scale.
2. For the full reproduction — the complete author-protocol pipeline on all four Foursquare cities, the 10-epoch pre-training with early stopping, the early-stopped fine-tuning, and the independent `eval.py` pass that reports acc@1 / acc@5 / MRR / Macro-F1 on the test split — follow `scripts/benchmark/tale/README.md` (one command: `DATASET=foursquare_ist bash scripts/benchmark/tale/run.sh`); the number basis is documented in [TALE](../available_algorithms/tale.md) and in the [Evaluation](../evaluation/index.md) chapter.
```

```{tip}
1. Introduced how to use the `TrajDL` `API` to reproduce the authors' check-in filters and global per-day split, build the pre-training corpus and the downstream prefix splits, and construct the time-sliced Huffman forest for TALE on the hub Foursquare IST data.
2. Ran both stages of TALE — time-aware hierarchical-softmax pre-training, then joint fine-tuning of the injected ERPP predictor — and its downstream inference on top of `TrajDL`.
```
