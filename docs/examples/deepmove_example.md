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

# DeepMove

In this document, we will implement the DeepMove algorithm with `TrajDL`. We introduce the following content in code form:

* Loading and preprocessing the Foursquare NYC check-in data
* Converting the raw check-in records into session-level `LocSeqDataset` splits following the authors' preprocessing protocol
* Building the Tokenizer
* Training and inference of the DeepMove model: the headline `attn_avg_long_user` variant — an LSTM over the concatenated long history and current session, a long-history mean-pool attention, and the user ID embedding

```{note}
DeepMove's author protocol has no separate validation split: the test split doubles as the validation split and the best epoch is selected by its accuracy (the Style B model-selection exception documented in `scripts/benchmark/deepmove/README.md`). This page follows the same protocol; the paper-protocol numbers and their basis are documented in [DeepMove](../available_algorithms/deepmove.md).
```

## Loading and preprocessing the Foursquare NYC data

The [Foursquare NYC dataset](../data/open_source_dataset.md) (TSMC2014) is a check-in dataset: every record of the raw dataset is a user's check-in at a venue (`poi_id`) with a UTC timestamp and the user's timezone offset; see [Open Source Datasets](../data/open_source_dataset.md) for the detailed introduction. Here we load it with `TrajDL`'s `FoursquareNYCDataset` interface. The raw layer stores `utc_time` as the original string; DeepMove works on wall-clock time, so `local_time = utc_time + tz_offset_min` — interpreting the stored string is algorithm-layer semantics.

```{code-cell} ipython3
from trajdl.datasets.open_source import FoursquareNYCDataset
from trajdl.datasets.open_source.foursquare import UTC_FORMAT

checkins = FoursquareNYCDataset().load(return_as="pl")
checkins.head(5)
```

The preprocessing follows the authors' protocol (`scripts/benchmark/deepmove/scripts/samples.py`, with the parameters recorded in the authors' released `foursquare.pk`):

* Filtering: a user must have more than 10 raw check-ins; a POI is usable when it is visited more than 10 times globally **or** more than once by this user; a user must end up with at least 5 valid sessions
* Sessions: after sorting the check-ins by time, a gap > 72 hours or a current session longer than 10 records starts a new session; check-ins with a gap ≤ 10 minutes are **dropped** (the authors' `else: pass` semantics); only sessions with at least 5 records are kept
* Split: per-user session-order prefix 80/20 (no validation split; see the note above)
* Time feature: `tim48` = the hour on weekdays, the hour + 24 on weekends (48 dimensions)

```{code-cell} ipython3
import polars as pl

TRACE_MIN, GLOBAL_VISIT = 10, 10
HOUR_GAP, MIN_GAP, SESSION_MAX = 72, 10, 10
SESSION_MIN, SESSIONS_MIN, TRAIN_SPLIT = 5, 5, 0.8


def tim48(local_time):
    # Weekday (Mon-Fri) -> hour; weekend -> hour + 24
    return int(local_time.hour + (24 if local_time.weekday() >= 5 else 0))


def build_user_sessions(rows, global_popular):
    """The session chain of the authors' filter_users_by_length (one user, time-ascending input)."""
    counts = rows["poi_id"].value_counts()
    topk1 = set(counts.filter(pl.col("count") > 1)["poi_id"])

    # local_time carries wall-clock datetimes; epoch seconds come from the
    # physical (microseconds since epoch) column — the identical naive-as-UTC
    # reading the pre-migration Timestamp.timestamp() had.
    stamps = rows["local_time"].to_list()
    tids = rows["local_time"].to_physical().to_numpy() / 1e6
    sessions, current, last_tid = [], [], None
    for poi, tmd, tid in zip(rows["poi_id"], stamps, tids):
        if poi not in global_popular and poi not in topk1:
            continue
        if last_tid is None:
            current = [(poi, tim48(tmd))]
        elif (tid - last_tid) / 3600 > HOUR_GAP or len(current) > SESSION_MAX:
            sessions.append(current)
            current = [(poi, tim48(tmd))]
        elif (tid - last_tid) / 60 > MIN_GAP:
            current.append((poi, tim48(tmd)))
        else:
            pass  # Gap <= 10 minutes: dropped (the authors' else: pass)
        last_tid = tid
    if current:
        sessions.append(current)

    sessions = [s for s in sessions if len(s) >= SESSION_MIN]
    return sessions if len(sessions) >= SESSIONS_MIN else []
```

For the demo we additionally keep only the first 167 users in `user_id` order (the demo-surface analog of the benchmark's `USE_SMALL_DATASET` knob) so the whole page executes inside a documentation build; the POI popularity counts are computed on the kept users, exactly like the benchmark's smoke branch does after filtering.

```{code-cell} ipython3
NUM_USERS = 167
demo_users = checkins["user_id"].unique().sort()[:NUM_USERS]

df = checkins.with_columns(
    (
        pl.col("utc_time").str.to_datetime(format=UTC_FORMAT, strict=False)
        + pl.duration(minutes=pl.col("tz_offset_min"))
    ).alias("local_time")
).drop_nulls("local_time")
df = (
    df.filter(pl.col("user_id").is_in(demo_users.to_list()))
    # The authors' input file is time-ordered per user; sorting makes that explicit
    .sort(["user_id", "local_time"])
)
print(f"demo check-ins: {df.height}, users: {df['user_id'].n_unique()}")

global_popular = set(
    df["poi_id"].value_counts().filter(pl.col("count") > GLOBAL_VISIT)["poi_id"]
)

train_records = {"sessions": [], "user_ids": []}
test_records = {"sessions": [], "user_ids": []}
for user_id, g in df.group_by("user_id", maintain_order=True):
    uid = user_id[0]
    if g.height <= TRACE_MIN:
        continue
    sessions = build_user_sessions(g, global_popular)
    if not sessions:
        continue
    split_id = int(len(sessions) * TRAIN_SPLIT)
    train_sessions, test_sessions = sessions[:split_id], sessions[split_id:]
    if train_sessions and test_sessions:
        train_records["sessions"].extend(train_sessions)
        train_records["user_ids"].extend([uid] * len(train_sessions))
        test_records["sessions"].extend(test_sessions)
        test_records["user_ids"].extend([uid] * len(test_sessions))

print(
    f"users kept: {len(set(train_records['user_ids']))}, "
    f"train sessions: {len(train_records['sessions'])}, "
    f"test sessions: {len(test_records['sessions'])}"
)
```

```{tip}
`TrajDL` also provides an extensible `OpenSourceDataset` interface so that users can configure and load their own open-source datasets.
```

## Building the LocSeqDataset and the Tokenizer

Each split is persisted to disk as a standard `LocSeqDataset` under `output/deepmove_demo/`, exactly like the benchmark's `_emit_locseqdataset()` helper. Two conventions carry the authors' semantics:

* `LocSeq` requires a monotonically increasing timestamp sequence, while `tim48` wraps around across days — so `ts_seq` encodes `position * 100 + tim48` and the `DeepMoveDataModule` recovers `tim48 = ts % 100` on its side; the model only consumes the 48-dimensional time index, not real timestamps
* DeepMove assembles long-history samples across rows and splits, which the row-unaware `LocSeqDataset` cannot carry — so a `<split>_meta.parquet` with a `user_id` column, row-aligned with the dataset, is written next to every split

```{code-cell} ipython3
import pyarrow as pa
import pyarrow.parquet as pq
from trajdl import LocSeq
from trajdl.datasets import LocSeqDataset

for name, records in [("train_ds", train_records), ("test_ds", test_records)]:
    seqs = [
        LocSeq.from_list(
            seq=[str(point[0]) for point in session],
            ts_seq=[i * 100 + int(point[1]) for i, point in enumerate(session)],
        )
        for session in records["sessions"]
    ]
    # force=True keeps the cell re-runnable when the demo artifacts already exist
    LocSeqDataset.init_from_seqs(seqs).save(f"output/deepmove_demo/{name}", force=True)
    pq.write_table(
        pa.table({"user_id": records["user_ids"]}),
        f"output/deepmove_demo/{name}_meta.parquet",
    )
    print(f"{name}: {len(seqs)}")
```

Every check-in venue already carries a unique ID, so no `GridSystem` discretization is needed; the `LocSeqTokenizer` builds the vocabulary directly from the session corpus. Like the benchmark, the vocabulary covers every location of both splits (the authors' `vid_list` basis, i.e. `min_count=0`):

```{code-cell} ipython3
from trajdl.tokenizers.locseq import LocSeqTokenizer

tokenizer = LocSeqTokenizer.fit(
    splits=[
        [[str(point[0]) for point in session] for session in records["sessions"]]
        for records in (train_records, test_records)
    ],
    min_count=0,
)
print("num vocab: ", len(tokenizer))
tokenizer.save_pretrained("output/deepmove_demo/tokenizer.json")
```

## Training and inference

`TrajDL`'s DeepMove training is written on the `Lightning` framework: the `DeepMoveDataModule` assembles one sample per (user, session) pair — the flattened long history plus the current session, with adjacent records that share a `tim48` merged into a mean-pool group (the authors' `history_count` semantics, including their missing final-flush defect, pinned bit-for-bit by the parity fixtures) — and `DeepMoveTrainingFramework` trains the injected model variant. The hyper-parameters below mirror `scripts/benchmark/deepmove/configs/deepmove_nyc.yaml` (the authors' released `res.txt` values); only the scale knobs (the demo user cap, `max_epochs=1`) are reduced for the page.

```{code-cell} ipython3
import lightning as L

L.seed_everything(42)  # the benchmark config pins seed_everything: 42

from trajdl.datasets.modules.deepmove import DeepMoveDataModule

data_module = DeepMoveDataModule(
    tokenizer=tokenizer,
    model_mode="attn_avg_long_user",
    train_ds_path="output/deepmove_demo/train_ds",
    test_ds_path="output/deepmove_demo/test_ds",
    train_batch_size=64,
    val_batch_size=64,
    num_cpus=0,
)
data_module.setup("fit")

train_batch = next(iter(data_module.train_dataloader()))
print("src (history + session, padded):", tuple(train_batch.src.shape))
print("target:", tuple(train_batch.target.shape))
print("uid:", train_batch.uid[:8].tolist())
```

Build the model: the headline `attn_avg_long_user` variant of the authors' released `res.txt` — a 1-layer LSTM (hidden 300) over the concatenated history + session, a dot-product attention over the mean-pooled history groups, and a 30-dimensional user ID embedding. The model itself is built inside `setup()` because the user ID embedding size depends on `uid_size`, which the data module reports after its own `setup()` — so the configuration needs no `uid_size` field:

```{code-cell} ipython3
from trajdl.algorithms.deepmove import DeepMoveTrainingFramework

model = DeepMoveTrainingFramework(
    tokenizer=tokenizer,
    model_mode="attn_avg_long_user",
    loc_emb_size=100,
    tim_emb_size=10,
    uid_emb_size=30,
    hidden_size=300,
    dropout_p=0.2,
    learning_rate=1e-3,
    lr_step=5,
    lr_decay=0.1,
    L2=0.0,
    rnn_type="LSTM",
    attn_type="dot",
)
```

`PytorchLightning`'s `Trainer` starts the training. `gradient_clip_val=5.0` mirrors the authors' clipping; the validation loop runs over the test split (the author protocol's model-selection basis), and the logged `val_acc1` is the user-macro accuracy@1 — the top-1 hit rate of each user, averaged over users. Like the benchmark's `ModelCheckpoint` callback, the checkpoint filename template carries the `{val_acc1}` field of the best epoch:

```{code-cell} ipython3
from lightning.pytorch.callbacks import ModelCheckpoint

trainer = L.Trainer(
    max_epochs=1,
    logger=False,
    enable_checkpointing=True,
    enable_progress_bar=False,
    default_root_dir="output/deepmove_demo/train",
    gradient_clip_val=5.0,
    callbacks=[
        ModelCheckpoint(
            save_top_k=1,
            monitor="val_acc1",
            mode="max",
            filename="model-{epoch:03d}-{val_acc1:.4f}",
        )
    ],
)
trainer.fit(model, data_module)
```

### Inference

The model's `forward` is the inference entry point: given a collated `DeepMoveSample` it returns the log-softmax next-location scores for every prediction position of each session (the current-session positions, left-padded by the history segment):

```{code-cell} ipython3
import torch

model.eval()
test_batch = next(iter(data_module.test_dataloader()))

with torch.inference_mode():
    log_probs = model(test_batch)

pred = log_probs.argmax(dim=-1)
hits = ((pred == test_batch.target) & test_batch.target_mask).sum().item()
total = test_batch.target_mask.sum().item()
print("log_probs shape (batch, steps, vocab):", tuple(log_probs.shape))
print("predicted tokens:", pred[0, :5].tolist())
print("target tokens:   ", test_batch.target[0, :5].tolist())
print(f"batch acc1: {hits / total:.4f}")
```

```{note}
1. One epoch on the small demo splits only demonstrates the execution flow — the accuracy figures are meaningless at this scale.
2. For the full reproduction — the complete Foursquare NYC protocol, the 20-epoch training with per-epoch user-macro accuracy, the authors' released-`foursquare.pk` reproduction path (one-shot `scripts/benchmark/deepmove/scripts/convert.py` + `STAGES=training,evaluation`), and the best-checkpoint re-evaluation — follow `scripts/benchmark/deepmove/README.md` (one command: `bash scripts/benchmark/deepmove/run.sh`); the number basis is documented in [DeepMove](../available_algorithms/deepmove.md) and in the [Evaluation](../evaluation/index.md) chapter.
```

```{tip}
1. Introduced how to use the `TrajDL` `API` to reproduce the authors' session-splitting protocol on the hub Foursquare NYC data and persist the `LocSeqDataset` splits (with the row-aligned `*_meta.parquet` the long-history assembly needs) plus the `LocSeqTokenizer`.
2. Ran DeepMove training — the `attn_avg_long_user` variant with the author-protocol time-scaled `ts_seq` encoding — and its next-location inference on top of `TrajDL`.
```
