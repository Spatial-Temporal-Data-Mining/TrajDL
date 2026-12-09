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

# TULER

In this document, we will implement the TULER algorithm with `TrajDL`. TULER (Trajectory-User Linking via Embedding and RNN) solves the **TUL** task — linking an unlinked trajectory sequence to the user who generated it — so it is a trajectory classification model rather than a next-location predictor. We introduce the following content in code form:

* Loading and preprocessing the Gowalla trajectory data
* Building the LocSeqDataset splits and the Tokenizer, and pre-training the location word embeddings
* Training and inference of the TULER model

```{note}
The TULER authors distribute only pre-processed corpus files (`gowalla_scopus_1104.dat`), which are not redistributed via any hub. This page therefore runs the same pipeline on the hub [Gowalla dataset](../data/open_source_dataset.md), building the per-`(user, day)` check-in sessions the way the other Gowalla benchmark pages do; the class count and corpus size are scaled down to a demo surface. The paper-protocol numbers and the TUL task basis are documented in [TULER](../available_algorithms/tuler.md).
```

## Loading and preprocessing the Gowalla trajectory data

The Gowalla dataset is a check-in dataset built on a location-based social network: every record of the raw dataset is a user's check-in at a location ID with a timestamp. Here we load it with `TrajDL`'s `GowallaDataset` interface and aggregate the check-ins into per-`(user, day)` sessions with at least 3 locations, keeping only the 25 most active users that have at least 20 sessions (the authors' TUL setting has 201 user classes; the demo shrinks the class count):

```{code-cell} ipython3
import polars as pl
from trajdl.datasets.open_source import GowallaDataset

checkins = GowallaDataset().load(return_as="pl").sort(["user_id", "check_in_time"])
checkins.head(5)
```

```{code-cell} ipython3
sessions = (
    checkins.with_columns(pl.col("check_in_time").dt.strftime("%Y%m%d").alias("ds"))
    .group_by("user_id", "ds")
    .agg(
        pl.col("loc_id").sort_by("check_in_time").alias("loc_seq"),
        pl.col("check_in_time").min().alias("start_ts"),
    )
    .filter(pl.col("loc_seq").list.len() >= 3)
)

NUM_USERS, MIN_SESSIONS, MAX_SESSIONS_PER_USER = 25, 20, 80
demo_users = (
    sessions.group_by("user_id")
    .agg(pl.len().alias("num_sessions"))
    .filter(pl.col("num_sessions") >= MIN_SESSIONS)
    .sort(["num_sessions", "user_id"], descending=[True, False])
    .limit(NUM_USERS)["user_id"]
)
sessions = (
    sessions.filter(pl.col("user_id").is_in(demo_users.to_list()))
    .sort(["user_id", "start_ts"])
    .with_columns(pl.int_range(pl.len()).over("user_id", order_by="start_ts").alias("rank"))
    .filter(pl.col("rank") < MAX_SESSIONS_PER_USER)
    .drop("rank")
)
print(f"sessions: {sessions.height}, users: {sessions['user_id'].n_unique()}")
sessions.head(5)
```

```{tip}
`TrajDL` also provides an extensible `OpenSourceDataset` interface so that users can configure and load their own open-source datasets.
```

## Building the LocSeqDataset and the Tokenizer

The benchmark preprocessing (`scripts/benchmark/tuler/scripts/samples.py`) walks each user's sessions in time order and holds out the last 10% of every user's sessions as the test split. We mirror that split, build the `user_map` (user ID → class index) that turns a session's owner into its classification label, and persist the splits as standard `LocSeqDataset` directories under `output/tuler_demo/`:

```{code-cell} ipython3
from trajdl import LocSeq
from trajdl.datasets import LocSeqDataset

NUM_TRAIN, NUM_VAL = 2000, 500  # demo caps
TEST_SET_RATIO = 0.1

split_df = sessions.with_columns(
    pl.int_range(pl.len()).over("user_id", order_by="start_ts").alias("k"),
    pl.len().over("user_id").alias("num_sessions"),
).with_columns(
    (pl.col("num_sessions") - (pl.col("num_sessions") * TEST_SET_RATIO).ceil()).alias(
        "split_line"
    )
)
train_df = split_df.filter(pl.col("k") < pl.col("split_line")).limit(NUM_TRAIN)
test_df = split_df.filter(pl.col("k") >= pl.col("split_line")).limit(NUM_VAL)

user_map = {
    str(uid): idx
    for idx, uid in enumerate(sorted(set(train_df["user_id"]) | set(test_df["user_id"])))
}
print(f"train: {train_df.height}, test: {test_df.height}, users: {len(user_map)}")


def save_split(df, name):
    seqs = [
        LocSeq.from_list(seq=loc_ids, entity_id=str(uid))
        for loc_ids, uid in zip(df["loc_seq"].to_list(), df["user_id"].cast(str).to_list())
    ]
    # force=True keeps the cell re-runnable when the demo artifacts already exist
    LocSeqDataset.init_from_seqs(seqs).save(f"output/tuler_demo/{name}", force=True)


save_split(train_df, "train_ds")
save_split(test_df, "test_ds")
```

Every Gowalla check-in location already carries a unique ID, so no `GridSystem` discretization is needed. Like the benchmark's `build_tokenizer()`, the `LocSeqTokenizer` is fitted over the whole corpus — the held-out test sessions included — because at evaluation time a trajectory can visit locations that appear only there:

```{code-cell} ipython3
from trajdl.tokenizers import LocSeqTokenizer

corpus = [LocSeq.from_list(seq=loc_ids) for loc_ids in sessions["loc_seq"].to_list()]
tokenizer = LocSeqTokenizer.fit(splits=[corpus])
print("num vocab: ", len(tokenizer))
tokenizer.save_pretrained("output/tuler_demo/tokenizer.json")
```

### Pre-training the location word embeddings

TULER feeds each location ID through a pre-trained word embedding: locations are treated as words and sessions as sentences, and the corpus is fed to word2vec (the skip-gram objective) offline. The cell below mirrors the hyper-parameters that `scripts/benchmark/tuler/pretrain.sh` passes to the pre-training entry — `vector_size=250`, `window=5`, `min_count=0`, `sample=0.001`, `negative=5`, `alpha=0.025`, `sg=1` — with the epoch count reduced for the demo:

```{code-cell} ipython3
from gensim.models import Word2Vec
from trajdl.utils import get_num_cpus

sentences = [[str(loc_id) for loc_id in loc_ids] for loc_ids in sessions["loc_seq"].to_list()]

word2vec = Word2Vec(
    sentences=sentences,
    vector_size=250,
    alpha=0.025,
    window=5,
    min_count=0,
    sample=0.001,
    negative=5,
    sg=1,
    hs=0,
    epochs=5,  # the benchmark trains 100 epochs on the full corpus
    seed=42,  # asset-layer seed of pretrain.sh (ASSET_SEED)
    workers=get_num_cpus(),
    compute_loss=True,
)
word2vec.save("output/tuler_demo/word2vec.model")
print("word2vec vocabulary:", len(word2vec.wv))
```

## Training and inference

The `TULERDataModule` encodes each session into token IDs, sorts the batch by descending length for `pack_padded_sequence`, and maps every session's owner through `user_map` into the classification label. Like the benchmark configuration, the page wires the test split in as the validation split (`val_ds_path`), since the TUL protocol has no separate validation set; running the code below gives the first batch of the training dataset:

```{code-cell} ipython3
import lightning as L

L.seed_everything(42)  # the benchmark config pins seed_everything: 42

from trajdl.datasets.modules.tuler import TULERDataModule

data_module = TULERDataModule(
    tokenizer=tokenizer,
    train_ds_path="output/tuler_demo/train_ds",
    val_ds_path="output/tuler_demo/test_ds",
    train_batch_size=4,
    val_batch_size=4,
    num_cpus=0,
    user_map=user_map,  # the module also accepts the path of a save_user_map JSON file
)

data_module.setup("fit")
next(iter(data_module.train_dataloader()))
```

Build the model with the `gowalla_gru1` variant of the benchmark configurations (`scripts/benchmark/tuler/configs/`): a 1-layer GRU over the frozen pre-trained location embeddings, hidden size 300, dropout 0.5, readout layer mapping to the user classes:

```{code-cell} ipython3
from trajdl.algorithms.tuler import TULER

model = TULER(
    tokenizer=tokenizer,
    num_users=len(user_map),
    embedding_dim=250,
    hidden_dim=300,
    rnn_type="gru",
    num_layers=1,
    dropout=0.5,
    embedding_path="output/tuler_demo/word2vec.model",
    # The model is produced by this notebook immediately above, so the
    # pickle-based gensim loader is trusted here.
    allow_gensim_pickle=True,
    freeze_embedding=True,
    bidirectional=False,
    learning_rate=2.5e-4,
)
model
```

```{note}
`embedding_path` is optional: without a pre-trained word2vec model TULER falls back to a randomly initialized `SimpleEmbedding` that is trained end to end. The `rnn_type="lstm"` + `bidirectional=True` combination corresponds to the Bi-LSTM ("Bi-TULER") variant in the benchmark configurations.
```

`PytorchLightning`'s `Trainer` starts the training; `gradient_clip_val=0.1` mirrors the benchmark configuration, and after every validation epoch the model prints the TUL metrics line (`acc1` / `acck` / `macro_f1`):

```{code-cell} ipython3
from lightning.pytorch.callbacks import ModelCheckpoint

trainer = L.Trainer(
    max_epochs=1,
    logger=False,
    enable_checkpointing=True,
    enable_progress_bar=False,
    default_root_dir="output/tuler_demo",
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
trainer.fit(model, data_module)
```

In `TULER`, the `forward` function is the inference function: given a batch of sequences it returns the logits of each sequence over the candidate users, and an `argmax` over the class axis gives the linked user:

```{code-cell} ipython3
import torch

model.eval()
val_loader = data_module.val_dataloader()
batch = next(iter(val_loader))

with torch.inference_mode():
    logits = model(batch)

print("logits shape (batch, num_users):", tuple(logits.shape))
print("predicted users:", logits.argmax(dim=-1).tolist())
print("actual users:   ", batch.labels.tolist())
```

```{note}
1. One epoch on the small demo corpus only demonstrates the execution flow — the accuracy figures are meaningless at this scale.
2. For the full reproduction — the authors' Gowalla corpus, the 100-epoch word2vec pre-training, the GRU/Bi-LSTM variants (`gowalla_gru1.yaml` / `gowalla_bilstm.yaml`), and the early-stopped training — follow `scripts/benchmark/tuler/README.md` (one command: `bash scripts/benchmark/tuler/run.sh`); the number basis is documented in [TULER](../available_algorithms/tuler.md) and in the [Evaluation](../evaluation/index.md) chapter.
```

```{tip}
1. Introduced how to use the `TrajDL` `API` to build the session-level `LocSeqDataset` splits, the `LocSeqTokenizer`, and the pre-trained location word embeddings for TULER on Gowalla.
2. Ran TULER training and user-trajectory-linking inference on top of `TrajDL`.
```
