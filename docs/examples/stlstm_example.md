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

# STLSTM

This section describes reproducing the `ST-LSTM` algorithm with `TrajDL` and running the experiments on the `Gowalla` dataset, covering:

* Preprocessing the `Gowalla` dataset
* Training and inference of the `TrajDL`-based `ST-LSTM` model

```{note}
The `ST-LSTM` authors did not provide the source code; `TrajDL` reproduced the model and the experiments from the paper's description on the Pytorch framework and implemented the complete `STLSTM` experiment pipeline.
```


## Preprocessing the Gowalla dataset

In [Open Source Dataset](../data/open_source_dataset.md) we already introduced that the `Gowalla` dataset is a check-in dataset built on a social network: every record of the raw dataset is a location ID, together with the longitude/latitude coordinates of that location ID. In [Quick Start](../getting_started/quick_start.md) we already showed how to use the `TrajDL` interfaces to load the `Gowalla` dataset and convert it into `Trajectory` and `LocSeq`. Those data preprocessing operations are not repeated in this chapter.

ST-LSTM additionally processes the *time intervals* and *distance intervals* between two adjacent locations of a trajectory sequence. The code below shows how to perform the preprocessing.

First load the `Gowalla` dataset and extract the check-in trajectory sequences from it:

```{code-cell} ipython3
from trajdl.datasets.open_source import GowallaDataset
import polars as pl

# Load the Gowalla dataset, group by user and day, and assign ids starting from 0 in time order within each group
original_df = (
    GowallaDataset()
    .load(return_as="pl")
    .sort(["user_id", "check_in_time"])
    .with_columns(ds=pl.col("check_in_time").dt.strftime("%Y%m%d"))
    .with_columns(tmp_id=pl.int_range(pl.len()).over("user_id", "ds"))
    .limit(50000)
)
original_df.head(7)
```

Compute the travel-time difference between every two adjacent locations:

```{code-cell} ipython3
df_with_ts = original_df.with_columns(
    ts_delta=(
        pl.col("check_in_time") - pl.col("check_in_time").shift(1)
    ).dt.total_seconds()
).with_columns(
    ts_delta=pl.when(pl.col("tmp_id") == 0)
    .then(pl.lit(0))
    .otherwise(pl.col("ts_delta"))
)
df_with_ts.head(7)
```

Compute the travel-distance difference between every two adjacent locations:

```{code-cell} ipython3
import math

# Use polars' powerful parallel computation to compute the distance between two consecutive points
df_with_dis = (
    df_with_ts.with_columns(
        lat1=pl.col("lat") * math.pi / 180, lng1=pl.col("lng") * math.pi / 180
    )
    .with_columns(lat2=pl.col("lat1").shift(1), lng2=pl.col("lng1").shift(1))
    .with_columns(
        dlat=(pl.col("lat2") - pl.col("lat1")),
        dlng=(pl.col("lng2") - pl.col("lng1")),
    )
    .with_columns(
        a=((pl.col("dlat") / 2).sin() ** 2)
        + pl.col("lat1").cos()
        * pl.col("lat2").cos()
        * ((pl.col("dlng") / 2).sin() ** 2)
    )
    .with_columns(dis_delta=2 * (pl.col("a") ** 0.5).arcsin() * 6371)
    .with_columns(
        dis_delta=pl.when(pl.col("tmp_id") == 0)
        .then(pl.lit(0))
        .otherwise(pl.col("dis_delta"))
    )
)

# Drop the unneeded intermediate columns
df_processed = df_with_dis.drop("lat1", "lat2", "lng1", "lng2", "dlat", "dlng", "a", "tmp_id")
df_processed.head(7)
```

Visit Sessions are split by "day", keeping only sequences with length greater than 3 and less than or equal to 10:

```{code-cell} ipython3
sessions = (
    df_processed.group_by("user_id", "ds")
    .agg(
        pl.len().alias("seq_len"),
        pl.col("loc_id").sort_by("check_in_time").alias("loc_seq"),
        pl.col("ts_delta").sort_by("check_in_time").alias("ts_delta"),
        pl.col("dis_delta").sort_by("check_in_time").alias("dis_delta"),
        (pl.col("check_in_time").min().dt.timestamp() / 1e6).alias("start_ts"),
    )
    .filter(pl.col("seq_len") > 3)
    .filter(pl.col("seq_len") <= 10)
    .select("user_id", "loc_seq", "ts_delta", "dis_delta", "start_ts")
)
sessions.head(5)
```

We split the dataset with a train:validation:test ratio of 6:2:2: first compute how many sessions each user has in total, sort each user's sessions by their start time, and split the three subsets in time order.

```{code-cell} ipython3
tmp_df = (
    sessions.sort(["user_id", "start_ts"])
    .with_columns(
        tmp_id=pl.int_range(pl.len()).over("user_id", order_by="start_ts")
    )
    .join(
        sessions.group_by("user_id").agg(pl.len().alias("num_sessions")),
        how="left",
        on=["user_id"],
    )
)
tmp_df.head(5)
```

```{code-cell} ipython3
# Split train:validation:test = 6:2:2
train_df = tmp_df.filter(pl.col("tmp_id") <= pl.col("num_sessions") * 0.6).select(
    "user_id", "loc_seq", "ts_delta", "dis_delta", "start_ts"
)

val_df = tmp_df.filter(
    (pl.col("tmp_id") > pl.col("num_sessions") * 0.6)
    & (pl.col("tmp_id") <= pl.col("num_sessions") * 0.8)
).select("user_id", "loc_seq", "ts_delta", "dis_delta", "start_ts")

test_df = tmp_df.filter(pl.col("tmp_id") > pl.col("num_sessions") * 0.8).select(
    "user_id", "loc_seq", "ts_delta", "dis_delta", "start_ts"
)
```

Build the training, validation, and test `LocSeqDataset`s respectively. Here we use the advanced method: `LocSeqDataset.init_from_table`; the constructed `ts_delta` and `dis_delta` features are added into the datasets with the `with_feature_table` method.

```{code-cell} ipython3
from tqdm.notebook import tqdm
from trajdl.datasets import LocSeqDataset

train_ds, val_ds, test_ds = [
    LocSeqDataset
    .init_from_table(
        df.select(
            pl.col("loc_seq").alias("seq"),
            pl.col("user_id").alias("entity_id"),
            "start_ts").to_arrow(),
        coord_system=None)
    .with_feature_table(
        df.select("ts_delta", "dis_delta").to_arrow()
    )
    for df in [train_df, val_df, test_df]
]
```

Build and save the LocSeqTokenizer. Here, every check-in location in the `Gowalla` dataset already has a unique ID, so there is no need to use `TrajDL`'s `GridSystem` to discretize `Trajectory`s.

```{code-cell} ipython3
from trajdl.tokenizers import LocSeqTokenizer

train_locseqs = [seq for seq in train_ds.iter_as_seqs()]
tokenizer = LocSeqTokenizer.fit(splits=[train_locseqs])
```

Compute the lower and upper bounds of the time intervals and the distance intervals, and build the `Bucketizer`s. Given one number or a set of numbers, the `Bucketizer` can call the `get_bucket_index` or `get_bucket_indices` function to compute the corresponding bucket — the bucket here is the `slot` slice of the paper.

```{code-cell} ipython3
# Compute the lower/upper bounds of ts_delta in the dataset
tsd_stats = (
    train_df
    .select(ts_delta=pl.col("ts_delta").explode())
    .select(ts_delta_max=pl.col("ts_delta").max(), ts_delta_min=pl.col("ts_delta").min())
)

# Compute the lower/upper bounds of dist_delta in the dataset
disd_stats = (
    train_df
    .select(dis_delta=pl.col("dis_delta").explode())
    .select(dis_delta_max=pl.col("dis_delta").max(), dis_delta_min=pl.col("dis_delta").min())
)

ts_delta_lower, ts_delta_upper = (
    math.floor(tsd_stats["ts_delta_min"][0]),
    math.ceil(tsd_stats["ts_delta_max"][0])
)

dis_delta_lower, dis_delta_upper = (
    math.floor(disd_stats["dis_delta_min"][0]),
    math.ceil(disd_stats["dis_delta_max"][0])
)

print(ts_delta_lower, ts_delta_upper, dis_delta_lower, dis_delta_upper)
```

Build the `Bucketizer`s:

```{code-cell} ipython3
from trajdl.tokenizers.bucketizers import Bucketizer

time_bucketizer = Bucketizer(
    lower_bound=ts_delta_lower,
    upper_bound=ts_delta_upper,
    num_buckets=10,
)
loc_bucketizer = Bucketizer(
    lower_bound=dis_delta_lower,
    upper_bound=dis_delta_upper,
    num_buckets=10,
)
```

## DataModule

```{code-cell} ipython3
from trajdl.datasets.modules.stlstm import STLSTMDataModule

data_module = STLSTMDataModule(
    tokenizer=tokenizer,
    train_table=train_ds,
    val_table=val_ds,
    test_table=test_ds,
    ts_bucketizer=time_bucketizer,
    loc_bucketizer=loc_bucketizer,
    train_batch_size=4,
    val_batch_size=4,
    num_train_batches=50,
    num_val_batches=20,
    num_cpus=-1,
)

data_module.setup("fit")
train_dataloader = data_module.train_dataloader()
next(iter(train_dataloader))
```

## ST-LSTM model

```{code-cell} ipython3
from trajdl.algorithms.loc_pred.stlstm import STLSTMModule

# Build the ST-LSTM model
model = STLSTMModule(
    tokenizer=tokenizer,
    embedding_dim=128,
    hidden_size=256,
    ts_bucketizer=time_bucketizer,
    loc_bucketizer=loc_bucketizer,
)
model
```

## Training

Run the following code to start training the model:

```{code-cell} ipython3
import lightning as L

trainer = L.Trainer(max_epochs=1, logger=False, enable_checkpointing=False)
trainer.fit(model, data_module)
```

## Inference

In `STLSTMModule`, the `forward` function is the inference function: its output is the predicted probability of the next location, and after an `argmax` operation it becomes the next-location prediction with the largest probability:

```{code-cell} ipython3
import torch

data_module.setup("test")
test_loader = data_module.test_dataloader()


with torch.inference_mode():
    predictions = trainer.predict(model, test_loader)

print(predictions[0].argmax(dim=-1))
```

```{tip}
1. This section covered the ST-LSTM algorithm's dataset preprocessing, spatio-temporal feature processing, and model training & inference.
2. The code in this section leans heavily on `Polars` for data processing; readers are encouraged to use `Polars` for data processing with `TrajDL` as well.
```

```{code-cell} ipython3

```
