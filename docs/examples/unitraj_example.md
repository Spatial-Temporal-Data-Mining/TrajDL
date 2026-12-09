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

# UniTraj

In this document, we will implement the UniTraj algorithm with `TrajDL`. UniTraj is the trajectory foundation model pre-trained with masked reconstruction: it consumes only the three minimal pieces of trajectory information (longitude, latitude, timestamp) and depends on no region-bound features such as POIs or road networks. We introduce the following content in code form:

* Loading and preprocessing the Chengdu trajectory data
* Building the `TrajectoryDataset` corpus that the pre-training data module consumes (UniTraj needs no Tokenizer)
* Training and inference of the UniTraj model: adaptive-resampling + masked-reconstruction pre-training, then a masked-point recovery check

```{note}
The benchmark reproduction trains on the authors' released WorldTrace sample corpus (`worldtrace_sample.pkl`), which comes from the authors' official channels and is not published through this project's hub channels (see `scripts/benchmark/unitraj/README.md`). UniTraj's input contract is exactly longitude/latitude/timestamp, so this page demonstrates the identical pipeline on the hub-cached `UniTE_chengdu` corpus — the road-network-matched trajectory dataset documented in [Open Source Datasets](../data/open_source_dataset.md); its sampling regime is not the WorldTrace 1 Hz basis, which is irrelevant for the pipeline itself but makes the demo figures incomparable to the paper's. The paper-protocol numbers and their basis are documented in [UniTraj](../available_algorithms/unitraj.md).
```

## Loading and preprocessing the Chengdu trajectory data

The [UniTE Chengdu dataset](../data/open_source_dataset.md) is a road-network-matched vehicle trajectory dataset of the city of Chengdu; its `trips` table stores one row per trip with list columns `seq` ([lon, lat] pairs), `time`, `road` and `road_prop`. The demo explodes those lists to point grain and assigns a within-trip `seq_i`. Here we load it with `TrajDL`'s `UniteChengduDataset` interface.

```{code-cell} ipython3
import polars as pl
from trajdl.datasets.open_source.conf import UniteChengduDataset

def explode_trips(trips: pl.DataFrame) -> pl.DataFrame:
    """Expand UniTE trip-grain list columns to one row per GPS point."""
    return (
        trips.explode("seq", "time", "road", "road_prop")
        .with_columns(
            pl.col("seq").arr.get(0).alias("lng"),
            pl.col("seq").arr.get(1).alias("lat"),
            pl.int_range(pl.len()).over("trip").alias("seq_i"),
        )
        .sort(["trip", "seq_i"])
    )


chengdu = UniteChengduDataset()
trips = chengdu.load(table="trips", return_as="pl")
print(f"raw trips table: {trips.height} rows / {trips['trip'].n_unique()} trips")
trips.head(5)
```

The authors' WorldTrace preprocessing drops trajectories with fewer than 32 points; the demo additionally caps the length at the model's 200-point window (the authors' sample-corpus convention: every sample corpus trajectory fits the window without truncation) and keeps only trajectories whose lng/lat/timestamp are complete. For the demo we then keep the first 2000 valid trajectories (the demo-surface analog of the benchmark's `USE_SMALL_DATASET` knob, which caps the converted trajectory count):

```{code-cell} ipython3
MIN_POINTS, MAX_POINTS = 32, 200
NUM_TRAIN = 2000

# Cap the demo pool before exploding the list columns; the full trips table
# carries ~140k trips / millions of points.
points = explode_trips(trips.head(10000))
invalid = (
    pl.col("lng").is_null()
    | pl.col("lng").is_nan()
    | pl.col("lat").is_null()
    | pl.col("lat").is_nan()
    | pl.col("time").is_null()
)
valid_trips = (
    points.group_by("trip", maintain_order=True)
    .agg(length=pl.len(), invalid=invalid.sum())
    .filter((pl.col("invalid") == 0) & (pl.col("length") >= MIN_POINTS) & (pl.col("length") <= MAX_POINTS))
    .head(NUM_TRAIN)
)
print(f"kept {valid_trips.height} trajectories / {valid_trips['length'].sum()} points")
valid_trips.drop("invalid").head(5)
```

```{tip}
`TrajDL` also provides an extensible `OpenSourceDataset` interface so that users can configure and load their own open-source datasets.
```

## Building the TrajectoryDataset corpus

`UnitrajDataModule` consumes an `L2 TrajectoryDataset` directory persisted to disk: `seq` holds `[lon, lat]` points and `ts_seq` the epoch-second timestamps — the conversion conventions `scripts/benchmark/unitraj/scripts/convert_to_arrow.py` applies to the authors' pickle. UniTraj tokenizes nothing: no grid, no vocabulary, no `Tokenizer` object; the spatio-temporal tokenization happens inside the model.

```{code-cell} ipython3
from trajdl import CoordinateSystem, trajdl_rust
from trajdl.datasets import TrajectoryDataset

rows = (
    points.filter(pl.col("trip").is_in(valid_trips["trip"].to_list()))
    .group_by("trip", maintain_order=True)
    .agg(
        lng=pl.col("lng"),
        lat=pl.col("lat"),
        ts=pl.col("time").dt.epoch("s"),
    )
)

trajs = []
for trip_id, lng_values, lat_values, ts_values in rows.iter_rows():
    traj = trajdl_rust.Trajectory.from_list(
        [[lng, lat] for lng, lat in zip(lng_values, lat_values)],
        coord_system=CoordinateSystem.Wgs84,
        entity_id=str(trip_id),
    )
    traj.ts_seq = ts_values
    traj.start_ts = ts_values[0]
    trajs.append(traj)

# force=True keeps the cell re-runnable when the demo artifacts already exist
TrajectoryDataset.init_from_seqs(trajs).save("output/unitraj_demo/chengdu_arrow", force=True)
print(f"saved {len(trajs)} trajectories to output/unitraj_demo/chengdu_arrow")
```

`UnitrajDataModule` loads that directory once and wraps it in the `UnitrajSampleDataset` adapter, which performs the two pre-training strategies per sample fetch: adaptive trajectory resampling (logarithmic retention ratio; the 30%-probability interval-consistent branch needs 360+ points and is inactive on this demo corpus) and self-supervised trajectory masking (the 0.7 / 0.15 / 0.05 / 0.1 mix of random / key-point / block / last-N masking), followed by first-point centering and normalization with the corpus statistics passed in as `norm_mean`/`norm_std`. Those two arguments are explicit on purpose: the statistics belong to the corpus, not to the framework — the demo below passes the authors' released pair, the same pair `configs/worldtrace_pretrain.yaml` carries. Like that config, the authors' protocol feeds the same corpus to the train and validation loaders.

```{code-cell} ipython3
import lightning as L

L.seed_everything(42)  # worldtrace_pretrain.yaml pins seed_everything: 42

from trajdl.datasets.modules.unitraj import UnitrajDataModule

data_module = UnitrajDataModule(
    data_path="output/unitraj_demo/chengdu_arrow",
    batch_size=64,  # the author protocol trains at batch size 1024; scaled down with the corpus
    num_workers=0,  # the demo runs in-process inside the docs-build kernel
    norm_mean=[5.3311563533497974e-05, -7.49477039789781e-05],  # the authors' released
    norm_std=[0.049923088401556015, 0.040688566863536835],  # sample-corpus statistics
)
batch = next(iter(data_module.train_dataloader()))
print("trajectory:", tuple(batch.trajectory.shape))  # [B, 2, 200] centered + normalized, padded to the window
print("intervals: ", tuple(batch.intervals.shape))  # resampled point-wise time gaps
print("indices:   ", tuple(batch.indices.shape))  # 100 = mask_ratio 0.5 x 200-point window
```

## Training and inference

`TrajDL`'s UniTraj training is written on the `Lightning` framework: the `UnitrajLightning` module wraps the RoPE-Transformer encoder-decoder and optimizes the masked-position reconstruction loss. The hyper-parameters below mirror `scripts/benchmark/unitraj/configs/worldtrace_pretrain.yaml`; only the scale knobs (demo corpus size, batch size, `max_epochs=1`) are reduced for the page.

```{code-cell} ipython3
from trajdl.algorithms.unitraj import UnitrajLightning

model = UnitrajLightning(
    trajectory_length=200,
    patch_size=1,
    embedding_dim=128,
    encoder_layers=8,
    encoder_heads=4,
    decoder_layers=4,
    decoder_heads=4,
    mask_ratio=0.5,
    learning_rate=1.0e-3,
    scheduler_factor=0.5,
    scheduler_patience=2,
)
```

```{code-cell} ipython3
trainer = L.Trainer(
    max_epochs=1,
    logger=False,
    enable_checkpointing=False,
    enable_progress_bar=False,
    default_root_dir="output/unitraj_demo/pretrain",
)
trainer.fit(model, data_module)
```

### Inference

The model's forward pass is the inference entry point: given a collated `UniTrajSample` it re-slots the masked positions and returns the reconstructed trajectory plus the mask marking them — the trajectory-recovery view of the pre-training proxy task. Reporting the error in metres requires undoing the normalization (the authors' corpus statistics) and the first-point centering (carried in `original`) on the masked positions:

```{code-cell} ipython3
import math

import torch

model.eval()
val_batch = next(iter(data_module.val_dataloader()))
with torch.inference_mode():
    predicted, mask = model(val_batch)
print("predicted:", tuple(predicted.shape), "mask:", tuple(mask.shape))

# per-dimension metres of one normalized unit: the norm_std passed to
# the DataModule (degrees) x the equirectangular conversion at the
# trajectory's first-point latitude
std = torch.tensor([0.049923088401556015, 0.040688566863536835])
metres_per_deg_lng = 111320.0 * torch.cos(val_batch.original[:, 1] * math.pi / 180.0)
valid = (val_batch.attention_mask > 0).unsqueeze(1)
error = (predicted - val_batch.trajectory).abs() * mask * valid
masked = (mask * valid).sum()
mae_m = (
    (error[:, 0] * metres_per_deg_lng[:, None]).sum() * std[0]
    + error[:, 1].sum() * std[1] * 110540.0
) / masked
print(f"masked-point reconstruction MAE: {mae_m:.2f} m over {int(masked)} masked points")
```

```{note}
1. One epoch on the 2000-trajectory demo corpus only demonstrates the execution flow — the validation loss and the reconstruction error are meaningless at this scale (the authors' protocol trains for hundreds of epochs with early stopping on the WorldTrace corpus).
2. For the full reproduction — the authors' `worldtrace_sample.pkl` corpus staged through the pickle → L2 Arrow conversion and the 1000-epoch masked-reconstruction pre-training with early stopping — follow `scripts/benchmark/unitraj/README.md` (one command: `DATA_DIR=/path/to/your/data bash scripts/benchmark/unitraj/run.sh`); the number basis is documented in [UniTraj](../available_algorithms/unitraj.md) and in the [Evaluation](../evaluation/index.md) chapter.
```

```{tip}
1. Introduced how to use the `TrajDL` `API` to derive the minimal-contract `TrajectoryDataset` corpus (coordinates + timestamps only) from the hub-cached UniTE Chengdu trips table for UniTraj.
2. Ran UniTraj's adaptive-resampling + masked-reconstruction pre-training and its masked-point recovery inference on top of `TrajDL`.
```
