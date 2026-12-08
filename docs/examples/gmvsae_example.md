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

# GMVSAE

In this section we mainly introduce anomaly detection over trajectory sequences with `TrajDL`, walking through the code details of some of GM-VSAE's formulas. The section covers:

* Data preprocessing
* GM-VSAE training
* Online anomalous sequence detection


## Data preprocessing

The dataset used by GM-VSAE is again the [Porto dataset](../data/open_source_dataset.md) introduced earlier, a taxi-trajectory dataset collected from taxis in the city of Porto. Below we use `TrajDL`'s grid system to convert the raw longitude/latitude point sequences into grid location sequences.

Here we use `SimpleGridSystem` to build the grid system and `RectangleBoundary` to build the region.

```{code-cell} ipython3
from trajdl import Coordinate, RectangleBoundary, SimpleGridSystem

# Grid size (0.1km, 0.1km)
grid_height, grid_width = 0.1, 0.1
lat_size, lng_size = grid_height / 110.574, grid_width / 111.320 / 0.99974
grid = SimpleGridSystem(
    # Use the lower-left and upper-right corner points of the city of Porto to build and partition the grid system
    RectangleBoundary(
        min_point=Coordinate.Wgs84(-8.690261, 41.140092),
        max_point=Coordinate.Wgs84(-8.549155, 41.185969),
    ),
    step_x=lng_size,
    step_y=lat_size,
)
print("Grid Size:", len(grid))
```

```{note}
Note that the coordinate system used here is the raw longitude/latitude coordinate system, not the Mercator coordinate system used in [T2VEC](./t2vec_example.md).
```

Below we load the Porto dataset with `TrajDL`'s public dataset interface `PortoDataset` and convert the trajectory-point sequences `Trajecotory` into location sequences `LocSeq`.

```{code-cell} ipython3
from collections import defaultdict

import polars as pl
from tqdm.notebook import tqdm
from tqdm.contrib import tenumerate
from trajdl import CoordinateSystem, LocSeq, Trajectory
from trajdl.datasets.open_source.conf import PortoDataset


# Define the shortest and the longest sequence lengths
shortest, longest = 20, 1200

def generate_od_map(shortest: int, longest: int):
    # Load the Porto dataset and return it as a pl.DataFrame
    trajectories = (
        PortoDataset()
        .load(return_as="pl", n_rows=500_000)
        .select("POLYLINE")
        .filter(
            (pl.col("POLYLINE").list.len() >= shortest)
            & (pl.col("POLYLINE").list.len() <= longest)
        )["POLYLINE"]
        .limit(100000)
    )
    print(len(trajectories), trajectories[0])

    # Define a function that converts an np.ndarray trajectory-point sequence into a LocSeq location sequence
    def transform_traj_into_loc_seq(traj, idx):
        # Check whether all points of the sequence lie within the city of Porto's grid system
        if all(grid.in_boundary_seq(traj)):
            loc_ids = grid.locate_in_grid_seq(traj)
            return LocSeq.from_list([str(id_) for id_ in loc_ids], entity_id=str(idx))
        return None

    # Build a dict keyed by OD pair, whose values are lists of location sequences
    od_agg = defaultdict(list)
    for idx, traj_pl in tenumerate(trajectories, desc="transform trajectories into location sequences"):
        # Convert the raw pl.DataFrame sequence into a location sequence
        traj = Trajectory.from_numpy(traj_pl.to_numpy(), CoordinateSystem.Wgs84)
        loc_seq = transform_traj_into_loc_seq(traj, idx)
        if loc_seq:
            od_agg[(loc_seq.o, loc_seq.d)].append(loc_seq)

    return od_agg


od_agg = generate_od_map(shortest, longest)
```

Next we count the trajectory sequences that share the same origin and destination — the "fixed trips" of the paper — and split the training and validation sets. The splitting logic is: first count how many origin-destination (OD) trips there are, then count how many trajectories each trip contains, and filter out trips with fewer than `min_od_traj_num` (10 here) trajectories. Then, from each trip, select the last 5 sequences as the validation set and keep the remaining sequences as the training set.

```{code-cell} ipython3
# Split into training and validation sets
min_od_traj_num = 10
test_traj_num = 5

train_loc_seqs, val_loc_seqs, valid_ods = [], [], set()
for od, loc_seqs in tqdm(od_agg.items(), desc="generating dataset"):
    num_loc_seqs = len(loc_seqs)
    # Filter out OD trips with fewer than min_od_traj_num trajectories
    if num_loc_seqs >= min_od_traj_num:
        for idx in range(num_loc_seqs - test_traj_num):
            train_loc_seqs.append(loc_seqs[idx])
        for idx in range(num_loc_seqs - test_traj_num, num_loc_seqs):
            val_loc_seqs.append(loc_seqs[idx])
        valid_ods.add(od)
print(len(train_loc_seqs), len(val_loc_seqs), len(valid_ods))
```

```{code-cell} ipython3
import numpy as np
from trajdl.datasets import LocSeqDataset


def generate_dataset(loc_seqs, nums):
    sample_idx = np.random.choice(
        list(range(len(loc_seqs))), size=nums, replace=False
    )
    loc_samples = [loc_seqs[i] for i in sample_idx]
    return LocSeqDataset.init_from_seqs(loc_samples)


train_dataset, val_dataset = (
    generate_dataset(train_loc_seqs, 800),
    generate_dataset(val_loc_seqs, 200),
)
print(train_dataset, val_dataset)
```

```{note}
Later in this section we train and pre-train the GM-VSAE model on the Porto dataset; considering the execution time, the dataset construction here samples 800 sequences from the training sequences `train_loc_seqs` and 200 sequences from the validation sequences `val_loc_seqs`. These parameters can be set freely when using `TrajDL`.
```

GM-VSAE has no labels for anomalous trajectories, so anomalous trajectory sequences must be constructed here for the sequence anomaly-detection downstream task. The construction method is: randomly select a certain proportion of trajectory sequences from the dataset, then randomly perturb every trajectory point on those sequences. The perturbation works by randomly picking one of the first-order or second-order neighbours of the grid where the point lies and replacing the point with it. The concrete implementation is as follows:

```{code-cell} ipython3
from trajdl import GridCoord

# First define the perturbation function on the GridSystem
def perturb_locseq(locseq, level, prob):
    loc_list = [locseq.o]
    for idx in range(1, len(locseq) - 1):
        loc = locseq[idx]
        # Get the neighbourhood of loc
        grid_coord = grid.to_grid_coordinate(loc)
        grid_x, grid_y = grid_coord.grid_x, grid_coord.grid_y
        offset = [[0, 1], [1, 0], [-1, 0], [0, -1], [1, 1], [-1, -1], [-1, 1], [1, -1]]
        x_offset, y_offset = offset[np.random.randint(0, len(offset))]
        if grid.in_boundary_by_grid_coordinate(
            GridCoord(grid_x + x_offset * level, grid_y + y_offset * level)
        ):
            grid_x += x_offset * level
            grid_y += y_offset * level
        loc_list.append(
            grid.locate_by_grid_coordinate(GridCoord(grid_x, grid_y))
            if np.random.random() < prob
            else loc
        )

    loc_list.append(locseq.d)
    return LocSeq.from_list(seq=[str(id_) for id_ in loc_list])
```

In what follows, this anomalous data will be used for online inference; to keep the display small, only 100 rows are selected as the test data.

```{code-cell} ipython3
# Perturb the dataset
rng = np.random.default_rng(seed=42)
# Perturbations stay within the second-order neighbourhood of the grid
level = 2
ratio = 0.1
point_prob = 0.3

tmp_loc_seqs = train_loc_seqs[:100]

num_train_trajs = len(tmp_loc_seqs)
print(f"num_train_trajs: {num_train_trajs}")

train_outlier_idx = rng.choice(
    num_train_trajs, int(num_train_trajs * ratio), replace=False
)
print(f"num outliers in training set: {train_outlier_idx.shape[0]}")

for outlier_idx in tqdm(train_outlier_idx):
    tmp_loc_seqs[outlier_idx] = perturb_locseq(
        tmp_loc_seqs[outlier_idx], level=level, prob=point_prob
    )

train_outliers_ds = LocSeqDataset.init_from_seqs(tmp_loc_seqs)
```

## Building the tokenizer

Next, we build the dataset's `tokenizer` with the `LocSeqTokenizer` provided by `TrajDL`; the subsequent model training will use this `tokenizer`.

```{code-cell} ipython3
from trajdl.tokenizers.locseq import LocSeqTokenizer

tokenizer = LocSeqTokenizer.fit(
    splits=[train_loc_seqs], count_start_end_token=False
)
```

## Building the DataModule

`TrajDL` already packages the `GMVSAEDataModule`: just import and instantiate it:

```{code-cell} ipython3
from trajdl.datasets.modules.gmvsae import GMVSAEDataModule

data_module = GMVSAEDataModule(
    tokenizer = tokenizer,
    train_table = train_dataset,
    val_table = val_dataset,
    test_table=train_outliers_ds,
    train_batch_size = 1,
    val_batch_size = 1,
    num_cpus = -1,
    num_train_batches = 5,
    num_val_batches = 5,
)

data_module.setup("fit")
train_dataloader = data_module.train_dataloader()
next(iter(train_dataloader))
```

## The GM-VSAE model

Use `GMVSAE` from `TrajDL` to build the model quickly:

```{code-cell} ipython3
from trajdl.algorithms.gmvsae import GMVSAE
from trajdl.common.enum import Mode

# Build the GM-VSAE model
model = GMVSAE(
    tokenizer=tokenizer,
    embedding_dim=32,
    hidden_size=256,
    mem_num=10,
    mode=Mode.TRAIN,
)
model
```

## Training

Run the code below to quickly start training the model:

```{code-cell} ipython3
import lightning as L

trainer = L.Trainer(max_epochs=1, logger=False, enable_checkpointing=False)
trainer.fit(model, data_module)
```

## Inference

In the inference part, the model outputs the anomaly score of each sequence. Above, we constructed `train_outliers_ds`, trajectory sequence data containing anomalies built via perturbation, together with the indices of the anomalous trajectories `train_outliers_idx`; we now run inference on this part of the data.

```{code-cell} ipython3
import torch

# Get the data from train_outliers_ds
data_module.setup("test")
test_loader = data_module.test_dataloader()

# Set the model to EVAL mode, in which the forward function outputs the anomaly score of each trajectory sequence
model.set_mode(Mode.EVAL)

with torch.inference_mode():
    predictions = trainer.predict(model, test_loader)
predictions = np.concatenate([i.detach().cpu().numpy() for i in predictions])

predictions
```

Use the code below to compute the AUC value:

```{code-cell} ipython3
from sklearn.metrics import auc, precision_recall_curve


# First define a function for computing the AUC
def auc_score(y_true, y_score):
    # shape of precision and recall is (N - 1,)
    # Subtracting from 1 here means 0 marks a normal sequence and 1 an anomalous one; precision_recall_curve's default pos_label is 1
    precision, recall, _ = precision_recall_curve(1 - y_true, 1 - y_score)
    # float
    return auc(recall, precision)


y_true = np.ones(shape=(len(train_outliers_ds)))
for idx in train_outlier_idx:
    y_true[idx] = 0

od_agg = defaultdict(list)
for idx, loc_seq in tenumerate(
    train_outliers_ds.iter_as_seqs(), total=len(train_outliers_ds)
):
    od_agg[(loc_seq.o, loc_seq.d)].append(idx)

od_auc = {}
for od, traj_indices in tqdm(od_agg.items()):
    od_true, od_pred = y_true[traj_indices], predictions[traj_indices]
    if od_true.sum() < od_true.shape[0]:
        od_auc[od] = auc_score(od_true, od_pred)

np.mean(list(od_auc.values()))
```

```{tip}
1. This section covered the data preprocessing approach of GM-VSAE.
2. This section covered building the GM-VSAE modules with `TrajDL` and running the experiment.
```
