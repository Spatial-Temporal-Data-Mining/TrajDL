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

# T2VEC

In this document, we will implement the T2VEC algorithm with `TrajDL`. We introduce the following content in code form:

* Loading and preprocessing the Porto trajectory dataset
* Converting the raw dataset into a TrajDL standard dataset
* Building the Tokenizer
* Training and inference of the T2VEC model


## Loading and preprocessing the Porto trajectory data

The [Porto dataset](../data/open_source_dataset.md) is the taxi-trajectory dataset of the city of Porto; see [Open Source Datasets](../data/open_source_dataset.md) for the detailed introduction. Here we load it with `TrajDL`'s `PortoDataset` interface.

```{code-cell} ipython3
import polars as pl
from trajdl.datasets.open_source import PortoDataset

# Return as a polars.DataFrame; limited to 10000 rows to keep the display small
porto = PortoDataset()

original_trajs = (
    porto.load(return_as="pl", n_rows=500_000)
    .filter(pl.col("MISSING_DATA") == False)
    .sort("TIMESTAMP")["POLYLINE"]
    .limit(10000)
)

original_trajs.head(1)
```

```{tip}
`TrajDL` also provides an extensible `OpenSourceDataset` interface so that users can configure and load their own open-source datasets.
```


## Building the TrajectoryDataset

After the Porto dataset is loaded, it still cannot be fed to the model directly: it must first be converted into `Trajectory`, the standard trajectory-point sequence type in `TrajDL`. Below we show how to perform the conversion with the `TrajDL` API.

```{code-cell} ipython3
from tqdm.contrib import tenumerate
from trajdl import CoordinateSystem, Trajectory

all_trajs = [
    Trajectory.from_numpy(traj_pl.to_numpy(), CoordinateSystem.Wgs84, entity_id=str(idx))
    for idx, traj_pl in tenumerate(original_trajs, desc="transform trajectorys")
]
print(all_trajs[0], all_trajs[0].seq[:10])
```

Next, we split the `Trajectory` list into training, validation, and test parts. We set the training set to 800 trajectories and the validation and test sets to 100 trajectories each, with a minimum sequence length of 20 and a maximum length of 100.

```{code-cell} ipython3
from tqdm.notebook import trange

# Define the hyper-parameters
NUM_TRAIN, NUM_VAL, TEST_START_IDX, NUM_TEST = 800, 100, 900, 100
MIN_LENGTH, MAX_LENGTH = 20, 100
MIN_LENGTH_TEST, MAX_LENGTH_TEST = 60, 200

all_trajs = all_trajs[:1000]

train_traj, val_traj = [], []
for idx in trange(NUM_TRAIN + NUM_VAL, desc="construct train and val set"):
    traj = all_trajs[idx]
    if MIN_LENGTH <= len(traj) <= MAX_LENGTH:
        if idx <= NUM_TRAIN:
            train_traj.append(traj)
        else:
            val_traj.append(traj)

test_traj = []
for idx in trange(TEST_START_IDX, len(all_trajs), desc="construct test set"):
    traj = all_trajs[idx]
    if len(test_traj) >= NUM_TEST:
        break
    if MIN_LENGTH_TEST <= len(traj) <= MAX_LENGTH_TEST:
        test_traj.append(traj)

print(len(train_traj), len(val_traj), len(test_traj))
```

```{tip}
If the dataset is too large, you can also convert it into a `TrajectoryDatset` and use the `save` function to keep the dataset on disk.
```

### Grid system

For the `Trajectory` data obtained above, the basic form of the data is sequences of longitude/latitude points of trajectories; we need to discretize them into `token`s, analogous to the natural-language-processing domain, so that they can later feed the `Embedding Layer` to obtain word embedding representations.

Therefore, `TrajDL` provides the `GridSystem` API: with this API, readers can directly set up a system that maps longitude/latitude points to grids, discretizing continuous coordinates into grid cells (a grid cell is a `token`). Under the hood, `GridSystem` wraps the `Rust`-implemented `trajdl_rust` extension to speed up the computation; see [Grid system](../tools/grid.md) for a detailed introduction.

The map of the city of Porto is shown in [Figure 1](#porto-map). We tile the map with cells of $100m \times 100m$ to build the grid system.

```{figure} ../_static/images/porto_google_map.jpg
:alt: Porto Map
:width: 500px
:align: center
:name: porto-map

Figure 1. Map of the city of Porto (map source: Google Map)
```

First create the grid system over the boundary of the city of Porto

```{code-cell} ipython3
from trajdl import Coordinate, RectangleBoundary

# Regional boundary in the longitude/latitude coordinate system
boundary_original = RectangleBoundary(
    min_point=Coordinate.Wgs84(-8.690261, 41.140092),
    max_point=Coordinate.Wgs84(-8.549155, 41.185969),
)
# Convert it to a boundary in the planar coordinate system
boundary = boundary_original.to_web_mercator()
print(f"boundary_original: {boundary_original}")
print(f"boundary: {boundary}")
```

From the printed `boundary_original` and `boundary` variables we can see there are two coordinate systems: one based on the raw longitude/latitude, and the Mercator projection system, which maps the original three-dimensional earth surface onto a two-dimensional plane. T2VEC uses the Mercator projection system, in which the unit is the "meter" and the scale at the equator is $1:1$ (that is, 1 meter at the equator in the Mercator system corresponds to 1 meter of actual distance). A more detailed introduction is in [Grid](../tools/grid.md).

`TrajDL` provides an API that converts longitude/latitude coordinates into planar coordinates:

```{code-cell} ipython3
print(Coordinate.Wgs84(-8.690261, 41.140092).to_web_mercator())
print(Coordinate.Wgs84(0, 0).to_web_mercator())
```

We can see that the longitude/latitude coordinate $(0,0)$ corresponds to the origin $(0,0)$ of the Mercator projection system. Next we build the grid system for the city of Porto's map in the Mercator system, where one grid cell is $100m \times 100m$

```{code-cell} ipython3
from trajdl import SimpleGridSystem

# The grid is partitioned at a distance of 100m
grid_width, grid_height = 100, 100

# Create the grid system
grid = SimpleGridSystem(
    # Use the lower-left and upper-right corner points of the city of Porto to build and partition the grid system
    boundary,
    step_x=grid_width,
    step_y=grid_height,
)
print(len(grid), grid.num_x_grids, grid.num_y_grids)
```

Given a longitude/latitude in the city of Porto, it maps to a grid `token` in the `SimpleGridSystem`

```{code-cell} ipython3
# Convert to the Mercator coordinate system
web_mercator_location = Coordinate.Wgs84(-8.610291, 41.140746).to_web_mercator()
# Convert to the grid id
x, y = web_mercator_location.x, web_mercator_location.y
grid_id = grid.locate_in_grid(Coordinate.WebMercator(x, y))

print(web_mercator_location, grid_id)
```

## Building the Tokenizer

After the `GridSystem` is built, we start building the `Tokenizer`. Here, the `Tokenizer`'s job is: given an input longitude/latitude point (analogous to a `word` in the natural-language-processing domain), convert it into a `token`, which is represented as an integer of type `int` and feeds the `Embedding Layer` to obtain the corresponding *word embedding*.

In `TrajDL`, we provide the `T2VECTokenizer` API to build the `Tokenizer`:

```{code-cell} ipython3
import os

from trajdl.tokenizers.t2vec import T2VECTokenizer

output_folder = "./output/t2vec"
os.makedirs(output_folder, exist_ok=True)

tokenizer = T2VECTokenizer.fit(
    web_grid=grid,
    gps_boundary=boundary_original,
    splits=[all_trajs],
    max_vocab_size=40000,  # Upper bound of tokens the vocabulary supports; tokens are ranked by their frequency in the dataset
    min_freq=100,  # A grid hit at least min_freq times is a `hot cell`; the tokenizer keeps only `hot cell`s
    with_kd_tree=True,
)
tokenizer.save_pretrained(os.path.join(output_folder, "tokenizer.json"))
print("num vocab: ", len(tokenizer))
```

Here we explain the meaning of the `min_freq` and `with_kd_tree` parameters:

* The larger the vocabulary the `Tokenizer` builds, the larger and more complex the subsequent computation, so we want to represent the whole dataset with the smallest possible vocabulary. That is exactly what the `min_freq` parameter limits: when a token occurs less frequently than `min_freq`, the `Tokenizer` drops it, balancing the vocabulary size against the information the vocabulary carries.
* Building on the previous point, if a trajectory point of a sequence hits a grid `cell` that has been dropped, the `Tokenizer` cannot convert that trajectory point into a `token`. To handle this, we provide a `KDTree` search: all `hot cell`s are organized into a `KDTree`, and when a trajectory point misses every `hot cell`, the `KDTree` searches for the `hot cell` nearest to the trajectory point to serve as its approximate `token`.


```{note}
The `boundary` variable passed into `T2VECTokenizer` is the raw-longitude/latitude-based `boundary_original`.
```

## K-nearest grids

In [T2VEC](../available_algorithms/t2vec.md), to compute the loss weighted by location distance, the authors additionally build two matrices: the matrix $V$ ( $N \times 10$ ) holding the indices of the 10 nearest grids of the current grid, and the matrix $D$ ( $N \times 10$ ) holding the distances to those 10 nearest grids. The tokenizer also integrates a function for building these two matrices, `k_nearest_hot_loc`.

```{code-cell} ipython3
from trajdl.common.enum import TokenEnum

k = 10  # the 10 nearest grids
SPECIAL_TOKENS = TokenEnum.values()
vocab_list = tokenizer.vocab.keys()  # Get all tokens of the vocabulary
loc_list, idx_list = zip(
    *((loc, tokenizer.token_to_id(loc)) for loc in vocab_list if loc not in SPECIAL_TOKENS)
)  # Remove the special tokens
```

```{code-cell} ipython3
import numpy as np

dists, locations = tokenizer.k_nearest_hot_loc(
    loc_list, k=k
)  # Get the k nearest grids and their distances

# (num_locations, k), the index matrix
V = np.zeros(shape=(len(vocab_list), k), dtype=np.int64)

# (num_locations, k), the distance matrix
D = np.zeros_like(V, dtype=np.float32)
D[idx_list, :] = dists

# For SPECIAL TOKENS, the nearest token is set to themselves
for token in SPECIAL_TOKENS:
    idx = tokenizer.token_to_id(token)
    V[idx] = idx

for line_idx, loc_list in zip(idx_list, locations):
    V[line_idx] = [tokenizer.token_to_id(loc) for loc in loc_list]

np.save(os.path.join(output_folder, "knn_indices.npy"), V)  # Save the indices of the k-nearest grids
np.save(os.path.join(output_folder, "knn_distances.npy"), D)  # Save the distances of the k-nearest grids
```

## Training and inference

The training part of `TrajDL` is written on the `Lightning` framework: typical modules such as the data module `T2VECDataModule` inherit from `LightningDataModule`, and the model module `T2VEC` is built on `LightningModule`. With just a few lines of code, users can train and run inference through the `TrajDL` `API`.

```{tip}
In addition, the `Lightning` framework supports training and validating models via a command line and configuration files. Readers who want to learn more about the `Lightning` CLI and configuration files can read [LightningCLI](../training/lightning_cli.md).
```

Here we only show how to train and run inference for the `T2VEC` model through the `API`.

Before building the data module, the degraded/raw trajectory pairs must be produced and persisted to disk. The cell below mirrors the pipeline of the benchmark preprocessing—each raw trajectory yields 20 degraded trajectories (5 downsampling rates × 4 perturbation rates), all tokenized through the fitted tokenizer and saved as standard `LocSeqDataset` directories—and simply runs it on the small train/val splits constructed above; to reproduce the paper, the benchmark script `scripts/benchmark/t2vec/scripts/samples.py` builds the very same paired datasets from the full Porto dataset.

```{code-cell} ipython3
import pyarrow as pa

from trajdl import LocSeq
from trajdl.datasets import LocSeqDataset
from trajdl.datasets.arrow.ext.t2vec import T2VECPairDataset
from trajdl.ops import batch_downsample_and_distort, seed_augmentation_rng

# Seed the shared augmentation RNG so the on-disk artifacts are reproducible (the benchmark uses the same asset seed)
seed_augmentation_rng(42)

# The same directory the T2VECDataModule cell below reads from
dataset_folder = "output/porto"
os.makedirs(dataset_folder, exist_ok=True)


def tokenize_traj(traj):
    # Merged grid tokens without BOS/EOS; traj_to_loc_seq also applies the
    # kd-tree vocabulary remapping, so every stored token is in the vocabulary
    return LocSeq.from_list(
        tokenizer.traj_to_loc_seq(traj, add_bos=False, add_eos=False),
        entity_id=traj.entity_id,
    )


def construct_traj_pair_dataset(split_name, traj_list):
    """Build the tokenized src/trg LocSeqDataset pair for one split (same public API as the benchmark)."""
    # trg dataset: tokenized raw trajectories
    trg_ds = LocSeqDataset.init_from_seqs(tokenize_traj(traj) for traj in traj_list)
    trg_ds.save(f"{dataset_folder}/{split_name}_trg_ds.parquet", force=True)

    # src dataset: tokenized degraded trajectories; the trg_idx feature column maps
    # each degraded trajectory back to its raw trajectory in the trg dataset
    src_seqs, trg_idx_list = [], []
    for traj_idx, traj in tenumerate(
        traj_list, desc=f"degrade {split_name} trajectories"
    ):
        degraded_trajs = batch_downsample_and_distort(
            seq=traj,
            downsample_rate_list=[0, 0.2, 0.4, 0.5, 0.6],
            keep_endpoints=True,
            allow_empty=False,
            distort_rate_list=[0, 0.2, 0.4, 0.6],
            distort_radius=50.0,
        )
        locseqs = [tokenize_traj(degraded) for degraded in degraded_trajs]
        src_seqs.extend(locseqs)
        trg_idx_list.extend([traj_idx] * len(locseqs))

    src_ds = LocSeqDataset.init_from_seqs(src_seqs)
    src_ds.with_feature_table(
        pa.table(
            {
                T2VECPairDataset.FEATURE_COL_TRG_IDX: pa.array(
                    trg_idx_list, type=pa.int64()
                )
            }
        )
    )
    src_ds.save(f"{dataset_folder}/{split_name}_src_ds.parquet", force=True)
    print(f"{split_name}: saved {len(src_ds)} degraded / {len(traj_list)} raw trajectories")


# Demo scale: reuse the small train/val trajectory splits built above
construct_traj_pair_dataset("train", train_traj)
construct_traj_pair_dataset("val", val_traj)
```

First, we use `TrajDL` to import the data module `T2VECDataModule`. This module stores degraded/raw trajectory pairs in the standard `LocSeqDataset` format (grid discretization is finished in the preprocessing stage and the token sequences are persisted to disk directly), and the collate stage only performs token-id encoding and padding.

```{code-cell} ipython3
from trajdl.datasets.modules.t2vec import T2VECDataModule

# T2VECDataModule takes the src/trg LocSeqDataset directory paths produced by preprocessing
# src_ds: degraded trajectories (the feature_table carries the trg_idx column mapping back to the raw trajectories)
# trg_ds: raw trajectories
data_module = T2VECDataModule(
    tokenizer=tokenizer,
    train_src_path="output/porto/train_src_ds.parquet",
    train_trg_path="output/porto/train_trg_ds.parquet",
    val_src_path="output/porto/val_src_ds.parquet",
    val_trg_path="output/porto/val_trg_ds.parquet",
    train_batch_size=4,
    val_batch_size=4,
    num_cpus=-1,
)
```

```{note}
1. `T2VECDataModule` uses the standard `LocSeqDataset` format. During preprocessing, degraded trajectory pairs (down-sampling + perturbation) are generated offline, the coordinate sequences are discretized into token sequences through the tokenizer, and everything is stored as Arrow-format `LocSeqDataset`. The collate stage only performs token-id encoding and padding, so it is extremely fast.
2. In the benchmark reproduction scripts, data preprocessing is done by the `construct_traj_pair_dataset()` function of `scripts/benchmark/t2vec/scripts/samples.py`; each raw trajectory produces 20 degraded trajectories (5 down-sampling rates × 4 perturbation rates).
```

Running the code below gives the first batch of the training dataset

```{code-cell} ipython3
data_module.setup("fit")
train_dataloader = data_module.train_dataloader()
next(iter(train_dataloader))
```

```{note}
`T2VECDataModule` uses `T2VECPairDataset` internally, mapping degraded trajectories back to raw trajectories through the `trg_idx` column of the feature_table for efficient zero-copy data loading.
```

The model can be imported directly with the `TrajDL` API:

```{code-cell} ipython3
from trajdl.algorithms.t2vec import T2VEC

# Build the model with default parameters; users can also change the model configuration per the documentation, e.g. using GRU or LSTM encoders
model = T2VEC(
    embedding_dim=256,
    hidden_size=256,
    tokenizer=tokenizer,
    knn_indices_path=os.path.join(output_folder, "knn_indices.npy"),
    knn_distances_path=os.path.join(output_folder, "knn_distances.npy"),
)
model
```

Using the `Trainer` from `PytorchLightning`, two lines of code are enough to start training, and the training results land in the `lightning_logs` folder. To illustrate the training flow, the code here trains for only one epoch, and at the end of the epoch validation runs on the `val_dataset`.

```{code-cell} ipython3
import lightning as L

# The progress bar is disabled because its rich rendering breaks inside the docs-build notebook capture
trainer = L.Trainer(
    max_epochs=1, logger=False, enable_checkpointing=False, enable_progress_bar=False
)
trainer.fit(model, data_module)
```

Once the model is trained, inference can begin. This demo data module only wires up the training and validation splits, so the inference samples are drawn from the validation dataloader:

```{code-cell} ipython3
import torch

# Draw two batches from the validation dataloader as inference inputs
val_dataloader = data_module.val_dataloader()
val_sample_1 = next(iter(val_dataloader))
val_sample_2 = next(iter(val_dataloader))

model.eval()

# After trainer.fit the model may sit on the GPU while dataloader samples still
# hold CPU tensors; move every tensor field of a sample to the model's device
# before the forward pass (a no-op on a CPU-only machine).
device = next(model.parameters()).device
for s in (val_sample_1, val_sample_2):
    s.src = s.src.to(device)
    if s.target is not None:
        s.target = s.target.to(device)

with torch.inference_mode():
    vec_1 = model(val_sample_1)
    vec_2 = model(val_sample_2)

batch_vec_1, batch_vec_2 = vec_1.detach().cpu().numpy(), vec_2.detach().cpu().numpy()
print(batch_vec_1.shape, batch_vec_2.shape)
```

Compute the pairwise trajectory similarities between the samples of the two batches:

```{code-cell} ipython3
from sklearn.metrics.pairwise import euclidean_distances

print(euclidean_distances(batch_vec_1, batch_vec_2))
```

```{note}
1. The API calls here only demonstrate how to use `TrajDL` to quickly train and run inference for the `T2VEC` model; the ablation studies in the paper are not designed as simply running inference on the test data and computing embedding similarities.
2. For the complete experiments, and for training and deploying models via the command line and `YAML` configuration files, see the Benchmark section, which already provides the complete configuration files and executable scripts for the T2VEC reproduction, covering data preprocessing, word-embedding model pre-training, model training & deployment, and reproduction of the paper's experiments (the code also includes many examples of flexibly using `PytorchLighting` for you to learn from).
```


```{tip}
1. Introduced how to use the `TrajDL` `API` to build the datasets, tokenizer, and augmented samples for T2VEC.
2. Quickly ran T2VEC training and inference on top of `TrajDL`.
```
