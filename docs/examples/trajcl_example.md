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

# TrajCL

In this document, we will implement the TrajCL algorithm with `TrajDL`. TrajCL learns trajectory embeddings by contrastive learning over augmented views, with a dual-feature attention backbone over a grid-cell token vocabulary initialized from node2vec cell embeddings. We introduce the following content in code form:

* Loading and preprocessing the Porto trajectory dataset
* Converting the raw dataset into the standard `TrajectoryDataset` splits (train / val / db)
* Building the Tokenizer and pre-training the cell embeddings with node2vec over the grid adjacency graph
* Training and inference of the TrajCL model: MoCo-style contrastive pre-training on two augmented views of every trajectory, then a mean-rank similarity-retrieval check

```{note}
The benchmark pipeline pre-trains the cell embeddings with `torch_geometric.nn.Node2Vec` (`scripts/benchmark/trajcl/pretrain.sh`), an extra dependency of the reproduction environment. This page runs the same node2vec objective inline instead: random walks over the same grid adjacency graph fed to the `gensim` skip-gram trainer (a `TrajDL` core dependency) at a reduced walk budget. The benchmark's node2vec runs with the return/in-out parameters `p = q = 1.0`, so its walks are unbiased uniform random walks — exactly what the inline cell generates. The paper-protocol numbers and their basis are documented in [TrajCL](../available_algorithms/trajcl.md).
```

## Loading and preprocessing the Porto trajectory data

The [Porto dataset](../data/open_source_dataset.md) is the taxi-trajectory dataset of the city of Porto; see [Open Source Datasets](../data/open_source_dataset.md) for the detailed introduction. Here we load it with `TrajDL`'s `PortoDataset` interface and apply the benchmark's filtering: drop `MISSING_DATA` records, keep trajectories with 20–200 points, and keep only trajectories whose every point lies inside the Porto filter boundary.

```{code-cell} ipython3
import polars as pl
from trajdl import RectangleBoundary, wgs84
from trajdl.datasets.open_source import PortoDataset

MIN_TRAJ_LEN, MAX_TRAJ_LEN = 20, 200
NUM_TRAIN, NUM_VAL, NUM_DB = 2000, 500, 500

# --- Data filter boundary (tight), same as scripts/benchmark/trajcl/scripts/samples.py ---
boundary = RectangleBoundary(
    min_point=wgs84(-8.7005, 41.1001),
    max_point=wgs84(-8.5192, 41.2086),
)

# Bounded read: the demo-surface analog of the benchmark's USE_SMALL_DATASET knob,
# which pre-reads a multiple of the target sizes as headroom before filtering
df = (
    PortoDataset()
    .load(return_as="pl")
    .limit((NUM_TRAIN + NUM_VAL + NUM_DB) * 2)
    .filter(~pl.col("MISSING_DATA"))
    .with_columns(length=pl.col("POLYLINE").list.len())
    .filter((pl.col("length") >= MIN_TRAJ_LEN) & (pl.col("length") <= MAX_TRAJ_LEN))
)
print(f"rows after MISSING_DATA / length filter: {df.height}")
df.select("length").head(5)
```

```{tip}
`TrajDL` also provides an extensible `OpenSourceDataset` interface so that users can configure and load their own open-source datasets.
```

The benchmark cuts three windows out of the filtered full corpus (train: the first 200,000 trajectories; val: 10,000 trajectories starting at the 70% mark, used by the trajsimi task; db: 100,000 trajectories starting at the 80% mark, used for retrieval). The demo slices contiguous caps out of the bounded read instead:

```{code-cell} ipython3
from trajdl import CoordinateSystem, Trajectory

all_trajs = [
    Trajectory.from_numpy(
        seq=coords_list.to_numpy(),
        coord_system=CoordinateSystem.Wgs84,
        entity_id=str(idx),
    )
    for idx, coords_list in enumerate(df["POLYLINE"])
]
filtered = [traj for traj in all_trajs if all(boundary.in_boundary_seq(traj))]
print(f"total trajectories after filtering: {len(filtered)}")

train_trajs = filtered[:NUM_TRAIN]
val_trajs = filtered[NUM_TRAIN : NUM_TRAIN + NUM_VAL]
db_trajs = filtered[NUM_TRAIN + NUM_VAL : NUM_TRAIN + NUM_VAL + NUM_DB]
print(f"splits — train: {len(train_trajs)}, val: {len(val_trajs)}, db: {len(db_trajs)}")
train_trajs[0].seq[:5]
```

## Building the GridSystem, the TrajectoryDataset splits, and the Tokenizer

Like the benchmark, `TrajCLTokenizer` discretizes coordinates with a 100 m x 100 m grid. The grid is built on the **CellSpace boundary**: the filter boundary expanded by a 500 m buffer. The buffer keeps every grid cell of a trajectory point at least 5 cells away from the boundary, so the adjacency graph used by node2vec gives interior, edge, and corner cells a uniform neighbourhood structure; the grid is column-major because the original TrajCL cell-id convention is `cell_id = i_x * num_y_grids + i_y`.

```{code-cell} ipython3
from trajdl import SimpleGridSystem

CELLSPACE_BUFFER = 500.0
web_mercator_boundary = boundary.to_web_mercator()
buffered_boundary = RectangleBoundary.from_list(
    [
        web_mercator_boundary.min_x - CELLSPACE_BUFFER,
        web_mercator_boundary.min_y - CELLSPACE_BUFFER,
        web_mercator_boundary.max_x + CELLSPACE_BUFFER,
        web_mercator_boundary.max_y + CELLSPACE_BUFFER,
    ]
)

grid = SimpleGridSystem(
    boundary=buffered_boundary,
    step_x=100.0,
    step_y=100.0,
    column_major=True,  # match the original TrajCL's column-major cell_id order
)
print(f"grid: {grid.num_x_grids} x {grid.num_y_grids} = {len(grid)} cells")
```

`TrajCLTokenizer` builds its vocabulary from the **entire grid** (every geometric cell), not from the cells the corpus actually visits: TrajCL has no KD-Tree fallback, and inference-time perturbations can push a point into a never-visited cell — with the geometric full-set vocabulary that point still lands on a real cell with a trained embedding instead of a random-init `[UNK]`.

```{code-cell} ipython3
from trajdl.tokenizers.trajcl import TrajCLTokenizer

tokenizer = TrajCLTokenizer.fit(web_grid=grid)
print(f"vocab size: {len(tokenizer)}")
tokenizer.save_pretrained("output/trajcl_demo/tokenizer.json")
```

Each split is persisted to disk as a standard `TrajectoryDataset`, stored in the Web Mercator coordinate system so training does not re-convert it — the same layout the benchmark's step 1 writes (`train_trajs/`, `val_trajs/`, `db_trajs/`):

```{code-cell} ipython3
from trajdl.datasets import TrajectoryDataset

for name, trajs in [
    ("train_trajs", train_trajs),
    ("val_trajs", val_trajs),
    ("db_trajs", db_trajs),
]:
    # force=True keeps the cell re-runnable when the demo artifacts already exist
    TrajectoryDataset.init_from_seqs([traj.to_web_mercator() for traj in trajs]).save(
        f"output/trajcl_demo/{name}", force=True
    )
    print(f"{name}: {len(trajs)}")
```

## Pre-training the cell embeddings with node2vec

TrajCL initializes its cell-embedding table from node2vec on the grid adjacency graph (the benchmark's `pretrain.sh`). The cell below builds the same graph — every cell connected to its eight neighbours (vertical, horizontal, and both diagonals; a vectorized equivalent of the benchmark's four-segment adjacency enumeration) — and generates uniform random walks (`p = q = 1.0`) from every cell; the walk budget is the demo-surface analog of the benchmark's lightweight smoke-test parameters.

```{code-cell} ipython3
import numpy as np

ASSET_SEED = 42  # the benchmark's asset-layer seed for the walk/negative-sampling RNG
rng = np.random.default_rng(ASSET_SEED)

nx, ny = grid.num_x_grids, grid.num_y_grids
num_cells = nx * ny
cell_ids = np.arange(num_cells)
ix, iy = cell_ids // ny, cell_ids % ny

# adjacency in CSR-style layout: flat neighbour list + per-node start offset + count
directions = np.array([(0, -1), (0, 1), (-1, 0), (1, 0), (-1, -1), (-1, 1), (1, -1), (1, 1)])
nbrs = np.zeros((num_cells, 8), dtype=np.int64)
valid = np.zeros((num_cells, 8), dtype=bool)
for j, (dx, dy) in enumerate(directions):
    x_ok, y_ok = ix + dx, iy + dy
    valid[:, j] = (x_ok >= 0) & (x_ok < nx) & (y_ok >= 0) & (y_ok < ny)
    nbrs[:, j] = (x_ok * ny + y_ok).clip(0, num_cells - 1)
counts = valid.sum(axis=1)
flat_nbrs = nbrs[valid]
starts = np.concatenate([[0], np.cumsum(counts)])
print(f"nodes: {num_cells}, directed adjacency entries: {int(counts.sum())}")

WALKS_PER_NODE, WALK_LEN = 4, 30
num_walks = num_cells * WALKS_PER_NODE
pos = np.repeat(cell_ids, WALKS_PER_NODE)
walks = np.empty((num_walks, WALK_LEN), dtype=np.int64)
walks[:, 0] = pos
for step in range(1, WALK_LEN):
    pick = (rng.random(num_walks) * counts[pos]).astype(np.int64)
    pos = flat_nbrs[starts[pos] + pick]
    walks[:, step] = pos
print(f"generated {num_walks} random walks of length {WALK_LEN}")
```

Each walk is one "sentence" of cell ids; the skip-gram-with-negative-sampling objective below is what `scripts/benchmark/trajcl/scripts/train_node2vec.py` optimizes through `torch_geometric` (an extra dependency of the reproduction environment) — here it runs on `gensim`, a `TrajDL` core dependency, with the embedding dimension fixed to the model's `embedding_dim`:

```{code-cell} ipython3
import torch
from gensim.models import Word2Vec

word2vec = Word2Vec(
    sentences=walks.tolist(),
    vector_size=256,  # the model's embedding_dim
    window=5,
    min_count=0,
    negative=5,
    sg=1,
    alpha=0.025,
    epochs=3,
    workers=16,
    seed=ASSET_SEED,
)
print(f"word2vec vocabulary: {len(word2vec.wv)}")

# Assemble the cell_embeddings matrix indexed by raw cell id — which, because the grid
# is column-major, is also the row order of the tokenizer's grid tokens
cell_embeddings = np.stack([word2vec.wv[cid] for cid in range(num_cells)]).astype(np.float32)
torch.save(torch.from_numpy(cell_embeddings), "output/trajcl_demo/cell_embeddings.pt")
print("cell_embeddings:", cell_embeddings.shape)
```

## Training and inference

`TrajDL`'s TrajCL training is written on the `Lightning` framework: the `TrajCLDataModule` applies two random augmentations to every trajectory at the collate stage (`mask` and `subset`, the benchmark's aug1/aug2 pair), encodes both views through the tokenizer, and attaches the normalized spatial features; `TrajCLLightning` then trains the dual-stream backbone with MoCo momentum contrast and a negative queue. Like the benchmark configuration, the data module only wires the training split — the contrastive objective needs no validation split, and the model quality is judged downstream by similarity retrieval. The hyper-parameters below mirror `scripts/benchmark/trajcl/configs/porto_config.yaml`; only the scale knobs (demo split sizes, batch size, `max_epochs=1`) are reduced for the page.

```{code-cell} ipython3
import lightning as L

L.seed_everything(42)  # the benchmark configs pin seed_everything: 42

from trajdl.datasets.modules.trajcl import TrajCLDataModule

data_module = TrajCLDataModule(
    tokenizer=tokenizer,
    train_ds_path="output/trajcl_demo/train_trajs",
    train_batch_size=64,
    val_batch_size=64,
    num_cpus=0,
    aug_types=["mask", "subset"],
    aug_kwargs={"subset_ratio": 0.7, "mask_ratio": 0.3, "min_length": 2},
    pin_memory=False,  # the demo runs in-process inside the docs-build kernel
)
data_module.setup("fit")

batch = next(iter(data_module.train_dataloader()))
print("view1_cell_seq:", tuple(batch.view1_cell_seq.shape))
print("view1_spatial_feat:", tuple(batch.view1_spatial_feat.shape))
```

Build the model: the node2vec table produced above is injected through `cell_embeddings_path` and frozen (`freeze_embedding=True` — the original TrajCL trains with the cell embeddings detached):

```{code-cell} ipython3
from trajdl.algorithms.trajcl import TrajCLLightning

model = TrajCLLightning(
    tokenizer=tokenizer,
    embedding_dim=256,
    hidden_dim=2048,
    num_heads=4,
    num_layers=2,
    attn_dropout=0.1,
    pos_dropout=0.1,
    proj_dim=128,
    queue_size=2048,
    temperature=0.05,
    cell_embeddings_path="output/trajcl_demo/cell_embeddings.pt",
    freeze_embedding=True,
    spatial_hidden=32,
    spatial_layers=3,
    learning_rate=0.001,
    weight_decay=0.0001,
)
```

```{code-cell} ipython3
trainer = L.Trainer(
    max_epochs=1,
    logger=False,
    enable_checkpointing=False,
    enable_progress_bar=False,
    default_root_dir="output/trajcl_demo/train",
)
trainer.fit(model, data_module)
```

### Inference

The model's `forward` is the inference entry point: given a batch collated by `collate_function_for_inference` (the augmentation-free collate — both views are the original trajectory) it returns one trajectory embedding per row. The validation split serves as the inference corpus here:

```{code-cell} ipython3
import torch
from torch.utils.data import DataLoader

model.eval()
val_ds = TrajectoryDataset.load("output/trajcl_demo/val_trajs")
inference_loader = DataLoader(
    val_ds,
    batch_size=64,
    shuffle=False,
    num_workers=0,
    collate_fn=data_module.collate_function_for_inference,
)

with torch.inference_mode():
    chunks = [model(batch).detach().cpu().numpy() for batch in inference_loader]
val_embeddings = np.concatenate(chunks)
print("trajectory embeddings:", val_embeddings.shape)
val_embeddings[:3, :6]
```

Compute the pairwise trajectory similarities between two groups of validation trajectories:

```{code-cell} ipython3
from sklearn.metrics.pairwise import euclidean_distances

euclidean_distances(val_embeddings[:4], val_embeddings[4:8])
```

Finally, a compact version of the benchmark's trajsimi retrieval evaluation (`eval.sh`): degrade `NUM_QUERY` database trajectories with the public `shift` augmentation as the query set — each query carries the row id of its ground-truth database trajectory — embed both sides, and score with the public `mean_rank_trajcl` metric (the same L1 / pessimistic-rank tier the benchmark's evaluation script reports):

```{code-cell} ipython3
from trajdl.datasets.modules.trajcl import trajcl_augment
from trajdl.metrics.rank import mean_rank_trajcl

db_ds = TrajectoryDataset.load("output/trajcl_demo/db_trajs")
NUM_QUERY = 300
query_labels = np.arange(NUM_QUERY)
query_trajs = [
    trajcl_augment(db_ds.get_view(i), "shift", mu=0.0, sigma=0.5, factor=100.0, bound=100.0)
    for i in query_labels
]


def embed_trajectories(trajs):
    loader = DataLoader(
        TrajectoryDataset.init_from_seqs(trajs),
        batch_size=64,
        shuffle=False,
        num_workers=0,
        collate_fn=data_module.collate_function_for_inference,
    )
    with torch.inference_mode():
        return np.concatenate([model(batch).detach().cpu().numpy() for batch in loader])


query_vec = embed_trajectories(query_trajs)
db_vec = embed_trajectories([view.to_web_mercator() for view in db_ds.iter_as_seqs()])
mean_rank = mean_rank_trajcl(
    query_vec, query_labels, db_vec, np.arange(len(db_ds)), db_size=len(db_ds), device=torch.device("cpu")
)
print(f"mean_rank: {mean_rank:.2f} (db size {len(db_ds)})")
```

```{note}
1. One epoch with the demo walk budget only demonstrates the execution flow — the similarity and mean-rank figures are meaningless at this scale. The demo retrieval set is also a surface of the benchmark's test protocol: the full `newsimi` test set degrades trajectories with the shared Rust augmentation ops at several rates, and the trajsimi task additionally scores against the hausdorff / lcss / edr ground-truth distance dictionaries from step 3.
2. For the full reproduction — the `torch_geometric` node2vec pre-training on the grid adjacency graph, the contrastive training over the 200,000-trajectory corpus (20 epochs with early stopping on `train_loss`), and the evaluation pass that reports `mean_rank:` under each DB size — follow `scripts/benchmark/trajcl/README.md` (one command: `bash scripts/benchmark/trajcl/run.sh`); the number basis is documented in [TrajCL](../available_algorithms/trajcl.md) and in the [Evaluation](../evaluation/index.md) chapter.
```

```{tip}
1. Introduced how to use the `TrajDL` `API` to build the Web-Mercator `TrajectoryDataset` splits, the full-grid `TrajCLTokenizer`, and the inline node2vec cell-embedding pre-training stage for TrajCL.
2. Ran TrajCL's MoCo contrastive training, its trajectory-embedding inference, and a compact mean-rank retrieval check on top of `TrajDL`.
```
