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

# TrjSR

In this document, we will implement the TrjSR algorithm with `TrajDL`. TrjSR treats a trajectory as a grayscale image: an SRResNet-style Generator upscales the low-resolution (LR) rendering of a degraded trajectory, an embedding-network Discriminator embeds images into 1280-dimensional vectors, and trajectory similarity is the L1 distance between those embeddings — so the model is trained as a super-resolution GAN and used as a learned similarity measure. We introduce the following content in code form:

* Loading and preprocessing the Porto trajectory data
* Converting the raw dataset into the high-resolution `TrajectoryDataset` splits and pre-generating the degraded (LR) training corpora
* Training and inference of the TrjSR model: the GAN training loop, then embedding extraction and a mean-rank similarity-retrieval check

```{note}
TrjSR has no tokenizer: coordinates become images. The `TrjSRDataModule` renders every trajectory with the Rust-accelerated `traj_to_image` on the fly (256 x 324 px for the high-resolution view, 128 x 162 px for the low-resolution view), so the demo persists only coordinates, never pixels — the official implementation stores 6.4 M image files instead. The full benchmark evaluates 13 degradation levels over a 101,000-trajectory test corpus; this page runs the `downsample_0.0` condition (the no-extra-degradation evaluation of the authors' even/odd test split) at demo scale. The paper-protocol numbers and their basis are documented in [TrjSR](../available_algorithms/trjsr.md).
```

## Loading and preprocessing the Porto trajectory data

The [Porto dataset](../data/open_source_dataset.md) is the taxi-trajectory dataset of the city of Porto; see [Open Source Datasets](../data/open_source_dataset.md) for the detailed introduction. Here we load it with `TrajDL`'s `PortoDataset` interface and apply the benchmark's filtering (`scripts/benchmark/trjsr/scripts/samples.py`): drop `MISSING_DATA` records, read the corpus in timestamp order, keep trajectories with at least 60 GPS points, and keep only trajectories whose every point lies inside the Porto boundary.

```{code-cell} ipython3
import polars as pl
from trajdl import RectangleBoundary, wgs84
from trajdl.datasets.open_source import PortoDataset

# --- TrjSR Porto boundary (same as the benchmark's samples.py) ---
BOUNDARY = RectangleBoundary(
    min_point=wgs84(-8.7005, 41.1001),
    max_point=wgs84(-8.5192, 41.2086),
)
MIN_TRAJ_LEN = 60
NUM_TRAIN, NUM_VAL, NUM_EVAL = 2000, 500, 250

# Bounded read: the demo-surface analog of the benchmark's USE_SMALL_DATASET knob,
# which pre-reads a multiple of the target sizes as headroom before filtering
df = (
    PortoDataset()
    .load(return_as="pl")
    .filter(~pl.col("MISSING_DATA"))
    .sort("TIMESTAMP")
    .limit((NUM_TRAIN + NUM_VAL + NUM_EVAL) * 8)
)
print(f"rows after MISSING_DATA filter (bounded read): {df.height}")
```

The benchmark then keeps the first 200,000 filtered trajectories and splits them 80/20 into train/val, with the following 101,000 trajectories (1,000 query + 100,000 database) reserved for evaluation; the demo caps each part and stops the boundary check as soon as the caps are filled. The boundary check is the vectorized equivalent of the benchmark's per-point loop:

```{code-cell} ipython3
import numpy as np
from trajdl import CoordinateSystem, Trajectory

filtered = []
for idx, traj_pl in enumerate(df["POLYLINE"]):
    coords = traj_pl.to_numpy()
    if len(coords) < MIN_TRAJ_LEN:
        continue
    inside = (
        (coords[:, 0] > BOUNDARY.min_x)
        & (coords[:, 0] < BOUNDARY.max_x)
        & (coords[:, 1] > BOUNDARY.min_y)
        & (coords[:, 1] < BOUNDARY.max_y)
    ).all()
    if inside:
        filtered.append(
            Trajectory.from_numpy(coords, CoordinateSystem.Wgs84, entity_id=str(idx))
        )
    if len(filtered) >= NUM_TRAIN + NUM_VAL + NUM_EVAL:
        break
print(f"filtered trajectories: {len(filtered)}")

train_val = filtered[: NUM_TRAIN + NUM_VAL]
split_idx = int(len(train_val) * 0.8)  # the benchmark's TRAIN_RATIO
train_trajs = train_val[:split_idx]
val_trajs = train_val[split_idx:]
eval_trajs = filtered[NUM_TRAIN + NUM_VAL : NUM_TRAIN + NUM_VAL + NUM_EVAL]
print(f"splits — train: {len(train_trajs)}, val: {len(val_trajs)}, eval: {len(eval_trajs)}")
train_trajs[0].seq[:5]
```

```{tip}
`TrajDL` also provides an extensible `OpenSourceDataset` interface so that users can configure and load their own open-source datasets.
```

## Building the HR and LR TrajectoryDatasets

TrjSR trains on (LR, HR) pairs: every high-resolution trajectory contributes 16 degraded variants — 4 distortion rates x 4 downsampling rates — produced by the public `gaussian_distort` and `downsampling` ops and stored as a second `TrajectoryDataset` whose feature table carries a `traj_idx` column mapping each LR record back to its HR row (the same zero-copy pairing the benchmark's preprocessing writes). Following the benchmark's asset-layer seeding, the shared augmentation RNG is re-seeded per input trajectory with `seed + row_index`, which makes the LR corpus a deterministic function of the seed and the HR content alone:

```{code-cell} ipython3
import pyarrow as pa
from trajdl.datasets import TrajectoryDataset
from trajdl.ops import downsampling, gaussian_distort, seed_augmentation_rng

# --- TrjSR degradation parameters (matching the original paper) ---
DISTORT_RATES = [0.0, 0.2, 0.4, 0.6]
DOWNSAMPLE_RATES = [0.0, 0.2, 0.4, 0.6]
DISTORT_SIGMA = 100.0  # Gaussian noise std in meters (Web Mercator)


def generate_lr_dataset(hr_trajs, output_path, seed=42):
    lr_seqs, traj_idx_list = [], []
    for traj_idx, traj in enumerate(hr_trajs):
        seed_augmentation_rng(seed + traj_idx)
        for distort_rate in DISTORT_RATES:
            distorted = (
                gaussian_distort(traj, rate=distort_rate, sigma=DISTORT_SIGMA)
                if distort_rate > 0.0
                else traj
            )
            for downsample_rate in DOWNSAMPLE_RATES:
                degraded = (
                    downsampling(
                        distorted, rate=downsample_rate, keep_endpoints=False, allow_empty=True
                    )
                    if downsample_rate > 0.0
                    else distorted
                )
                lr_seqs.append(degraded)
                traj_idx_list.append(traj_idx)
    lr_ds = TrajectoryDataset.init_from_seqs(lr_seqs)
    lr_ds.with_feature_table(
        pa.table({"traj_idx": pa.array(traj_idx_list, type=pa.int64())})
    )
    # force=True keeps the cell re-runnable when the demo artifacts already exist
    lr_ds.save(output_path, force=True)
    print(f"saved {len(lr_ds)} LR records to {output_path}")


for name, trajs in [
    ("train_trajs", train_trajs),
    ("val_trajs", val_trajs),
    ("eval_trajs", eval_trajs),
]:
    TrajectoryDataset.init_from_seqs(trajs).save(f"output/trjsr_demo/{name}", force=True)
    print(f"{name}: {len(trajs)}")

generate_lr_dataset(train_trajs, "output/trjsr_demo/lr_train_trajs")
generate_lr_dataset(val_trajs, "output/trjsr_demo/lr_val_trajs")
```

The `TrjSRDataModule` loads the four dataset directories, renders the (LR, HR) image pair of every record on the fly, and mirrors the official dataset's sample caps — the official `MyDataset` slices the first 1,280,000 training and 320,000 validation records; the demo caps the same knobs at demo scale:

```{code-cell} ipython3
import lightning as L

L.seed_everything(42)  # scripts/benchmark/trjsr/configs/trjsr_pretrain.yaml pins seed_everything: 42

from trajdl.datasets.modules.trjsr import TrjSRDataModule

data_module = TrjSRDataModule(
    train_hr_path="output/trjsr_demo/train_trajs",
    train_lr_path="output/trjsr_demo/lr_train_trajs",
    val_hr_path="output/trjsr_demo/val_trajs",
    val_lr_path="output/trjsr_demo/lr_val_trajs",
    # the yaml/CLI-friendly list form of the WGS84 boundary above
    boundary=[-8.7005, 41.1001, -8.5192, 41.2086],
    batch_size=32,  # the official DataLoader(batch_size=32)
    num_workers=0,  # the demo runs in-process inside the docs-build kernel
    max_train_samples=6400,
    max_val_samples=1600,
)
data_module.setup("fit")

batch = next(iter(data_module.train_dataloader()))
print("lr_images:", tuple(batch.lr_images.shape))
print("hr_images:", tuple(batch.hr_images.shape))
```

## Training and inference

`TrajDL`'s TrjSR training is written on the `Lightning` framework: `TrjSRLightning` runs the authors' GAN loop under manual optimization with two Adam optimizers (lr 1e-4) — per step the Generator upscales the LR image, the Discriminator step minimizes the L1 distance between `D(hr)` and `D(sr.detach())`, and the Generator step minimizes `0.1 * MSE(sr, hr)` (the adversarial term is detached in the official code, so the generator is effectively trained by the reconstruction loss alone while the discriminator independently learns the similarity embedding). The hyper-parameters below mirror `scripts/benchmark/trjsr/configs/trjsr_pretrain.yaml`; only the scale knobs (demo split sizes, sample caps, `max_epochs=1`) are reduced for the page:

```{code-cell} ipython3
from lightning.pytorch.callbacks import ModelCheckpoint
from trajdl.algorithms.trjsr import TrjSRLightning

model = TrjSRLightning(
    scale_factor=2,
    num_channels=16,
    num_residual_blocks=3,
    embedding_dim=1280,
    learning_rate=1e-4,
    image_weight=0.1,
    adv_weight=1.0,
)

trainer = L.Trainer(
    max_epochs=1,
    logger=False,
    enable_checkpointing=True,
    enable_progress_bar=False,
    default_root_dir="output/trjsr_demo",
    callbacks=[
        # the benchmark's ModelCheckpoint: best checkpoints keyed by the val_vec_loss metric
        ModelCheckpoint(
            dirpath="output/trjsr_demo/lightning_logs",
            filename="trjsr-{epoch:02d}-{val_vec_loss:.4f}",
            monitor="val_vec_loss",
            mode="min",
            save_top_k=3,
            save_last=True,
        )
    ],
)
trainer.fit(model, data_module)
```

### Inference

The authors' evaluation protocol builds the test pairs from the evaluation corpus by splitting every trajectory into its even-indexed points (the query) and odd-indexed points (the database); `query[i]`'s ground truth is `db[i]`, paired by row index. The full benchmark re-renders this pair under 13 degradation levels; the demo runs the `downsample_0.0` condition — the pair without extra degradation:

```{code-cell} ipython3
NUM_QUERY = 150  # the first NUM_QUERY eval trajectories supply the query side
query_seqs, db_seqs = [], []
for i, traj in enumerate(eval_trajs):
    coords = np.asarray(traj.seq, dtype=np.float64)
    if i < NUM_QUERY:
        query_seqs.append(
            Trajectory.from_numpy(coords[::2], CoordinateSystem.Wgs84, entity_id=str(i))
        )
    db_seqs.append(
        Trajectory.from_numpy(coords[1::2], CoordinateSystem.Wgs84, entity_id=str(i))
    )

pair_dir = "output/trjsr_demo/eval_pairs/downsample_0.0"
TrajectoryDataset.init_from_seqs(query_seqs).save(f"{pair_dir}/query", force=True)
TrajectoryDataset.init_from_seqs(db_seqs).save(f"{pair_dir}/db", force=True)
print(f"query: {len(query_seqs)}, db: {len(db_seqs)}")
```

Embedding extraction reloads the best checkpoint the way the benchmark's `evaluate.sh` does, renders every test trajectory as an LR image, and pushes it through `G(LR) -> SR -> D(SR)`; the mean rank is computed by the public `mean_rank_trjsr` metric — the same L1 / last-among-ties / 0-indexed tier the benchmark's evaluation script reports:

```{code-cell} ipython3
import torch
from torch.utils.data import DataLoader, Dataset
from trajdl import traj_to_image
from trajdl.metrics.rank import mean_rank_trjsr

trained = TrjSRLightning.load_from_checkpoint(
    trainer.checkpoint_callback.best_model_path, map_location="cpu"
)
trained.eval()
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
trained.to(device)

boundary_web = BOUNDARY.to_web_mercator()


class LROnlyDataset(Dataset):
    """Yields LR trajectory views — evaluation needs no HR pairing."""

    def __init__(self, dataset):
        self._dataset = dataset

    def __len__(self):
        return len(self._dataset)

    def __getitem__(self, idx):
        return self._dataset.get_view(idx)


def render_collate(views):
    imgs = []
    for view in views:
        img = traj_to_image(view.to_web_mercator(), boundary_web, 162, 128, 2)
        # ToTensor: H x W uint8 -> 1 x H x W float32 in [0, 1]
        imgs.append(torch.from_numpy(img.astype(np.float32) / 255.0).unsqueeze(0))
    return torch.stack(imgs)


@torch.no_grad()
def embed_dir(path):
    loader = DataLoader(
        LROnlyDataset(TrajectoryDataset.load(path)),
        batch_size=64,
        shuffle=False,
        num_workers=0,
        collate_fn=render_collate,
    )
    vecs = []
    for lr_imgs in loader:
        sr_imgs = trained.generator(lr_imgs.to(device))
        vecs.append(trained.discriminator(sr_imgs).detach().cpu().numpy())
    return np.concatenate(vecs)


query_vec = embed_dir(f"{pair_dir}/query")
db_vec = embed_dir(f"{pair_dir}/db")
print("embeddings:", query_vec.shape, db_vec.shape)
print(f"mean_rank: {mean_rank_trjsr(query_vec, db_vec, device):.2f}")
```

```{note}
1. One epoch on the small demo splits only demonstrates the execution flow — the mean-rank figure is meaningless at this scale (the retrieval is nearly trivial already because the query and its ground truth are even/odd halves of the same trajectory).
2. For the full reproduction — the 200,000-trajectory corpus, the 10-epoch GAN training with `EarlyStopping` on `val_vec_loss`, the 13 degradation levels over the 101,000-trajectory test corpus with the byte-for-byte official degradation operators, and the DB-size ablation that reports `mean_rank:` lines — follow `scripts/benchmark/trjsr/README.md` (one command: `bash scripts/benchmark/trjsr/run.sh`); the number basis is documented in [TrjSR](../available_algorithms/trjsr.md) and in the [Evaluation](../evaluation/index.md) chapter.
```

```{tip}
1. Introduced how to use the `TrajDL` `API` to build the HR `TrajectoryDataset` splits and the pre-degraded LR corpora (the 4 x 4 distortion / downsampling grid with per-trajectory augmentation seeding and the `traj_idx` feature column) for TrjSR.
2. Ran TrjSR's super-resolution GAN training, its `G(LR) -> D(SR)` embedding inference with on-the-fly Rust image rendering, and a compact mean-rank retrieval check on top of `TrajDL`.
```
