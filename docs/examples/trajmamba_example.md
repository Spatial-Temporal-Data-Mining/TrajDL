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

# TrajMamba

In this document, we will implement the TrajMamba algorithm with `TrajDL`. TrajMamba pre-trains vehicle trajectory embeddings with a dual-view selective state space encoder (a GPS branch and a road-network branch per block), injects travel-purpose semantics through road/POI text-view contrastive learning, and compresses trajectories through knowledge-distillation pre-training with a learnable mask generator. We introduce the following content in code form:

* Loading and preprocessing the Chengdu trajectory data, deriving the per-point kinematic features
* Building the `TripColumnarStore` splits and the model-input assets (road-segment adjacency, road/POI text embeddings)
* Training and inference of the TrajMamba model: two-stage distillation pre-training, destination-prediction fine-tuning and testing, then trajectory-embedding inference

```{note}
This page requires the optional `trajdl[mamba]` kernels (`mamba-ssm` and
`causal-conv1d`) and a CUDA GPU. It is executed in the local GPU documentation
build; a CPU-only documentation runner cannot execute this page.
```

```{note}
The benchmark reproduction consumes the authors' compressed corpus artifacts (`AUTHOR_PROCESSED_DIR`: the keep-0/keep-5 corpora produced by the authors' stay-point/steady-pace compression; see `scripts/benchmark/trajmamba/README.md`) — those artifacts come from the authors' reference-implementation run and are not published through this project's hub channels, while the hub cache supplies the auxiliary tables: the pois/road_info tables and the road/POI text embeddings (`unite_chengdu_embedding`, bit-for-bit identical to the authors' released npy files). This page therefore derives the corpus inline from the hub-cached `UniTE_chengdu` trips table — the same source data the authors compress — with their `cal_high_order_features` formulas and their [5, 120] point-count cut (extended by one point so the pred_len = 5 destination-prediction split keeps input points), rebuilds the road-segment adjacency from road_info plus the demo training corpus (the vectorized equivalent the benchmark falls back to when the authors' road_meta npz is absent), and substitutes the uncompressed trips for the compressed corpora as the demo-surface analog of the keep-0 corpus. The upstream text-embedding assets are referenced by size/shape only, never as raw vectors. The paper-protocol numbers and their basis are documented in [TrajMamba](../available_algorithms/trajmamba.md).
```

## Loading and preprocessing the Chengdu trajectory data

The [UniTE Chengdu dataset](../data/open_source_dataset.md) is a road-network-matched vehicle trajectory dataset of the city of Chengdu; its `trips` table stores one row per trip with list columns `seq` ([lon, lat] pairs), `time`, `road` and `road_prop`. The demo explodes those lists to point grain, assigns a within-trip `seq_i`, and keeps complete points only — the same layout the authors' point-level trips tables provide to `TripColumnarStore`. Here we load it with `TrajDL`'s `UniteChengduDataset` interface.

```{code-cell} ipython3
import numpy as np
import polars as pl
from trajdl.datasets.open_source.conf import UniteChengduDataset

MIN_TRIP_LEN, MAX_TRIP_LEN = 6, 120  # the authors' [5, 120] cut + one point for the pred_len = 5 split
NUM_TRAIN, NUM_VAL, NUM_TEST = 2000, 500, 500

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
# Cap the demo pool before exploding the list columns; the full trips table
# carries ~140k trips / millions of points.
raw = chengdu.load(table="trips", return_as="pl").head(10000)
points = explode_trips(raw).filter(
    pl.col("lng").is_not_null()
    & pl.col("lng").is_not_nan()
    & pl.col("lat").is_not_null()
    & pl.col("lat").is_not_nan()
    & pl.col("time").is_not_null()
    & pl.col("road").is_not_null()
    & pl.col("road").is_not_nan()
)
print(f"rows after completeness filter: {points.height}")
points.head(5)
```

The authors ship pre-split train/valid/test corpora (8:1:1 by departure time); the demo takes consecutive trip-id windows out of the length-filtered table instead — the demo-surface analog of the benchmark's `USE_SMALL_DATASET` small-corpus knob:

```{code-cell} ipython3
stats = (
    points.group_by("trip", maintain_order=True)
    .agg(length=pl.len())
    .filter((pl.col("length") >= MIN_TRIP_LEN) & (pl.col("length") <= MAX_TRIP_LEN))
)
split_ids, cursor = {}, 0
for name, size in [("train", NUM_TRAIN), ("val", NUM_VAL), ("test", NUM_TEST)]:
    split_ids[name] = stats["trip"][cursor : cursor + size]
    cursor += size
demo_ids = np.concatenate([s.to_numpy() for s in split_ids.values()]).tolist()
sub = points.filter(pl.col("trip").is_in(demo_ids))
print(f"demo rows: {sub.height}", {k: len(v) for k, v in split_ids.items()})
```

The authors' corpus pipeline computes three higher-order movement features per point from the coordinates and timestamps — speed, acceleration, and movement angle — each looked at the segment from the point to its successor and set to 0 on the trip's last point, plus `delta_t`, the elapsed seconds since the trip start. The cell below applies the same formulas vectorized over all demo trips (the per-trip pandas loop of `cal_high_order_features` becomes trip-boundary masks):

```{code-cell} ipython3
trip_ids = sub["trip"].to_numpy()
change = np.flatnonzero(trip_ids[1:] != trip_ids[:-1]) + 1
bounds = np.concatenate([[0], change, [len(trip_ids)]])
first_of = np.repeat(bounds[:-1], np.diff(bounds))  # row index of each point's trip start
last_of = np.repeat(bounds[1:] - 1, np.diff(bounds))  # row index of each trip's last point

lng = sub["lng"].to_numpy()
lat = sub["lat"].to_numpy()
road = sub["road"].to_numpy().astype(np.float64)
ts = sub["time"].to_physical().cast(pl.Int64).to_numpy() / 1e9

delta_t = ts - ts[first_of]
fwd = np.ones(len(ts), dtype=bool)
fwd[last_of] = False  # a point is "forward-valid" when its successor stays in the same trip
time_diff = np.full(len(ts), 1.0)  # forward time gap, with the authors' non-zero guard
time_diff[:-1] = ts[1:] - ts[:-1]
time_diff = np.where((time_diff != 0) & fwd, time_diff, 1.0)

# haversine distance to the next point (metres)
rlng, rlat = np.radians(lng), np.radians(lat)
d_x, d_y = np.zeros(len(ts)), np.zeros(len(ts))
d_x[:-1] = rlng[1:] - rlng[:-1]
d_y[:-1] = rlat[1:] - rlat[:-1]
h = np.sin(d_y / 2) ** 2 + np.cos(rlat) * np.roll(np.cos(rlat), -1) * np.sin(d_x / 2) ** 2
dist = np.where(fwd, 2 * np.arcsin(np.sqrt(h)) * 6371 * 1000, 0.0)

speed = np.where(fwd, dist / time_diff, 0.0)
acc = np.zeros(len(ts))
acc[:-1] = np.where(fwd[:-1], (speed[1:] - speed[:-1]) / time_diff[:-1], 0.0)
# movement angle: bearing towards the next point, degrees in [0, 360)
y = np.sin(d_x) * np.roll(np.cos(rlat), -1)
x = np.cos(rlat) * np.roll(np.sin(rlat), -1) - np.sin(rlat) * np.roll(np.cos(rlat), -1) * np.cos(d_x)
angle = np.degrees(np.arctan2(y, x)) % 360

trips_df = pl.DataFrame(
    {
        "trip": trip_ids,
        "lng": lng,
        "lat": lat,
        "timestamp": ts,
        "delta_t": delta_t,
        "road": road,
        "speed": speed,
        "acc": acc,
        "courseAngle": angle,
    }
)
print(f"demo trips table: {trips_df.height} points")
trips_df.head(5)
```

```{tip}
`TrajDL` also provides an extensible `OpenSourceDataset` interface so that users can configure and load their own open-source datasets.
```

## Building the TripColumnarStore splits and the model inputs

`TripColumnarStore` is TrajMamba's columnar data layer: the trips table is materialized once into an `(N, 8)` float32 point matrix (lng/lat/timestamp/delta_t/road/speed/acc/courseAngle) plus per-trip offsets, so every batch is a vectorized fancy-index gather. The timestamp is reset to the last Monday before the corpus start (the public `get_last_monday(BASE_TIME)` pair, mirroring the authors' `TrajClipDataset`), and the border statistics are computed from the **train** point set only — the validation/test splits reuse it:

```{code-cell} ipython3
from trajdl.algorithms.trajmamba.feature_layout import BASE_TIME, get_last_monday
from trajdl.datasets.modules.trajmamba import TripColumnarStore

base_timestamp = get_last_monday(BASE_TIME)
stores, borders = {}, None
for name in ("train", "val", "test"):
    df = trips_df.filter(pl.Series(np.isin(trip_ids, split_ids[name].to_numpy())))
    stores[name] = TripColumnarStore.from_trips_df(df, base_timestamp, borders=borders)
    if borders is None:
        borders = stores[name].borders
    lens = stores[name].lengths(np.arange(len(stores[name])))
    print(f"{name}: {len(stores[name])} trips, {int(lens.sum())} points, max_len={int(lens.max())}")
print("spatial_border:", np.round(np.array(borders["spatial_border"]), 4).tolist())
print("high_order_feature_border:", np.round(np.array(borders["high_order_feature_border"]), 2).tolist())
```

The benchmark's `preprocessing.sh` persists each store as an Arrow IPC file under `DATA_DIR` and stages the model-input assets there; the demo mirrors that layout under `output/trajmamba_demo/` (all artifacts are gitignored). The road/POI text embeddings come from the hub-cached `unite_chengdu_embedding` dataset — row ids align one-to-one with the road_info/pois tables of the city dataset, and only their shapes are shown here:

```{code-cell} ipython3
from pathlib import Path

from trajdl.datasets.open_source.conf import UniteChengduEmbeddingDataset

demo_dir = Path("output/trajmamba_demo")
demo_dir.mkdir(parents=True, exist_ok=True)
for name, store in stores.items():
    store.save(demo_dir / f"{name}.arrow")

embed_ds = UniteChengduEmbeddingDataset()
road_info = chengdu.load(table="road_info", return_as="pl")
pois = chengdu.load(table="pois", return_as="pl")
tables = {"road_info": road_info, "pois": pois}
for table in ("road_embed", "poi_embed"):
    tables[table] = embed_ds.load(table=table, return_as="pl").sort("id")["embed"].to_numpy()
    np.save(demo_dir / f"{table}.npy", tables[table])
np.save(demo_dir / "poi_coors.npy", pois[["lng", "lat"]].to_numpy())
print(
    f"poi_coors: {pois[['lng', 'lat']].to_numpy().shape}, "
    f"road_embed: {tables['road_embed'].shape}, poi_embed: {tables['poi_embed'].shape}"
)
```

The teacher's road view needs the road-segment adjacency — the neighbor set of every segment (segments sharing an origin/destination endpoint) with a per-slot [length normalization, train-corpus transition probability] weight pair. This is `construct_road_neighbor_sets` in the authors' pipeline; the benchmark rebuilds it vectorized from road_info plus the training corpus when the authors' road_meta npz is absent, and the cell below runs that same rebuild:

```{code-cell} ipython3
def build_road_neighbors(road_info: pl.DataFrame, train_store: TripColumnarStore) -> dict:
    road = road_info["road"].to_numpy()
    o = road_info["o"].to_numpy()
    d = road_info["d"].to_numpy()
    length = road_info["length"].to_numpy().astype(np.float64)
    num_road = int(road.max() + 1)

    endpoint_mask = (
        (o[None, :] == o[:, None]) | (o[None, :] == d[:, None])
        | (d[None, :] == o[:, None]) | (d[None, :] == d[:, None])
    )
    self_mask = road[None, :] == road[:, None]
    neighbor_mask = endpoint_mask & ~self_mask  # row order = road_info row order

    counts = neighbor_mask.sum(axis=1)
    max_n = int(counts.max())
    pos = np.argsort(~neighbor_mask, axis=1, kind="stable")[:, :max_n]
    valid = np.take_along_axis(neighbor_mask, pos, axis=1)
    sets = np.where(valid, road[pos], 0).astype(np.int64)
    lengths = np.where(valid, length[pos], 0.0)
    len_sum = lengths.sum(axis=1, keepdims=True)
    len_sum[len_sum == 0] = 1.0
    len_w = lengths / len_sum

    # transition probability: one count per consecutive (from, to) segment pair of
    # the training corpus; self-to-self transitions take the extra last column
    trans_p = np.zeros((num_road, max_n + 1), dtype=np.float64)
    road_seq = train_store.points[:, 4].astype(np.int64)
    offsets = train_store.offsets
    for i in range(len(train_store)):
        seq = road_seq[offsets[i] : offsets[i + 1]]
        if len(seq) < 2:
            continue
        start_points, end_points = seq[:-1], seq[1:]
        same = start_points == end_points
        np.add.at(trans_p, (start_points[same], max_n), 1)
        diff = ~same
        if diff.any():
            slots = np.argmax(sets[start_points[diff]] == end_points[diff, None], axis=1)
            np.add.at(trans_p, (start_points[diff], slots), 1)
    trans_sum = trans_p.sum(axis=-1, keepdims=True)
    trans_sum[trans_sum == 0] = 1.0
    trans_p /= trans_sum

    return {
        "road_neighbors_sets": sets,
        "road_neighbors_num": counts.astype(np.int64),
        "road_neighbors_weight": np.stack([len_w, trans_p[:, :-1]], axis=-1),
    }


road_neighbors = build_road_neighbors(road_info, stores["train"])
np.savez(demo_dir / "road_neighbors.npz", **road_neighbors)
print(
    f"road_neighbors: {road_neighbors['road_neighbors_sets'].shape} neighbour sets, "
    f"{road_neighbors['road_neighbors_num'].min()}–{road_neighbors['road_neighbors_num'].max()} neighbours per segment"
)
```

## Training and inference

TrajMamba's training runs through Lightning frameworks in the library (the benchmark orchestrates them through `scripts/benchmark/trajmamba/run.sh` with `STAGES=pretrain,finetune,test`, each stage a LightningCLI `main.py fit` on the matching YAML under `scripts/benchmark/trajmamba/configs/` — `chengdu_teacher.yaml`, `chengdu_student.yaml`, `chengdu_finetune.yaml`): stage 1 trains the `TrajClip` teacher with the road/POI text-view contrastive objective, stage 2 loads the teacher's encoder into the `Trajectory_Mamba` student and distills the teacher's full-trajectory embeddings through the MEC loss while the learnable mask generator compresses trajectories; the fine-tuning stage attaches the MLP head for destination prediction (the road segment of the trip's last point). The hyper-parameters below mirror `scripts/benchmark/trajmamba/configs/chengdu_student.yaml`; only the epoch counts (and the MEC λ-schedule warmup horizon, which the scheduler pre-allocates inside the stage-2 budget) are reduced for the page. The Mamba2 kernels of the `trajdl[mamba]` extras require a CUDA device, and the driver below selects it the same way the benchmark does.

```{code-cell} ipython3
import copy
import random

import torch
from trajdl.algorithms.trajmamba import MEC, MlpPredictor, TrajClip, Trajectory_Mamba

SEED = 42  # configs/*.yaml pin seed_everything: 42 (Lightning seed_everything trio)
torch.manual_seed(SEED)
np.random.seed(SEED)
random.seed(SEED)
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

# re-read the persisted demo stores, mirroring the preprocessing.sh -> run.sh handoff
stores = {name: TripColumnarStore.load(demo_dir / f"{name}.arrow") for name in ("train", "val", "test")}
borders = stores["train"].borders
road_embed = np.load(demo_dir / "road_embed.npy")
poi_embed = np.load(demo_dir / "poi_embed.npy")
poi_coors = np.load(demo_dir / "poi_coors.npy")
road_neighbors = np.load(demo_dir / "road_neighbors.npz")

model_cfg = {
    "embed_size": 64,
    "d_model": 256,
    "n_layer": 5,
    "d_state": 32,
    "headdim": 64,
    "d_inner": 256,
    "add_bcdt_item": True,
}
mamba_model = Trajectory_Mamba(
    num_road=road_embed.shape[0],  # 4315 road segments
    spatial_border=borders["spatial_border"],
    high_order_feature_border=borders["high_order_feature_border"],
    temporal_border=borders["temporal_border"],
    device=device,
    **model_cfg,
).to(device)
teacher = TrajClip(
    road_embed=road_embed,
    road_neighbors={k: road_neighbors[k] for k in road_neighbors.files},
    poi_embed=poi_embed,
    poi_coors=poi_coors,
    spatial_border=borders["spatial_border"],
    high_order_feature_border=borders["high_order_feature_border"],
    device=device,
    **model_cfg,
    road_weight=1,
    poi_weight=1,
    pois_dist_thres=300,
    poi_max_neighbors=10,
    road_transW_lambda=1.0,
    poi_distW_lambda=0.5,
).to(device)
pred_head = MlpPredictor(
    spatial_border=borders["spatial_border"],
    input_size=256,
    hidden_size=256,
    output_size=4315,  # the destination vocabulary: one class per road segment
    dropout=0.3,
    pred_type="classification",
).to(device)
print(f"device: {device}, student parameters: {sum(p.numel() for p in mamba_model.parameters()) / 1e6:.2f} M")
```

### Pre-training

Stage 1 trains the teacher on the trajectory / road-view / POI-view InfoNCE pair; the benchmark config trains 5 epochs at batch size 16, the page runs one. The teacher embeds are then generated over the unshuffled training corpus (the authors' unshuffle-loader semantics) and stage 2 distills from them while the mask generator learns to compress:

```{code-cell} ipython3
batch_size = 16  # configs/chengdu_student.yaml data/model batch_size
train_loader = stores["train"].pretrain_dataloader(batch_size, shuffle=True, num_workers=0)

optimizer = torch.optim.Adam(teacher.parameters(), lr=1e-3)  # pretrain.lr_1
teacher.train()
losses = []
for batch_points, batch_lens in train_loader:
    optimizer.zero_grad()
    loss, _ = teacher.loss(batch_points.to(device), batch_lens.to(device))
    loss.backward()
    optimizer.step()
    losses.append(loss.item())
print(f"stage 1 (TrajClip teacher): avg loss {np.mean(losses):.5f}")
```

```{code-cell} ipython3
teacher.eval()
embed_chunks = []
with torch.no_grad():
    for batch_points, batch_lens in stores["train"].pretrain_dataloader(batch_size, shuffle=False, num_workers=0):
        h, _, _ = teacher.forward_w_processtime_cal(batch_points.to(device), batch_lens.to(device))
        embed_chunks.append(h.cpu().numpy())
teacher_embeds = torch.from_numpy(np.concatenate(embed_chunks, 0)).float()
print("teacher embeds:", tuple(teacher_embeds.shape))

mamba_model.traj_view.load_state_dict(copy.deepcopy(teacher.traj_view).state_dict())

num_iter = (len(stores["train"]) + batch_size - 1) // batch_size
mec_loss = MEC(
    mamba_model.output_size,
    1,  # stage-2 epoch count (pretrain.num_epoch_2, reduced for the page)
    num_iter,
    batch_size,
    hidden_size=256,
    n=5,
    warmup_epoch=1,  # the lamda schedule pre-allocates the warmup inside the stage-2 budget
    eps=512,
).to(device)
optimizer = torch.optim.Adam(list(mamba_model.parameters()) + list(mec_loss.parameters()), lr=1e-4)  # pretrain.lr_2


def union_collate(idxs):
    idxs = np.asarray(idxs, dtype=np.int64)
    batch_points, batch_lens = stores["train"].batch(idxs)
    return (batch_points, batch_lens), teacher_embeds[torch.from_numpy(idxs)]


from torch.utils.data import DataLoader

loader = DataLoader(range(len(stores["train"])), batch_size=batch_size, shuffle=True, collate_fn=union_collate, num_workers=0)
mamba_model.train()
losses, ratios = [], []
for it, ((batch_points, batch_lens), teacher_h) in enumerate(loader):
    optimizer.zero_grad()
    loss, kept_lens, _ = mamba_model.loss(
        batch_points.to(device), batch_lens.to(device), teacher_h.to(device), 0.5, mec_loss, it
    )
    loss.backward()
    optimizer.step()
    losses.append(loss.item())
    ratios.append((kept_lens.cpu() / batch_lens.cpu()).mean().item())
print(
    f"stage 2 (MEC distillation): avg loss {np.mean(losses):.5f}, "
    f"avg compressed ratio {np.mean(ratios) * 100:.3f}%"
)
```

### Fine-tuning and testing the destination predictor

The downstream task drops the last `pred_len = 5` trajectory points from the input and predicts the road segment of the trip's final point (`pred_cols: ["road"]`, a 4315-way classification; the benchmark fine-tunes up to 20 epochs with patience 5 on validation acc@1 — the page runs two epochs):

```{code-cell} ipython3
from trajdl.metrics.classification import classification_metrics

PRED_LEN = 5


@torch.no_grad()
def test_model(eval_model, head, store, batch_size=16):
    eval_model.eval()
    head.eval()
    predictions, targets = [], []
    for batch_points, batch_lens, label in store.dp_dataloader(batch_size, shuffle=False, pred_len=PRED_LEN, num_workers=0):
        predictions.append(head(eval_model(batch_points.to(device), batch_lens.to(device))).cpu().numpy())
        targets.append(label.cpu().numpy())
    return np.concatenate(predictions, 0), np.concatenate(targets, 0)


optimizer = torch.optim.Adam(list(mamba_model.parameters()) + list(pred_head.parameters()), lr=1e-3)  # finetune.lr
for epoch_i in range(2):  # finetune.num_epoch, reduced for the page
    mamba_model.train()  # ft_encoder: true — the benchmark keeps both towers in train mode between validations
    pred_head.train()
    losses = []
    for batch_points, batch_lens, label in stores["train"].dp_dataloader(
        16, shuffle=True, pred_len=PRED_LEN, num_workers=0
    ):
        optimizer.zero_grad()
        loss = pred_head.loss(mamba_model(batch_points.to(device), batch_lens.to(device)), label.to(device))
        loss.backward()
        optimizer.step()
        losses.append(loss.item())
    predictions, targets = test_model(mamba_model, pred_head, stores["val"])
    print(
        f"finetune epoch {epoch_i + 1}: avg loss {np.mean(losses):.5f}, val "
        f"{classification_metrics(targets.squeeze(-1).astype(int), predictions)}"
    )

predictions, targets = test_model(mamba_model, pred_head, stores["test"])
print("test:", classification_metrics(targets.squeeze(-1).astype(int), predictions))
```

### Inference

The student encoder's forward pass is the embedding entry point: given a padded batch and the valid lengths it returns one 256-dimensional trajectory embedding per row (the mask generator compresses the visible points on the fly). The validation split serves as the inference corpus here, and the pairwise similarity check works on the embeddings:

```{code-cell} ipython3
from sklearn.metrics.pairwise import euclidean_distances

mamba_model.eval()
chunks = []
with torch.no_grad():
    for batch_points, batch_lens in stores["test"].pretrain_dataloader(16, shuffle=False, num_workers=0):
        chunks.append(mamba_model(batch_points.to(device), batch_lens.to(device)).cpu().numpy())
test_embeddings = np.concatenate(chunks, 0)
print("trajectory embeddings:", test_embeddings.shape)
euclidean_distances(test_embeddings[:4], test_embeddings[4:8])
```

```{note}
1. One-pass training on the demo corpus only demonstrates the execution flow — the losses, the compressed ratio, and the acc@1 / acc@5 figures are meaningless at this scale (the demo also substitutes uncompressed trips for the authors' compressed keep-0/keep-5 corpora, so its destination-prediction input distribution differs from the benchmark's).
2. For the full reproduction — the authors' compressed corpora staged through `preprocessing.sh`, the 5+5-epoch two-stage pre-training, and the fine-tuning with patience-5 early stopping plus the optional similar-trajectory retrieval stage — follow `scripts/benchmark/trajmamba/README.md` (one command: `CITY=chengdu AUTHOR_PROCESSED_DIR=/path/to/processed_data DATA_DIR=/path/out bash scripts/benchmark/trajmamba/run.sh`); the number basis is documented in [TrajMamba](../available_algorithms/trajmamba.md) and in the [Evaluation](../evaluation/index.md) chapter.
```

```{tip}
1. Introduced how to use the `TrajDL` `API` to derive the authors' point-level feature layout from the hub-cached UniTE Chengdu trips table and materialize the `TripColumnarStore` columnar splits with the road-segment adjacency for TrajMamba.
2. Ran TrajMamba's two-stage distillation pre-training (TrajClip teacher, MEC student), the destination-prediction fine-tuning and testing, and the trajectory-embedding inference on top of `TrajDL`.
```
