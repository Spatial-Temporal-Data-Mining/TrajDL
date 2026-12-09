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

# TransferTraj

In this document, we will implement the TransferTraj algorithm with `TrajDL` and run its signature experiment — a cross-region transfer from Chengdu to Xi'an. TransferTraj pre-trains a vehicle-trajectory encoder once on one region and transfers it to other regions and other tasks without retraining: the learned weights are region-agnostic (coordinates enter relative to the trajectory's first point, TRIE rotates attention by relative offsets, SC-MoE routes by the local spatial context), while everything region-specific sits in the POI / road-network embedding assets. We introduce the following content in code form:

* Loading and preprocessing the Chengdu and Xi'an trajectory data (the benchmark's dual-carrier conversion, demo-capped)
* Building the per-region assets (POI / road embedding tables and UTM coordinates) and the pre-training data module
* Training and inference of the TransferTraj model: pre-training on Chengdu, then the chengdu -> xian region transfer — re-attaching the Xi'an assets to the trained encoder and running the four downstream tasks with a frozen encoder (the wo_finetune tier), plus trajectory-embedding inference

```{note}
The pipeline fact source is `scripts/benchmark/transfertraj/` (the self-contained reproduction ledger): the corpus is the UniTE-published chengdu/xian datasets (hub cache), the input branch is fixed to `road`, and the released evaluation tier is the four downstream tasks (`classification` / `destination` / `tte` / `search`) probed over a frozen encoder (wo_finetune). The paper's zero-shot region-transfer axis is what this page demonstrates: the full ledger pre-trains and evaluates each city on its own corpus, whereas here the encoder is pre-trained on chengdu only, the four region-asset buffers (POI/road embeddings and their UTM coordinates) of the checkpoint are re-attached to the destination region's assets — the same handover the authors' code performs through `load_transfer_feature` after loading weights — and the downstream probes are trained on xian data. The POI/road embedding assets are upstream released artifacts, referenced by size/shape only, never as raw vectors. The page additionally reports the same-region chengdu reference under the identical protocol. The paper-protocol numbers and their basis are documented in [TransferTraj](../available_algorithms/transfertraj.md) and in the [Evaluation](../evaluation/index.md) chapter.
```

## Loading and preprocessing the Chengdu and Xi'an trajectory data

The [UniTE Chengdu and Xi'an datasets](../data/open_source_dataset.md) are road-network-matched vehicle trajectory datasets; the `trips` table stores one row per trip with list columns `seq` ([lon, lat] pairs), `time`, `road` and `road_prop`, while `trip_info` stores one row per trip (departure/arrival time, length in km, driver). The demo explodes the trip lists to point grain and assigns a within-trip `seq_i`. Here we load both cities with `TrajDL`'s `UniteChengduDataset` / `UniteXianDataset` interfaces.

```{code-cell} ipython3
import numpy as np
import polars as pl
import pyarrow as pa
import pyarrow.parquet as pq
from trajdl import CoordinateSystem, LocSeq, Trajectory
from trajdl.datasets import LocSeqDataset, TrajectoryDataset
from trajdl.datasets.open_source.conf import (
    UniteChengduDataset,
    UniteChengduEmbeddingDataset,
    UniteXianDataset,
    UniteXianEmbeddingDataset,
)

city_datasets = {"chengdu": UniteChengduDataset(), "xian": UniteXianDataset()}
embedding_datasets = {
    "chengdu": UniteChengduEmbeddingDataset(),
    "xian": UniteXianEmbeddingDataset(),
}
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


TRIP_BUDGET = 6000  # trip_info head taken before the row-order 8:1:1 split
raw_trips = {city: ds.load(table="trips", return_as="pl") for city, ds in city_datasets.items()}
trip_info = {city: ds.load(table="trip_info", return_as="pl") for city, ds in city_datasets.items()}
# Cap the demo pool before exploding the list columns; the full trips tables
# carry ~140k trips / millions of points per city.
trips = {
    city: explode_trips(
        raw_trips[city].filter(
            pl.col("trip").is_in(trip_info[city].head(TRIP_BUDGET)["trip"].to_list())
        )
    )
    for city in city_datasets
}
print({city: (len(trips[city]), len(trip_info[city])) for city in trips})
trips["chengdu"].head(5)
```

The benchmark preprocessing (`scripts/benchmark/common/scripts/samples.py`, the shared implementation the transfertraj `preprocessing.sh` calls) keeps every raw point the reference pipeline keeps (same-second duplicates included, in stored `(trip, seq_i)` order), splits `trip_info` by row order 8:1:1 (train/valid/test in departure order), and keeps only trips with no NaN in any point row and a point count in [6, 120]. The demo additionally truncates `trip_info` to its first rows before the split and caps each split (train <= 2000, valid/test <= 500 per region) — the demo-surface analog of the benchmark's `USE_SMALL_DATASET` knob — so the whole page executes inside a documentation build; its simplified cell below also drops same-second duplicate points, which the benchmark does not, applies the [6, 120] filter to the post-dedup point count rather than the raw count, and builds per-row `Trajectory`/`LocSeq` objects, whereas the benchmark builds whole splits with `TrajectoryDataset.init_from_points` and `locate_dataset`. Each retained trip is written as two row-aligned carriers plus the label sidecar, mirroring the ledger's dual-carrier layout: `trajectory.parquet` (GPS + per-point unix timestamps, the pre-training input) and `locseq.parquet` (road-segment token sequences, the downstream-task carrier), with `feature_table.parquet` carrying the task labels (`driver`, `travel_time_minutes`, `dest_road`, ...).

```{code-cell} ipython3
from pathlib import Path

MIN_TRIP_LEN, MAX_TRIP_LEN = 6, 120
NUM_TRAIN, NUM_VAL, NUM_TEST = 2000, 500, 500
demo_dir = Path("output/transfertraj_demo")


def ts_seconds(s):
    # pl.Datetime -> unix seconds with explicit unit handling (no py tz involved)
    return s.dt.epoch(time_unit="s").cast(pl.Int64).to_numpy()


def build_city_splits(city):
    df = trips[city]
    ts_all, trip_all = ts_seconds(df["time"]), df["trip"].to_numpy()
    keep = np.ones(len(df), dtype=bool)
    keep[1:] = (ts_all[1:] > ts_all[:-1]) | (trip_all[1:] != trip_all[:-1])
    df = df.filter(pl.Series(keep))

    info = trip_info[city].head(TRIP_BUDGET)
    ids = info["trip"].to_numpy()
    df = df.filter(pl.col("trip").is_in(ids))
    grouped = {trip: g.sort("seq_i") for (trip,), g in df.group_by("trip", maintain_order=True)}
    nan_trips = set()
    for col in df.columns:
        if df[col].null_count():
            nan_trips.update(df.filter(pl.col(col).is_null())["trip"].to_list())

    n = info.height
    split_ids = {
        "train": ids[: int(n * 0.8)],
        "valid": ids[int(n * 0.8) : int(n * 0.8) + int(n * 0.1)],
        "test": ids[int(n * 0.8) + int(n * 0.1) :],
    }
    caps = {"train": NUM_TRAIN, "valid": NUM_VAL, "test": NUM_TEST}
    counts = df["trip"].value_counts()
    counts_all = dict(zip(counts["trip"].to_list(), counts["count"].to_list()))
    for split, trip_ids in split_ids.items():
        kept = [
            t
            for t in trip_ids
            if t in counts_all
            and MIN_TRIP_LEN <= counts_all[t] <= MAX_TRIP_LEN
            and t not in nan_trips
        ][: caps[split]]
        info_sub = info.filter(pl.col("trip").is_in(list(kept)))
        trajs, locseqs, feature_rows = [], [], []
        for row in info_sub.iter_rows(named=True):
            df_trip = grouped[row["trip"]]
            ts_seq = ts_seconds(df_trip["time"]).astype(np.int64)
            lng_lat = df_trip.select(["lng", "lat"]).to_numpy().astype(np.float64)
            traj = Trajectory.from_numpy(lng_lat, CoordinateSystem.Wgs84, entity_id=str(row["driver"]))
            traj.start_ts = int(ts_seq[0])
            traj.ts_seq = ts_seq.tolist()
            trajs.append(traj)
            locseqs.append(
                LocSeq.from_list(seq=[str(int(r)) for r in df_trip["road"].to_numpy()], ts_seq=ts_seq.tolist())
            )
            feature_rows.append(
                {
                    "driver": int(row["driver"]),
                    "travel_time_minutes": (row["end"] - row["start"]).total_seconds() / 60.0,
                    "dest_road": int(df_trip["road"][-1]),
                    "dest_lng": float(lng_lat[-1, 0]),
                    "dest_lat": float(lng_lat[-1, 1]),
                    "trip_length_km": float(row["length"]),
                }
            )
        split_dir = demo_dir / city / split
        split_dir.mkdir(parents=True, exist_ok=True)
        TrajectoryDataset.init_from_seqs(trajs).save(split_dir / "trajectory.parquet", force=True)
        LocSeqDataset.init_from_seqs(locseqs).save(split_dir / "locseq.parquet", force=True)
        pq.write_table(pa.Table.from_pylist(feature_rows), split_dir / "feature_table.parquet")
        print(f"{city} {split}: {len(trajs)} trips (kept of {len(trip_ids)})")


for city in ("chengdu", "xian"):
    build_city_splits(city)
```

## Building the region assets and the pre-training data module

TransferTraj consumes two per-region assets: the POI and road-segment embedding tables (64-dimensional text embeddings released with the city corpus, sorted by id to align with the `pois` / `road_info` tables row by row) and their GPS-to-UTM coordinates (zone 48 for chengdu, zone 49 for xian). The cell below mirrors the ledger's asset materialization (`python -m trajdl.datasets.open_source.transfertraj_assets`, driven by `pretrain.sh`) with the public API: it materializes the four `.npy` files and the `config.json` sidecar under `output/transfertraj_demo/<city>/transfertraj/` and prints only row counts and shapes — the embedding values themselves are upstream released content and are never displayed.

```{code-cell} ipython3
import json

from trajdl.utils.geo import coord_transform_GPS_UTM

UTM_ZONES = {"chengdu": 48, "xian": 49}


def build_city_assets(city):
    ds = city_datasets[city]
    pois = ds.load(table="pois", return_as="pl")
    road_info = ds.load(table="road_info", return_as="pl")
    embed_ds = embedding_datasets[city]
    poi_embed = embed_ds.load(table="poi_embed", return_as="pl").sort("id")["embed"].to_numpy().astype(np.float32)
    road_embed = embed_ds.load(table="road_embed", return_as="pl").sort("id")["embed"].to_numpy().astype(np.float32)
    assert len(poi_embed) == len(pois), f"poi embed/coords row count mismatch: {len(poi_embed)} vs {len(pois)}"
    assert len(road_embed) == len(road_info), f"road embed/coords row count mismatch: {len(road_embed)} vs {len(road_info)}"
    zone = UTM_ZONES[city]
    poi_coors = coord_transform_GPS_UTM(pois.select(["lng", "lat"]).to_numpy().astype(np.float64).copy(), zone).astype(np.float32)
    road_coors = coord_transform_GPS_UTM(road_info.select(["road_lng", "road_lat"]).to_numpy().astype(np.float64).copy(), zone).astype(np.float32)
    assets_dir = demo_dir / city / "transfertraj"
    assets_dir.mkdir(parents=True, exist_ok=True)
    for name, array in [("poi_embed", poi_embed), ("poi_coors", poi_coors), ("road_embed", road_embed), ("road_coors", road_coors)]:
        np.save(assets_dir / f"{name}.npy", array)
    (assets_dir / "config.json").write_text(
        json.dumps({"city": city, "utm_zone": zone, "n_poi": len(poi_coors), "n_road": len(road_coors), "embed_dim": int(poi_embed.shape[1])}, indent=2)
    )
    print(f"{city} assets (zone {zone}): poi_embed {poi_embed.shape}, road_embed {road_embed.shape}, poi_coors {poi_coors.shape}, road_coors {road_coors.shape}")


for city in ("chengdu", "xian"):
    build_city_assets(city)
```

The pre-training model and data module take the values of `scripts/benchmark/transfertraj/configs/chengdu_transfertraj_pretrain.yaml` (only the epoch count is reduced for the page): span masking with `span_div_ratio=0.2` / `span_mask_ratio=0.4` plus scattered modality masking at `feature_mask_prob=0.2`, UTM zone 48 for the chengdu corpus, and batch size 5 — the authors' full-run value, a hard GPU-memory bound from the (B, T, N_poi) distance matrices.

```{code-cell} ipython3
import lightning as L
from trajdl.algorithms.transfertraj import TransferTrajLightning
from trajdl.datasets.modules.transfertraj import TransferTrajDataModule

L.seed_everything(42)  # the config's seed_everything

chengdu_assets = demo_dir / "chengdu" / "transfertraj"
model = TransferTrajLightning(
    embed_size=64,
    d_model=128,
    rafee_layer=2,
    poi_dist=100.0,
    rn_dist=100.0,
    poi_embed_path=str(chengdu_assets / "poi_embed.npy"),
    poi_coors_path=str(chengdu_assets / "poi_coors.npy"),
    road_embed_path=str(chengdu_assets / "road_embed.npy"),
    road_coors_path=str(chengdu_assets / "road_coors.npy"),
    learning_rate=0.001,
)
dm = TransferTrajDataModule(
    span_div_ratio=0.2,
    span_mask_ratio=0.4,
    feature_mask_prob=0.2,
    utm_zone=48,
    train_ds_path=str(demo_dir / "chengdu" / "train" / "trajectory.parquet"),
    val_ds_path=str(demo_dir / "chengdu" / "valid" / "trajectory.parquet"),
    train_batch_size=5,
    val_batch_size=5,
    num_cpus=0,
)
print(f"trainable parameters: {sum(p.numel() for p in model.parameters()) / 1e6:.2f} M (the checkpoint additionally carries the frozen POI/road asset buffers)")
```

## Training and inference

### Pre-training on Chengdu

One `LightningCLI fit` equivalent on the chengdu corpus. The pre-training collate redraws the masked spans and masked modalities from the epoch RNG on every pass, so at this demo scale the epoch losses are run-health evidence, not effect numbers — the ledger pre-trains 30 epochs and picks the best-train-loss checkpoint (`find_best_checkpoint` over the `ModelCheckpoint(monitor="train_loss")` outputs).

```{code-cell} ipython3
trainer = L.Trainer(
    max_epochs=2,  # the config's 30 epochs, reduced for the page
    precision="32-true",
    enable_progress_bar=False,
    enable_model_summary=False,
    logger=False,
    default_root_dir=str(demo_dir / "chengdu" / "pretrain"),
)
trainer.fit(model, dm)
print("epoch losses:", {k: float(v) for k, v in trainer.callback_metrics.items()})
ckpt_path = demo_dir / "chengdu" / "pretrain" / "transfertraj_demo.ckpt"
trainer.save_checkpoint(str(ckpt_path))
print(f"checkpoint saved: {ckpt_path.name} ({ckpt_path.stat().st_size / 1e6:.1f} MB)")
```

### Transferring the encoder from Chengdu to Xi'an

In the TrajDL port the POI/road embedding matrices and coordinates are registered buffers, so a checkpoint is self-contained for its training region. The region transfer therefore keeps every learned weight and re-attaches the destination region's assets: the trained state dict is loaded with the four asset buffers held out (`missing_keys` is asserted to be exactly those buffers), while the freshly constructed encoder supplies the xian asset tensors — the same handover the authors' code performs by re-attaching region features after loading weights. This is sound because the learned part consumes the assets only through nearest-POI/road distance neighborhoods and per-point mean pooling, and consumes positions only as offsets relative to the first point — no region identifier ever enters the computation.

```{code-cell} ipython3
import torch
from trajdl.algorithms.transfertraj import TransferTraj, use_math_sdp

use_math_sdp()  # the source main.py SDP backend choice, kept identical on the port side
device = "cuda" if torch.cuda.is_available() else "cpu"
ASSET_BUFFERS = ("poi_embed_mat", "poi_coors", "road_embed_mat", "road_coors")
ckpt = torch.load(str(ckpt_path), map_location="cpu", weights_only=False)
hparams = ckpt["hyper_parameters"]


def build_encoder(city):
    """Trained weights + the region's asset buffers (the ledger's TransferTrajEncoder construction basis)."""
    assets = demo_dir / city / "transfertraj"
    encoder = TransferTraj(
        embed_size=hparams["embed_size"],
        d_model=hparams["d_model"],
        rafee_layer=hparams["rafee_layer"],
        poi_dist=hparams["poi_dist"],
        rn_dist=hparams["rn_dist"],
        poi_embed=np.load(assets / "poi_embed.npy"),
        poi_coors=np.load(assets / "poi_coors.npy"),
        road_embed=np.load(assets / "road_embed.npy"),
        road_coors=np.load(assets / "road_coors.npy"),
    )
    state_dict = {
        k[len("model.") :]: v
        for k, v in ckpt["state_dict"].items()
        if k.startswith("model.") and k[len("model.") :] not in ASSET_BUFFERS
    }
    missing, unexpected = encoder.load_state_dict(state_dict, strict=False)
    assert sorted(missing) == sorted(ASSET_BUFFERS) and not unexpected
    return encoder.to(device).eval(), json.loads((assets / "config.json").read_text())["utm_zone"]


def encode_trajectories(encoder, coords_list, ts_list, utm_zone, chunk_size=64):
    """Trajectory embeddings of ragged GPS inputs (the ledger's TransferTrajEncoder basis:
    GPS -> UTM, four-channel prompt relative to the first point, last-valid-hidden pooling;
    chunk 64 bounds the (B, T, N_poi) distance-matrix memory)."""
    from trajdl.algorithms.transfertraj.point_state import PointState
    from trajdl.utils.geo import coord_transform_GPS_UTM

    outs = []
    for start in range(0, len(coords_list), chunk_size):
        utms = [
            coord_transform_GPS_UTM(np.asarray(c, dtype=np.float64).copy(), utm_zone)
            for c in coords_list[start : start + chunk_size]
        ]
        tss = [np.asarray(ts, dtype=np.float64) for ts in ts_list[start : start + chunk_size]]
        lengths = [u.shape[0] for u in utms]
        batch, max_len = len(utms), max(lengths)
        inp = np.zeros((batch, max_len, 4, 2), dtype=np.float64)
        inp[:, :, :, 1] = PointState.PAD
        for i, (utm, ts) in enumerate(zip(utms, tss)):
            rel = utm - utm[0:1]
            inp[i, : utm.shape[0], 0, 0] = rel[:, 0]
            inp[i, : utm.shape[0], 1, 0] = rel[:, 1]
            inp[i, : utm.shape[0], 2, 0] = ts
            inp[i, : utm.shape[0], 3, 0] = ts - ts[0]
            inp[i, : utm.shape[0], :, 1] = PointState.KNOWN
        positions = torch.zeros(batch, max_len, dtype=torch.long)
        for i, length in enumerate(lengths):
            positions[i, :length] = torch.arange(length)
        with torch.no_grad():
            _, mem_seq = encoder(
                torch.from_numpy(inp).float().to(device),
                positions.to(device),
                torch.from_numpy(np.stack([u[0] for u in utms])).float().to(device),
            )
        idx = torch.arange(batch, device=device)
        outs.append(mem_seq[idx, torch.tensor(lengths, device=device) - 1])
    return torch.cat(outs).cpu().numpy().astype(np.float32)


chengdu_encoder, _ = build_encoder("chengdu")  # same-region reference
xian_encoder, xian_zone = build_encoder("xian")  # the chengdu -> xian transfer
print(f"asset buffers re-attached per region: {sorted(ASSET_BUFFERS)}; xian UTM zone: {xian_zone}")
```

### Downstream evaluation of the transferred encoder (wo_finetune)

The evaluation mirrors the ledger's `eval.sh` loop over the four UniTE tasks with the framework's public task layer (`trajdl.evaluation`): `classification` (full trajectory, driver label), `destination` (input cut by the last 5 points, last road-segment label) and `tte` (same cut, trip minutes) run a linear probe over frozen embeddings (the benchmark's probe settings), and `search` (the ksegsimidx query protocol, L2 hit@1) uses `RetrievalHead`. The chengdu rows are the same-region reference; the xian rows are the zero-shot region transfer — the encoder has never seen a xian trajectory.

```{code-cell} ipython3
from trajdl import evaluation as ev

PROBE_KWARGS = {"hidden_size": 256, "max_epochs": 10, "lr": 1e-3, "batch_size": 256}


def run_downstream_tasks(city, encoder, utm_zone):
    converted = demo_dir / city
    for task in ("destination", "tte", "classification"):
        train = ev.build_task_samples(task, converted / "train", branch="road")
        test = ev.build_task_samples(task, converted / "test", branch="road")
        train_batch = ev.samples_to_embedding_batch(train)
        test_batch = ev.samples_to_embedding_batch(test)
        x_train = encode_trajectories(encoder, train_batch.coords, train_batch.timestamps, utm_zone)
        x_test = encode_trajectories(encoder, test_batch.coords, test_batch.timestamps, utm_zone)
        if task == "tte":
            head = ev.ProbingHead("regression", device=device, **PROBE_KWARGS)
            head.fit(x_train, train.labels)
            print(f"[{city}] tte: {ev.regression_metrics(test.labels, head.scores(x_test))}")
        else:
            if task == "destination":
                y_train, y_test, num_classes = ev.factorize_label_symbols(train.label_symbols, test.label_symbols)
            else:
                y_train, y_test = train.labels, test.labels
                num_classes = int(max(y_train.max(), y_test.max())) + 1
            head = ev.ProbingHead("classification", num_classes=num_classes, device=device, **PROBE_KWARGS)
            head.fit(x_train, y_train)
            print(f"[{city}] {task}: {ev.classification_metrics(y_test, head.scores(x_test), ks=(1, 5, 10))}")
    try:
        batch, qry_idx, tgt_idx, neg_idx = ev.build_search_inputs(converted / "test", stat_split_dir=converted / "train", branch="road")
        emb = encode_trajectories(encoder, batch.coords, batch.timestamps, utm_zone)
        db = np.concatenate([emb[tgt_idx], emb[neg_idx]], axis=0)
        print(f"[{city}] search: {ev.RetrievalHead().evaluate(emb[qry_idx], db, np.arange(len(qry_idx)), ks=(1,), metric='l2')}")
    except ev.DegenerateCorpusError as exc:  # small-corpus skip declared by the benchmark convention
        print(f"[{city}] search SKIPPED (degenerate small corpus): {exc}")


print("== chengdu (same-region reference) ==")
run_downstream_tasks("chengdu", chengdu_encoder, UTM_ZONES["chengdu"])
print("== xian (zero-shot region transfer: chengdu -> xian) ==")
run_downstream_tasks("xian", xian_encoder, xian_zone)
```

### Inference

Encoding the transferred xian test split shows the final artifact — one 128-dimensional embedding per trajectory, produced by an encoder that never saw a xian trajectory during training and directly comparable with the chengdu embeddings under the shared weights:

```{code-cell} ipython3
xian_test = ev.build_task_samples("classification", demo_dir / "xian" / "test", branch="road")
xian_embeddings = encode_trajectories(xian_encoder, xian_test.coords, xian_test.ts_seqs, xian_zone)
print(f"xian test embeddings: {xian_embeddings.shape}")
torch.cdist(torch.from_numpy(xian_embeddings[:4]), torch.from_numpy(xian_embeddings[4:8])).numpy()
```

```{note}
1. Two-pass pre-training on a demo-capped corpus only demonstrates the execution flow — the losses and all acc@k / MAE / hit@1 figures above are meaningless at this scale (the driver-classification vocabulary alone has thousands of classes over 2000 training trips, so the linear probe cannot learn it in ten epochs). The SC-MoE router noise is active under eval (inherent to the source), so the embeddings depend on the kernel's RNG state, seeded above.
2. For the full reproduction — the full hub corpora, the 30-epoch pre-training per city, the best-train-loss checkpoint selection, and the two-tier (wo_finetune / full) four-task evaluation — follow `scripts/benchmark/transfertraj/README.md` (one command: `WORK_DIR=/path/to/workdir bash scripts/benchmark/transfertraj/run.sh`, city-switched with `CITY=chengdu|xian`); the number basis is documented in [TransferTraj](../available_algorithms/transfertraj.md) and in the [Evaluation](../evaluation/index.md) chapter.
```

```{tip}
1. Introduced how to use the `TrajDL` `API` to build the row-aligned dual-carrier splits and the POI/road asset buffers of two regions from the hub-cached UniTE corpora, and to transfer a pre-trained encoder across regions by re-attaching the destination region's asset buffers — no learned weight is touched.
2. Ran TransferTraj's pre-training, the zero-shot chengdu -> xian region transfer, the four-task frozen-encoder (wo_finetune) evaluation, and the cross-region trajectory-embedding inference on top of `TrajDL`.
```
