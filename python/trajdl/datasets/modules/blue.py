# Copyright 2026 All authors of TrajDL
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#    http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.

"""BLUE data module: per-point geometric features + multi-scale patches + equivalent collate.

Data protocol: the authors' traj.parquet is written
into an L2 TrajectoryDataset by the benchmark converter
(scripts/benchmark/blue/scripts/convert_to_arrow.py) (the base data split carries a
call_type/traj_id feature table, the retrieval trio carries no label); the
feature store is built from L2. Bit-for-bit aligned with the baseline
source preprocess.py/_get_features + datasets.py/collate_fn_* (parity is locked
by py_tests/algorithms/parity/test_blue_features_parity.py):
- per-point features (pyproj WGS84): fwd/bk dist (m), fwd/bk azimuth (deg), with 0 at the last/first point;
- multi-scale patching: round-3 consecutive dedup patches (s3); the s3 tokens are
  patched again at round 2 (s2); patch_len is a flat list, grouped per traj
  without crossing boundaries;
- collate: padded to max_len within the batch; x = [normalized lon/lat, fwd/bk
  dist (km), fwd/bk az (half circle)], time_x = 6-dimensional normalized time
  features; mask_y marks the valid points.
"""

from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import ClassVar

import numpy as np
import pyarrow as pa
import pyproj
import torch
from lightning import LightningDataModule
from torch.utils.data import DataLoader, Dataset

from ...common.samples import BluePretrainSample
from ..arrow import TrajectoryDataset
from ..arrow.convert import (
    arrow_column_to_matrix,
    list_child,
    list_offsets,
    matrix_to_arrow_column,
    primitive_to_numpy,
)

MAX_LEN = 256
TIME_OFFSET_FEATURES = 6


def time_features_norm(time_seq: np.ndarray) -> np.ndarray:
    """6-dimensional normalized time features (N, 6), matching the source time_features(freq='s').

    Epoch seconds are decomposed on the UTC calendar — the identical
    machine-timezone-independent semantics the pre-migration naive
    epoch-based datetime index had. The weekday component is Monday=0
    (weekday off-by-one guard: py_tests/algorithms/parity/
    test_blue_features_parity.py byte-compares time_fea against the
    authors' golden).
    """
    stamps = [datetime.fromtimestamp(ts, timezone.utc) for ts in time_seq]
    return np.vstack(
        [
            np.asarray([s.second for s in stamps]) / 59.0 - 0.5,
            np.asarray([s.minute for s in stamps]) / 59.0 - 0.5,
            np.asarray([s.hour for s in stamps]) / 23.0 - 0.5,
            np.asarray([s.weekday() for s in stamps]) / 6.0 - 0.5,
            (np.asarray([s.day for s in stamps]) - 1) / 30.0 - 0.5,
            (np.asarray([s.timetuple().tm_yday for s in stamps]) - 1) / 365.0 - 0.5,
        ]
    ).T.astype(np.float64)


def multi_scale_patches(gps: np.ndarray, scale: int):
    """round-scale consecutive-dedup patching: returns the deduplicated coordinates and each patch length."""
    rounded = np.round(gps, decimals=scale)
    diff_mask = np.any(rounded[1:] != rounded[:-1], axis=1)
    start_index = np.where(diff_mask)[0] + 1
    patch_lens = np.diff(np.concatenate(([0], start_index, [len(gps)])))
    unique_index = np.insert(diff_mask, 0, True)
    return rounded[unique_index], patch_lens


def build_blue_features(
    gps: np.ndarray, time_seq: np.ndarray, geodesic: pyproj.Geod
) -> dict[str, np.ndarray]:
    """Features of a single trajectory (input already truncated to MAX_LEN, length >= 1).

    Returns gps (N,2), fwd/bk_dist, fwd/bk_az (N,), time_fea (N,6),
    patch_len_s3, patch_len_s2 (flat int64), traj_len_s3 and traj_len_s2 (int).
    """
    n = len(gps)
    if n > 1:
        lons, lats = gps[:, 0], gps[:, 1]
        az1, az2, dist = geodesic.inv(lons[:-1], lats[:-1], lons[1:], lats[1:])
        fwd_dist = np.concatenate([dist, [0.0]])
        bk_dist = np.concatenate([[0.0], dist])
        fwd_az = np.concatenate([az1, [0.0]])
        bk_az = np.concatenate([[0.0], az2])
    else:
        fwd_dist = bk_dist = fwd_az = bk_az = np.zeros(n)

    _, patch_len_s3 = multi_scale_patches(gps, scale=3)
    gps_s3, _ = multi_scale_patches(gps, scale=3)
    _, patch_len_s2 = multi_scale_patches(gps_s3, scale=2)

    return dict(
        gps=gps,
        fwd_dist=fwd_dist,
        bk_dist=bk_dist,
        fwd_az=fwd_az,
        bk_az=bk_az,
        time_fea=time_features_norm(time_seq),
        patch_len_s3=patch_len_s3.astype(np.int64),
        patch_len_s2=patch_len_s2.astype(np.int64),
        traj_len_s3=np.int64(len(patch_len_s3)),
        traj_len_s2=np.int64(len(patch_len_s2)),
    )


@dataclass
class BlueFeatureStore:
    """Columnar store of trajectory features: one row per trajectory, variable-length columns kept as offsets + flat arrays."""

    gps_flat: np.ndarray  # (P, 2) float64
    fwd_dist: np.ndarray  # (P,) float64
    bk_dist: np.ndarray
    fwd_az: np.ndarray
    bk_az: np.ndarray
    time_fea_flat: np.ndarray  # (P, 6) float64
    offsets: np.ndarray  # (N+1,) int64
    patch_len_s3: np.ndarray  # (P3,) int64 flat
    traj_len_s3: np.ndarray  # (N,) int64
    patch_len_s2: np.ndarray  # (P2,) int64 flat
    traj_len_s2: np.ndarray  # (N,) int64
    labels: np.ndarray  # (N,) int64，-1 = 无标签

    def __len__(self) -> int:
        return len(self.offsets) - 1

    def __getitem__(self, idx: int) -> dict[str, np.ndarray]:
        s, e = self.offsets[idx], self.offsets[idx + 1]
        s3, e3 = int(self.traj_len_s3[:idx].sum()), int(
            self.traj_len_s3[: idx + 1].sum()
        )
        s2, e2 = int(self.traj_len_s2[:idx].sum()), int(
            self.traj_len_s2[: idx + 1].sum()
        )
        return dict(
            gps=self.gps_flat[s:e],
            fwd_dist=self.fwd_dist[s:e],
            bk_dist=self.bk_dist[s:e],
            fwd_az=self.fwd_az[s:e],
            bk_az=self.bk_az[s:e],
            time_fea=self.time_fea_flat[s:e],
            patch_len_s3=self.patch_len_s3[s3:e3],
            patch_len_s2=self.patch_len_s2[s2:e2],
            traj_len_s3=self.traj_len_s3[idx],
            traj_len_s2=self.traj_len_s2[idx],
            label=int(self.labels[idx]),
        )

    def save(self, path: Path) -> None:
        """Persisted as Arrow IPC: one row per traj, point-level flat arrays carried by large_list columns.

        The values buffer of large_list is shared zero-copy with the source
        numpy arrays; gps/time_fea express their (P, W) matrices with an inner
        fixed_size_list; the grouping of patch_len_s3/s2 differs from the point
        offsets (accumulated by traj_len), so each keeps its own offsets.
        """
        path = Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)

        def _grouped(values: np.ndarray, lens: np.ndarray) -> pa.LargeListArray:
            offs = np.zeros(len(lens) + 1, dtype=np.int64)
            np.cumsum(lens, out=offs[1:])
            return pa.LargeListArray.from_arrays(offs, pa.array(values))

        schema = pa.schema(
            [
                ("gps", pa.large_list(pa.list_(pa.float64(), 2))),
                ("fwd_dist", pa.large_list(pa.float64())),
                ("bk_dist", pa.large_list(pa.float64())),
                ("fwd_az", pa.large_list(pa.float64())),
                ("bk_az", pa.large_list(pa.float64())),
                (
                    "time_fea",
                    pa.large_list(pa.list_(pa.float64(), TIME_OFFSET_FEATURES)),
                ),
                ("patch_len_s3", pa.large_list(pa.int64())),
                ("patch_len_s2", pa.large_list(pa.int64())),
                ("traj_len_s3", pa.int64()),
                ("traj_len_s2", pa.int64()),
                ("labels", pa.int64()),
            ]
        )
        point_lens = self.offsets[1:] - self.offsets[:-1]
        batch = pa.record_batch(
            [
                pa.LargeListArray.from_arrays(
                    self.offsets, matrix_to_arrow_column(self.gps_flat)
                ),
                _grouped(self.fwd_dist, point_lens),
                _grouped(self.bk_dist, point_lens),
                _grouped(self.fwd_az, point_lens),
                _grouped(self.bk_az, point_lens),
                pa.LargeListArray.from_arrays(
                    self.offsets, matrix_to_arrow_column(self.time_fea_flat)
                ),
                _grouped(self.patch_len_s3, self.traj_len_s3),
                _grouped(self.patch_len_s2, self.traj_len_s2),
                pa.array(self.traj_len_s3),
                pa.array(self.traj_len_s2),
                pa.array(self.labels),
            ],
            schema=schema,
        )
        with pa.OSFile(str(path), "wb") as sink:
            with pa.ipc.new_file(sink, schema) as writer:
                writer.write_batch(batch)

    @classmethod
    def load(cls, path: Path) -> "BlueFeatureStore":
        with pa.memory_map(str(path), "rb") as source:
            table = pa.ipc.open_file(source).read_all()

        def _flat(name: str, width: int) -> np.ndarray:
            return arrow_column_to_matrix(list_child(table[name]))

        return cls(
            gps_flat=_flat("gps", 2),
            fwd_dist=primitive_to_numpy(list_child(table["fwd_dist"])),
            bk_dist=primitive_to_numpy(list_child(table["bk_dist"])),
            fwd_az=primitive_to_numpy(list_child(table["fwd_az"])),
            bk_az=primitive_to_numpy(list_child(table["bk_az"])),
            time_fea_flat=_flat("time_fea", TIME_OFFSET_FEATURES),
            offsets=list_offsets(table["gps"]),
            patch_len_s3=primitive_to_numpy(list_child(table["patch_len_s3"])),
            patch_len_s2=primitive_to_numpy(list_child(table["patch_len_s2"])),
            traj_len_s3=primitive_to_numpy(table["traj_len_s3"]),
            traj_len_s2=primitive_to_numpy(table["traj_len_s2"]),
            labels=primitive_to_numpy(table["labels"]),
        )

    @classmethod
    def from_l2(cls, ds, with_labels: bool = True) -> "BlueFeatureStore":
        """Build the feature store from an L2 TrajectoryDataset (row order = L2 row order).

        Equivalent to the source _get_features: truncate to MAX_LEN first, then
        per-point features + multi-scale patches; the similarity retrieval trio has
        no class semantics, so the label is filled with -1 when with_labels=False
        or when there is no call_type column. Features align bit-for-bit with the
        source; parity is locked by
        py_tests/algorithms/parity/test_blue_features_parity.py.
        """
        geodesic = pyproj.Geod(ellps="WGS84")

        if with_labels and "call_type" in ds.feature_names:
            labels = primitive_to_numpy(ds.get_feature_column("call_type")).astype(
                np.int64, copy=False
            )
        else:
            labels = np.full(len(ds), -1, dtype=np.int64)

        gps_chunks, fea_chunks, offs = [], [], [0]
        fwd_chunks, bk_chunks, faz_chunks, baz_chunks = [], [], [], []
        p3, tl3, p2, tl2 = [], [], [], []

        for i in range(len(ds)):
            view = ds.get_view(i)
            gps = np.asarray(view.seq, dtype=np.float64)[:MAX_LEN]
            ts = np.asarray(view.ts_seq, dtype=np.int64)[:MAX_LEN]
            f = build_blue_features(gps, ts, geodesic)
            gps_chunks.append(f["gps"])
            fea_chunks.append(f["time_fea"])
            fwd_chunks.append(f["fwd_dist"])
            bk_chunks.append(f["bk_dist"])
            faz_chunks.append(f["fwd_az"])
            baz_chunks.append(f["bk_az"])
            offs.append(offs[-1] + len(gps))
            p3.append(f["patch_len_s3"])
            tl3.append(f["traj_len_s3"])
            p2.append(f["patch_len_s2"])
            tl2.append(f["traj_len_s2"])

        return cls(
            gps_flat=np.concatenate(gps_chunks, axis=0),
            fwd_dist=np.concatenate(fwd_chunks),
            bk_dist=np.concatenate(bk_chunks),
            fwd_az=np.concatenate(faz_chunks),
            bk_az=np.concatenate(baz_chunks),
            time_fea_flat=np.concatenate(fea_chunks, axis=0),
            offsets=np.array(offs, dtype=np.int64),
            patch_len_s3=np.concatenate(p3) if p3 else np.zeros(0, np.int64),
            traj_len_s3=np.array(tl3, dtype=np.int64),
            patch_len_s2=np.concatenate(p2) if p2 else np.zeros(0, np.int64),
            traj_len_s2=np.array(tl2, dtype=np.int64),
            labels=labels,
        )


def blue_collate(batch: list[dict], mbr: dict[str, float], with_label: bool = False):
    """Batching equivalent to the source collate_fn_pretrain/inference/cls.

    x = [normalized lon/lat, fwd_dist/1e3, bk_dist/1e3, fwd_az/180, bk_az/180].
    """
    b = len(batch)
    lens = np.array([len(item["gps"]) for item in batch])
    max_len = int(lens.max())

    traj_x = torch.zeros((b, max_len, 6), dtype=torch.float32)
    mask_y = torch.zeros((b, max_len), dtype=torch.float32)
    time_x = torch.zeros((b, max_len, TIME_OFFSET_FEATURES), dtype=torch.float32)
    # Hot path: the per-row patch-length views are copied
    # straight into flat columnar buffers (single int64 copy per batch)
    # instead of being exploded into Python ints via .tolist().
    total_s3 = int(sum(len(item["patch_len_s3"]) for item in batch))
    total_s2 = int(sum(len(item["patch_len_s2"]) for item in batch))
    patch_s3 = np.empty(total_s3, dtype=np.int64)
    patch_s2 = np.empty(total_s2, dtype=np.int64)
    cur_s3 = cur_s2 = 0

    lon_span = mbr["max_lon"] - mbr["min_lon"]
    lat_span = mbr["max_lat"] - mbr["min_lat"]

    for k, item in enumerate(batch):
        n = lens[k]
        gps = torch.as_tensor(item["gps"], dtype=torch.float32).clone()
        gps[:, 0] = (gps[:, 0] - mbr["min_lon"]) / lon_span
        gps[:, 1] = (gps[:, 1] - mbr["min_lat"]) / lat_span
        feats = torch.stack(
            [
                gps[:, 0],
                gps[:, 1],
                torch.as_tensor(item["fwd_dist"], dtype=torch.float32) / 1000,
                torch.as_tensor(item["bk_dist"], dtype=torch.float32) / 1000,
                torch.as_tensor(item["fwd_az"], dtype=torch.float32) / 180,
                torch.as_tensor(item["bk_az"], dtype=torch.float32) / 180,
            ],
            dim=1,
        )
        traj_x[k, :n] = feats
        mask_y[k, :n] = 1.0
        time_x[k, :n] = torch.as_tensor(item["time_fea"], dtype=torch.float32)
        patch_s3[cur_s3 : cur_s3 + len(item["patch_len_s3"])] = item["patch_len_s3"]
        cur_s3 += len(item["patch_len_s3"])
        patch_s2[cur_s2 : cur_s2 + len(item["patch_len_s2"])] = item["patch_len_s2"]
        cur_s2 += len(item["patch_len_s2"])

    data = dict(
        x=traj_x,
        mask_y=mask_y,
        time_x=time_x,
        traj_len_s5=torch.as_tensor(lens, dtype=torch.long),
        patch_len_s3=torch.as_tensor(patch_s3, dtype=torch.long),
        traj_len_s3=torch.as_tensor(
            [int(i["traj_len_s3"]) for i in batch], dtype=torch.long
        ),
        patch_len_s2=torch.as_tensor(patch_s2, dtype=torch.long),
        traj_len_s2=torch.as_tensor(
            [int(i["traj_len_s2"]) for i in batch], dtype=torch.long
        ),
    )
    if with_label:
        return data, torch.as_tensor([i["label"] for i in batch], dtype=torch.long)
    return data


@dataclass
class BlueDataConfig:
    data_dir: Path  # 含 *_arrow/（L2 目录）+ index.npy（或检索三件套）
    mbr: dict[str, float]
    batch_size: int = 256
    num_workers: int = 8
    cache_dir: Path = None  # 特征存储缓存目录（默认 data_dir/.blue_cache）
    with_label: bool = False  # True 时 collate 返回 (data, labels)（分类下游）


class BlueDataModule(LightningDataModule):
    """BLUE pre-training/classification data module (split fixed by index.npy, the same partition as the anchor).

    Constructor arguments map one-to-one onto the BlueDataConfig fields (the flat
    form keeps compatibility with LightningCLI's jsonargparse group mode; the
    dataclass is there for reuse on the script side).
    """

    path_params: ClassVar[tuple[str, ...]] = ("data_dir", "cache_dir")

    def __init__(
        self,
        data_dir: str | None = None,
        mbr: dict | None = None,
        batch_size: int = 256,
        num_workers: int = 8,
        cache_dir: str | None = None,
        with_label: bool = False,
    ):
        super().__init__()
        self.config = BlueDataConfig(
            data_dir=Path(data_dir) if data_dir is not None else None,
            mbr=mbr,
            batch_size=batch_size,
            num_workers=num_workers,
            cache_dir=Path(cache_dir) if cache_dir is not None else None,
            with_label=with_label,
        )

    def _base_store(self) -> BlueFeatureStore:
        """Feature store over the whole corpus (train/eval/test share one copy; index.npy only selects row subsets)."""
        cache = (
            self.config.cache_dir or Path(self.config.data_dir) / ".blue_cache"
        ) / "base.arrow"
        if cache.exists():
            return BlueFeatureStore.load(cache)
        ds = TrajectoryDataset.load(Path(self.config.data_dir) / "traj_arrow")
        store = BlueFeatureStore.from_l2(ds, with_labels=True)
        store.save(cache)
        return store

    def _load_index(self, name: str) -> np.ndarray:
        return np.load(Path(self.config.data_dir) / f"{name}_index.npy")

    def setup(self, stage: str | None = None) -> None:
        pass  # 惰性加载（_store 按需构建/读取缓存）

    def _collate(self, batch):
        out = blue_collate(batch, self.config.mbr, with_label=self.config.with_label)
        if self.config.with_label:
            return out  # (data, labels): classification batches stay plain
            # tuples; folding them into a Sample record is a deferred item
        return BluePretrainSample(**out)

    def train_dataloader(self) -> DataLoader:
        # 源码 pretrain/classification 的 train loader 均 drop_last=True
        return self._loader_by_index("train", shuffle=True, drop_last=True)

    def val_dataloader(self) -> DataLoader:
        return self._loader_by_index("eval", shuffle=False)

    def test_dataloader(self) -> DataLoader:
        return self._loader_by_index("test", shuffle=False)

    def _loader_by_index(
        self, name: str, shuffle: bool, drop_last: bool = False
    ) -> DataLoader:
        """Build the loader over the row subset given by index.npy (0-based row order, matching iloc in the source)."""
        store = self._base_store()
        idx = self._load_index(name)
        ds = BlueSubset(store, idx)
        return DataLoader(
            ds,
            batch_size=self.config.batch_size,
            shuffle=shuffle,
            num_workers=self.config.num_workers,
            collate_fn=self._collate,
            drop_last=drop_last,
            pin_memory=True,
        )

    def _similarity_loader(self, name: str, limit: int | None = None) -> DataLoader:
        cache = (
            self.config.cache_dir or Path(self.config.data_dir) / ".blue_cache"
        ) / f"sim_{name}.arrow"
        if cache.exists():
            store = BlueFeatureStore.load(cache)
        else:
            l2 = TrajectoryDataset.load(Path(self.config.data_dir) / f"{name}_arrow")
            store = BlueFeatureStore.from_l2(l2, with_labels=False)
            store.save(cache)
        idx = np.arange(len(store) if limit is None else min(limit, len(store)))
        ds = BlueSubset(store, idx)
        return DataLoader(
            ds,
            batch_size=self.config.batch_size,
            shuffle=False,
            num_workers=self.config.num_workers,
            collate_fn=self._collate,
            pin_memory=True,
        )

    def similarity_dataloaders(self):
        """Loaders for the retrieval trio (database/query_sim/query; label/query truncated to the first 1000 rows,
        matching [:1000] in the source).
        """
        return (
            self._similarity_loader("database_traj"),
            self._similarity_loader("query_sim_traj", 1000),
            self._similarity_loader("query_traj", 1000),
        )


class BlueSubset(Dataset):
    """Row-subset view of a BlueFeatureStore (the index.npy order is the data order)."""

    def __init__(self, store: BlueFeatureStore, index: np.ndarray):
        self.store = store
        self.index = np.asarray(index, dtype=np.int64)

    def __len__(self) -> int:
        return len(self.index)

    def __getitem__(self, i: int) -> dict:
        return self.store[int(self.index[i])]
