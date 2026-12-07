# Copyright 2024 All authors of TrajDL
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

# Provenance: attribution-only reimplementation of the TransferTraj pre-training
# data pipeline (https://github.com/wtl52656/TransferTraj, reference snapshot
# ``TransferTraj/data.py`` PretrainPadder); the upstream reference publishes no
# license, so no code is copied — the RNG call sequence and output numerics were
# aligned at the operator level and re-expressed independently; registered in NOTICE.

"""TransferTraj pre-training data module (an operator-level semantics-aligned port of
TransferTraj's source data.py PretrainPadder: the RNG call sequence and the output numbers
align bit-for-bit with the reference, expressions rewritten from the reference's operator
semantics — the upstream publishes no license, so no line is copied; verified by parity
unit tests).

The only difference from the source is the data carrier: the source passes a pd.DataFrame per
sample (GPS→UTM done once at Dataset init), while this port consumes the TrajectoryDataset produced
by the UniTE conversion (GPS + per-point unix ts) and materializes it in a single setup-pass via
:class:`TransferTrajFeatureStore` (L3, flat + offsets columnar, BlueFeatureStore pattern):
zero-copy flatten reads of Arrow columns + one pyproj transform over the whole corpus of GPS
points + vectorized four-channel construction (bit-for-bit identical to the per-sample
:func:`materialize_transfertraj_sample`), persistable through ``feature_store_dir`` for reuse
(preprocess once, share across a run series). What remains in the collate hot path is the per-sample
RNG mask (the np.random call sequence is aligned operation by operation with the source, locked by
parity unit tests; without an explicit seed it matches the source, reproducibility provided by the
LightningCLI seed_everything + worker seed chain) + flat batch-level vectorized assignment over
offsets + a single padding pass (bit-for-bit identical to the per-sample implementation).

Feature channel order (same as the source's ``[X_COL, Y_COL, T_COL, DT_COL]``):
0/1 = UTM coordinates relative to the first point, 2 = absolute epoch seconds, 3 = seconds offset
from the first point.
"""

import math
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pyarrow as pa
import torch
from torch.utils.data import DataLoader

from ...algorithms.transfertraj.model import S_COLS, T_COLS
from ...algorithms.transfertraj.point_state import (
    FEATURE_NULL,
    POSITION_PAD,
    PointState,
)
from ...common.samples import TransferTrajSample
from ...utils.geo import coord_transform_GPS_UTM
from .abstract import BaseTrajectoryDataModule


def materialize_transfertraj_sample(
    utm: np.ndarray, ts: np.ndarray
) -> tuple[np.ndarray, np.ndarray]:
    """Single-sample feature materialization: four-channel prompt relative to the first point (L, 4) + absolute first point (2,).

    Same semantics as the df construction in ``TransferTrajDataset.__getitem__``
    (X/Y = UTM relative to the first point, T = absolute epoch seconds, DT = seconds
    offset from the first point); no RNG, done once during setup.
    """
    rel = utm - utm[0:1]
    prompt = np.stack([rel[:, 0], rel[:, 1], ts, ts - ts[0]], axis=1)
    return prompt, utm[0]


@dataclass
class TransferTrajFeatureStore:
    """TransferTraj pre-training L3 feature store: flat + offsets columnar (BlueFeatureStore pattern).

    Row = trajectory. prompt_flat (P, 4) holds the four-channel features of the whole
    corpus contiguously, offsets (N+1,) separates the rows, first_point (N, 2) is the
    absolute UTM first point; ``__getitem__`` returns zero-copy slices (the collate is
    structurally the same as the per-sample list carrier). Forked workers share it
    zero-copy through COW.
    """

    prompt_flat: np.ndarray  # (P, 4) float64
    offsets: np.ndarray  # (N+1,) int64
    first_point: np.ndarray  # (N, 2) float64 绝对 UTM

    def __len__(self) -> int:
        return len(self.offsets) - 1

    def __getitem__(self, idx: int) -> tuple[np.ndarray, np.ndarray]:
        s, e = int(self.offsets[idx]), int(self.offsets[idx + 1])
        return self.prompt_flat[s:e], self.first_point[idx]

    def save(self, path: Path) -> None:
        """Persisted as Arrow IPC: one row per trajectory, prompt as a large_list column (point-level fsl<double>[4])."""
        path = Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)
        lens = np.diff(self.offsets)
        offs = np.zeros(len(lens) + 1, dtype=np.int64)
        np.cumsum(lens, out=offs[1:])
        schema = pa.schema(
            [
                ("prompt", pa.large_list(pa.list_(pa.float64(), 4))),
                ("first_point", pa.list_(pa.float64(), 2)),
            ]
        )
        prompt_col = pa.LargeListArray.from_arrays(
            offs,
            pa.FixedSizeListArray.from_arrays(
                pa.array(self.prompt_flat.reshape(-1)), 4
            ),
        )
        fp_col = pa.FixedSizeListArray.from_arrays(
            pa.array(self.first_point.reshape(-1)), 2
        )
        with pa.OSFile(str(path), "wb") as sink:
            with pa.ipc.new_file(sink, schema) as writer:
                writer.write_table(
                    pa.Table.from_arrays([prompt_col, fp_col], schema=schema)
                )

    @classmethod
    def load(cls, path: Path) -> "TransferTrajFeatureStore":
        # zero_copy_only=True is exact for this path, not optimistic: save()
        # is the file's only producer and writes null-free numpy-backed
        # columns, combine_chunks() re-bases slice offsets, and list offset
        # buffers carry no validity bitmap. A would-be copy here can only
        # mean a corrupted store, so fail loudly (zero-copy findings, P4
        # wave). The returned arrays are zero-copy views that pin the mmap'ed
        # Arrow buffers (valid past file close and even unlink); they are
        # shared read-only by design.
        with pa.memory_map(str(path), "rb") as source:
            table = pa.ipc.open_file(source).read_all()
        prompt_col = table.column("prompt").combine_chunks()
        fp_col = table.column("first_point").combine_chunks()
        lens = np.diff(prompt_col.offsets.to_numpy(zero_copy_only=True)).astype(
            np.int64
        )
        starts = np.zeros(len(lens) + 1, dtype=np.int64)
        np.cumsum(lens, out=starts[1:])
        prompt_flat = np.asarray(
            prompt_col.flatten().flatten().to_numpy(zero_copy_only=True),
            dtype=np.float64,
        ).reshape(-1, 4)
        first_point = np.asarray(
            fp_col.flatten().to_numpy(zero_copy_only=True), dtype=np.float64
        ).reshape(-1, 2)
        return cls(prompt_flat, starts, first_point)


def build_transfertraj_feature_store(ds, utm_zone: int) -> TransferTrajFeatureStore:
    """Single-pass materialization of the whole corpus: zero-copy Arrow column reads +
    one pyproj transform over all GPS points + vectorized four-channel construction
    (O(N_traj) pyproj calls → 1 call).

    Bit-for-bit identical to the per-sample :func:`materialize_transfertraj_sample` (neither
    the elementwise pyproj transform nor the first-point-relative construction carries
    cross-point state).
    """
    seq_col = ds.seq.combine_chunks()
    ts_col = ds.ts_seq.combine_chunks()
    if seq_col.null_count or ts_col.null_count:
        raise ValueError("TransferTraj feature store requires null-free seq/ts columns")
    # zero_copy_only=True matches that null-free contract exactly: the schema
    # is a fixed geometry layout (no dictionary variants), combine_chunks()
    # re-bases slice offsets, and list offset buffers carry no validity
    # bitmap. The only remaining way a copy could be requested is value-level
    # nulls inside a non-null list — data the old ``False`` silently laundered
    # into NaN, which must now fail loudly (zero-copy findings, P4 wave).
    lens = np.diff(seq_col.offsets.to_numpy(zero_copy_only=True)).astype(np.int64)
    starts = np.zeros(len(lens) + 1, dtype=np.int64)
    np.cumsum(lens, out=starts[1:])
    total = int(starts[-1])
    if total == 0:
        return TransferTrajFeatureStore(
            np.empty((0, 4), dtype=np.float64),
            starts,
            np.empty((0, 2), dtype=np.float64),
        )

    # 拷贝出可写数组：coord_transform_GPS_UTM 是 in-place 变换，不能写穿 Arrow 缓冲
    # （to_numpy(zero_copy_only=True) 返回的是视图，np.array 才强制出这份拷贝）
    gps = np.array(
        seq_col.flatten().flatten().to_numpy(zero_copy_only=True),
        dtype=np.float64,
    ).reshape(-1, 2)
    ts = np.asarray(ts_col.flatten().to_numpy(zero_copy_only=True), dtype=np.float64)
    if len(gps) != total or len(ts) != total:
        raise ValueError(
            f"seq/ts column point counts inconsistent with offsets: gps={len(gps)} ts={len(ts)} expected={total}"
        )

    utm = coord_transform_GPS_UTM(gps, utm_zone)
    firsts = utm[starts[:-1]]
    rel = utm - np.repeat(firsts, lens, axis=0)
    dt = ts - np.repeat(ts[starts[:-1]], lens)
    prompt = np.empty((total, 4), dtype=np.float64)
    prompt[:, 0] = rel[:, 0]
    prompt[:, 1] = rel[:, 1]
    prompt[:, 2] = ts
    prompt[:, 3] = dt
    return TransferTrajFeatureStore(prompt, starts, firsts)


def transfertraj_pretrain_collate(
    samples,
    span_div_ratio: float,
    span_mask_ratio: float,
    feature_mask_prob: float,
):
    """PretrainPadder-equivalent collate (inputs must first go through :func:`materialize_transfertraj_sample`).

    Each sample still issues 4 calls in the source order (span_div choice →
    span_mask choice → feature rand → side rand), bit-for-bit identical to
    the per-sample implementation and to the source df version (locked by
    parity unit tests); everything besides the RNG (the (L,4,2) row
    construction, mask assignment, padding) is done as batch-level
    vectorization over flat + offsets, and the output satisfies torch.equal
    against the per-sample implementation.

    Parameters
    ----------
    samples : list
        Each item is ``(prompt, first_point)`` — the materialized
        four-channel features (L, 4) float64 and the absolute UTM first
        point (2,) float64.

    Returns
    -------
    TransferTrajSample
        input_seq/target_seq are padded (B, L, 4, 2) — value + token dual
        channels; positions (B, L); first_point (B, 2) absolute UTM.
    """
    n_batch = len(samples)
    lens = np.fromiter((p.shape[0] for p, _ in samples), dtype=np.int64, count=n_batch)
    total = int(lens.sum())

    # flat 工作区：value (P,4) 双份（input 被 mask / output 保持原值）+ token (P,4) 双份
    value_in = np.empty((total, 4), dtype=np.float64)
    value_out = np.empty((total, 4), dtype=np.float64)
    token_in = np.full((total, 4), PointState.KNOWN, dtype=np.float64)
    token_out = np.full((total, 4), PointState.KNOWN, dtype=np.float64)
    span_flat = np.zeros(total, dtype=bool)
    spatial_sel = np.zeros(total, dtype=bool)
    temporal_sel = np.zeros(total, dtype=bool)

    # 逐样本 RNG 阶段（调用序列与源码逐操作对齐）+ prompt 拷入
    # Hot path: iterate the length column directly and
    # cast per row — the RNG calls keep receiving plain Python ints, so the
    # stream is bit-identical to the locked per-sample reference without
    # materializing the whole column into a list.
    off = 0
    for (prompt, _), row_len in zip(samples, lens):
        valid_len = int(row_len)
        span_div_idx = sorted(
            set(
                np.random.choice(
                    valid_len, math.ceil(valid_len * span_div_ratio), replace=False
                )
            )
            | {0, valid_len}
        )
        spans_idx = np.stack([span_div_idx[:-1], span_div_idx[1:]], axis=1)
        masked_span_i = np.random.choice(
            spans_idx.shape[0],
            math.ceil(spans_idx.shape[0] * span_mask_ratio),
            replace=False,
        )

        mask_bool = np.zeros(valid_len, dtype=bool)
        for lo, hi in spans_idx[masked_span_i]:
            mask_bool[lo:hi] = True
        prompt_mask = np.random.rand(valid_len) < feature_mask_prob
        spatial_mask = np.random.rand(valid_len) < 0.5
        temporal_mask = ~spatial_mask

        span_flat[off : off + valid_len] = mask_bool
        spatial_sel[off : off + valid_len] = prompt_mask & spatial_mask
        temporal_sel[off : off + valid_len] = prompt_mask & temporal_mask
        value_in[off : off + valid_len] = prompt
        off += valid_len
    np.copyto(value_out, value_in)

    # 批级 mask 赋值（与逐样本同序：先 span 后逐点；span 全通道，
    # 逐点单侧 spatial 只写 S_COLS / temporal 只写 T_COLS）
    for cols in (S_COLS, T_COLS):
        value_in[np.ix_(span_flat, cols)] = FEATURE_NULL
        token_in[np.ix_(span_flat, cols)] = PointState.MASK
        token_out[np.ix_(span_flat, cols)] = PointState.UNKNOWN
    value_in[np.ix_(spatial_sel, S_COLS)] = FEATURE_NULL
    token_in[np.ix_(spatial_sel, S_COLS)] = PointState.MASK
    token_out[np.ix_(spatial_sel, S_COLS)] = PointState.UNKNOWN
    value_in[np.ix_(temporal_sel, T_COLS)] = FEATURE_NULL
    token_in[np.ix_(temporal_sel, T_COLS)] = PointState.MASK
    token_out[np.ix_(temporal_sel, T_COLS)] = PointState.UNKNOWN

    # 单次 padding + 逐样本切片回填（等价旧 pad_batch_3d/2d）
    max_len = int(lens.max())
    input_padded = np.empty((n_batch, max_len, 4, 2), dtype=np.float64)
    output_padded = np.empty((n_batch, max_len, 4, 2), dtype=np.float64)
    input_padded[..., 0] = FEATURE_NULL
    input_padded[..., 1] = PointState.PAD
    output_padded[..., 0] = FEATURE_NULL
    output_padded[..., 1] = PointState.PAD
    pos_padded = np.where(
        np.arange(max_len)[None, :] < lens[:, None],
        np.arange(max_len)[None, :],
        POSITION_PAD,
    )
    # Hot path: one vectorized scatter into the padded
    # buffers (unique (row, position) pairs) instead of per-row slicing
    # driven by a materialized length list.
    row_ids = np.repeat(np.arange(n_batch, dtype=np.int64), lens)
    within = np.arange(total, dtype=np.int64) - np.repeat(
        np.concatenate(([0], np.cumsum(lens)[:-1])), lens
    )
    input_padded[row_ids, within, :, 0] = value_in
    input_padded[row_ids, within, :, 1] = token_in
    output_padded[row_ids, within, :, 0] = value_out
    output_padded[row_ids, within, :, 1] = token_out

    first_point = np.stack([fp for _, fp in samples])
    return TransferTrajSample(
        input_seq=torch.from_numpy(input_padded).float(),
        target_seq=torch.from_numpy(output_padded).float(),
        positions=torch.from_numpy(pos_padded).long(),
        first_point=torch.from_numpy(first_point).float(),
    )


def pad_batch_3d(batch):
    """Pad the batch to the maximum length of the batch.

    Parameters
    ----------
    batch : list
        The batch of arrays to pad, [(L1, F, 2), (L2, F, 2), ...].

    Returns
    -------
    np.ndarray
        The padded array.
    """
    max_len = max(arr.shape[0] for arr in batch)
    padded_batch = np.stack(
        (
            np.full(
                (len(batch), max_len, batch[0].shape[1]), FEATURE_NULL, dtype=np.float64
            ),
            np.full(
                (len(batch), max_len, batch[0].shape[1]),
                PointState.PAD,
                dtype=np.float64,
            ),
        ),
        axis=-1,
    )
    for i, arr in enumerate(batch):
        padded_batch[i, : arr.shape[0]] = arr
    return padded_batch


def pad_batch_2d(batch):
    """Pad the batch to the maximum length of the batch.

    Parameters
    ----------
    batch : list
        The batch of arrays to pad, [(L1,), (L2,), ...].

    Returns
    -------
    np.ndarray
        The padded array.
    """
    max_len = max(arr.shape[0] for arr in batch)
    padded_batch = np.full((len(batch), max_len), POSITION_PAD, dtype=np.float64)
    for i, arr in enumerate(batch):
        padded_batch[i, : arr.shape[0]] = arr
    return padded_batch


@dataclass
class TransferTrajDataModule(BaseTrajectoryDataModule):
    span_div_ratio: float = 0.2
    span_mask_ratio: float = 0.4
    feature_mask_prob: float = 0.2
    utm_zone: int = 48
    pin_memory: bool = True
    feature_store_dir: str = ""

    def setup(self, stage: str) -> None:
        super().setup(stage)
        self._train_samples = self._get_store("train", self.train_ds)
        self._val_samples = self._get_store("val", self.val_ds)
        self._test_samples = self._get_store("test", self.test_ds)

    def _get_store(self, split: str, ds):
        """Materialize in a single pass into the L3 feature store; when ``feature_store_dir`` is non-empty
        persist it for reuse (an existing file is loaded directly — the 5 seeds share one preprocessing
        artifact).
        """
        if ds is None:
            return None
        if not self.feature_store_dir:
            return build_transfertraj_feature_store(ds, self.utm_zone)
        path = Path(self.feature_store_dir) / f"{split}.arrow"
        if path.exists():
            return TransferTrajFeatureStore.load(path)
        store = build_transfertraj_feature_store(ds, self.utm_zone)
        store.save(path)
        return store

    def _make_loader(self, samples, batch_size: int, shuffle: bool) -> DataLoader:
        def collate(idxs):
            return transfertraj_pretrain_collate(
                [samples[i] for i in idxs],
                self.span_div_ratio,
                self.span_mask_ratio,
                self.feature_mask_prob,
            )

        return DataLoader(
            range(len(samples)),
            batch_size=batch_size,
            shuffle=shuffle,
            collate_fn=collate,
            num_workers=self.num_cpus,
            pin_memory=self.pin_memory,
        )

    def collate_function(self, ds) -> tuple:
        store = build_transfertraj_feature_store(ds, self.utm_zone)
        return transfertraj_pretrain_collate(
            [store[i] for i in range(len(store))],
            self.span_div_ratio,
            self.span_mask_ratio,
            self.feature_mask_prob,
        )

    def train_dataloader(self) -> DataLoader:
        return self._make_loader(
            self._train_samples, self.train_batch_size, shuffle=True
        )

    def val_dataloader(self) -> DataLoader:
        if not self._val_samples:
            return []
        return self._make_loader(self._val_samples, self.val_batch_size, shuffle=False)

    def test_dataloader(self) -> DataLoader:
        if not self._test_samples:
            return []
        return self._make_loader(self._test_samples, self.val_batch_size, shuffle=False)
