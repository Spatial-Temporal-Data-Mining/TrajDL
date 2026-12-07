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

"""TrajMamba columnar trajectory data layer.

The corpus is materialized once into a columnar store from the author pipeline's
artifact (the ``trips`` table: one GPS point per row, the ``trip`` column marking
the trajectory): ``points (N, 8) float32`` (lng/lat/timestamp/delta_t/road/
speed/acc/courseAngle, column order follows the
:data:`~trajdl.algorithms.trajmamba.feature_layout.FEATURE_COL_GROUPS` convention) +
``offsets (T+1,) int64``. Collate gathers whole batches with numpy fancy
indexing, so the hot path has zero per-point Python loops; the timestamp's
Monday base reset is done during materialization (the author
``TrajClipDataset.__init__`` semantics) and the border statistics are computed
during materialization as well (author semantics: only train-split statistics;
val/test/compressed corpora share the train border).

Compatibility note: on the author side the same semantics are handled by
``TrajClipDataset`` (pandas groupby returning one DataFrame per trip) +
``PretrainPadder``/``DpPadder`` (per-row to_numpy + pad_batch); this
implementation aligns with them bit-for-bit (pad value 0, float32, same column
order).
"""

from dataclasses import dataclass
from pathlib import Path
from typing import ClassVar

import lightning as L
import numpy as np
import orjson
import pyarrow as pa
import torch
from torch.utils.data import DataLoader

from ...algorithms.trajmamba.feature_layout import (
    ACC_COL,
    ANGLE_COL,
    DT_COL,
    FEATURE_PAD,
    HIGH_ORDER_COLS,
    NUM_FEATURES,
    ROAD_COL,
    SPATIAL_COLS,
    T_COL,
    TEMPORAL_COLS,
    TRAJ_ID_COL,
    V_COL,
    X_COL,
    Y_COL,
)
from ..arrow.convert import (
    arrow_column_to_matrix,
    flat_values_offsets,
    list_child,
    list_offsets,
    matrix_to_arrow_column,
)

_FEATURE_COLS = [X_COL, Y_COL, T_COL, DT_COL, ROAD_COL, V_COL, ACC_COL, ANGLE_COL]
_FEATURE_COL_INDEX = {name: i for i, name in enumerate(_FEATURE_COLS)}


def _resolve_feature_cols(cols):
    """DpPadder's pred_cols use the author trips-table column names (e.g. ["road"], "road",
    [X_COL, Y_COL]); resolve them uniformly into numeric indices of the 8-column layout.

    The selector is name-only: the positional bare-int arm is rejected, and
    unknown names no longer pass through silently.
    """
    if isinstance(cols, str):
        cols = [cols]
    if isinstance(cols, (int, np.integer)):
        raise ValueError(
            f"pred_cols must use author trips-table column names, got the "
            f"positional index {int(cols)!r} (the selector is name-only)"
        )
    resolved = []
    for c in cols:
        if isinstance(c, (int, np.integer)) or c not in _FEATURE_COL_INDEX:
            raise ValueError(
                f"unknown pred_cols entry {c!r}; valid author column names: "
                f"{sorted(_FEATURE_COL_INDEX)}"
            )
        resolved.append(_FEATURE_COL_INDEX[c])
    return resolved


def trips_df_to_points(df, base_timestamp: float, borders: dict | None = None):
    """Convert the author trips table into an (N, 8) float32 point-feature matrix (row order preserved, no sorting).

    In the author pipeline's output (``concat(groupby(trip))``) the rows of the same
    trip are contiguous and groups are ordered by ascending trip id; this function
    consumes that layout as agreed, with no implicit reordering. The timestamp gets a
    Monday base reset (same as the author's ``TrajClipDataset``). When ``borders`` is
    omitted it is computed from the float64 point set (the author's semantics of taking
    min/max from the pandas df, before the float32 conversion, to avoid double
    rounding).
    """
    # to_numpy() takes no dtype kwarg on the polars face, and the post-cast is
    # numerically identical for both frames (the columns are float64 end to end).
    # np.array already produces an owned array, so an explicit copy=True
    # would be a redundant second copy.
    # The in-place base reset below is instead guarded by the writable +
    # non-aliasing assertion (anti copy-on-write regression).
    src = df[_FEATURE_COLS].to_numpy()
    points64 = np.array(src, dtype=np.float64)
    assert points64.flags.writeable and not any(
        np.shares_memory(points64, df[c].to_numpy()) for c in _FEATURE_COLS
    ), "trips points must be an owned writable array: the in-place base reset may not write through the source frame columns"
    points64[:, TEMPORAL_COLS[0]] -= base_timestamp
    if borders is None:
        borders = compute_borders(points64)
    return points64.astype(np.float32), borders


def compute_borders(points: np.ndarray) -> dict:
    """Border statistics over the train-split point set (author ``TrajClipDataset`` semantics)."""
    return {
        "spatial_border": [
            points[:, SPATIAL_COLS].min(axis=0).tolist(),
            points[:, SPATIAL_COLS].max(axis=0).tolist(),
        ],
        "temporal_border": [
            points[:, TEMPORAL_COLS].min(axis=0).tolist(),
            points[:, TEMPORAL_COLS].max(axis=0).tolist(),
        ],
        "high_order_feature_border": [
            points[:, HIGH_ORDER_COLS].min(axis=0).tolist(),
            points[:, HIGH_ORDER_COLS].max(axis=0).tolist(),
        ],
    }


@dataclass
class TripColumnarStore:
    """Columnar trajectory store with vectorized batches.

    Attributes:
        points: (N, 8) float32, row order = the author trips table row order (trips grouped contiguously).
        offsets: (T+1,) int64, the row range of trip i is [offsets[i], offsets[i+1]).
        borders: {"spatial_border": [[2], [2]], "temporal_border": ..., ...}.
    """

    points: np.ndarray
    offsets: np.ndarray
    borders: dict

    def __post_init__(self):
        self.points = np.ascontiguousarray(self.points, dtype=np.float32)
        self.offsets = np.ascontiguousarray(self.offsets, dtype=np.int64)
        assert self.points.ndim == 2 and self.points.shape[1] == NUM_FEATURES, (
            f"points must be 2-D with {NUM_FEATURES} feature columns, got "
            f"shape {self.points.shape}"
        )
        assert self.offsets.ndim == 1 and self.offsets[0] == 0, (
            f"offsets must be 1-D starting at 0, got ndim={self.offsets.ndim}, "
            f"offsets[:1]={self.offsets[:1].tolist()}"
        )
        assert self.offsets[-1] == len(self.points), (
            f"offsets must end at the point count, got "
            f"offsets[-1:]={self.offsets[-1:].tolist()} and "
            f"len(points)={len(self.points)}"
        )

    @classmethod
    def from_trips_df(
        cls, df, base_timestamp: float, borders: dict | None = None
    ) -> "TripColumnarStore":
        """Build from the author trips table; when ``borders`` is omitted it is computed from this table (only train passes an external one)."""
        points, borders = trips_df_to_points(df, base_timestamp, borders)
        trip_ids = df[TRAJ_ID_COL].to_numpy()
        change_at = np.flatnonzero(trip_ids[1:] != trip_ids[:-1]) + 1
        offsets = np.empty(len(change_at) + 2, dtype=np.int64)
        offsets[0], offsets[-1] = 0, len(trip_ids)
        offsets[1:-1] = change_at
        return cls(points=points, offsets=offsets, borders=borders)

    @classmethod
    def from_l2(
        cls, ds, base_timestamp: float, borders: dict | None = None
    ) -> "TripColumnarStore":
        """Build from an L2 TrajectoryDataset (bit-for-bit equivalent to ``from_trips_df``).

        L2 conventions (output of convert_to_arrow.py): seq = [lng, lat] (float64);
        the feature table holds the point-level columns timestamp/delta_t/road/speed/acc/courseAngle
        (list columns; the authoritative time is T_COL float64 — the author timestamp includes
        non-integer-second values, ts_seq is only its int64 floor projection and takes no part in
        the numbers). The 8-column layout and column order follow ``_FEATURE_COLS``; the timestamp
        Monday base reset and the float64 border statistics follow the author's semantics.
        """
        feature_cols = {
            c: _FEATURE_COL_INDEX[c]
            for c in (T_COL, DT_COL, ROAD_COL, V_COL, ACC_COL, ANGLE_COL)
        }
        assert all(
            c in ds.feature_names for c in feature_cols
        ), "L2 dataset must carry timestamp/delta_t/road/speed/acc/courseAngle feature columns"

        # feature 列整列零拷贝展平（与 seq 列同为点级 flat 顺序），
        # 长度/offsets 由列 offsets 推导，替代逐行 len(get_view) 与逐值 as_py；
        # seq 为嵌套 list 列，保留逐行视图读取
        ts_values, fe_offsets = flat_values_offsets(
            ds.get_feature_column(next(iter(feature_cols)))
        )
        lengths = np.diff(fe_offsets).astype(np.int64)
        offsets = np.concatenate([[0], np.cumsum(lengths)]).astype(np.int64)

        points64 = np.empty((int(lengths.sum()), NUM_FEATURES), dtype=np.float64)
        off = 0
        for i in range(len(ds)):
            view = ds.get_view(i)
            n = len(view)
            seq = np.asarray(view.seq, dtype=np.float64)
            points64[off : off + n, 0] = seq[:, 0]
            points64[off : off + n, 1] = seq[:, 1]
            off += n

        for col, j in feature_cols.items():
            values, _ = flat_values_offsets(ds.get_feature_column(col))
            points64[:, j] = values

        points64[:, TEMPORAL_COLS[0]] -= base_timestamp
        if borders is None:
            borders = compute_borders(points64)
        return cls(points=points64.astype(np.float32), offsets=offsets, borders=borders)

    @classmethod
    def load(cls, path) -> "TripColumnarStore":
        """Loading from Arrow IPC persistence: zero-copy memory-map read, borders stored in schema metadata.

        One row per trip, points is a large_list<fixed_size_list<float32,8>>: the values
        buffer is exactly the row-major flattening of the (P, 8) matrix, offsets the trip row
        boundaries.
        """
        path = Path(path)
        with pa.memory_map(str(path), "rb") as source:
            table = pa.ipc.open_file(source).read_all()
        borders = orjson.loads(table.schema.metadata[b"borders"])
        return cls(
            points=arrow_column_to_matrix(list_child(table["points"])),
            offsets=list_offsets(table["points"]),
            borders=borders,
        )

    def save(self, path) -> None:
        path = Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)
        schema = pa.schema(
            [("points", pa.large_list(pa.list_(pa.float32(), NUM_FEATURES)))],
            metadata={"borders": orjson.dumps(self.borders).decode()},
        )
        col = pa.LargeListArray.from_arrays(
            self.offsets, matrix_to_arrow_column(self.points)
        )
        batch = pa.record_batch([col], schema=schema)
        with pa.OSFile(str(path), "wb") as sink:
            with pa.ipc.new_file(sink, schema) as writer:
                writer.write_batch(batch)

    def __len__(self) -> int:
        return len(self.offsets) - 1

    def lengths(self, idxs: np.ndarray) -> np.ndarray:
        idxs = np.asarray(idxs, dtype=np.int64)
        return self.offsets[idxs + 1] - self.offsets[idxs]

    def _gather_batch(self, idxs: np.ndarray, lens: np.ndarray):
        """Vectorized ragged gather: returns (B, Lmax, 8) float32 and the gather source per row range.

        Equivalent to slicing ``points[start:end]`` for each trip and right-padding with
        0; the pad value semantics are FEATURE_PAD=0.
        """
        starts = self.offsets[idxs]
        B, total = len(idxs), int(lens.sum())
        row = np.repeat(np.arange(B, dtype=np.int64), lens)
        seg_base = np.repeat(np.cumsum(lens) - lens, lens)
        col = np.arange(total, dtype=np.int64) - seg_base
        gather = np.repeat(starts, lens) + col
        out = np.full((B, int(lens.max()), NUM_FEATURES), FEATURE_PAD, dtype=np.float32)
        out[row, col] = self.points[gather]
        return out

    def batch(self, idxs) -> tuple:
        """Pretrain collate (author ``PretrainPadder`` semantics).

        Returns
        -------
        tuple
            (padded_points (B, Lmax, 8) FloatTensor, valid_lens (B,) LongTensor)
        """
        idxs = np.asarray(idxs, dtype=np.int64)
        lens = self.lengths(idxs)
        padded = torch.from_numpy(self._gather_batch(idxs, lens))
        valid_lens = torch.from_numpy(lens).long()
        return padded, valid_lens

    def batch_dp(self, idxs, pred_len: int) -> tuple:
        """Input part of the downstream collate (author ``DpPadder`` semantics): the trailing
        ``pred_len`` points are removed from the input.

        Returns
        -------
        tuple
            (padded_points (B, Lmax, 8), valid_lens (B,))
        """
        idxs = np.asarray(idxs, dtype=np.int64)
        full_lens = self.lengths(idxs)
        lens = full_lens - pred_len
        assert (lens > 0).all(), f"trip shorter than pred_len={pred_len}"
        padded = torch.from_numpy(self._gather_batch(idxs, lens))
        valid_lens = torch.from_numpy(lens).long()
        return padded, valid_lens

    def dp_labels(self, idxs, cols) -> torch.Tensor:
        """DpPadder label: the requested feature columns of the last point of each full trajectory,
        (B, len(cols)) float32 (author semantics: ``astype(float)``, road classification casts to
        long inside pred_head).
        """
        idxs = np.asarray(idxs, dtype=np.int64)
        end = self.offsets[idxs + 1] - 1
        labels = self.points[end][:, _resolve_feature_cols(cols)]
        return torch.from_numpy(labels.astype(np.float32))

    def dp_dataloader(
        self,
        batch_size: int,
        shuffle: bool,
        pred_len: int,
        num_workers: int = 0,
        collate=None,
    ) -> DataLoader:
        """Downstream DataLoader iterating over trip indices (labels carry DpPadder semantics)."""
        collate = collate or _DpCollate(self, pred_len)
        return DataLoader(
            range(len(self)),
            batch_size=batch_size,
            shuffle=shuffle,
            collate_fn=collate,
            num_workers=num_workers,
        )

    def pretrain_dataloader(
        self, batch_size: int, shuffle: bool, num_workers: int = 0, collate=None
    ) -> DataLoader:
        collate = collate or self.batch
        return DataLoader(
            range(len(self)),
            batch_size=batch_size,
            shuffle=shuffle,
            collate_fn=collate,
            num_workers=num_workers,
        )


class _DpCollate:
    """DpPadder-equivalent collate: returns (points, valid_lens, labels)."""

    def __init__(self, store: TripColumnarStore, pred_len: int, label_cols=None):
        self.store = store
        self.pred_len = pred_len
        self.label_cols = ROAD_COL if label_cols is None else label_cols

    def __call__(self, idxs):
        idxs = np.asarray(idxs, dtype=np.int64)
        points, valid_lens = self.store.batch_dp(idxs, self.pred_len)
        labels = self.store.dp_labels(idxs, self.label_cols)
        return points, valid_lens, labels


def trajmamba_meta(data_dir: str | Path) -> dict:
    """Frozen corpus constants for the TrajMamba Lightning frameworks.

    Reads the train-split border statistics from ``train_keep0.arrow`` schema
    metadata, ``num_road`` from ``road_embed.npy`` (row count) and ``num_trips``
    from the train store length. run.sh calls this once and writes ``meta.json``
    into the run dir; the model frameworks load it via ``meta_path`` (same
    constants the author's driver sources from the corpus).
    """
    data_dir = Path(data_dir)
    store = TripColumnarStore.load(data_dir / "train_keep0.arrow")
    num_road = int(np.load(data_dir / "road_embed.npy", mmap_mode="r").shape[0])
    return {**store.borders, "num_road": num_road, "num_trips": len(store)}


class TrajMambaDataModule(L.LightningDataModule):
    """LightningDataModule wrapping the TrajMamba columnar stores.

    Subclasses ``L.LightningDataModule`` directly (not ``BaseSeqDataModule``):
    the data contract is ``TripColumnarStore`` Arrow-IPC files, not the
    three-layer LocSeq/Trajectory dataset contract.

    Modes:
        pretrain: ``train_keep0.arrow``; batch ``(points, valid_lens)``.
        distill: ``train_keep0.arrow`` + materialized teacher embeddings
            (``teacher_embeds_path``, row order = trip index order); batch
            ``((points, valid_lens), teacher_h)`` via the union collate.
        finetune: ``train_keep5/valid_keep5/test_keep5.arrow``; batch
            ``(points, valid_lens, labels)`` with DpPadder semantics.

    ``path_params`` marks the path-valued init args resolved by the CLI;
    hyperparameters are kept as plain attributes (no ``save_hyperparameters``).
    """

    path_params: ClassVar[tuple[str, ...]] = ("data_dir", "teacher_embeds_path")

    def __init__(
        self,
        data_dir: str,
        mode: str,
        batch_size: int = 16,
        val_batch_size: int = 16,
        num_workers: int = 2,
        pred_len: int = 5,
        pred_cols: list[str] | None = None,
        teacher_embeds_path: str | None = None,
    ):
        super().__init__()
        if mode not in ("pretrain", "distill", "finetune"):
            raise ValueError(
                f"mode must be 'pretrain', 'distill' or 'finetune', got {mode!r}"
            )
        if mode == "distill" and teacher_embeds_path is None:
            raise ValueError("distill mode requires teacher_embeds_path")
        self.data_dir = data_dir
        self.mode = mode
        self.batch_size = batch_size
        self.val_batch_size = val_batch_size
        self.num_workers = num_workers
        self.pred_len = pred_len
        self.pred_cols = ["road"] if pred_cols is None else pred_cols
        self.teacher_embeds_path = teacher_embeds_path

    def setup(self, stage: str) -> None:
        data_dir = Path(self.data_dir)
        if self.mode in ("pretrain", "distill"):
            self.train_store = TripColumnarStore.load(data_dir / "train_keep0.arrow")
            if self.mode == "distill":
                self.teacher_embeds = torch.load(
                    self.teacher_embeds_path, map_location="cpu", weights_only=True
                )
        else:  # finetune
            self.train_store = TripColumnarStore.load(data_dir / "train_keep5.arrow")
            self.valid_store = TripColumnarStore.load(data_dir / "valid_keep5.arrow")
            self.test_store = TripColumnarStore.load(data_dir / "test_keep5.arrow")
        self.num_trips = len(self.train_store)
        self.borders = self.train_store.borders

    def _union_collate(self, idxs):
        """Distill union collate (verbatim author ``union_collate`` semantics)."""
        idxs = np.asarray(idxs, dtype=np.int64)
        points, valid_lens = self.train_store.batch(idxs)
        return (points, valid_lens), self.teacher_embeds[torch.from_numpy(idxs)]

    def train_dataloader(self) -> DataLoader:
        if self.mode == "pretrain":
            return self.train_store.pretrain_dataloader(
                self.batch_size, shuffle=True, num_workers=self.num_workers
            )
        if self.mode == "distill":
            return DataLoader(
                range(self.num_trips),
                batch_size=self.batch_size,
                shuffle=True,
                collate_fn=self._union_collate,
                num_workers=self.num_workers,
            )
        return self.train_store.dp_dataloader(
            self.batch_size,
            shuffle=True,
            pred_len=self.pred_len,
            num_workers=self.num_workers,
            collate=_DpCollate(self.train_store, self.pred_len, self.pred_cols),
        )

    def val_dataloader(self) -> DataLoader | None:
        if self.mode != "finetune":
            return None
        return self.valid_store.dp_dataloader(
            self.val_batch_size,
            shuffle=False,
            pred_len=self.pred_len,
            collate=_DpCollate(self.valid_store, self.pred_len, self.pred_cols),
        )

    def test_dataloader(self) -> DataLoader | None:
        if self.mode != "finetune":
            return None
        return self.test_store.dp_dataloader(
            self.val_batch_size,
            shuffle=False,
            pred_len=self.pred_len,
            collate=_DpCollate(self.test_store, self.pred_len, self.pred_cols),
        )
