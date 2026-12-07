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
# 唯一实现声明（WS2 合流）：this module is the single implementation of the
# UniTE-protocol task materialization; its consumer is
# `scripts/benchmark/common/scripts/evaluate.py`。合流后实现只有这一份：改这里即改全部消费方，
# 不需要同步第二份镜像。
"""Framework public API: sample materialization for the 4 UniTE downstream tasks (basis pinned from the UniTE source code, 2026-09-14).

Protocol sources (the UniTE authors' public reference implementation):

- classification (downstream/task.py:9): full trajectory → driver ID classification; Acc@1/5/10 + macro-F1
- destination (downstream/task.py:23): encoder input = the first ``valid_len - pre_length``
  points (pre_length=5, config); label = the last token of the original sequence (road id / grid cell)
- tte (downstream/task.py:48): same ``pre_length=5`` truncation, label = trip time in minutes, MSE
- search (downstream/task.py:70 + data.py:1041 ``ksegsimidx-1000-10000``): after
  minmax-normalizing coordinates to **[-1, 1]** (the minmax semantics of UniTE's
  ``Normalizer``), anchor=(-0.5,-0.5); qry = trajectories whose **max** per-point
  distance to the anchor is < 0.5; neg = trajectories whose **min** is > 1.0;
  positive pairs = query set resampled to 6-segment means (``MIN_TRIP_LEN``) +
  per-feature minmax + the 2nd neighbor of a BallTree 2NN; take the first 1000
  pairs / 10000 negatives; evaluation = L2 hit rate (``cal_pres_and_labels``, hit@1)

Declared deviation: UniTE's normalization statistics come from the stat table; this module
substitutes the min/max of ``stat_split_dir`` (the train split by convention), falling back to
the eval split's own statistics when it is not provided. The deviation only affects the qry/neg
selection boundaries, not the pairing/evaluation formulas; exact comparability is guaranteed by
the UniTE authors' reference implementation under the same protocol.

Output is uniformly **symbolic** token sequences (road id strings / "G_x_y"); the vocab → id
mapping is left to each algorithm's adapter (P4.3) so this module stays algorithm-agnostic; task
samples directly carry the three row-aligned payloads tokens/timestamps/coords, converted by
:func:`samples_to_embedding_batch` into a ``trajdl.evaluation.EmbeddingBatch`` fed to the adapter
(interface closed, data open).
"""

from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pyarrow.parquet as pq
from sklearn.neighbors import BallTree

from trajdl.datasets import LocSeqDataset, TrajectoryDataset
from trajdl.evaluation import EmbeddingBatch

# UniTE config：destination / tte 的截断长度（downstreams/*.json pre_length）
PRE_LENGTH = 5
# ksegsimidx-1000-10000（config/baseline/*/downstreams/*_search.json）
NUM_TARGET = 1000
NUM_NEGATIVE = 10000
# data.py resample_to_k_segments 的 kseg = MIN_TRIP_LEN
KSEG = 6
# data.py:1057-1062 的 anchor 与阈值（[-1,1] 归一化坐标）
ANCHOR = np.array([-0.5, -0.5])
QRY_MAX_DIST = 0.5
NEG_MIN_DIST = 1.0

_BRANCH_DIRS = {"road": "locseq.parquet", "grid": "locseq_grid.parquet"}


class DegenerateCorpusError(ValueError):
    """System-boundary error for query construction degrading because the corpus is too small (the smoke small-N tier).

    With fewer than 2 trajectories inside the anchor window the ksegsimidx protocol has no
    solution (BallTree 2NN needs at least 2 points); ``build_search_indices`` raises this named
    error instead of the obscure reshape crash. It is a ValueError subclass (generic-catch
    semantics unchanged), so callers (unite/transfertraj evaluate.py) can precisely declare
    skipping search without swallowing other ValueErrors.
    """


@dataclass
class TokenTaskSamples:
    """Task samples of one split (symbolic, row order = converted data row order).

    labels: classification → int64 driver id; tte → float64 minutes;
    destination → None (symbolic labels live in ``label_symbols``, factorized uniformly
    across splits).
    ts_seqs: per-point epoch seconds (row-aligned with seqs; needed by time-encoding
    adapters such as CTLE).
    coords: per-trajectory (L, 2) float64 GPS (row-aligned with seqs, same truncation;
    needed by coordinate-type adapters such as trajcl).
    """

    task: str
    seqs: list
    labels: np.ndarray | None
    label_symbols: list | None = None
    ts_seqs: list | None = None
    coords: list | None = None


def _load_locseq(split_dir: Path, branch: str) -> LocSeqDataset:
    """Load the split's LocSeqDataset core carrier (no feature table attached)."""
    return LocSeqDataset.load(str(Path(split_dir) / _BRANCH_DIRS[branch]))


def _attach_feature_table(ds: LocSeqDataset, split_dir: Path) -> None:
    """Attach the split's row-aligned feature carrier through the dataset accessor.

    The feature parquet is only ever an argument of
    ``set_feature_table`` — task code reads feature values via the dataset
    (``get_feature_column``/``get_feature``), never by pulling columns out of a
    second ``pq.read_table`` of the file. The accessor also enforces the
    row-alignment invariant of the four carriers on entry.
    """
    ds.set_feature_table(pq.read_table(Path(split_dir) / "feature_table.parquet"))


def load_token_and_ts(split_dir: Path, branch: str = "road") -> tuple:
    """Read the token sequences and per-point epoch seconds of a split (``branch="road"|"grid"``)."""
    ds = _load_locseq(split_dir, branch)
    return ds.seq.to_pylist(), ds.ts_seq.to_pylist()


def load_token_seqs(split_dir: Path, branch: str = "road") -> list:
    """Read the token sequences of a split, returning list[list[str]]."""
    return load_token_and_ts(split_dir, branch)[0]


def build_classification(split_dir: Path, branch: str = "road") -> TokenTaskSamples:
    """Full trajectories + driver ids (UniTE Classification, no truncation)."""
    ds = _load_locseq(split_dir, branch)
    _attach_feature_table(ds, split_dir)
    seqs = ds.seq.to_pylist()
    ts_seqs = ds.ts_seq.to_pylist()
    labels = ds.get_feature_column("driver")
    labels = labels.combine_chunks().to_numpy(zero_copy_only=False).astype(np.int64)
    return TokenTaskSamples(
        task="classification",
        seqs=seqs,
        labels=labels,
        ts_seqs=ts_seqs,
        coords=_load_traj_coords(split_dir),
    )


def build_destination(
    split_dir: Path, branch: str = "road", pre_length: int = PRE_LENGTH
) -> TokenTaskSamples:
    """Truncate the last ``pre_length`` points + last-token symbolic label (UniTE Destination).

    Encoder input = the first ``valid_len - pre_length`` points (UniTE task.py:23)—the last
    pre_length points (including the destination itself) must be cut from the encoder input,
    otherwise the label leaks.
    """
    seqs, ts_seqs = load_token_and_ts(split_dir, branch)
    coords = _load_traj_coords(split_dir)
    symbols = [seq[-1] for seq in seqs]
    return TokenTaskSamples(
        task="destination",
        seqs=[seq[:-pre_length] for seq in seqs],
        labels=None,
        label_symbols=symbols,
        ts_seqs=[ts[:-pre_length] for ts in ts_seqs],
        coords=[c[:-pre_length] for c in coords],
    )


def build_tte(
    split_dir: Path, branch: str = "road", pre_length: int = PRE_LENGTH
) -> TokenTaskSamples:
    """Truncate the last ``pre_length`` points + trip time in minutes (UniTE TTE, regression).

    Truncation is the same as destination: the full sequence + timestamps would expose the
    trip duration (last ts - first ts) directly in the encoder input (leakage; the r7/r8
    tte/destination numbers were voided and rerun because of this).
    """
    ds = _load_locseq(split_dir, branch)
    _attach_feature_table(ds, split_dir)
    seqs = ds.seq.to_pylist()
    ts_seqs = ds.ts_seq.to_pylist()
    coords = _load_traj_coords(split_dir)
    minutes = ds.get_feature_column("travel_time_minutes")
    minutes = minutes.combine_chunks().to_numpy(zero_copy_only=False).astype(np.float64)
    return TokenTaskSamples(
        task="tte",
        seqs=[seq[:-pre_length] for seq in seqs],
        labels=minutes,
        ts_seqs=[ts[:-pre_length] for ts in ts_seqs],
        coords=[c[:-pre_length] for c in coords],
    )


def build_task_samples(
    task: str, split_dir: Path, branch: str = "road"
) -> TokenTaskSamples:
    """Dispatch sample materialization by task name (the single task entry of evaluate.py)."""
    builders = {
        "classification": build_classification,
        "destination": build_destination,
        "tte": build_tte,
    }
    if task not in builders:
        raise ValueError(f"unknown probe task: {task!r}")
    return builders[task](split_dir, branch=branch)


def samples_to_embedding_batch(samples: TokenTaskSamples) -> EmbeddingBatch:
    """Task samples → ``EmbeddingBatch`` (three row-aligned payloads, ragged)."""
    return EmbeddingBatch(
        tokens=samples.seqs,
        timestamps=samples.ts_seqs,
        coords=samples.coords,
    )


def build_search_inputs(
    eval_split_dir: Path,
    stat_split_dir: Path | None = None,
    branch: str = "road",
    num_target: int = NUM_TARGET,
    num_negative: int = NUM_NEGATIVE,
    kseg: int = KSEG,
) -> tuple:
    """One-stop entry for the search task: full ``EmbeddingBatch`` + (qry, tgt, neg) indices.

    Indices point into batch rows (= eval split rows); the embedding stage takes encode inputs
    in the same row order, then slices queries/positives/negatives with the indices.
    """
    seqs, ts_seqs = load_token_and_ts(eval_split_dir, branch)
    coords = _load_traj_coords(eval_split_dir)
    batch = EmbeddingBatch(tokens=seqs, timestamps=ts_seqs, coords=coords)
    qry_idx, tgt_idx, neg_idx = build_search_indices(
        eval_split_dir,
        stat_split_dir=stat_split_dir,
        num_target=num_target,
        num_negative=num_negative,
        kseg=kseg,
    )
    return batch, qry_idx, tgt_idx, neg_idx


def factorize_label_symbols(*symbol_lists: list) -> tuple:
    """Factorize destination symbolic labels uniformly across splits.

    Returns
    -------
    tuple
        ``(ids_per_split..., num_classes)``, ids numbered contiguously from 0 (in first-occurrence order).
    """
    mapping: dict = {}
    ids_per_split = []
    for symbols in symbol_lists:
        ids = np.empty(len(symbols), dtype=np.int64)
        for i, sym in enumerate(symbols):
            if sym not in mapping:
                mapping[sym] = len(mapping)
            ids[i] = mapping[sym]
        ids_per_split.append(ids)
    return (*ids_per_split, len(mapping))


def _load_traj_coords(dataset_dir: Path) -> list:
    """TrajectoryDataset row → (L, 2) float64 coordinate array (row order = the row-alignment basis).

    The seq column is ``large_list<fixed_size_list<double>[2]>``: flatten the
    fixed_size_list shell first and then take the values, otherwise to_numpy
    yields an object array.
    """
    ds = TrajectoryDataset.load(str(Path(dataset_dir) / "trajectory.parquet"))
    return [
        ds.seq[i]
        .values.flatten()
        .to_numpy(zero_copy_only=False)
        .astype(np.float64)
        .reshape(-1, 2)
        for i in range(len(ds))
    ]


def resample_to_k_segments(trips: list, kseg: int) -> np.ndarray:
    """data.py:1601 semantics: equal-width 6-segment means → per-feature minmax → flatten to (n, kseg*2).

    Input coordinates are already normalized; callers guarantee each trajectory length ≥ kseg
    (ensured by the 6~120 filter).
    """
    kseg_trips = []
    for trip in trips:
        seg = len(trip) // kseg
        means = [trip[i * seg : (i + 1) * seg].mean(axis=0) for i in range(kseg - 1)]
        means.append(trip[(kseg - 1) * seg :].mean(axis=0))
        kseg_trips.append(np.asarray(means))
    arr = np.asarray(kseg_trips, dtype=np.float64)
    for f in range(arr.shape[-1]):
        lo, hi = arr[..., f].min(), arr[..., f].max()
        arr[..., f] = (arr[..., f] - lo) / (hi - lo)
    return arr.reshape(len(trips), -1)


def build_search_indices(
    eval_split_dir: Path,
    stat_split_dir: Path | None = None,
    num_target: int = NUM_TARGET,
    num_negative: int = NUM_NEGATIVE,
    kseg: int = KSEG,
) -> tuple:
    """ksegsimidx-N-M pairing (data.py:1041-1091), returns ``(qry_idx, tgt_idx, neg_idx)``.

    Indices point into the trajectory/locseq/feature_table rows of the eval split (four
    carriers row-aligned); the embedding stage takes encode inputs in the same row order.
    """
    eval_coords = _load_traj_coords(eval_split_dir)
    ref = eval_coords if stat_split_dir is None else _load_traj_coords(stat_split_dir)
    ref_pts = np.concatenate(ref, axis=0)
    lo = ref_pts.min(axis=0)
    span = np.where(ref_pts.max(axis=0) - lo > 0, ref_pts.max(axis=0) - lo, 1.0)

    norm = [(c - lo) / span * 2.0 - 1.0 for c in eval_coords]
    dists = [np.sqrt(((c - ANCHOR) ** 2).sum(-1)) for c in norm]
    qry_index = np.array(
        [i for i, d in enumerate(dists) if d.max() < QRY_MAX_DIST], dtype=np.int64
    )
    neg_index = np.array(
        [i for i, d in enumerate(dists) if d.min() > NEG_MIN_DIST], dtype=np.int64
    )

    # 系统边界校验（冒烟小 N 档位）：锚点窗口内不足 2 条轨迹时
    # ksegsimidx 出题退化（BallTree 2NN 至少 2 点）——命名错误替代 reshape 的
    # 晦涩崩溃，调用方（unite/transfertraj evaluate.py）据此声明跳过 search。
    if len(qry_index) < 2:
        raise DegenerateCorpusError(
            f"search task degenerate: {len(qry_index)} of {len(dists)} test trips "
            f"within QRY_MAX_DIST={QRY_MAX_DIST} of ANCHOR {ANCHOR.tolist()} "
            f"(corpus too small for the ksegsimidx protocol)"
        )

    qry_seg = resample_to_k_segments([norm[i] for i in qry_index], kseg)
    tree = BallTree(qry_seg)
    _, index = tree.query(qry_seg, 2)
    tgt_index = qry_index[index[:, 1]]

    return qry_index[:num_target], tgt_index[:num_target], neg_index[:num_negative]
