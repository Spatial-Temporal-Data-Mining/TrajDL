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

import argparse
import os
from pathlib import Path
from typing import List, Optional

import numpy as np
import polars as pl
import pyarrow as pa
from tqdm import tqdm, trange
from tqdm.contrib import tenumerate
from trajdl import (
    CoordinateSystem,
    LocSeq,
    RectangleBoundary,
    SimpleGridSystem,
    Trajectory,
    wgs84,
)
from trajdl.common.enum import TokenEnum
from trajdl.datasets import LocSeqDataset, TrajectoryDataset
from trajdl.datasets.arrow.ext.t2vec import T2VECPairDataset
from trajdl.datasets.open_source.conf import PortoDataset
from trajdl.ops import batch_downsample_and_distort, seed_augmentation_rng
from trajdl.tokenizers.t2vec import T2VECTokenizer

boundary = RectangleBoundary(wgs84(-8.735152, 40.953673), wgs84(-8.156309, 41.307945))
grid = SimpleGridSystem(boundary=boundary.to_web_mercator(), step_x=100.0, step_y=100.0)

# 训练样本范围、验证样本范围、测试样本起始下标，测试样本数
NUM_TRAIN, NUM_VAL, TEST_START_IDX, NUM_TEST = 1000000, 10000, 1020000, 101000

# 训练和验证样本的序列长度范围
MIN_LENGTH, MAX_LENGTH = 20, 100

# 测试样本的序列长度范围
MIN_LENGTH_TEST, MAX_LENGTH_TEST = 60, 200

# KNN的size
K = 10


def get_all_trajs(limit: Optional[int] = None) -> List[Trajectory]:
    """Load all trajectory data"""
    df = (
        PortoDataset()
        .load(return_as="pl")
        .filter(~pl.col("MISSING_DATA"))
        .sort("TIMESTAMP")
    )
    if limit is not None:
        df = df.limit(limit)
    trajs = df["POLYLINE"]
    print(f"num trajectories: {len(trajs)}")

    return [
        Trajectory.from_numpy(
            traj_pl.to_numpy(), CoordinateSystem.Wgs84, entity_id=str(idx)
        )
        for idx, traj_pl in tenumerate(trajs, desc="transform trajectories")
    ]


def construct_dataset(output_folder: Path, small_n: Optional[int] = None):
    """Build the datasets: tokenizer, training set, validation set, test set"""
    # 如果设置了 USE_SMALL_DATASET，在 polars 层限制读取量以加速预处理
    polars_limit = small_n * 4 + 1000 if small_n is not None else None

    # 读取轨迹数据
    all_trajs: List[Trajectory] = get_all_trajs(limit=polars_limit)

    # 根据 small_n 调整数据集分割点
    if small_n is not None:
        num_train = small_n
        num_val = small_n
        test_start = small_n * 2 + 100
        num_test = min(small_n, len(all_trajs) - test_start)
    else:
        num_train = NUM_TRAIN
        num_val = NUM_VAL
        test_start = TEST_START_IDX
        num_test = NUM_TEST

    # 构建tokenizer
    # 小数据集模式下降低 min_freq，避免 vocab 过小
    min_freq = 5 if small_n is not None else 100
    tokenizer = T2VECTokenizer.fit(
        web_grid=grid,
        gps_boundary=boundary,
        splits=[all_trajs],
        max_vocab_size=40000,
        min_freq=min_freq,
        with_kd_tree=True,
    )
    print(f"num vocab: {len(tokenizer)}")
    tokenizer.save_pretrained(output_folder / "tokenizer.json")

    # 遍历轨迹序列，取出训练集和验证集的部分
    train_traj, val_traj = [], []
    for idx in trange(
        min(num_train + num_val, len(all_trajs)), desc="construct train and val set"
    ):
        traj = all_trajs[idx]
        if MIN_LENGTH <= len(traj) <= MAX_LENGTH:
            if idx <= num_train:
                train_traj.append(traj)
            else:
                val_traj.append(traj)

    # 取出测试集的部分
    test_traj = []
    for idx in trange(
        min(test_start, len(all_trajs)), len(all_trajs), desc="construct test set"
    ):
        traj = all_trajs[idx]
        if len(test_traj) >= num_test:
            break
        if MIN_LENGTH_TEST <= len(traj) <= MAX_LENGTH_TEST:
            test_traj.append(traj)

    print("saving test dataset...")
    TrajectoryDataset.init_from_seqs(test_traj).save(output_folder / "test_ds.parquet")

    return tokenizer, train_traj, val_traj


def _tokenize_to_locseq(tokenizer: T2VECTokenizer, traj: Trajectory) -> LocSeq:
    # merged grid tokens without BOS/EOS; traj_to_loc_seq also applies the
    # kd-tree vocabulary remapping, so every stored token is in the vocab
    return LocSeq.from_list(
        tokenizer.traj_to_loc_seq(traj, add_bos=False, add_eos=False),
        entity_id=traj.entity_id,
    )


def _generate_degraded_locseqs(
    tokenizer: T2VECTokenizer, traj: Trajectory
) -> List[LocSeq]:
    """Generate degraded token sequences from a single original trajectory.

    Applies all combinations of downsampling and distortion rates
    (5 downsample x 4 distort = 20 degraded trajectories per input) on the
    raw coordinates, then tokenizes each degraded trajectory so that
    training consumes token sequences directly.
    """
    degraded_trajs = batch_downsample_and_distort(
        seq=traj,
        downsample_rate_list=[0, 0.2, 0.4, 0.5, 0.6],
        keep_endpoints=True,
        allow_empty=False,
        distort_rate_list=[0, 0.2, 0.4, 0.6],
        distort_radius=50.0,
    )
    return [_tokenize_to_locseq(tokenizer, t) for t in degraded_trajs]


def construct_traj_pair_dataset(
    output_folder: Path,
    dataset_type: str,
    traj_list: List[Trajectory],
    tokenizer: T2VECTokenizer,
) -> None:
    """Construct paired loc seq datasets in standard LocSeqDataset format.

    Produces two LocSeqDataset directories, both tokenized with the same
    tokenizer fitted in this preprocessing run:
    - ``{dataset_type}_trg_ds.parquet/``: token sequences of the originals
    - ``{dataset_type}_src_ds.parquet/``: token sequences of the degraded
      trajectories, with a feature_table containing ``trg_idx`` mapping each
      degraded sequence back to its original in the trg dataset.

    Discretization (grid mapping + kd-tree vocab remapping + duplicate
    merging) runs exactly once here; T2VECSampler reads lengths vectorized
    from the seq column and the DataModule collate only maps tokens to ids.

    Runs single-process on purpose: the Rust tokenizer needs only ~20us per
    trajectory, far below the ~1ms+ pickle/IPC cost of shipping a task to a
    worker and receiving the pyo3 result back, so process parallelism is a
    net slowdown here.

    Parameters
    ----------
    output_folder : Path
        Root output directory.
    dataset_type : str
        Dataset split name: 'train' or 'val'.
    traj_list : List[Trajectory]
        Original trajectories for this split.
    tokenizer : T2VECTokenizer
        The tokenizer fitted in the same preprocessing run; the stored
        token sequences must stay paired with it.
    """
    # Tokenize originals into the trg dataset (streaming, bounded memory)
    trg_path = output_folder / f"{dataset_type}_trg_ds.parquet"
    print(f"Saving {len(traj_list)} original loc seqs to {trg_path}...")
    trg_iter = (_tokenize_to_locseq(tokenizer, traj) for traj in traj_list)
    trg_dataset = LocSeqDataset.init_from_seqs(
        tqdm(
            trg_iter, total=len(traj_list), desc=f"Tokenizing -> {dataset_type}_trg_ds"
        )
    )
    trg_dataset.save(trg_path)

    # Generate degraded token sequences with trg_idx tracking (streaming)
    trg_idx_list: List[int] = []

    def _stream_degraded_locseqs():
        for traj_idx, traj in tenumerate(
            traj_list,
            total=len(traj_list),
            desc=f"Generating degraded loc seqs -> {dataset_type}_src_ds",
        ):
            locseqs = _generate_degraded_locseqs(tokenizer, traj)
            trg_idx_list.extend([traj_idx] * len(locseqs))
            yield from locseqs

    src_dataset = LocSeqDataset.init_from_seqs(_stream_degraded_locseqs())

    src_dataset.with_feature_table(
        pa.table(
            {
                T2VECPairDataset.FEATURE_COL_TRG_IDX: pa.array(
                    trg_idx_list, type=pa.int64()
                ),
            }
        )
    )

    src_path = output_folder / f"{dataset_type}_src_ds.parquet"
    src_dataset.save(src_path)
    print(
        f"  Saved {len(src_dataset)} degraded loc seqs to {src_path} "
        f"(from {len(traj_list)} originals)"
    )


def train_knn(output_folder: Path, tokenizer: T2VECTokenizer):
    """Train the KNN index used by T2VEC for nearest-neighbour lookup"""
    vocab_list = tokenizer.vocab.keys()
    SPECIAL_TOKENS = TokenEnum.values()
    loc_list, idx_list = zip(
        *(
            (loc, tokenizer.token_to_id(loc))
            for loc in vocab_list
            if loc not in SPECIAL_TOKENS
        )
    )
    dists, locations = tokenizer.k_nearest_hot_loc(loc_list, k=K)

    # (num_locations, K)
    V = np.zeros(shape=(len(vocab_list), K), dtype=np.int64)

    # (num_locations, K)
    D = np.zeros_like(V, dtype=np.float32)
    D[idx_list, :] = dists

    for token in SPECIAL_TOKENS:
        idx = tokenizer.token_to_id(token)
        V[idx] = idx

    for line_idx, loc_list in zip(idx_list, locations):
        V[line_idx] = [tokenizer.token_to_id(loc) for loc in loc_list]

    np.save(output_folder / "knn_indices.npy", V)
    np.save(output_folder / "knn_distances.npy", D)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--output_folder",
        type=Path,
        required=False,
        default=Path("output") / "porto",
        help="directory for managing the data",
    )
    args = parser.parse_args()

    # 数据集资产种子：预处理经
    # batch_downsample_and_distort 消费共享 AUG_RNG，ASSET_SEED 恒 42 保证
    # 预处理产物可复现且 5-seed 各 run 共享同一份。
    seed_augmentation_rng(int(os.environ.get("ASSET_SEED", "42")))

    output_folder = args.output_folder

    # USE_SMALL_DATASET: 在 polars 层限制读取量，避免遍历全量 Porto 数据
    small_n_str = os.environ.get("USE_SMALL_DATASET")
    small_n = int(small_n_str) if small_n_str is not None else None

    tokenizer, train_traj_list, val_traj_list = construct_dataset(
        output_folder, small_n=small_n
    )
    train_knn(output_folder, tokenizer)

    # LocSeqDataset format: tokenized at preprocessing; training only maps
    # tokens to ids
    construct_traj_pair_dataset(output_folder, "train", train_traj_list, tokenizer)
    construct_traj_pair_dataset(output_folder, "val", val_traj_list, tokenizer)
