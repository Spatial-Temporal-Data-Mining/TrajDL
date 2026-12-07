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
from collections import defaultdict
from pathlib import Path
from typing import Generator, Optional

import numpy as np
import polars as pl
from joblib import Parallel, delayed
from tqdm import tqdm
from tqdm.contrib import tenumerate
from trajdl import (
    CoordinateSystem,
    GridCoord,
    LocSeq,
    RectangleBoundary,
    SimpleGridSystem,
    Trajectory,
    wgs84,
)
from trajdl.datasets import LocSeqDataset
from trajdl.datasets.open_source.conf import PortoDataset
from trajdl.tokenizers.locseq import LocSeqTokenizer

# 数据集资产种子：ASSET_SEED env 可覆盖，非数字值
# 由 int() 直接抛错（数值校验 fail-fast）
SEED = int(os.environ.get("ASSET_SEED", "42"))


def height2lat(height: float) -> float:
    return height / 110.574


def width2lng(width: float) -> float:
    return width / 111.320 / 0.99974


def get_loc_seqs(
    grid: SimpleGridSystem,
    shortest: int,
    longest: int,
    limit: Optional[int] = None,
) -> Generator[LocSeq, None, None]:
    df = PortoDataset().load(return_as="pl").select("POLYLINE")
    if limit is not None:
        df = df.limit(limit)
    trajectories = df.filter(
        (pl.col("POLYLINE").list.len() >= shortest)
        & (pl.col("POLYLINE").list.len() <= longest)
    )["POLYLINE"]

    trajectories = [
        Trajectory.from_numpy(traj_pl.to_numpy(), CoordinateSystem.Wgs84)
        for traj_pl in trajectories
    ]

    def transform_traj_into_loc_seq(traj: Trajectory, idx: int) -> Optional[LocSeq]:
        if all(grid.in_boundary_seq(traj)):
            return LocSeq.from_list(
                [str(loc) for loc in grid.locate_in_grid_seq(traj)], entity_id=str(idx)
            )
        return None

    return Parallel(n_jobs=-1, return_as="generator_unordered")(
        delayed(transform_traj_into_loc_seq)(traj, idx)
        for idx, traj in tenumerate(
            trajectories, desc="transform trajectories into location sequences"
        )
    )


def _perturb_point(
    grid: SimpleGridSystem, loc: Optional[str], level: int, offset=None
) -> str:
    """
    This function perturbs a location
    First restore the position to its row/column coordinates inside the grid, then move the coordinate in the 8 directions of the 3x3 outer ring to obtain a new location
    level denotes the outward displacement distance: 1 is the 3x3 outer ring, 2 is the next ring out; in practice level 2 only travels the second-order distance of the 8 directions, i.e. an asterisk-shaped move

    Parameters
    ----------
    loc: str, position id
    level: int, level
    """
    if loc is None:
        raise ValueError("loc is None")

    grid_x, grid_y = grid.to_grid_coordinate(loc)

    if offset is None:
        offset = [[0, 1], [1, 0], [-1, 0], [0, -1], [1, 1], [-1, -1], [-1, 1], [1, -1]]
        x_offset, y_offset = offset[np.random.randint(0, len(offset))]
    else:
        x_offset, y_offset = offset
    if grid.in_boundary_by_grid_coordinate(
        GridCoord(grid_x + x_offset * level, grid_y + y_offset * level)
    ):
        grid_x += x_offset * level
        grid_y += y_offset * level
    return str(grid.locate_by_grid_coordinate(GridCoord(grid_x, grid_y)))


def perturb_locseq(
    locseq: LocSeq, level: int, prob: float, grid: SimpleGridSystem
) -> LocSeq:
    loc_list = [locseq.o]
    for idx in range(1, len(locseq) - 1):
        loc = locseq[idx]
        loc_list.append(
            _perturb_point(grid, loc, level) if np.random.random() < prob else loc
        )
    loc_list.append(locseq.d)
    return LocSeq.from_list(seq=loc_list)


def perturb_train_outliers(
    train_loc_seqs: list,
    grid: SimpleGridSystem,
    output_folder,
    seed: Optional[int] = None,
    ratio: float = 0.05,
    level: int = 2,
    point_prob: float = 0.3,
) -> np.ndarray:
    """Asset-layer outlier perturbation.

    Randomly selects outliers from train_loc_seqs by ratio and perturbs them
    with perturb_locseq; the artifacts are persisted to disk as
    ``train_outliers_perturb`` and ``train_outlier_idx.npy``. All randomness
    comes from the global np.random (selection) and perturb_locseq
    (displacement): the entry pins the global stream to seed (default the
    module constant ASSET_SEED), so two calls with the same seed produce
    bit-for-bit identical artifacts (asserted by
    py_tests/ops/test_ops_rng_determinism.py).
    """
    if seed is None:
        seed = SEED
    np.random.seed(seed)
    rng = np.random.default_rng(seed=seed)

    num_train_trajs = len(train_loc_seqs)
    train_outlier_idx = rng.choice(
        num_train_trajs, int(num_train_trajs * ratio), replace=False
    )

    if train_outlier_idx.shape[0] > 0:
        for outlier_idx in tqdm(train_outlier_idx):
            train_loc_seqs[outlier_idx] = perturb_locseq(
                train_loc_seqs[outlier_idx],
                level=level,
                prob=point_prob,
                grid=grid,
            )

        LocSeqDataset.init_from_seqs(train_loc_seqs).save(
            os.path.join(output_folder, "train_outliers_perturb")
        )

        np.save(os.path.join(output_folder, "train_outlier_idx.npy"), train_outlier_idx)

    return train_outlier_idx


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

    output_folder = args.output_folder
    os.makedirs(output_folder, exist_ok=True)

    grid_height, grid_width = 0.1, 0.1
    lat_size, lng_size = height2lat(grid_height), width2lng(grid_width)
    grid = SimpleGridSystem(
        RectangleBoundary(
            min_point=wgs84(-8.690261, 41.140092),
            max_point=wgs84(-8.549155, 41.185969),
        ),
        step_x=lng_size,
        step_y=lat_size,
    )
    print("Grid size:", len(grid))

    shortest, longest = 20, 1200
    min_od_traj_num = 25
    test_traj_num = 5
    assert min_od_traj_num > test_traj_num

    small_n_str = os.environ.get("USE_SMALL_DATASET")
    small_n = int(small_n_str) if small_n_str is not None else None
    # 如果设置了 USE_SMALL_DATASET，在 polars 层限制读取量以加速预处理
    # 读取 50000 条，足以形成有效 OD 对（每组 >= 25 条），同时大幅减少加载时间
    polars_limit = 50000 if small_n is not None else None

    od_agg = defaultdict(list)
    for loc_seq in get_loc_seqs(grid, shortest, longest, limit=polars_limit):
        if loc_seq:
            od_agg[(loc_seq.o, loc_seq.d)].append(loc_seq)

    train_path = os.path.join(output_folder, "train_ds")
    val_path = os.path.join(output_folder, "val_ds")

    # 划分训练和验证集
    train_loc_seqs, val_loc_seqs, valid_ods = [], [], set()
    for od, loc_seqs in tqdm(od_agg.items(), desc="generating dataset"):
        num_loc_seqs = len(loc_seqs)
        if num_loc_seqs >= min_od_traj_num:
            for idx in range(num_loc_seqs - test_traj_num):
                train_loc_seqs.append(loc_seqs[idx])
            for idx in range(num_loc_seqs - test_traj_num, num_loc_seqs):
                val_loc_seqs.append(loc_seqs[idx])
            valid_ods.add(od)

    # 存储训练和验证集
    # USE_SMALL_DATASET: 限制数据集规模用于本地快速测试（tokenizer 仍用完整数据构建）
    if small_n is not None:
        train_loc_seqs = train_loc_seqs[:small_n]
        val_loc_seqs = val_loc_seqs[:small_n]

    for loc_seqs, path in [(train_loc_seqs, train_path), (val_loc_seqs, val_path)]:
        LocSeqDataset.init_from_seqs(loc_seqs).save(path)
    # fit 在扰动之前、且覆盖全部 split：val 含 58 个 train 未访问的格子，
    # 不喂会在 val_loss 里产生 [UNK] 标签污染早停（作者侧全网格词表无此问题）
    tokenizer: LocSeqTokenizer = LocSeqTokenizer.fit(
        splits=[train_loc_seqs, val_loc_seqs], count_start_end_token=False
    )
    tokenizer.save_pretrained(os.path.join(output_folder, "tokenizer.json"))

    # 对数据集进行扰动（数据集资产构造函数：同 seed 双调用产物逐位等，
    # 断言见 py_tests/ops/test_ops_rng_determinism.py）
    num_train_trajs = len(train_loc_seqs)
    print(f"num_train_trajs: {num_train_trajs}")
    train_outlier_idx = perturb_train_outliers(
        train_loc_seqs, grid, output_folder, seed=SEED
    )
    print(f"num outliers in training set: {train_outlier_idx.shape[0]}")
