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
import shutil
from pathlib import Path
from typing import List, Optional, Tuple

import orjson
import polars as pl
from trajdl import CoordinateSystem, GridCoord, RectangleBoundary, Trajectory, wgs84
from trajdl.datasets import TrajectoryDataset
from trajdl.datasets.open_source import PortoDataset
from trajdl.grid import SimpleGridSystem
from trajdl.tokenizers.trajcl import TrajCLTokenizer

# 长度过滤范围，与 TrajCL 原始代码保持一致
MIN_TRAJ_LEN = 20
MAX_TRAJ_LEN = 200

# 训练集大小（固定前 N 条），与原始 TrajCL read_traj_dataset 一致
NUM_TRAIN = 200000

# val 集大小（用于 trajsimi 任务），与原始 TrajCL read_trajsimi_traj_dataset 一致
NUM_VAL = 10000

# 评测数据库大小，与原始 TrajCL generate_newsimi_test_dataset 一致
NUM_DB = 100000

# CellSpace 缓冲区大小（米），与原始 TrajCL Config.cellspace_buffer 一致。
# 原版 TrajCL 使用"两层 boundary"设计：
#   1. 数据过滤 boundary（紧）：WGS84 原始范围，用于过滤轨迹
#   2. CellSpace boundary（松）：Web Mercator + ±500m 缓冲区，用于 Grid 划分、
#      Node2Vec 图构建、generate_spatial_features 归一化
# 缓冲区确保所有轨迹点距离 Grid 边界至少 500m（即至少 5 个 cell 的距离）。
# 这对 Node2Vec 的 embedding 质量至关重要：网格邻接图中，内部 cell 有 8 个
# 一阶邻居（上下左右 + 4 个对角线），但如果没有 buffer，边缘 cell 只有 5 个
# 一阶邻居，四角 cell 更是只有 3 个。邻居数量不足会导致 Node2Vec 随机游走
# 的路径多样性下降，学到的 embedding 质量变差。加上 buffer 后，边缘 cell 虽
# 无轨迹点经过，但作为图节点参与 Node2Vec 训练，为真正有轨迹经过的边缘区域
# cell 补齐了完整的邻居结构，确保所有 cell 都能学到充分的空间上下文信息。
CELLSPACE_BUFFER = 500.0

# --- 数据过滤 boundary（紧）---
boundary = RectangleBoundary(
    min_point=wgs84(-8.7005, 41.1001),
    max_point=wgs84(-8.5192, 41.2086),
)

# --- CellSpace boundary（松，加缓冲区）---
web_mercator_boundary = boundary.to_web_mercator()
buffered_web_mercator_boundary = RectangleBoundary.from_list(
    [
        web_mercator_boundary.min_x - CELLSPACE_BUFFER,
        web_mercator_boundary.min_y - CELLSPACE_BUFFER,
        web_mercator_boundary.max_x + CELLSPACE_BUFFER,
        web_mercator_boundary.max_y + CELLSPACE_BUFFER,
    ]
)

grid_system = SimpleGridSystem(
    boundary=buffered_web_mercator_boundary,
    step_x=100.0,
    step_y=100.0,
    column_major=True,  # Match original TrajCL's CellSpace column-major cell_id order
)


def load_and_split_trajs(
    num_train: int,
    num_val: int,
    num_db: int,
    limit: Optional[int] = None,
) -> Tuple[List[Trajectory], List[Trajectory], List[Trajectory]]:
    """Read the Porto dataset, filter it, and split it directly into train/val/db following the original TrajCL logic.

    Streaming: filtered trajectories are assigned to partitions by index
    without materializing a full list, so the whole dataset never resides in
    memory at once.

    Data split (identical to the original TrajCL):
    - train: [0, 200000)           TrajCL contrastive-learning training
    - val:   [70%l, 70%l+10000)    trajsimi task (internally re-split into trains/evals/tests)
    - db:    [80%l, 80%l+100000)   similarity retrieval test

    Returns
    -------
    (train_trajs, val_trajs, db_trajs)
    """
    df = PortoDataset().load(return_as="pl")
    if limit is not None:
        df = df.limit(limit)
    df = (
        df.filter(~pl.col("MISSING_DATA"))
        .with_columns(length=pl.col("POLYLINE").list.len())
        .filter((pl.col("length") >= MIN_TRAJ_LEN) & (pl.col("length") <= MAX_TRAJ_LEN))
    )

    # 构建轨迹序列
    all_trajs = (
        Trajectory.from_numpy(
            seq=coords_list.to_numpy(),
            coord_system=CoordinateSystem.Wgs84,
            entity_id=str(idx),
        )
        for idx, coords_list in enumerate(df["POLYLINE"])
    )

    # 通过boundary过滤，确保每个轨迹点都在boundary内
    filtered = [traj for traj in all_trajs if all(boundary.in_boundary_seq(traj))]

    num_filtered = len(filtered)
    print(f"total trajectories after filtering: {num_filtered}")

    # 按 TrajCL 逻辑计算分割索引
    # val 从 70% 位置开始，取 10000 条（用于 trajsimi）
    val_start = int(num_filtered * 0.7)
    val_end = val_start + num_val
    # db 从 80% 位置开始
    db_start = int(num_filtered * 0.8)
    db_end = db_start + num_db

    train_trajs = filtered[:num_train]
    val_trajs = filtered[val_start:val_end]
    db_trajs = filtered[db_start:db_end]

    # 释放完整列表
    del filtered

    print(
        f"split — train: [0, {len(train_trajs)}), "
        f"val: [{val_start}, {val_end}), "
        f"db: [{db_start}, {db_end})"
    )
    print(
        f"sizes — train: {len(train_trajs)}, val: {len(val_trajs)}, db: {len(db_trajs)}"
    )

    return train_trajs, val_trajs, db_trajs


def connect_adjacent_cells_in_grid_system(
    grid_system: SimpleGridSystem,
) -> List[Tuple[str, str]]:
    """Build the adjacent-cell edge list of the grid system for node2vec.

    Fully identical to the original CellSpace.all_neighbour_cell_pairs_permutated_optmized():
    traversed in four segments by adjacency type (vertical, horizontal,
    diagonal (+1,+1), diagonal (+1,-1)), guaranteeing the same edge directions
    and order as the original.
    """
    edges = []
    nx = grid_system.num_x_grids
    ny = grid_system.num_y_grids

    # 1. 垂直 (0, +1): (i_x, i_y-1) -> (i_x, i_y)
    for i_x in range(nx):
        for i_y in range(1, ny):
            loc1 = grid_system.locate_by_grid_coordinate(GridCoord(i_x, i_y - 1))
            loc2 = grid_system.locate_by_grid_coordinate(GridCoord(i_x, i_y))
            edges.append((loc1, loc2))

    # 2. 水平 (+1, 0): (i_x-1, i_y) -> (i_x, i_y)
    for i_x in range(1, nx):
        for i_y in range(ny):
            loc1 = grid_system.locate_by_grid_coordinate(GridCoord(i_x - 1, i_y))
            loc2 = grid_system.locate_by_grid_coordinate(GridCoord(i_x, i_y))
            edges.append((loc1, loc2))

    # 3. 对角线1 (+1, +1): (i_x-1, i_y-1) -> (i_x, i_y)
    for i_x in range(1, nx):
        for i_y in range(1, ny):
            loc1 = grid_system.locate_by_grid_coordinate(GridCoord(i_x - 1, i_y - 1))
            loc2 = grid_system.locate_by_grid_coordinate(GridCoord(i_x, i_y))
            edges.append((loc1, loc2))

    # 4. 对角线2 (+1, -1): (i_x-1, i_y) -> (i_x, i_y-1)
    for i_x in range(1, nx):
        for i_y in range(1, ny):
            loc1 = grid_system.locate_by_grid_coordinate(GridCoord(i_x - 1, i_y))
            loc2 = grid_system.locate_by_grid_coordinate(GridCoord(i_x, i_y - 1))
            edges.append((loc1, loc2))

    return edges


def _remove_if_exists(p: Path) -> None:
    """Delete the path if it already exists; works for both files and directories."""
    if p.exists():
        if p.is_dir():
            shutil.rmtree(p)
        else:
            p.unlink()


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--output_folder",
        type=Path,
        required=False,
        default=Path("output") / "porto",
        help="output-file root directory; under cloud containers, run.sh passes it in via RUN_DIR",
    )
    args = parser.parse_args()

    output_folder: Path = args.output_folder
    os.makedirs(output_folder, exist_ok=True)

    # USE_SMALL_DATASET: 在 polars 层限制读取量，用于本地冒烟测试
    small_n_str = os.environ.get("USE_SMALL_DATASET")
    small_n = int(small_n_str) if small_n_str is not None else None
    # 预留足够的行数：small_n * 4 保证过滤后各分区都有足够数据
    polars_limit = small_n * 4 if small_n is not None else None

    # USE_SMALL_DATASET 模式下按比例缩小各分区
    if small_n is not None:
        # 实际大小在拿到 l 后确定，这里先用占位值；load_and_split_trajs 内部会按 l 计算
        # 小数据集下 num_train、num_val、num_db 先给较大值，切片时自然被 l 限制
        num_train = small_n
        num_val = small_n
        num_db = small_n
    else:
        num_train = NUM_TRAIN
        num_val = NUM_VAL
        num_db = NUM_DB

    # -------------------------------------------------------------------------
    # Step 1: 读取、过滤并直接切分为 train / val / db
    #
    # 原始 TrajCL read_traj_dataset（大数据集分支）：
    #   train : [0,       200000)
    #   (test : [80%l,    100%l)，训练中未使用)
    #
    # 原始 TrajCL read_trajsimi_traj_dataset（trajsimi 任务）：
    #   从 [70%l, 70%l+10000) 提取 10000 条，内部再划分为 trains/evals/tests
    #
    # 原始 TrajCL generate_newsimi_test_dataset：
    #   db    : [80%l,    80%l + 100000)  ← db ⊆ "test" 区间，与 train 无重叠
    # -------------------------------------------------------------------------
    train_trajs, val_trajs, db_trajs = load_and_split_trajs(
        num_train=num_train,
        num_val=num_val,
        num_db=num_db,
        limit=polars_limit,
    )

    def save_ds(traj_list: List[Trajectory], output_folder: Path, filename: str):
        _remove_if_exists(output_folder / filename)
        # 将轨迹转换为 Web Mercator 坐标系存储，避免训练时重复转换
        TrajectoryDataset.init_from_seqs(
            [traj.to_web_mercator() for traj in traj_list]
        ).save(output_folder / filename)

    # 存储训练集、val集和DB
    save_ds(train_trajs, output_folder, "train_trajs")
    save_ds(val_trajs, output_folder, "val_trajs")
    save_ds(db_trajs, output_folder, "db_trajs")

    # -------------------------------------------------------------------------
    # Step 2: Fit TrajCLTokenizer
    #
    # 词表覆盖整个网格（geometric full set），与 Node2Vec 在网格邻接图上的
    # 输出 row 顺序一一对齐，避免推理 distort 触发 [UNK]。详见
    # 详见 tokenizer.md「t2vec / trajcl Tokenizer 的设计差异与 OOV 陷阱」。
    # -------------------------------------------------------------------------
    tokenizer = TrajCLTokenizer.fit(web_grid=grid_system)
    print(f"vocab size: {len(tokenizer)}")
    tokenizer.save_pretrained(output_folder / "tokenizer.json")

    # -------------------------------------------------------------------------
    # Step 3: 构造相邻网格 edge list，供 node2vec 使用
    # -------------------------------------------------------------------------
    edges = connect_adjacent_cells_in_grid_system(grid_system=grid_system)
    print(f"num edges: {len(edges)}")
    print(f"grid: {grid_system.num_x_grids} x {grid_system.num_y_grids}")
    print(f"sample edges: {edges[:2]}")

    with open(output_folder / "edges.txt", "wb") as f:
        f.write(orjson.dumps(edges))
