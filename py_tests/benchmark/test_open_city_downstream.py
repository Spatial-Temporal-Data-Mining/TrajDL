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

"""UniTE 下游任务物化（trajdl.evaluation.tasks）的合成数据单测。

WS2 合流后任务物化上收为框架公开 API（矩阵侧的原脚本副本
``downstream_tasks.py`` 已删除），fixture 直接包导入被测模块。
"""

from pathlib import Path

import numpy as np
import pytest
import trajdl.evaluation.tasks as tasks_module

from py_tests.benchmark.open_city_utils import (
    write_feature_table,
    write_token_split,
    write_traj_split,
)

REPO_ROOT = Path(__file__).resolve().parents[2]


@pytest.fixture(scope="module")
def tasks():
    return tasks_module


@pytest.fixture(scope="module")
def split_dir(tmp_path_factory):
    """3 条轨迹的小 split：token 序列长度 8/9/6；GPS 坐标行对齐。"""
    root = tmp_path_factory.mktemp("unite_split")
    token_seqs = [[f"r{i}_{j}" for j in range(n)] for i, n in enumerate([8, 9, 6])]
    write_token_split(root, token_seqs)
    write_feature_table(root, drivers=[7, 7, 3], minutes=[10.0, 20.5, 3.25])
    write_traj_split(
        root,
        [
            [(104.0 + 0.001 * j, 30.0) for j in range(8)],
            [(104.0 + 0.001 * j, 30.01) for j in range(9)],
            [(104.0 + 0.001 * j, 30.02) for j in range(6)],
        ],
    )
    return root


def test_load_token_seqs(tasks, split_dir):
    seqs = tasks.load_token_seqs(split_dir, branch="road")
    assert [len(s) for s in seqs] == [8, 9, 6]
    assert seqs[0][0] == "r0_0" and seqs[2][-1] == "r2_5"


def test_build_classification(tasks, split_dir):
    samples = tasks.build_classification(split_dir, branch="road")
    assert samples.task == "classification"
    assert samples.labels.tolist() == [7, 7, 3]  # 全序列，无截断
    assert len(samples.seqs[1]) == 9
    # coords 与 seqs 行对齐、无截断
    assert len(samples.coords) == 3
    assert samples.coords[1].shape == (9, 2)
    batch = tasks.samples_to_embedding_batch(samples)
    assert len(batch) == 3 and batch.tokens == tuple(samples.seqs)


def test_build_destination(tasks, split_dir):
    samples = tasks.build_destination(split_dir, branch="road")
    assert len(samples.seqs[0]) == 3  # 8 - PRE_LENGTH
    assert len(samples.seqs[1]) == 4
    assert samples.labels is None
    assert samples.label_symbols == ["r0_7", "r1_8", "r2_5"]  # 原序列末 token
    # coords 同步截尾（末 5 点含目的地本身，必须从编码输入截掉）
    assert [len(c) for c in samples.coords] == [3, 4, 1]


def test_build_tte(tasks, split_dir):
    samples = tasks.build_tte(split_dir, branch="road")
    assert samples.labels.tolist() == [10.0, 20.5, 3.25]
    assert len(samples.seqs[2]) == 1  # 6 - 5
    assert [len(c) for c in samples.coords] == [3, 4, 1]
    assert [len(ts) for ts in samples.ts_seqs] == [3, 4, 1]


def test_build_task_samples_dispatch(tasks, split_dir):
    samples = tasks.build_task_samples("tte", split_dir, branch="road")
    assert samples.task == "tte"
    with pytest.raises(ValueError):
        tasks.build_task_samples("search", split_dir)


def test_factorize_label_symbols(tasks):
    train = ["a", "b", "a"]
    test = ["c", "b"]
    train_ids, test_ids, num_classes = tasks.factorize_label_symbols(train, test)
    assert train_ids.tolist() == [0, 1, 0]
    assert test_ids.tolist() == [2, 1]
    assert num_classes == 3


@pytest.fixture(scope="module")
def search_dirs(tmp_path_factory):
    """train 提供统计；eval：两条近锚点轨迹（互为最近邻）+ 一条远轨迹。"""
    root = tmp_path_factory.mktemp("unite_search")
    train_dir = root / "train"
    eval_dir = root / "test"
    train_dir.mkdir()
    eval_dir.mkdir()

    # train 坐标覆盖 [104, 105] x [30, 31] → 归一化映射到 [-1, 1]
    write_traj_split(
        train_dir,
        [
            [(104.0, 30.0), (105.0, 30.0), (105.0, 31.0), (104.0, 31.0)] * 2,
        ],
    )

    # A/B：锚点附近（归一化后 ~(-0.8, -0.8)，max dist ≈ 0.42 < 0.5），互为正样本
    base = [(104.1 + 1e-5 * j, 30.1 + 1e-5 * j) for j in range(8)]
    perturbed = [(lng + 1e-4, lat + 1e-4) for lng, lat in base]
    # C：远角（归一化 (1, 1)，min dist ≈ 2.12 > 1.0）
    far = [(104.9 + 1e-5 * j, 30.9 + 1e-5 * j) for j in range(8)]
    write_traj_split(eval_dir, [base, perturbed, far])
    return train_dir, eval_dir


def test_build_search_indices(tasks, search_dirs):
    train_dir, eval_dir = search_dirs
    qry, tgt, neg = tasks.build_search_indices(eval_dir, stat_split_dir=train_dir)
    assert qry.tolist() == [0, 1]  # A/B 是查询；C 不是（max dist 太远）
    assert tgt.tolist() == [1, 0]  # 互为最近邻（2NN 取第 2，跳过自身）
    assert neg.tolist() == [2]


def test_build_search_indices_num_target(tasks, search_dirs):
    train_dir, eval_dir = search_dirs
    qry, tgt, _ = tasks.build_search_indices(
        eval_dir, stat_split_dir=train_dir, num_target=1
    )
    assert qry.tolist() == [0] and tgt.tolist() == [1]


def test_build_search_indices_degenerate_corpus_raises(tasks, tmp_path):
    """USE_SMALL_DATASET 小 N 档位：锚点窗口内轨迹 <2 → 命名 ValueError（WS4 冒烟守卫）。

    退化形态 = 单一远角轨迹（归一化 (1,1)，min dist ≈ 2.12 > QRY_MAX_DIST），
    复刻 unite N=100 冒烟里 test split 无 query 的真实退化；旧行为是 reshape
    size-0 的晦涩崩溃，现为系统边界命名错误，evaluate.py 据此声明跳过 search。
    """
    root = tmp_path / "degenerate"
    train_dir = root / "train"
    eval_dir = root / "test"
    train_dir.mkdir(parents=True)
    eval_dir.mkdir(parents=True)
    write_traj_split(
        train_dir,
        [[(104.0, 30.0), (105.0, 30.0), (105.0, 31.0), (104.0, 31.0)] * 2],
    )
    write_traj_split(
        eval_dir, [[(104.9 + 1e-5 * j, 30.9 + 1e-5 * j) for j in range(8)]]
    )
    with pytest.raises(ValueError, match="search task degenerate"):
        tasks.build_search_indices(eval_dir, stat_split_dir=train_dir)


def test_resample_to_k_segments(tasks):
    # 8 点 → 6 段（seg=1）：前 5 段各 1 点，末段吸收 x=5,6,7（均值 6）
    trip = np.array([[float(i), 0.0] for i in range(8)])
    out = tasks.resample_to_k_segments([trip], kseg=6)
    assert out.shape == (1, 12)
    # 每特征 minmax 后：最小段 → 0，最大段 → 1
    assert out[0, 0] == 0.0  # 第 0 段 = x=0
    assert out[0, 5 * 2] == 1.0  # 第 5 段（均值 6）为最大
