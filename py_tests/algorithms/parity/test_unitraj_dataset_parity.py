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

"""UniTraj 数据层 parity：L3 UnitrajSampleDataset 必须逐位复现旧 pandas 实现.

golden（原 fixtures/unitraj/unitraj_dataset_parity.npz，已按 zero-binary ruling 退役）
冻结在代码形态模块 ``gold_unitraj_dataset``：每个 seed 的期望输出
（trajectory / intervals / attention_mask / original / indices 五字段，来自
unitraj_legacy 的逐位快照）以 sha256 摘要 + 首/中/尾行探针钉死（形 B），
内嵌的 L2 形式源数据（seq [lon,lat] 扁平 + ts + offsets，前 60 行）为
作者外部样例语料的派生物、按输入数据整体内联（形 A）。摘要即冻结期望，
绝不在运行时由任何实现再生成（反自比对契约见 gold 模块 docstring）；
生成端 scripts/benchmark/unitraj/scripts/gen_dataset_parity_fixtures.py 重捕获
时会对照这些摘要交叉核对。

RNG 协议与生成端一致：每个样本前 random.seed + np.random.seed 同种子重置，
因此与 DataLoader worker 数 / 迭代顺序无关。
"""

import hashlib
import random

import numpy as np
import pytest
from trajdl import CoordinateSystem, trajdl_rust
from trajdl.datasets import TrajectoryDataset
from trajdl.datasets.arrow.ext.unitraj import Normalize, UnitrajSampleDataset

from py_tests.algorithms.parity import gold_unitraj_dataset as gold

#: Coordinate statistics of the authors' sample corpus (the pair the goldens
#: were captured with; corpus property, not an algorithm default).
NORM_MEAN = [5.3311563533497974e-05, -7.49477039789781e-05]
NORM_STD = [0.049923088401556015, 0.040688566863536835]

pytestmark = pytest.mark.slow

SEEDS = list(gold.SEEDS)
EXPECTED_KINDS = ("traj", "interval", "mask", "original", "indices")
_KIND_FIELD = {
    "traj": "trajectory",
    "interval": "intervals",
    "mask": "attention_mask",
    "original": "original",
    "indices": "indices",
}
# 探针行（与 gold 记录的 first/middle/last 行一致）与列窗口规则
# （[0:8] / [d//2-4 : d//2+4] / [-8:]），逐位比对时按行定位。
_PROBE_ROW_FOR = {
    "first": 0,
    "middle": gold.NUM_SAMPLES // 2,
    "last": gold.NUM_SAMPLES - 1,
}


def _row_windows(d: int) -> dict:
    return {
        "first": slice(0, 8),
        "middle": slice(d // 2 - 4, d // 2 + 4),
        "last": slice(-8, None),
    }


def _build_l2(src_seq: np.ndarray, src_ts: np.ndarray, src_offsets: np.ndarray):
    trajs = []
    for i in range(len(src_offsets) - 1):
        s, e = src_offsets[i], src_offsets[i + 1]
        ts = src_ts[s:e].tolist()
        t = trajdl_rust.Trajectory.from_list(
            src_seq[s:e].tolist(),
            coord_system=CoordinateSystem.Wgs84,
            entity_id=str(i),
        )
        t.ts_seq = ts
        t.start_ts = ts[0]
        trajs.append(t)
    return TrajectoryDataset.init_from_seqs(trajs)


@pytest.fixture(scope="module")
def sample_ds(tmp_path_factory):
    src = gold.DATASET_GOLD
    ds = _build_l2(
        src["src_seq_flat"]["values"],
        src["src_ts_flat"]["values"],
        src["src_offsets"]["values"],
    )
    assert len(ds) == gold.NUM_SAMPLES
    # 锁定 save/load 往返：生产 DataModule 走 load 路径
    path = tmp_path_factory.mktemp("unitraj_l2") / "wt"
    ds.save(path)
    loaded = TrajectoryDataset.load(path)
    return UnitrajSampleDataset(
        loaded, transform=Normalize(mean=NORM_MEAN, std=NORM_STD)
    )


@pytest.mark.parametrize("seed", SEEDS)
def test_unitraj_dataset_parity(sample_ds, seed):
    records = {kind: gold.DATASET_GOLD[f"{kind}_{seed}"] for kind in EXPECTED_KINDS}
    # 60 行样本按行序流式进各自的 sha256：C 序整块字节 == 行字节按序拼接，
    # 因此流式摘要与 blob 时代对 (60, ...) 整体做 array_equal 同覆盖强度。
    digesters = {kind: hashlib.sha256() for kind in EXPECTED_KINDS}
    for idx in range(gold.NUM_SAMPLES):
        random.seed(seed)
        np.random.seed(seed)
        item = sample_ds[idx]

        for kind in EXPECTED_KINDS:
            rec = records[kind]
            arr = np.ascontiguousarray(item[_KIND_FIELD[kind]].numpy())
            assert arr.dtype == np.dtype(
                rec["dtype"]
            ), f"{kind} dtype mismatch (seed={seed}, idx={idx})"
            assert arr.shape == tuple(
                rec["shape"][1:]
            ), f"{kind} shape mismatch (seed={seed}, idx={idx})"
            if "values" in rec:
                # 形 A 内联记录：逐行逐位比对（blob 时代 array_equal 的强度原样保留）
                assert np.array_equal(
                    arr, rec["values"][idx]
                ), f"{kind} mismatch (seed={seed}, idx={idx})"
            else:
                # 形 B 记录：首/中/尾真实行撞上行号时逐位比对，其余行由摘要整体钉住
                windows = _row_windows(arr.shape[-1])
                for probe, row in _PROBE_ROW_FOR.items():
                    if row == idx:
                        assert np.array_equal(
                            arr[..., windows[probe]].reshape(-1),
                            np.asarray(rec["slices"][probe], dtype=arr.dtype),
                        ), f"{kind} row probe {probe!r} mismatch (seed={seed}, idx={idx})"
            digesters[kind].update(arr.tobytes())

    for kind in EXPECTED_KINDS:
        assert digesters[kind].hexdigest() == records[kind]["sha256"], (
            f"{kind} bytes drifted from the frozen legacy-implementation capture "
            f"(seed={seed})"
        )
