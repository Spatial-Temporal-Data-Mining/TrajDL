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

"""DataModule 裸表分支（``*_table`` 传原始表）回归测试。

coord_system 化重构（audit-questions Q1 同类扫描）后，
``BaseLocSeqDataModule.init_from_table`` / ``BaseTrajectoryDataModule.init_from_table``
的裸表分支漏传 coord_system，任何走到该分支的调用都必抛 TypeError。
修复口径与 ``docs/advanced/arrow.md`` 一致：

- LocSeq 数据集无坐标系 → 裸表分支固定 ``coord_system=None``；
- Trajectory 数据集的坐标系必须由用户显式声明 → 裸表分支要求
  ``coord_system`` 参数，缺失时给出指向性 ValueError（禁止默认值静默贴错标签）。
"""

import pytest
from trajdl import CoordinateSystem, LocSeq, Trajectory
from trajdl.datasets.arrow.locseq import LocSeqDataset
from trajdl.datasets.arrow.traj import TrajectoryDataset
from trajdl.datasets.modules.gmvsae import GMVSAEDataModule
from trajdl.datasets.modules.trajcl import TrajCLDataModule


def _make_locseq_table():
    ds = LocSeqDataset.init_from_seqs(
        [
            LocSeq.from_list([f"loc_{i}_{j}" for j in range(3)], entity_id=str(i))
            for i in range(3)
        ]
    )
    return ds.core_table


def _make_trajectory_table():
    ds = TrajectoryDataset.init_from_seqs(
        [
            Trajectory.from_list(
                [[116.0 + i * 0.01, 39.0 + i * 0.01]],
                CoordinateSystem.Wgs84,
                entity_id=str(i),
            )
            for i in range(3)
        ]
    )
    return ds.core_table


class TestDataModuleRawTableInit:
    """``*_table`` 传原始 arrow 表时的构造口径。"""

    def test_locseq_module_raw_table_defaults_coord_system_none(self):
        """LocSeq DataModule 裸表分支：无坐标系语义，coord_system 固定 None。"""
        module = GMVSAEDataModule(tokenizer=None)
        ds = module.init_from_table(_make_locseq_table())
        assert isinstance(ds, LocSeqDataset)
        assert ds.coord_system is None
        assert len(ds) == 3

    def test_trajectory_module_raw_table_requires_coord_system(self):
        """Trajectory DataModule 裸表分支：缺 coord_system 报指向性 ValueError。"""
        module = TrajCLDataModule()
        with pytest.raises(ValueError, match="coord_system"):
            module.init_from_table(_make_trajectory_table())

    def test_trajectory_module_raw_table_with_coord_system(self):
        """Trajectory DataModule 裸表分支：显式声明 coord_system 后正常构造。"""
        module = TrajCLDataModule()
        ds = module.init_from_table(
            _make_trajectory_table(), coord_system=CoordinateSystem.Wgs84
        )
        assert isinstance(ds, TrajectoryDataset)
        assert ds.coord_system == CoordinateSystem.Wgs84
        assert len(ds) == 3

    def test_module_passthrough_for_dataset_instance(self):
        """传 BaseArrowDataset 实例仍直通返回，不受裸表分支修复影响。"""
        ds = LocSeqDataset.init_from_seqs([LocSeq.from_list(["a", "b"], entity_id="0")])
        module = GMVSAEDataModule(tokenizer=None, train_table=ds)
        assert module.init_from_table(ds) is ds
