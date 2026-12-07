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

from unittest.mock import patch

import pyarrow as pa
import torch
from trajdl import Coordinate, CoordinateSystem, RectangleBoundary, Trajectory
from trajdl.common.samples import TrjSRSample
from trajdl.datasets.arrow import TrajectoryDataset
from trajdl.datasets.modules.trjsr import TrjSRDataModule


def _boundary():
    return RectangleBoundary(
        min_point=Coordinate.Wgs84(-8.735152, 40.953673),
        max_point=Coordinate.Wgs84(-8.156309, 41.307945),
    )


def test_trjsr_num_workers_default_auto_resolves():
    with patch("trajdl.datasets.modules.trjsr.get_num_cpus", return_value=5):
        dm = TrjSRDataModule(boundary=_boundary())
    assert dm.num_workers == 5


def test_trjsr_num_workers_explicit_passthrough():
    dm = TrjSRDataModule(boundary=_boundary(), num_workers=3)
    assert dm.num_workers == 3


def _tiny_traj(i: int, jitter: float = 0.0) -> Trajectory:
    """One Porto-region polyline with 3 points (jitter = LR degradation stand-in)."""
    return Trajectory.from_list(
        [[-8.70 + 0.01 * j + jitter, 41.10 + 0.01 * j] for j in range(3)],
        CoordinateSystem.Wgs84,
        entity_id=f"t{i}",
    )


def _write_four_dirs(tmp_path) -> None:
    """train/val HR dirs + LR dirs carrying the traj_idx feature table."""
    for split, n in (("train", 4), ("val", 2)):
        hr = TrajectoryDataset.init_from_seqs([_tiny_traj(i) for i in range(n)])
        hr.save(tmp_path / f"{split}_hr")
        lr = TrajectoryDataset.init_from_seqs([_tiny_traj(i, 0.0005) for i in range(n)])
        lr.with_feature_table(
            pa.table({"traj_idx": pa.array(list(range(n)), type=pa.int64())})
        )
        lr.save(tmp_path / f"{split}_lr")


def test_trjsr_setup_and_batch_face(tmp_path):
    """setup → dataloader 端到端牙齿（base 契约的收口配套）。

    base 契约的 checklist 要求 DataModule setup + dataloader 1 batch 形状
    检查：base 词汇的 train_ds/val_ds 由 setup 填充，batch 面是 TrjSRSample
    （LR/HR 图像张量，float32、[0, 1]、官方宽高），无 test 语料时
    test_dataloader 按 base 契约返回空列表。
    """
    _write_four_dirs(tmp_path)
    dm = TrjSRDataModule(
        train_hr_path=str(tmp_path / "train_hr"),
        train_lr_path=str(tmp_path / "train_lr"),
        val_hr_path=str(tmp_path / "val_hr"),
        val_lr_path=str(tmp_path / "val_lr"),
        boundary=_boundary(),
        batch_size=2,
        num_workers=0,
    )
    assert dm.train_ds is None and dm.val_ds is None and dm.test_ds is None

    dm.setup("fit")
    assert dm.train_ds is not None and dm.val_ds is not None
    assert dm.test_ds is None
    assert len(dm.train_ds) == 4 and len(dm.val_ds) == 2

    batch = next(iter(dm.train_dataloader()))
    assert isinstance(batch, TrjSRSample)
    assert batch.lr_images.shape == (2, 1, 128, 162)
    assert batch.hr_images.shape == (2, 1, 256, 324)
    assert batch.lr_images.dtype == torch.float32
    assert bool((batch.hr_images >= 0).all() and (batch.hr_images <= 1).all())

    val_batch = next(iter(dm.val_dataloader()))
    assert isinstance(val_batch, TrjSRSample)
    assert val_batch.hr_images.shape == (2, 1, 256, 324)

    assert dm.test_dataloader() == []
