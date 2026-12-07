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

"""UniTraj Lightning 封装与数据模块的基础单测."""

import numpy as np
import pytest
import torch
from trajdl import CoordinateSystem, trajdl_rust
from trajdl.algorithms.unitraj import UnitrajLightning
from trajdl.algorithms.unitraj.model import specified_mask_indices
from trajdl.common.samples import UniTrajSample
from trajdl.datasets import TrajectoryDataset
from trajdl.datasets.arrow.ext.unitraj import logarithmic_sampling_ratio
from trajdl.datasets.modules.unitraj import UnitrajDataModule

#: Coordinate statistics of the authors' sample corpus (corpus property; the
#: framework no longer carries a fallback pair).
NORM_MEAN = [5.3311563533497974e-05, -7.49477039789781e-05]
NORM_STD = [0.049923088401556015, 0.040688566863536835]


def test_logarithmic_sampling_ratio_boundaries():
    assert logarithmic_sampling_ratio(10) == 1.0
    assert logarithmic_sampling_ratio(36) == 1.0
    assert logarithmic_sampling_ratio(600) == pytest.approx(0.35)
    assert logarithmic_sampling_ratio(1000) == pytest.approx(0.35)
    mid = logarithmic_sampling_ratio(300)
    assert 0.35 < mid < 1.0


def test_unitraj_lightning_loss_matches_source_formula():
    torch.manual_seed(2026)
    module = UnitrajLightning(trajectory_length=200)
    module.eval()

    B, L = 2, 200
    traj = torch.randn(B, 2, L)
    atten = torch.ones(B, L)
    batch = UniTrajSample(
        trajectory=traj,
        attention_mask=atten,
        original=traj[:, :, 0],
        intervals=torch.randint(1, 900, (B, L)).float(),
        indices=torch.tensor([np.arange(100), np.arange(100)]),
    )
    loss, batch_size = module.compute_loss(batch, rng=np.random.RandomState(2026))

    atten_expanded = atten.unsqueeze(1).expand_as(traj)
    predicted_traj, mask = module.model(
        traj, batch.intervals, batch.indices, rng=np.random.RandomState(2026)
    )
    expected = torch.mean((predicted_traj - traj) ** 2 * mask * atten_expanded) / 0.5
    assert torch.equal(loss, expected)
    assert batch_size == B


def test_specified_mask_indices_repeatable_with_explicit_rng():
    a = specified_mask_indices(10, [7, 8], rng=np.random.RandomState(3))
    b = specified_mask_indices(10, [7, 8], rng=np.random.RandomState(3))
    assert np.array_equal(a[0], b[0]) and np.array_equal(a[1], b[1])
    c = specified_mask_indices(10, [7, 8], rng=np.random.RandomState(4))
    assert not np.array_equal(a[0], c[0])


def test_unitraj_lightning_configure_optimizers():
    module = UnitrajLightning(
        learning_rate=5e-4, scheduler_factor=0.3, scheduler_patience=4
    )
    out = module.configure_optimizers()
    optim = out["optimizer"]
    sched = out["lr_scheduler"]["scheduler"]
    assert out["lr_scheduler"]["monitor"] == "val_loss"
    assert optim.defaults["lr"] == 5e-4
    assert isinstance(sched, torch.optim.lr_scheduler.ReduceLROnPlateau)
    assert sched.factor == 0.3
    assert sched.patience == 4


def _tiny_l2(tmp_path, n=6, length=40):
    rng = np.random.RandomState(7)
    trajs = []
    for i in range(n):
        ts = (1_704_067_200 + np.arange(length) * 60).tolist()
        pts = [
            [116.4 + rng.randn() * 0.01, 39.9 + rng.randn() * 0.01]
            for _ in range(length)
        ]
        t = trajdl_rust.Trajectory.from_list(
            pts, coord_system=CoordinateSystem.Wgs84, entity_id=str(i)
        )
        t.ts_seq = ts
        t.start_ts = ts[0]
        trajs.append(t)
    path = tmp_path / "tiny_unitraj"
    TrajectoryDataset.init_from_seqs(trajs).save(path)
    return path


def test_unitraj_datamodule_batches(tmp_path):
    np.random.seed(11)
    torch.manual_seed(11)
    dm = UnitrajDataModule(
        data_path=str(_tiny_l2(tmp_path)),
        batch_size=3,
        num_workers=0,
        norm_mean=NORM_MEAN,
        norm_std=NORM_STD,
    )
    loader = dm.train_dataloader()
    batches = list(loader)
    assert len(batches) == 2
    for batch in batches:
        assert isinstance(batch, UniTrajSample)
        assert batch.batch_size == 3
        assert batch.trajectory.shape == (3, 2, 200)
        assert batch.attention_mask.shape == (3, 200)
        assert batch.intervals.shape == (3, 200)
        assert batch.intervals[:, 0].eq(0).all()
        assert batch.indices.shape == (3, 100)
        assert batch.trajectory.abs().max() < 1.0
