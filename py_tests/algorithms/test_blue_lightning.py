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

"""BLUE Lightning 模块单测：LR 调度与 timm 逐位对齐 + 模块冒烟/加载 roundtrip."""

import math

import numpy as np
import pytest
import torch
from trajdl.algorithms.blue import (
    BLUEClassifier,
    BlueCosineWarmup,
    BLUESelfSupervised,
)
from trajdl.common.samples import BluePretrainSample

from py_tests.algorithms.parity.fixture_generators import blue_batch

try:
    from timm.scheduler import CosineLRScheduler as _TimmCosine

    HAS_TIMM = True
except ImportError:
    HAS_TIMM = False


def _make_optimizer(lr: float = 1e-4):
    param = torch.nn.Parameter(torch.zeros(1))
    return torch.optim.Adam([param], lr=lr)


@pytest.mark.skipif(not HAS_TIMM, reason="timm 未安装")
@pytest.mark.parametrize("warmup_t", [5, 10])
def test_scheduler_bitwise_parity_vs_timm(warmup_t):
    """与 timm CosineLRScheduler 的 lr 序列逐位相等（含构造时刻与 30 之后）."""
    opt_t = _make_optimizer()
    opt_m = _make_optimizer()
    timm_sched = _TimmCosine(
        opt_t, t_initial=30, warmup_t=warmup_t, warmup_lr_init=1e-6, lr_min=1e-6
    )
    mine = BlueCosineWarmup(
        opt_m, t_initial=30, warmup_t=warmup_t, warmup_lr_init=1e-6, lr_min=1e-6
    )

    # 构造时刻：两者都应已把 lr 置为 warmup_lr_init（epoch 0 训练值）
    assert opt_t.param_groups[0]["lr"] == 1e-6
    assert opt_m.param_groups[0]["lr"] == 1e-6

    # 公式逐位一致：t = 0..35（覆盖 warmup、余弦衰减、t >= t_initial 的 lr_min 段）
    for t in range(36):
        mine.last_epoch = t
        assert mine.get_lr() == timm_sched._get_lr(t)

    # Lightning 逐 epoch 末 step() 的应用序列（epoch e 训练于 lr(e)）
    opt_m2 = _make_optimizer()
    mine2 = BlueCosineWarmup(
        opt_m2, t_initial=30, warmup_t=warmup_t, warmup_lr_init=1e-6, lr_min=1e-6
    )
    for t in range(1, 36):
        mine2.step()
        assert opt_m2.param_groups[0]["lr"] == timm_sched._get_lr(t)[0]


def _fixture_batch():
    # encoder forward 会就地修改 traj_len_*（cls 偏移，与源码一致），故逐次克隆
    # blue_batch.npz 不再是入库 blob：字节由 fixture_generators 现场重建并钉摘要
    batch = blue_batch()
    return dict(
        x=torch.from_numpy(batch["x"]).clone(),
        time_x=torch.from_numpy(batch["time_x"]).clone(),
        mask_y=torch.from_numpy(batch["mask_y"]).clone(),
        traj_len_s5=torch.from_numpy(batch["traj_len_s5"]).long().clone(),
        patch_len_s3=torch.from_numpy(batch["patch_len_s3"]).long().clone(),
        traj_len_s3=torch.from_numpy(batch["traj_len_s3"]).long().clone(),
        patch_len_s2=torch.from_numpy(batch["patch_len_s2"]).long().clone(),
        traj_len_s2=torch.from_numpy(batch["traj_len_s2"]).long().clone(),
    )


def _tiny_kwargs() -> dict:
    return dict(
        d_model=32,
        n_heads=4,
        d_ff=64,
        dropout=0.1,
        n_layers_s5=1,
        n_layers_s3=1,
        n_layers_s2=1,
        cls=True,
    )


def test_pretrain_module_step_and_optimizer():
    torch.manual_seed(2026)
    model = BLUESelfSupervised(**_tiny_kwargs())
    batch = BluePretrainSample(**_fixture_batch())
    loss = model.training_step(batch, 0)
    assert torch.isfinite(loss).item()

    cfg = model.configure_optimizers()
    assert set(cfg) == {"optimizer", "lr_scheduler"}
    scheduler = cfg["lr_scheduler"]["scheduler"]
    assert cfg["lr_scheduler"]["interval"] == "epoch"
    # 构造时刻 lr = warmup_lr_init；warmup 段（t=0..4）线性上升，t=5 起余弦
    assert scheduler.get_lr() == [1e-6]
    for t in range(1, 5):
        scheduler.step()
        expected = 1e-6 + t * ((1e-4 - 1e-6) / 5)
        assert scheduler.get_last_lr()[0] == expected
    scheduler.step()
    assert scheduler.get_last_lr()[0] == 1e-6 + 0.5 * (1e-4 - 1e-6) * (
        1 + math.cos(math.pi * 5 / 30)
    )


def test_classifier_roundtrip_and_freeze(tmp_path):
    torch.manual_seed(2026)
    pretrain = BLUESelfSupervised(**_tiny_kwargs())
    ckpt = tmp_path / "pretrain.ckpt"
    torch.save({"state_dict": pretrain.state_dict()}, ckpt)

    model = BLUEClassifier(
        pretrained_ckpt_path=str(ckpt), n_classes=3, **_tiny_kwargs()
    )
    batch = _fixture_batch()
    labels = torch.randint(0, 3, (batch["x"].shape[0],))
    logits = model(batch)
    assert logits.shape == (batch["x"].shape[0], 3)
    # encoder forward 就地修改 traj_len_*，第二次前向必须用全新 batch
    loss = model.training_step((_fixture_batch(), labels), 0)
    assert torch.isfinite(loss).item()
    # 权重确实来自预训练 ckpt
    assert torch.equal(
        model.net.spa_emb.linear.weight, pretrain.net.spa_emb.linear.weight
    )

    frozen = BLUEClassifier(
        pretrained_ckpt_path=str(ckpt), probe_linear=True, n_classes=3, **_tiny_kwargs()
    )
    assert all(not p.requires_grad for p in frozen.net.parameters())
    assert all(p.requires_grad for p in frozen.mlp.parameters())


def test_multi_cls_evaluation_matches_source():
    from trajdl.metrics.classification import multi_cls_evaluation

    preds = [
        np.array([[0.9, 0.05, 0.05], [0.1, 0.8, 0.1]]),
        np.array([[0.2, 0.3, 0.5]]),
    ]
    truths = [np.array([0, 1]), np.array([2])]
    res = multi_cls_evaluation(preds, truths, n_classes=3)
    assert res == {"Mi-F1": 1.0, "Ma-F1": 1.0}

    preds = [np.array([[0.9, 0.05, 0.05], [0.1, 0.8, 0.1]])]
    truths = [np.array([0, 2])]
    res = multi_cls_evaluation(preds, truths, n_classes=3)
    # class0 f1=1, class1 f1=0（无样本）, class2 f1=0 → macro=1/3
    assert res == {"Mi-F1": 0.5, "Ma-F1": 0.33333}
