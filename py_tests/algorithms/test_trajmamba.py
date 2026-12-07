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

"""TrajMamba 算法层单测。

CPU 子集（MlpPredictor / helpers / 惰性导入边界）随默认 pytest 执行；模型
forward / loss / 训练步依赖 mamba_ssm CUDA 内核（triton），标记 ``slow`` 并在
测试内运行时门控，仅在具备 GPU 与 ``trajdl[mamba]`` 依赖的环境（外部调度 GPU 容器）以
``pytest -m slow`` 执行。
"""

import numpy as np
import pytest
import torch
from trajdl.algorithms.trajmamba.helpers import get_batch_mask, pack_input, pad_input

# shared asset builders (plain-named home per the underscore-naming rule);
# B / L / NUM_ROAD keep being re-exported from this module for the
# framework-test importers.
from py_tests.algorithms.trajmamba_assets import (
    NUM_ROAD,
    B,
    L,
    make_input_seq,
    make_poi,
    make_road_neighbors,
    require_mamba_gpu,
)

D_MODEL = 256

# kernel 形状对齐真实 run（configs/chengdu.json：d_model=256 / d_state=32 /
# d_inner=256 / add_bcdt_item=true）——mamba_ssm triton autotune 按隐层维度 N
# 选配置，tiny 形状会落入未经验证的配置分支（r2 实证：bwd kernel load_binary
# 报 misaligned address），故仅缩小 n_layer 与 batch 规模
MODEL_KW = {
    "embed_size": 64,
    "d_model": D_MODEL,
    "n_layer": 1,
    "d_state": 32,
    "headdim": 64,
    "d_inner": 256,
    "use_higher_features": True,
    "add_bcdt_item": True,
}
SPATIAL_BORDER = [[104.0, 30.0], [105.0, 31.0]]
HIGH_ORDER_BORDER = [[0.0, -5.0, 0.0], [30.0, 5.0, 360.0]]
TEMPORAL_BORDER = [[1_538_000_000.0, 0.0], [1_538_000_000.0 + 7 * 86400.0, 3600.0]]


def _has_mamba_ssm() -> bool:
    try:
        import mamba_ssm  # noqa: F401
    except ImportError:
        return False
    return True


def test_mlp_predictor_classification():
    from trajdl.algorithms.trajmamba.predictor import MlpPredictor

    torch.manual_seed(42)
    head = MlpPredictor(
        input_size=D_MODEL,
        hidden_size=32,
        output_size=10,
        pred_type="classification",
        spatial_border=[104.0, 105.0],
    )
    traj_h = torch.randn(B, D_MODEL)
    pred = head(traj_h)
    assert pred.shape == (B, 10)
    loss = head.loss(traj_h, torch.tensor([[1], [7]]))
    assert loss.ndim == 0 and torch.isfinite(loss)
    loss.backward()


def test_mlp_predictor_regression():
    from trajdl.algorithms.trajmamba.predictor import MlpPredictor

    torch.manual_seed(42)
    head = MlpPredictor(
        input_size=D_MODEL,
        hidden_size=32,
        output_size=2,
        pred_type="regression",
        spatial_border=[104.0, 105.0],
    )
    traj_h = torch.randn(B, D_MODEL)
    pred = head(traj_h)
    assert pred.shape == (B, 2)
    loss = head.loss(traj_h, torch.randn(B, 2))
    assert loss.ndim == 0 and torch.isfinite(loss)
    loss.backward()


def test_pack_pad_roundtrip():
    valid_lens = torch.tensor([L, L - 1])
    mask = get_batch_mask(B, L, valid_lens)
    assert mask.sum().item() == 1
    x = torch.arange(B * L, dtype=torch.float32).reshape(B, L, 1)
    packed, indices = pack_input(x, ~mask)
    assert packed.shape == (B * L - 1, 1)
    out = pad_input(packed, indices, B, L)
    expected = x.clone()
    expected[mask] = 0.0
    assert torch.equal(out, expected)


def test_lazy_import_boundary():
    import trajdl.algorithms.trajmamba as pkg

    if _has_mamba_ssm():
        assert callable(pkg.TrajClip)
    else:
        with pytest.raises(ImportError, match=r"trajdl\[mamba\]"):
            _ = pkg.TrajClip


@pytest.mark.slow
def test_trajclip_pretrain_training_step():
    require_mamba_gpu()
    from trajdl.algorithms.trajmamba import TrajClip

    torch.manual_seed(42)
    device = torch.device("cuda")
    road_embed = np.random.RandomState(0).randn(NUM_ROAD, 12).astype(np.float32)
    poi_embed, poi_coors = make_poi()
    model = TrajClip(
        road_embed=road_embed,
        road_neighbors=make_road_neighbors(),
        poi_embed=poi_embed,
        poi_coors=poi_coors,
        spatial_border=SPATIAL_BORDER,
        high_order_feature_border=HIGH_ORDER_BORDER,
        device=device,
        pois_dist_thres=300.0,
        poi_max_neighbors=2,
        **MODEL_KW,
    ).to(device)

    seq = make_input_seq().to(device)
    valid_lens = torch.tensor([L, L - 1], device=device)

    traj_h = model(seq, valid_lens)
    assert traj_h.shape == (B, D_MODEL)

    optimizer = torch.optim.Adam(model.parameters(), lr=1e-3)
    weight_before = model.traj_view["spatial_embed_layer"][0].weight.detach().clone()
    optimizer.zero_grad()
    loss, _ = model.loss(seq, valid_lens)
    assert loss.ndim == 0 and torch.isfinite(loss)
    loss.backward()
    optimizer.step()
    assert not torch.equal(
        weight_before, model.traj_view["spatial_embed_layer"][0].weight
    )


@pytest.mark.slow
def test_trajectory_mamba_student_training_step():
    require_mamba_gpu()
    from trajdl.algorithms.trajmamba import MEC, Trajectory_Mamba

    torch.manual_seed(42)
    device = torch.device("cuda")
    model = Trajectory_Mamba(
        num_road=NUM_ROAD,
        spatial_border=SPATIAL_BORDER,
        high_order_feature_border=HIGH_ORDER_BORDER,
        temporal_border=TEMPORAL_BORDER,
        device=device,
        **MODEL_KW,
    ).to(device)
    mec = MEC(
        embed_dim=D_MODEL,
        num_epoch=1,
        num_iter=4,
        batch_size=B,
        hidden_size=32,
        n=2,
        eps=512,
        warmup_epoch=0,
    ).to(device)

    seq = make_input_seq().to(device)
    valid_lens = torch.tensor([L, L - 1], device=device)
    teacher_h = torch.randn(B, D_MODEL, device=device)

    traj_h = model(seq, valid_lens)
    assert traj_h.shape == (B, D_MODEL)

    optimizer = torch.optim.Adam(
        list(model.parameters()) + list(mec.parameters()), lr=1e-3
    )
    weight_before = model.traj_view["spatial_embed_layer"][0].weight.detach().clone()
    optimizer.zero_grad()
    loss, new_valid_lens, _ = model.loss(
        seq, valid_lens, teacher_h, MEC_weight=1.0, MEC_loss=mec, it=0
    )
    assert loss.ndim == 0 and torch.isfinite(loss)
    assert new_valid_lens.shape == (B,)
    loss.backward()
    optimizer.step()
    assert not torch.equal(
        weight_before, model.traj_view["spatial_embed_layer"][0].weight
    )
