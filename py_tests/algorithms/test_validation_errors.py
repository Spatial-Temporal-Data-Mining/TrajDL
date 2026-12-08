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

"""Negative tests for the typed raises installed by the assert sweep.

Every ``assert`` that the audit reclassified as a typed ``raise`` (the
argument-validation and lifecycle-guard classes) gets one test here: the
exception type plus a message substring that names the offending parameter
(and its value where the message carries it), so a message regression is
caught and not just a type change.

Construction is deliberately minimal: each case stops at the guard it
targets, so no checkpoint, dataset or CUDA device is needed. Modules that
import ``mamba_ssm`` at module scope skip where that optional package is
absent (``pytest.importorskip`` inside the test, so the non-mamba cases keep
running).
"""

import pytest
import torch


# --------------------------------------------------------- trajcl / trajsimi.py
def test_hitting_ratio_rejects_out_of_range_topk():
    from trajdl.algorithms.trajcl.trajsimi import TrajSimiLightning

    preds = torch.zeros(3, 3)
    with pytest.raises(ValueError, match="pred_topk and truth_topk must both be"):
        TrajSimiLightning.hitting_ratio(preds, preds, pred_topk=3, truth_topk=3)


# ------------------------------------------------------ trajmamba / helpers.py
def test_lamda_scheduler_rejects_inconsistent_length():
    from trajdl.algorithms.trajmamba.helpers import lamda_scheduler

    # negative warmup_epochs is the reachable misuse: it skips the warmup
    # branch and leaves one extra slice in the concatenated schedule
    with pytest.raises(ValueError, match="must equal the schedule length"):
        lamda_scheduler(0.0, 1.0, epochs=2, niter_per_ep=1, warmup_epochs=-1)


# ------------------------------------------------ trajmamba / mamba2_core.py (2)
def test_create_block_rejects_unknown_block_type():
    pytest.importorskip("mamba_ssm")
    from trajdl.algorithms.trajmamba.mamba2_core import create_block

    with pytest.raises(ValueError, match="block_type must be one of"):
        create_block(8, d_intermediate=0, block_type="Linear")


def test_mixer_model_rejects_unknown_block_type():
    pytest.importorskip("mamba_ssm")
    from trajdl.algorithms.trajmamba.mamba2_core import TrajMixerModel2

    with pytest.raises(ValueError, match="block_type must be one of"):
        TrajMixerModel2(
            d_model=8,
            n_layer=1,
            d_intermediate=0,
            aux_feature_size=0,
            block_type="Linear",
            # skip the triton LayerNorm branch so the guard is what raises
            fused_add_norm=False,
        )


# ----------------------------------------------------- trajmamba / trajclip.py
def test_trajclip_rejects_odd_d_model():
    pytest.importorskip("mamba_ssm")
    from trajdl.algorithms.trajmamba.trajclip import TrajClip

    # the parity guard runs before any argument is consumed, so placeholders
    # are enough for the rest of the signature
    with pytest.raises(ValueError, match="d_model must be even"):
        TrajClip(
            embed_size=8,
            d_model=3,
            road_embed=None,
            road_neighbors=None,
            poi_embed=None,
            poi_coors=None,
            spatial_border=None,
            high_order_feature_border=None,
            device=None,
        )


# ---------------------------------------------- trajmamba / trajectory_mamba.py
def test_trajectory_mamba_rejects_odd_d_model():
    pytest.importorskip("mamba_ssm")
    from trajdl.algorithms.trajmamba.trajectory_mamba import Trajectory_Mamba

    with pytest.raises(ValueError, match="d_model must be even"):
        Trajectory_Mamba(
            embed_size=8,
            d_model=3,
            num_road=4,
            spatial_border=None,
            high_order_feature_border=None,
            temporal_border=None,
            device=None,
        )


# ---------------------------------------------------------- unitraj / model.py
def test_unitraj_attention_rejects_odd_head_dim():
    from trajdl.algorithms.unitraj.model import Attention

    with pytest.raises(ValueError, match="head_dim must be even for RoPE"):
        Attention(embedding_dim=8, num_heads=1, head_dim=3, max_seq_len=8)


# --------------------------------------------------------- loss / sampled_softmax
def test_sampled_softmax_rejects_too_many_samples():
    from trajdl.loss import SampledSoftmaxLoss

    with pytest.raises(ValueError, match="num_samples must be smaller than num_words"):
        SampledSoftmaxLoss(
            weights=torch.zeros(10, 4),
            bias=torch.zeros(10, 1),
            num_words=10,
            num_samples=10,
        )


# ---------------------------------------------- datasets/modules/trajsimi.py:223
def test_train_collate_requires_setup(monkeypatch):
    from trajdl.datasets.modules import TrajSimiDataModule

    # a non-str tokenizer is stored as-is; the trajectory processing is stubbed
    # so the lifecycle guard (train_simi_matrix filled by setup()) is reached
    dm = TrajSimiDataModule(data_dir="unused", metric="edr", tokenizer=object())
    monkeypatch.setattr(
        dm,
        "_process_trajectories",
        lambda trajs: (torch.zeros(1, 1), torch.zeros(1, 1, 4), [1]),
    )

    with pytest.raises(RuntimeError, match="call setup"):
        dm._train_collate_fn([(0, None)])
