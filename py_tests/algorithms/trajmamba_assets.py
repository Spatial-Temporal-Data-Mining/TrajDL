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

"""Shared TrajMamba test-asset builders (deterministic, seeded).

House convention:
test-fixture builders that several test modules share live in a plain-named
helper module, not behind underscore imports of another test module.  The
kernel shapes below stay aligned with the real run (configs/chengdu.json:
d_model=256 / d_state=32 / d_inner=256 / add_bcdt_item=true) — mamba_ssm
triton autotune selects its config by the hidden dimension N, and tiny
shapes land in an unvalidated config branch (r2 evidence: bwd kernel
load_binary reports "misaligned address"), so only n_layer and the batch
scale are reduced here.
"""

import numpy as np
import pytest
import torch
from trajdl.algorithms.trajmamba.feature_layout import NUM_FEATURES

B, L = 2, 4
NUM_ROAD = 8
NUM_POI = 4


def require_mamba_gpu():
    """Skip-gate for tests that execute the mamba_ssm / triton CUDA kernels."""
    pytest.importorskip("mamba_ssm")
    if not torch.cuda.is_available():
        pytest.skip("TrajMamba kernels (mamba_ssm / triton) require a CUDA device")


def make_input_seq() -> torch.Tensor:
    ts = 1_538_000_000 + torch.arange(L, dtype=torch.float32) * 600.0
    cols = [
        torch.linspace(104.1, 104.13, L).repeat(B, 1),
        torch.linspace(30.1, 30.13, L).repeat(B, 1),
        ts.repeat(B, 1),
        (torch.arange(L, dtype=torch.float32) * 600.0).repeat(B, 1),
        (torch.arange(L) % NUM_ROAD).float().repeat(B, 1),
        torch.full((B, L), 10.0),
        torch.full((B, L), 0.5),
        torch.full((B, L), 90.0),
    ]
    seq = torch.stack(cols, dim=-1)
    assert seq.shape == (B, L, NUM_FEATURES)
    return seq


def make_road_neighbors() -> dict:
    sets = (np.arange(NUM_ROAD * 3).reshape(NUM_ROAD, 3) % NUM_ROAD).astype(np.int64)
    num = np.array([3, 2, 1, 2, 3, 1, 2, 3], dtype=np.int64)
    weight = np.random.RandomState(0).rand(NUM_ROAD, 3, 2).astype(np.float32)
    return {
        "road_neighbors_sets": sets,
        "road_neighbors_num": num,
        "road_neighbors_weight": weight,
    }


def make_poi():
    embed = np.random.RandomState(1).randn(NUM_POI, 12).astype(np.float32)
    coors = np.array(
        [[104.10, 30.10], [104.1005, 30.1005], [104.101, 30.101], [104.1015, 30.1015]],
        dtype=np.float64,
    )
    return embed, coors


def write_assets(tmp_path):
    """Materialize the four corpus asset files under ``tmp_path``."""
    road_embed = np.random.RandomState(0).randn(NUM_ROAD, 12).astype(np.float32)
    np.save(tmp_path / "road_embed.npy", road_embed)
    poi_embed, poi_coors = make_poi()
    np.save(tmp_path / "poi_embed.npy", poi_embed)
    np.save(tmp_path / "poi_coors.npy", poi_coors)
    np.savez(tmp_path / "road_neighbors.npz", **make_road_neighbors())
