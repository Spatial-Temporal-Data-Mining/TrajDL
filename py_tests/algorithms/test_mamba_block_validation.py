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

"""Bad-input behaviour of the TrajMamba2 / Mamba2_fix blocks.

The module hard-imports ``mamba_ssm``, so the whole file skips where that
package is absent. Only CPU-reachable paths are covered, under the repo's
message-carrying-validation and missing-dependency rules: the typed
constructor validations, the two guards that raise a ``RuntimeError``
with install guidance (module globals monkeypatched to their "package
missing" value), and the internal invariants that must carry a message.
Kernel-running forwards are out of scope -- they need a CUDA device and
live in the ``slow`` markers of ``test_trajmamba.py``.
"""

import pytest
import torch

pytest.importorskip("mamba_ssm")

from trajdl.algorithms.trajmamba import mamba_block  # noqa: E402
from trajdl.algorithms.trajmamba.mamba_block import (  # noqa: E402
    Mamba2_fix,
    TrajMamba2,
)

D_MODEL = 64
B, L = 2, 4


class _FakeProcessGroup:
    """The two members the blocks read from a real process group."""

    def __init__(self, size, rank=0):
        self._size = size
        self._rank = rank

    def size(self):
        return self._size

    def rank(self):
        return self._rank


# ---------------------------------------------------------------- ① ValueError
def test_d_inner_must_be_divisible_by_world_size():
    with pytest.raises(ValueError) as excinfo:
        TrajMamba2(D_MODEL, d_inner=3, process_group=_FakeProcessGroup(2))
    message = str(excinfo.value)
    assert "d_inner" in message
    assert "d_inner=3" in message
    assert "world_size=2" in message


def test_ngroups_must_be_divisible_by_world_size():
    with pytest.raises(ValueError) as excinfo:
        TrajMamba2(D_MODEL, ngroups=3, process_group=_FakeProcessGroup(2))
    message = str(excinfo.value)
    assert "ngroups" in message
    assert "ngroups=3" in message
    assert "world_size=2" in message


def test_d_ssm_must_be_divisible_by_headdim():
    with pytest.raises(ValueError) as excinfo:
        TrajMamba2(D_MODEL, d_ssm=100, headdim=64)
    message = str(excinfo.value)
    assert "d_ssm" in message
    assert "d_ssm=100" in message
    assert "headdim" in message


@pytest.mark.parametrize(
    "a_init_range",
    [
        pytest.param((0, 1), id="low-not-positive"),
        pytest.param((16, 1), id="high-below-low"),
        pytest.param((-1, 16), id="negative-low"),
    ],
)
def test_a_init_range_must_be_positive_and_ordered(a_init_range):
    with pytest.raises(ValueError) as excinfo:
        TrajMamba2(D_MODEL, A_init_range=a_init_range)
    message = str(excinfo.value)
    assert "A_init_range" in message
    assert str(a_init_range) in message


# ------------------------------------------------------------- ② RuntimeError
def test_rmsnorm_requires_layernorm_gated(monkeypatch):
    monkeypatch.setattr(mamba_block, "RMSNormGated", None)
    with pytest.raises(RuntimeError) as excinfo:
        TrajMamba2(D_MODEL, rmsnorm=True)
    message = str(excinfo.value)
    assert "RMSNormGated" in message
    assert "pip install mamba-ssm" in message


@pytest.mark.parametrize(
    "block_factory",
    [
        pytest.param(lambda: TrajMamba2(D_MODEL), id="TrajMamba2"),
        pytest.param(
            lambda: Mamba2_fix(D_MODEL, use_mem_eff_path=False), id="Mamba2_fix"
        ),
    ],
)
def test_varlen_conv1d_requires_causal_conv1d(monkeypatch, block_factory):
    block = block_factory()
    monkeypatch.setattr(mamba_block, "causal_conv1d_fn", None)
    seq_idx = torch.zeros(B, L, dtype=torch.int32)
    with pytest.raises(RuntimeError) as excinfo:
        block(torch.randn(B, L, D_MODEL), seq_idx=seq_idx)
    message = str(excinfo.value)
    assert "causal-conv1d" in message
    assert "pip install causal-conv1d" in message


# -------------------------------------------------- ③ invariants keep a message
def test_forward_without_s4_requires_external_bcdt():
    block = TrajMamba2(D_MODEL, aux_feature_size=4)
    with pytest.raises(AssertionError, match="B/C/dt must be passed in"):
        block(torch.randn(B, L, D_MODEL))


def test_forward_deriving_bcdt_rejects_external_bcdt():
    block = TrajMamba2(D_MODEL)
    with pytest.raises(AssertionError, match="external B/C/dt must be None"):
        block(torch.randn(B, L, D_MODEL), B=torch.zeros(1))


@pytest.mark.parametrize(
    "block_factory",
    [
        pytest.param(lambda: TrajMamba2(D_MODEL), id="TrajMamba2"),
        pytest.param(
            lambda: Mamba2_fix(D_MODEL, use_mem_eff_path=False), id="Mamba2_fix"
        ),
    ],
)
def test_activation_invariant_carries_message(block_factory):
    block = block_factory()
    block.activation = "gelu"
    with pytest.raises(AssertionError, match="activation must be 'silu' or 'swish'"):
        block(torch.randn(B, L, D_MODEL))
