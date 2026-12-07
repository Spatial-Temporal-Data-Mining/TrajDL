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

# Provenance: attribution-only reimplementation of the BLUE embedding layers
# (https://github.com/slzhou-xy/BLUE, reference snapshot ``BLUE/model/embedding.py``);
# the upstream reference publishes no license, so no code is copied — the sinusoidal
# table lives in the shared ``embeddings.position.SinusoidalPE``; registered in NOTICE.

"""BLUE embedding layers: attribution-only reimplementation of the layers in
``BLUE/model/embedding.py`` of the BLUE authors' public repository (credit:
https://github.com/slzhou-xy/BLUE). The upstream reference publishes no license,
so nothing is copied from it; the operator-level semantics are preserved through
the shared position-embedding module and independent TrajDL-style definitions.
"""

import torch
from torch import nn

from ..embeddings.position import SinusoidalPE


class BluePosEmbedding(SinusoidalPE):
    """WS5-style compat shim delegating to ``embeddings.position.SinusoidalPE``.

    This was the sixth interleaved sinusoidal twin in the codebase, merged
    into the shared module as the blue row of the WS5 preset table: same
    preset as ctle (``interleaved`` / ``table`` / ``exp_neg_ratio`` /
    ``row_major`` / buffer ``pe``), because blue's frozen pre-refactor op
    order -- ``arange(...).float()`` then ``* -(log(10000)/d)`` then
    ``Tensor.exp()`` -- was measured bitwise-equal to the ctle formula
    (``torch.equal``, pinned by
    ``py_tests/algorithms/embeddings/test_blue_pe_gold.py`` alongside the
    frozen pre-refactor checksums).  Keeps the legacy
    ``BluePosEmbedding(d_model, max_len=512)`` call surface, the ``pe``
    buffer and the ``pe.pe`` checkpoint key path (blue parity fixture
    ``encoder.pe.pe``), and carries no math itself.

    Disclosed delta (no live caller): the legacy forward sliced
    ``pe[:, : x.shape[-2]]`` while the shared return-mode forward slices
    ``x.size(1)``.  Blue's model is the only caller and always feeds rank-3
    ``(B, T, C)`` (``model.py``: ``x = x + self.pe(x)``), where the two
    slices coincide bitwise -- pinned by the gold test above.
    """

    def __init__(self, d_model: int, max_len: int = 512):
        super().__init__(
            dim=d_model,
            max_len=max_len,
            layout="interleaved",
            store="table",
            buffer_name="pe",
            table_shape="row_major",
            forward_mode="return",
            freq_variant="exp_neg_ratio",
        )


class BlueSpaEmbedding(nn.Module):
    def __init__(self, c_in: int, d_model: int):
        super().__init__()
        self.linear = nn.Linear(c_in, d_model)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.linear(x)


class BlueTemporalEmbedding(nn.Module):
    """Temporal embedding: first half linear, second half periodic sine, concatenated to d_model dims."""

    def __init__(self, c_in: int, d_model: int):
        super().__init__()
        self.te_scale = nn.Linear(c_in, d_model // 2)
        self.te_periodic = nn.Linear(c_in, d_model // 2)

    def forward(self, t: torch.Tensor) -> torch.Tensor:
        out1 = self.te_scale(t)
        out2 = torch.sin(self.te_periodic(t))
        return torch.cat([out1, out2], -1)
