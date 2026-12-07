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

# Provenance: attribution-only reimplementation of the TransferTraj component layers
# (https://github.com/wtl52656/TransferTraj, reference snapshot
# ``TransferTraj/models/encode.py``); the upstream reference publishes no license, so
# no code is copied — operator-level semantics re-expressed independently; registered
# in NOTICE.

"""TransferTraj component layers (an operator-level semantics-aligned port of the model
definitions in ``TransferTraj/models/encode.py`` in the TransferTraj authors' public reference implementation — credit: https://github.com/wtl52656/TransferTraj: operator sequences,
construction order, and tensor-operation order aligned one by one, expression rewritten
from the reference's operator semantics (no line copied — the upstream publishes no
license), numerics unchanged; the checkpoint's state_dict key layout matches the reference).

Only the classes actually consumed by the TransferTraj main model are ported;
MultiLayerPerceptron / Regressor, unused in the reference, are not included.
SCMoE's ``NoisyTopkRouter`` injects ``randn_like`` noise even at inference time
(eval mode does not affect randn); this is inherent behavior of the reference
implementation and the port keeps the semantics—determinism of the evaluation
basis is controlled by the caller's seed.
"""

import math

import torch
from torch import nn
from torch.nn import functional as F

from ..embeddings.position import FourierEncode as _SharedFourierEncode
from ..embeddings.position import SinusoidalPE


class PositionalEncode(SinusoidalPE):
    """WS5 compat shim delegating to ``embeddings.position.SinusoidalPE``.

    Keeps the legacy ``PositionalEncode(hidden_size)`` call surface (positional
    and keyword) and the ``inv_freq`` state_dict key with its ``(dim/2,)``
    shape and ``1.0 / (10000.0 ** pair_steps)`` bit pattern; this is the
    transfertraj-PE row of the WS5 preset table and carries no math itself --
    the shared ``forward`` recomputes ``cat[sin, cos].view(B, T, -1)`` from
    the buffer verbatim.
    """

    def __init__(self, hidden_size):
        super().__init__(
            dim=hidden_size,
            layout="halves",
            store="inv_freq",
            buffer_name="inv_freq",
            freq_variant="inv_pow",
        )


class FourierEncode(_SharedFourierEncode):
    """WS5 compat shim delegating to ``embeddings.position.FourierEncode``.

    Keeps the legacy ``FourierEncode(embed_size)`` call surface (positional
    and keyword) and the ``omega`` / ``bias`` state_dict keys plus the plain
    ``div_term`` float attribute; this is the transfertraj-Fourier row of the
    WS5 preset table -- the shared class already reproduces the legacy
    initialiser and ``forward`` bit-for-bit, so nothing is overridden here.
    """

    def __init__(self, embed_size):
        super().__init__(embed_size=embed_size)


class NoisyTopkRouter(nn.Module):
    """Top-k MoE router whose logits are perturbed by a learned-noise draw.

    Returns the dense routing weights over all experts, the selected expert
    indices per token, and additionally the *noise-free* softmax weights.
    """

    def __init__(self, n_embed, num_experts, top_k):
        super().__init__()
        self.top_k = top_k
        self.topkroute_linear = nn.Linear(n_embed, num_experts)
        self.noise_linear = nn.Linear(n_embed, num_experts)

    def forward(self, mh_output):
        mh_logits = self.topkroute_linear(mh_output)
        noise_logits = self.noise_linear(mh_output)
        # softplus keeps the per-logit noise scale positive
        noise_scale = F.softplus(noise_logits)
        noise = torch.randn_like(mh_logits) * noise_scale
        noisy_logits = mh_logits + noise
        top_k_logits, indices = noisy_logits.topk(self.top_k, dim=-1)
        # drop the unselected experts out of the softmax entirely
        masked_logits = torch.full_like(noisy_logits, float("-inf"))
        sparse_logits = masked_logits.scatter(-1, indices, top_k_logits)
        weights = F.softmax(sparse_logits, dim=-1)
        return weights, indices, F.softmax(mh_logits, dim=-1)


class Expert(nn.Module):
    """One MoE expert: a bottleneck-free 4x MLP with ReLU and dropout."""

    def __init__(self, n_embd):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(n_embd, 4 * n_embd),
            nn.ReLU(),
            nn.Linear(4 * n_embd, n_embd),
            nn.Dropout(0.1),
        )

    def forward(self, x):
        return self.net(x)


class SCMoE(nn.Module):
    """Sparse top-k mixture of experts gated by the noisy router above."""

    def __init__(self, n_embed, num_experts=8, top_k=4):
        super().__init__()
        self.router = NoisyTopkRouter(n_embed, num_experts, top_k)
        experts = [Expert(n_embed) for _ in range(num_experts)]
        self.experts = nn.ModuleList(experts)
        self.top_k = top_k

    def forward(self, x):
        gating_output, indices, softmax_gating_output = self.router(x)
        final_output = torch.zeros_like(x)

        rows = x.view(-1, x.size(-1))
        row_gates = gating_output.view(-1, gating_output.size(-1))

        # one pass per expert: only the tokens that routed into it are run
        for i, expert in enumerate(self.experts):
            expert_mask = (indices == i).any(dim=-1)
            flat_mask = expert_mask.view(-1)

            if flat_mask.any():
                expert_output = expert(rows[flat_mask])
                # gate the expert's contribution by this row's routing weight
                gating_scores = row_gates[flat_mask, i].unsqueeze(1)
                weighted = expert_output * gating_scores
                final_output[expert_mask] += weighted.squeeze(1)

        return final_output, softmax_gating_output


class RoPE_Attention_float(nn.Module):
    """Causal attention whose rotary angles are driven by normalised
    coordinates (learned projection ``Wr``) instead of integer indices.
    """

    def __init__(self, hidd_dim):
        super().__init__()
        self.hidd_dim: int = hidd_dim
        self.wq = nn.Linear(self.hidd_dim, self.hidd_dim)
        self.wk = nn.Linear(self.hidd_dim, self.hidd_dim)
        self.wv = nn.Linear(self.hidd_dim, self.hidd_dim)
        # per-pair rotation frequencies from the 2-D coordinate
        self.Wr = nn.Linear(2, self.hidd_dim // 2, bias=False)

    def forward(self, x, norm_coord, causal_mask, batch_mask):
        q, k, v = self.wq(x), self.wk(x), self.wv(x)
        q, k = self.apply_rotary_emb(q, k, norm_coord)
        # attention with causal masking over the rotated queries/keys
        scale = math.sqrt(self.hidd_dim)
        scores = torch.matmul(q, k.transpose(1, 2)) / scale
        scores = scores.masked_fill(causal_mask, float("-inf"))
        scores = scores.masked_fill(batch_mask, float("-inf"))
        attn = F.softmax(scores.float(), dim=-1)
        return torch.matmul(attn, v)

    def apply_rotary_emb(self, xq, xk, norm_coord):
        # pair up adjacent channels and reinterpret each pair as a complex
        # number so the rotation becomes a plain complex multiplication
        pair_xq = xq.float().unflatten(-1, (-1, 2))
        pair_xk = xk.float().unflatten(-1, (-1, 2))
        xq_ = torch.view_as_complex(pair_xq)
        xk_ = torch.view_as_complex(pair_xk)
        _freqs_cis = self.precompute_freqs_cis(norm_coord)
        # rotate in the complex plane, then flatten the pairs back to channels
        xq_out = torch.view_as_real(xq_ * _freqs_cis).flatten(2)
        xk_rot = torch.view_as_real(xk_ * _freqs_cis).flatten(2)
        return xq_out.type_as(xq), xk_rot.type_as(xk)

    def precompute_freqs_cis(self, norm_coord):
        freqs = self.Wr(norm_coord)
        # unit-modulus complex rotations e ** (i * freq)
        return torch.polar(torch.ones_like(freqs), freqs)


class RTTE_Encoder(nn.Module):
    """Stack of RTTE encoder layers (self-attention block + sparse MoE FFN)."""

    def __init__(self, dim, layers, max_seq_len=10000):
        super().__init__()
        self.dim = dim
        self.max_seq_len = max_seq_len
        blocks = (RTTE_Encoder_layer(dim) for _ in range(layers))
        self.layers = nn.ModuleList(blocks)

    def forward(self, x, norm_coord, mask, src_key_padding_mask):
        # one extra singleton axis so the key padding broadcasts over queries
        src_key_padding_mask = src_key_padding_mask.unsqueeze(1)
        for layer in self.layers:
            x = layer(x, norm_coord, mask, src_key_padding_mask)
        return x


class RTTE_Encoder_layer(nn.Module):
    """Pre-norm style RTTE block: rotary attention, then the sparse MoE.

    ``wq`` / ``wk`` / ``wv`` / ``fc`` are unused by ``forward`` (attention
    lives inside ``RoPE_Attention_float``, the FFN inside ``MoE_fc``); they
    are constructed in the reference order to keep the state_dict key layout
    and the initialisation RNG stream identical to the reference model.
    """

    def __init__(self, dim: int, max_seq_len: int = 10000):
        super().__init__()
        self.dim = dim
        self.wq = nn.Linear(dim, dim)
        self.wk = nn.Linear(dim, dim)
        self.wv = nn.Linear(dim, dim)
        self.norm: nn.LayerNorm = nn.LayerNorm(dim)
        ffn = [nn.Linear(dim, dim), nn.ReLU(), nn.Linear(dim, dim)]
        self.fc = nn.Sequential(*ffn)
        self.MoE_fc = SCMoE(dim)
        self.fc_norm = nn.LayerNorm(dim)
        self.RoPE_Attention_float = RoPE_Attention_float(dim)

    def forward(self, x, norm_coord, causal_mask, batch_mask):
        x_attn = self.RoPE_Attention_float(x, norm_coord, causal_mask, batch_mask)
        x = self.norm(x + x_attn)
        final_output, _ = self.MoE_fc(x)
        x = self.fc_norm(x + final_output)
        return x
