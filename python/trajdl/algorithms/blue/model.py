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

# Provenance: attribution-only reimplementation of BLUE
# (https://github.com/slzhou-xy/BLUE, reference snapshot ``BLUE/model/network.py``);
# the upstream reference publishes no license, so no code is copied — operator-level
# semantics were re-expressed in TrajDL style; registered in NOTICE.

"""BLUE (KDD'25) multi-scale trajectory representation model.

Three-scale hierarchy: s5 (point level) → s3 (round-3 patch attention pooling)
→ s2 (round-2 patch pooling); the encoder aggregates bottom-up and the
decoder upsamples top-down with cross-attention. Pre-training objectives =
point-level spatial regression (6 dims: normalized lon/lat + fwd/bk dist +
fwd/bk az) and temporal-feature regression (6 dims: normalized
Second/Minute/Hour/DayOfWeek/DayOfMonth/DayOfYear).
Provenance: attribution-only reimplementation of the model definitions in
``BLUE/model/network.py`` of the BLUE authors' public repository (credit:
https://github.com/slzhou-xy/BLUE). The upstream reference publishes no
license, so nothing is copied from it: the architecture's operator sequence
and call order were aligned item by item at the operator level and re-expressed
in TrajDL style, leaving zero verbatim-overlap lines with the upstream.
"""

from dataclasses import dataclass

import torch
import torch.nn.functional as F
from torch import nn

from .embedding import BluePosEmbedding, BlueSpaEmbedding, BlueTemporalEmbedding


@dataclass
class BlueConfig:
    d_model: int = 128
    n_heads: int = 4
    d_ff: int = 512
    dropout: float = 0.1
    n_layers_s5: int = 2
    n_layers_s3: int = 4
    n_layers_s2: int = 2
    cls: bool = True
    n_classes: int = 3
    batch_size: int = 256


def _pad_mask(lengths: torch.Tensor, width: int) -> torch.Tensor:
    """True marks padding slots: the column index is at or beyond the sample's valid length in ``[B, width]``."""
    return torch.arange(width, device=lengths.device).unsqueeze(0) >= lengths.unsqueeze(
        1
    )


def _group_offsets(counts: torch.Tensor) -> torch.Tensor:
    """Start offset of each group (excluding the offset after the last group): ``[0, c0, c0 + c1, ...]``.

    Slices the ``counts`` tensor directly (int64) so the offsets stay on the
    same device as counts — under CUDA, round-tripping through a host list
    would make the later group_of_member indexing fail across devices.
    """
    return torch.cumsum(F.pad(counts[:-1], (1, 0)), dim=0)


def _group_members(counts: torch.Tensor) -> torch.Tensor:
    """Group id of each member: ``[0, 0, 1, 2, 2, ...]``, length = sum(counts)."""
    return torch.repeat_interleave(
        torch.arange(counts.size(0), device=counts.device), counts
    )


def _regroup(
    src: torch.Tensor,
    group_of_member: torch.Tensor,
    starts: torch.Tensor,
    n_groups: int,
    width: int,
    fill: torch.Tensor,
) -> torch.Tensor:
    """Scatter the flattened ``[sum(counts), D]`` back into ``[n_groups, width, D]`` by (group id, within-group index).

    Within-group index = the member's global index minus its group start;
    padding rows keep the fill value (zeros) untouched.
    """
    dense = fill.new_zeros(n_groups, width, src.size(-1))
    within = (
        torch.arange(src.size(0), device=group_of_member.device)
        - starts[group_of_member]
    )
    dense[group_of_member, within] = src
    return dense


def _pool_to_groups(
    points: torch.Tensor, counts: torch.Tensor, scorer: nn.Module
) -> torch.Tensor:
    """Slice the flat point set into patches by consecutive counts and take the attention-weighted sum (softmax-normalized).

    Operator order matches the source: scatter into padded patches → score →
    set padding-slot scores to -inf → softmax along the patch dimension →
    weighted sum.
    """
    width = counts.max().item()
    padded = _regroup(
        points,
        _group_members(counts),
        _group_offsets(counts),
        counts.size(0),
        width,
        points,
    )
    score = scorer(padded)
    score[_pad_mask(counts, width)] = float("-inf")
    score = torch.softmax(score, dim=1)
    return torch.sum(score * padded, dim=1)


def _redistribute_to_trajs(
    pooled: torch.Tensor,
    counts_per_traj: torch.Tensor,
    fill: torch.Tensor,
) -> tuple[torch.Tensor, int]:
    """Redistribute the flat patch sequence back to ``[n_traj, max_len, D]`` by each trajectory's patch count; returns (tensor, max_len)."""
    max_len = counts_per_traj.max().item()
    aligned = _regroup(
        pooled,
        _group_members(counts_per_traj),
        _group_offsets(counts_per_traj),
        counts_per_traj.size(0),
        max_len,
        fill,
    )
    return aligned, max_len


class BlueDecoder(nn.Module):
    """Top-down decoder: s2 → s3 → s5; each level first applies cross-attention to the level above, then self-attention."""

    def __init__(self, config: BlueConfig):
        super().__init__()
        d_model, n_heads, d_ff, dropout = (
            config.d_model,
            config.n_heads,
            config.d_ff,
            config.dropout,
        )

        def _stack(n_layers: int) -> nn.TransformerEncoder:
            layer = nn.TransformerEncoderLayer(
                d_model=d_model,
                nhead=n_heads,
                dim_feedforward=d_ff,
                dropout=dropout,
                batch_first=True,
            )
            return nn.TransformerEncoder(layer, num_layers=n_layers)

        self.decoder_s2 = _stack(config.n_layers_s2)

        self.decoder_up_s3_cross_attn = nn.MultiheadAttention(
            embed_dim=d_model, num_heads=n_heads, dropout=dropout, batch_first=True
        )
        self.decoder_up_s3_attn = nn.MultiheadAttention(
            embed_dim=d_model, num_heads=n_heads, dropout=dropout, batch_first=True
        )
        self.decoder_s3 = _stack(config.n_layers_s3)

        self.decoder_up_s5_cross_attn = nn.MultiheadAttention(
            embed_dim=d_model, num_heads=n_heads, dropout=dropout, batch_first=True
        )
        self.decoder_up_s5_attn = nn.MultiheadAttention(
            embed_dim=d_model, num_heads=n_heads, dropout=dropout, batch_first=True
        )
        self.decoder_s5 = _stack(config.n_layers_s5)

    def forward(self, x_s5, x_s3, x_s2, traj_len_s5, traj_len_s3, traj_len_s2):
        # 注意：encoder 在 cls 开启时已就地 +1 过各级 traj_len，这里直接用
        mask_s2 = _pad_mask(traj_len_s2, traj_len_s2.max().item())
        mask_s3 = _pad_mask(traj_len_s3, traj_len_s3.max().item())
        mask_s5 = _pad_mask(traj_len_s5, traj_len_s5.max().item())

        x_s2 = self.decoder_s2(x_s2, src_key_padding_mask=mask_s2)

        h_s3 = self.decoder_up_s3_cross_attn(
            query=x_s3, key=x_s2, value=x_s2, key_padding_mask=mask_s2
        )[0]
        h_s3 = self.decoder_up_s3_attn(
            query=h_s3, key=h_s3, value=h_s3, key_padding_mask=mask_s3
        )[0]
        x_s3 = self.decoder_s3(h_s3 + x_s3, src_key_padding_mask=mask_s3)

        h_s5 = self.decoder_up_s5_cross_attn(
            query=x_s5, key=x_s3, value=x_s3, key_padding_mask=mask_s3
        )[0]
        h_s5 = self.decoder_up_s5_attn(
            query=h_s5, key=h_s5, value=h_s5, key_padding_mask=mask_s5
        )[0]
        x_s5 = self.decoder_s5(h_s5 + x_s5, src_key_padding_mask=mask_s5)

        return x_s5


def _patch_score_head(width: int) -> nn.Sequential:
    """Shared attention-scoring head: project to width → normalize → ReLU → score each
    patch to a single logit. One factory feeds both pooling rounds (s5→s3, s3→s2),
    so both heads keep the reference's layer order — and with it the positional
    state_dict key layout of ``nn.Sequential``.
    """
    return nn.Sequential(
        nn.Linear(width, width),
        nn.LayerNorm(width),
        nn.ReLU(inplace=True),
        nn.Linear(width, 1),
    )


class BlueEncoder(nn.Module):
    """Bottom-up encoder: encode s5 → attention-pool patches into s3 → pool again into s2."""

    def __init__(self, config: BlueConfig):
        super().__init__()
        d_model, n_heads, d_ff, dropout = (
            config.d_model,
            config.n_heads,
            config.d_ff,
            config.dropout,
        )

        self.cls = config.cls
        self.cls_token = None
        if self.cls:
            self.cls_token = nn.Parameter(torch.randn(d_model))

        self.pe = BluePosEmbedding(d_model)
        self.dropout = nn.Dropout(dropout)

        self.encoder_s5 = nn.TransformerEncoder(
            nn.TransformerEncoderLayer(
                d_model=d_model,
                nhead=n_heads,
                dim_feedforward=d_ff,
                dropout=dropout,
                batch_first=True,
            ),
            num_layers=config.n_layers_s5,
        )
        self.encoder_s3 = nn.TransformerEncoder(
            nn.TransformerEncoderLayer(
                d_model=d_model,
                nhead=n_heads,
                dim_feedforward=d_ff,
                dropout=dropout,
                batch_first=True,
            ),
            num_layers=config.n_layers_s3,
        )
        self.encoder_s2 = nn.TransformerEncoder(
            nn.TransformerEncoderLayer(
                d_model=d_model,
                nhead=n_heads,
                dim_feedforward=d_ff,
                dropout=dropout,
                batch_first=True,
            ),
            num_layers=config.n_layers_s2,
        )

        self.patch_attn_s3 = _patch_score_head(d_model)
        self.patch_attn_s2 = _patch_score_head(d_model)

    def forward(
        self, x, traj_len_s5, traj_len_s3, patch_len_s3, traj_len_s2, patch_len_s2
    ):
        # ---- s5：可选 cls 前缀 + 位置编码 + 编码 ----
        if self.cls_token is not None:
            cls_pad = self.cls_token.unsqueeze(0).repeat(x.size(0), 1, 1)
            x = torch.cat([cls_pad, x], dim=1)
            traj_len_s5 += 1  # 就地 +1，与源码行为一致（调用方张量同步增长）

        mask = _pad_mask(traj_len_s5, traj_len_s5.max().item())

        x = x + self.pe(x)
        x_s5 = self.encoder_s5(x, src_key_padding_mask=mask)

        # ---- s5 -> s3：剥 cls、按 patch 池化、回填轨迹轴、编码 ----
        if self.cls_token is not None:
            body = x_s5[:, 1:]
            mask = mask[:, 1:]
            cls_row = x_s5[:, 0]
        else:
            body = x_s5
            cls_row = None

        valid = mask.reshape(-1)
        body = body.reshape(-1, body.size(-1))[~valid]

        x_s3 = _pool_to_groups(body, patch_len_s3, self.patch_attn_s3)
        x_s3_aligned, max_len = _redistribute_to_trajs(x_s3, traj_len_s3, x)

        if cls_row is not None:
            max_len += 1
            traj_len_s3 += 1
            x_s3 = torch.cat([cls_row.unsqueeze(1), x_s3_aligned], dim=1)
        else:
            x_s3 = x_s3_aligned
        mask = _pad_mask(traj_len_s3, max_len)
        x_s3 = x_s3 + self.pe(x_s3)
        x_s3 = self.encoder_s3(x_s3, src_key_padding_mask=mask)

        # ---- s3 -> s2：与 s5 -> s3 完全同构，仅 patch/长度换到 s2 粒度 ----
        if self.cls_token is not None:
            body = x_s3[:, 1:]
            mask = mask[:, 1:]
            cls_row = x_s3[:, 0]
        else:
            body = x_s3
            cls_row = None

        valid = mask.reshape(-1)
        body = body.reshape(-1, body.size(-1))[~valid]

        x_s2 = _pool_to_groups(body, patch_len_s2, self.patch_attn_s2)
        x_s2_aligned, max_len = _redistribute_to_trajs(x_s2, traj_len_s2, x)

        if cls_row is not None:
            max_len += 1
            traj_len_s2 += 1
            x_s2 = torch.cat([cls_row.unsqueeze(1), x_s2_aligned], dim=1)
        else:
            x_s2 = x_s2_aligned
        mask = _pad_mask(traj_len_s2, max_len)
        assert ((~mask).sum(dim=1) == traj_len_s2).all().item() is True, (
            f"pad mask must keep every trajectory's real length, expected "
            f"traj_len_s2={traj_len_s2.tolist()}, got "
            f"{(~mask).sum(dim=1).tolist()}"
        )
        x_s2 = x_s2 + self.pe(x_s2)
        x_s2 = self.encoder_s2(x_s2, src_key_padding_mask=mask)

        return x_s5, x_s3, x_s2


class BlueNet(nn.Module):
    """BLUE pre-training network: dual embeddings + multi-scale encoder/decoder + spatial and temporal regression heads."""

    def __init__(self, config: BlueConfig):
        super().__init__()
        self.cls = config.cls
        self.spa_emb = BlueSpaEmbedding(6, config.d_model)
        self.time_emb = BlueTemporalEmbedding(6, config.d_model)
        self.encoder = BlueEncoder(config)
        self.decoder = BlueDecoder(config)
        self.predictor_spa = nn.Sequential(
            nn.Linear(config.d_model, config.d_model),
            nn.ReLU(inplace=True),
            nn.Linear(config.d_model, 6),
        )
        self.predictor_time = nn.Sequential(
            nn.Linear(config.d_model, config.d_model),
            nn.ReLU(inplace=True),
            nn.Linear(config.d_model, 6),
        )

    def forward_encoder(self, data) -> torch.Tensor:
        """For retrieval/downstream use: returns each trajectory's cls vector (first slot of s2) in the batch."""
        x = self.spa_emb(data["x"]) + self.time_emb(data["time_x"])
        _, _, x_s2 = self.encoder(
            x,
            data["traj_len_s5"],
            data["traj_len_s3"],
            data["patch_len_s3"],
            data["traj_len_s2"],
            data["patch_len_s2"],
        )
        return x_s2[:, 0]

    def forward_loss(self, data):
        x = self.spa_emb(data["x"]) + self.time_emb(data["time_x"])

        # cls 存在时 encoder 内部对 traj_len_* 做 +1，与源码一致（就地修改）
        x_s5, x_s3, x_s2 = self.encoder(
            x,
            data["traj_len_s5"],
            data["traj_len_s3"],
            data["patch_len_s3"],
            data["traj_len_s2"],
            data["patch_len_s2"],
        )
        x_s5_out = self.decoder(
            x_s5,
            x_s3,
            x_s2,
            data["traj_len_s5"],
            data["traj_len_s3"],
            data["traj_len_s2"],
        )

        # 剥掉 cls 位，仅保留点级输出
        x_s5_out = x_s5_out[:, 1:]

        keep = data["mask_y"].reshape(-1).bool()
        x_s5_out = x_s5_out.reshape(-1, x_s5_out.shape[-1])[keep]

        spa_loss = F.mse_loss(
            self.predictor_spa(x_s5_out),
            data["x"].reshape(-1, data["x"].shape[-1])[keep],
        )
        time_loss = F.mse_loss(
            self.predictor_time(x_s5_out),
            data["time_x"].reshape(-1, data["time_x"].shape[-1])[keep],
        )

        return spa_loss, time_loss
