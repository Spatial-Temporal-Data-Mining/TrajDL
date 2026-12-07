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

# Masked trajectory backbone of TrajMamba, rebuilt by TrajDL from the model
# definitions in the TrajMamba authors' public reference implementation: the
# wording below is TrajDL's own, while the tensor-operation order and
# numerics stay aligned with the reference implementation.

import time

import numpy as np
import torch
import torch.nn.functional as F
from einops import rearrange, repeat
from mamba_ssm import Mamba
from torch import nn

from .encode import FourierEncode
from .feature_layout import FEATURE_COL_GROUPS, MAX_TRIP_LEN
from .helpers import (
    get_batch_mask,
    lamda_scheduler,
    pack_input,
    pad_input,
    tokenize_timestamp,
)
from .mamba2_core import TrajMixerModel2


class GateMask(nn.Module):
    """Predicts a per-point keep probability that truncates each trajectory to
    its most informative prefix.

    A learnable position prior ``mu`` (one vector per trajectory step) is
    modulated by the local trend of the input sequence through a single Mamba
    layer; the strongest three channels vote for the score of every token.
    """

    def __init__(
        self, d_model, expand=2, sigma=0.5, pooling_method="sigmoid", device=None
    ):
        super().__init__()
        # per-position learnable prior over MAX_TRIP_LEN steps
        self.mu = nn.Parameter(torch.randn(MAX_TRIP_LEN, d_model))
        self.sigma = sigma  # std of the training-time noise, read by cal_mask_loss
        self.based = 0.5
        self.device = device
        self.pooling_method = pooling_method
        # trend modulator: a bare Mamba layer lacks the Block-level
        # LayerNorms, so both are kept here to stop intermediate values from
        # drifting
        self.trend_func = Mamba(
            d_model=d_model, dtype=torch.float32, expand=expand, device=device
        )
        self.pre_norm = nn.LayerNorm(d_model, eps=1e-5, device=device)
        self.final_norm = nn.LayerNorm(d_model, eps=1e-5, device=device)

    def forward(
        self,
        hidden_state,
        valid_lens,
        batch_arr,
        batch_mask,
        cu_seqlens=None,
        seq_idx=None,
    ):
        """Score every point and turn the scores into a keep mask.

        Parameters
        ----------
        hidden_state : FloatTensor
            Mask-view features, shape (B, L, H).
        valid_lens : LongTensor
            Valid length of every trajectory.
        batch_arr : IntTensor
            Row indices, shape (B,).
        batch_mask : BoolTensor
            Padding mask, shape (B, L).

        Returns
        -------
        tuple
            (keep mask FloatTensor (B, L), masked lengths LongTensor,
            widest masked length int, raw scores FloatTensor (B, L))
        """
        prior = self.mu[: hidden_state.size(1)].unsqueeze(0)

        scores = self.refactor_mask(
            prior, hidden_state, seq_idx, cu_seqlens
        )  # (B, L, H)
        scores = scores.topk(k=3, dim=-1)[0].mean(
            dim=-1
        )  # (B, L, H) -> (B, L), scored per token

        # stochastic exploration around the score while training; the raw
        # scores are what gets returned and regularised by the mask loss
        probe = (
            scores
            if not self.training
            else scores + torch.normal(0, self.sigma, scores.shape, device=self.device)
        )
        keep_mask = self.hard_sigmoid(probe.masked_fill(batch_mask, 0))
        # first and last valid points are always kept
        keep_mask[:, 0] = 1.0
        keep_mask[batch_arr, valid_lens - 1] = 1.0

        kept_lens = (keep_mask != 0).sum(
            dim=-1
        )  # length left per trajectory after masking
        kept_L = kept_lens.max().item()  # widest masked length in this batch

        return keep_mask, kept_lens, kept_L, scores

    def refactor_mask(self, mu, x, seq_idx=None, cu_seqlens=None):
        """Modulate the position prior ``mu`` by the residual-normalised trend
        of ``x``.

        Returns the modulated prior with the broadcast shape of (B, L, H).
        """
        residual = x
        trend = self.trend_func(self.pre_norm(residual))
        trend = self.final_norm(trend + residual)  # residual connection + norm

        mu = mu + self.based

        mu = mu * torch.sigmoid(mu * trend)

        return mu

    def hard_sigmoid(self, x):
        """clamp-based surrogate of the sigmoid gate."""
        return torch.clamp(x, 0.0, 1.0)


class MEC(nn.Module):
    """Maximum Entropy Coding loss between two embedding views.

    Liu X, Wang Z, Li Y, et al. Self-Supervised Learning via Maximum Entropy
    Coding. NeuralIPS 2022.
    """

    def __init__(
        self,
        embed_dim,
        num_epoch,
        num_iter,
        batch_size,
        hidden_size=256,
        n=5,
        eps=512,
        warmup_epoch=10,
    ):
        super().__init__()
        self.n = n  # order of the truncated log-det series
        # non-linear casting applied on top of the encoder embeddings
        self.predictor = nn.Sequential(
            nn.Linear(embed_dim, hidden_size, bias=False),
            nn.BatchNorm1d(hidden_size),
            nn.ReLU(inplace=True),
            nn.Linear(hidden_size, embed_dim),
        )
        # decay 8x -> 1x of the MEC temperature d/Nϵ2, with a linear warmup
        mec_temperature = 1 / (batch_size * eps / embed_dim)
        self.lamda_schedule = lamda_scheduler(
            8 / mec_temperature,
            1 / mec_temperature,
            num_epoch,
            num_iter,
            warmup_epochs=warmup_epoch,
        )

    def forward(self, z, p, batch_size, it):
        """MEC value between student embedding ``z`` (through the predictor)
        and teacher embedding ``p`` at schedule step ``it``.
        """
        # MEC against the (detached) teacher embedding of the other view
        z_proj = self.predictor(z)
        lamda_inv = self.lamda_schedule[it]
        score = self.mec(p, z_proj, lamda_inv) / batch_size
        return -1 * score * lamda_inv

    def mec(self, z1, z2, lamda_inv):
        """trace of the truncated log series of the normalised cross-similarity."""
        left, right = F.normalize(z1), F.normalize(z2)
        c = torch.mm(left, right.transpose(0, 1)) / lamda_inv  # (B, B)
        power = c
        sum_p = torch.zeros_like(c)
        # log det(I - c) ~ -sum_k c^k / k, truncated at order n, alternating sign
        sign = 1
        for k in range(1, self.n + 1):
            if k > 1:
                power = torch.mm(power, c)
            if (k + 1) % 2 == 0:
                sum_p += sign * power / k
            else:
                sum_p -= sign * power / k
        trace = torch.trace(sum_p)
        return trace


class Trajectory_Mamba(nn.Module):
    """Trajectory backbone of TrajMamba: embeds trajectories with a masked
    varlen Traj-Mamba encoder and exposes the mask score for self-supervision.
    """

    def __init__(
        self,
        embed_size,
        d_model,
        num_road,
        spatial_border,
        high_order_feature_border,
        temporal_border,
        device,
        use_higher_features=True,
        n_layer=4,
        d_state=128,
        headdim=64,
        d_inner=0,
        use_S4_form=False,
        add_bcdt_item=False,
        mask_weight=0.5,
    ):
        """Build the masked Traj-Mamba backbone.

        Parameters
        ----------
        embed_size : int
            Width of the learnable embedding tables.
        d_model : int
            Width of the sequence model.
        num_road : int
            Size of the road vocabulary.
        spatial_border : list
            [[x_min, y_min], [x_max, y_max]] for the spatial columns.
        high_order_feature_border : list
            [[x_min, y_min], [x_max, y_max]] for the high-order columns.
        temporal_border : list
            [[lo, lo], [hi, hi]] bounds for the temporal columns.
        device :
            Placement of every parameter.
        use_higher_features : bool, optional
            Feed high-order features into the encoder. Defaults to True.
        n_layer : int, optional
            Number of stacked Traj-Mamba blocks. Defaults to 4.
        d_state : int, optional
            State size of the Traj-SSM. Defaults to 128.
        headdim : int, optional
            Head dimension of the Traj-SSM. Defaults to 64.
        d_inner : int, optional
            Inner width of the Traj-Mamba blocks; 0 means 2*d_model.
        mask_weight : float, optional
            Weight of the mask loss. Defaults to 0.5.
        """
        super().__init__()
        if d_model % 2 != 0:
            raise ValueError(f"d_model must be even, got d_model={d_model}")
        # layout of the raw batch columns
        self.spatial_size = len(FEATURE_COL_GROUPS["spatial"])
        self.temporal_size = len(FEATURE_COL_GROUPS["temporal"])
        self.high_order_feature_size = len(FEATURE_COL_GROUPS["high_order_features"])
        self.num_road = num_road
        # the backbone width doubles as the output width
        self.output_size = d_model
        self.device = device
        # per-column normalisation ranges are dataset constants: like every
        # other frozen tensor here they must stay out of gradient updates
        self.spatial_border = nn.Parameter(
            torch.tensor(spatial_border), requires_grad=False
        )
        self.temporal_border = nn.Parameter(
            torch.tensor(temporal_border), requires_grad=False
        )
        self.high_order_feature_border = nn.Parameter(
            torch.tensor(high_order_feature_border), requires_grad=False
        )
        self.use_higher_features = use_higher_features

        self.mask_generator = GateMask(
            device=device, d_model=self.spatial_size + self.temporal_size + 1
        )

        half = d_model // 2
        self.traj_view = nn.ModuleDict(
            dict(
                spatial_embed_layer=nn.Sequential(
                    nn.Linear(self.spatial_size, embed_size),
                    nn.LeakyReLU(),
                    nn.Linear(embed_size, half),
                ),
                temporal_embed_modules=nn.ModuleList(
                    [FourierEncode(embed_size) for _ in range(5)]
                ),
                # last two tokens are the fine-grained time features
                fine_temporal_embed_layer=nn.Sequential(
                    nn.LeakyReLU(), nn.Linear(embed_size * 2, half)
                ),
                # first three tokens are the coarse-grained time features
                coarse_temporal_embed_layer=nn.Sequential(
                    nn.LeakyReLU(), nn.Linear(embed_size * 3, half)
                ),
                road_index_embed_layer=nn.Sequential(
                    nn.Embedding(num_road, embed_size),
                    nn.LayerNorm(embed_size),
                    nn.Linear(embed_size, half),
                ),
                seq_encoder=TrajMixerModel2(
                    d_model=d_model,
                    n_layer=n_layer,
                    d_intermediate=0,
                    aux_feature_size=(
                        self.high_order_feature_size if self.use_higher_features else 0
                    ),
                    d_state=d_state,
                    headdim=headdim,
                    d_inner=d_inner,
                    use_S4_form=use_S4_form,
                    add_bcdt_item=add_bcdt_item,
                    device=device,
                    dtype=torch.float32,
                ),
            )
        )

        self.mask_weight = mask_weight

    def forward(self, input_seq, valid_lens):
        """Embed one batch of trajectories.

        Parameters
        ----------
        input_seq : FloatTensor
            Trajectory features, shape (B, L, F).
        valid_lens : LongTensor
            Valid length of every trajectory.

        Returns
        -------
        Tensor
            Trajectory embeddings, shape (B, E).
        """
        temporal, road, norm_spatial, norm_high, mask_view = self._prepare_views(
            input_seq
        )
        traj_h, _, _ = self.cal_traj_h(
            norm_spatial, temporal, road, norm_high, valid_lens, mask_view
        )

        return traj_h

    def _prepare_views(self, input_seq):
        """Slice the raw batch and normalise the spatial, temporal, road and
        high-order columns.

        Returns ``(temporal, road, norm_spatial, norm_high, mask_generator_input)``
        where ``mask_generator_input`` is the normalised
        (spatial, temporal, road) concatenation fed to the GateMask.
        """
        spatial = input_seq[:, :, FEATURE_COL_GROUPS["spatial"]]  # (B, L, 2)
        temporal = input_seq[:, :, FEATURE_COL_GROUPS["temporal"]]  # (B, L, 2)
        road = input_seq[:, :, FEATURE_COL_GROUPS["road"]].long()  # (B,L)
        spatial_lo = self.spatial_border[0].unsqueeze(0).unsqueeze(0)
        spatial_span = (
            (self.spatial_border[1] - self.spatial_border[0]).unsqueeze(0).unsqueeze(0)
        )
        norm_spatial = (spatial - spatial_lo) / spatial_span
        temporal_lo = self.temporal_border[0].unsqueeze(0).unsqueeze(0)
        temporal_span = (
            (self.temporal_border[1] - self.temporal_border[0])
            .unsqueeze(0)
            .unsqueeze(0)
        )
        norm_temporal = (temporal - temporal_lo) / temporal_span
        norm_road = road / (self.num_road - 1)
        mask_generator_input = torch.cat(
            [norm_spatial, norm_temporal, norm_road.unsqueeze(-1)], dim=-1
        )
        high_order_features = input_seq[
            :, :, FEATURE_COL_GROUPS["high_order_features"]
        ]  # (B, L, 3)
        high_lo = self.high_order_feature_border[0].unsqueeze(0).unsqueeze(0)
        high_span = (
            (self.high_order_feature_border[1] - self.high_order_feature_border[0])
            .unsqueeze(0)
            .unsqueeze(0)
        )
        norm_high = (high_order_features - high_lo) / high_span
        return temporal, road, norm_spatial, norm_high, mask_generator_input

    def cal_traj_h(
        self,
        norm_spatial,
        temporal,
        road,
        aux_features,
        valid_lens,
        mask_generator_input=None,
    ):
        """Encode trajectories from their spatio-temporal columns (public view entry).

        The GateMask first decides which points survive; the surviving points
        are packed into a fresh varlen batch and encoded, so the returned
        lengths refer to the masked sequences.

        Parameters
        ----------
        norm_spatial : FloatTensor
            Normalised spatial features, shape (B, L, F_s).
        temporal : FloatTensor
            Raw temporal features, shape (B, L, F_t).
        road : LongTensor
            Road indices, shape (B, L).
        aux_features : FloatTensor
            Normalised high-order features, shape (B, L, F_h) or None.
        mask_generator_input : FloatTensor
            Normalised (spatial, temporal, road) concatenation,
            shape (B, L, F_s+F_t+1), consumed by the GateMask.

        Returns
        -------
        tuple
            (embeddings FloatTensor (B, E), masked lengths LongTensor,
            raw mask scores FloatTensor (B, L))
        """
        B = norm_spatial.size(0)
        L = norm_spatial.size(1)
        # padding mask of the valid lengths, plus the row-index vector the
        # GateMask writes its always-keep points with
        batch_mask = get_batch_mask(B, L, valid_lens)
        batch_rows = torch.arange(end=B, device=valid_lens.device, dtype=torch.int32)

        keep_mask, kept_lens, keep_len, scores = self._mask_trajectory(
            mask_generator_input, valid_lens, batch_mask, batch_rows
        )

        return self._encode_masked(
            norm_spatial,
            temporal,
            road,
            aux_features,
            batch_rows,
            keep_mask,
            kept_lens,
            keep_len,
            scores,
        )

    def _mask_trajectory(self, mask_generator_input, valid_lens, batch_mask, batch_arr):
        """Zero the padded mask-input rows and score every point with the GateMask.

        Returns ``(keep_mask, kept_lens, keep_len, scores)``.
        """
        scored_input = mask_generator_input.masked_fill(batch_mask.unsqueeze(-1), 0.0)
        return self.mask_generator(scored_input, valid_lens, batch_arr, batch_mask)

    def _encode_masked(
        self,
        norm_spatial,
        temporal,
        road,
        aux_features,
        batch_arr,
        keep_mask,
        kept_lens,
        keep_len,
        scores,
    ):
        """Embed the features of the points selected by the mask gate.

        ``keep_mask`` / ``kept_lens`` / ``keep_len`` come from
        :meth:`_mask_trajectory`; the surviving points are packed, encoded by
        the varlen Traj-Mamba encoder and averaged per trajectory.
        """
        B = norm_spatial.size(0)
        kept_mask_pad = get_batch_mask(B, keep_len, kept_lens)

        spatial_emb = self.traj_view["spatial_embed_layer"](norm_spatial)  # (B, L, E)

        token_embs = [
            self.traj_view["temporal_embed_modules"][i](token)
            for i, token in enumerate(tokenize_timestamp(temporal))
        ]
        fine_temporal = self.traj_view["fine_temporal_embed_layer"](
            torch.cat(token_embs[-2:], dim=-1)
        )
        coarse_temporal = self.traj_view["coarse_temporal_embed_layer"](
            torch.cat(token_embs[:-2], dim=-1)
        )
        # negative temporal values mean "feature absent" and zero both temporal parts
        absent = temporal[..., :1] < 0
        fine_temporal = fine_temporal.masked_fill(absent, 0)
        coarse_temporal = coarse_temporal.masked_fill(absent, 0)

        road_emb = self.traj_view["road_index_embed_layer"](road)

        traj_h = torch.cat(
            [road_emb + coarse_temporal, spatial_emb + fine_temporal], dim=-1
        )

        keep_h, keep_pos = pack_input(traj_h, keep_mask)
        keep_aux = rearrange(aux_features, "b s ... -> (b s) ...")[keep_pos]

        slot_idx, pad_idx = pack_input(
            repeat(batch_arr, "B -> B L", L=keep_len), ~kept_mask_pad
        )
        slot_lens = F.pad(torch.cumsum(kept_lens, dim=0, dtype=torch.int32), (1, 0))
        keep_h = self.traj_view["seq_encoder"](
            keep_h,
            keep_aux.unsqueeze(0),
            slot_lens[-1],
            slot_idx.unsqueeze(0),
            slot_lens,
        )
        traj_h = pad_input(keep_h, pad_idx, B, keep_len).sum(1) / kept_lens.unsqueeze(
            -1
        )

        return traj_h, kept_lens, scores

    def loss(
        self,
        input_seq,
        valid_lens,
        teacher_traj_h,
        MEC_weight=0,
        MEC_loss=None,
        it=None,
    ):
        """Mask loss plus (optional) MEC distillation loss for one batch.

        Parameters
        ----------
        input_seq : FloatTensor
            Trajectory features, shape (B, L, F).
        valid_lens : LongTensor
            Valid length of every trajectory.
        teacher_traj_h : FloatTensor
            Teacher embeddings to distil from.
        MEC_weight : float, optional
            Weight of the MEC term. Defaults to 0.
        MEC_loss : callable, optional
            MEC module invoked as ``MEC_loss(traj_h, teacher_traj_h, B, it)``.
            Defaults to None.
        it : int, optional
            Current step into the lamda schedule. Defaults to None.

        Returns
        -------
        tuple
            (loss FloatTensor, masked lengths LongTensor,
            input-prep seconds float)
        """
        t0 = time.time()
        temporal, road, norm_spatial, norm_high, mask_view = self._prepare_views(
            input_seq
        )
        t1 = time.time()

        traj_h, kept_lens, scores = self.cal_traj_h(
            norm_spatial, temporal, road, norm_high, valid_lens, mask_view
        )

        mask_loss = self.cal_mask_loss(scores, valid_lens)
        distill = (
            MEC_loss(traj_h, teacher_traj_h, traj_h.size(0), it) if MEC_weight else 0
        )

        loss = self.mask_weight * mask_loss + MEC_weight * distill
        return loss, kept_lens, (t1 - t0)

    def cal_mask_loss(self, scores, valid_lens):
        """Mean Gaussian-CDF regulariser of the mask scores over valid points."""
        if len(scores.shape) > 1:
            score_pad = get_batch_mask(scores.size(0), scores.size(1), valid_lens)
            scores = scores.masked_fill(score_pad, 0)
        cdf = 0.5 + 0.5 * torch.erf(scores / (self.mask_generator.sigma * np.sqrt(2)))
        return cdf.mean()

    def forward_on_search_mode(self, input_seq, valid_lens):
        """``forward`` with wall-time accounting: (embedding, encode seconds, input-prep seconds)."""
        t0 = time.time()
        temporal, road, norm_spatial, norm_high, mask_view = self._prepare_views(
            input_seq
        )
        t1 = time.time()

        traj_h, _, _ = self.cal_traj_h(
            norm_spatial, temporal, road, norm_high, valid_lens, mask_view
        )
        t2 = time.time()

        return traj_h, (t2 - t1), (t1 - t0)

    def cal_compressed_traj(self, input_seq, valid_lens):
        """Return the trajectories reduced to their mask-surviving points.

        The surviving raw rows are re-padded into a (B, keep_len, F) batch,
        together with the masked lengths and the widest masked length.
        """
        *_, mask_view = self._prepare_views(input_seq)

        B, L = input_seq.size(0), input_seq.size(1)
        batch_mask = get_batch_mask(B, L, valid_lens)
        batch_rows = torch.arange(end=B, dtype=torch.int32, device=valid_lens.device)
        keep_mask, kept_lens, keep_len, _ = self._mask_trajectory(
            mask_view, valid_lens, batch_mask, batch_rows
        )

        kept_mask_pad = get_batch_mask(B, keep_len, kept_lens)
        _, fill_pos = pack_input(
            repeat(batch_rows, "B -> B L", L=keep_len), ~kept_mask_pad
        )
        survivors, _ = pack_input(input_seq, keep_mask)
        compressed = pad_input(survivors, fill_pos, B, keep_len)
        return compressed, kept_lens, keep_len
