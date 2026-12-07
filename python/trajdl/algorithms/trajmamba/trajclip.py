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

# TrajDL rebuild of the authors' published TrajMamba model definition
# (TrajMamba/TrajCLIP.py in the authors' public reference implementation):
# naming, comments and code expression are TrajDL's own style; the
# tensor-operation sequence is bit-for-bit aligned with the reference (golden
# parity checks run in the contributor test suite); imports are switched to
# in-package modules and mamba_ssm is an optional dependency guarded centrally
# by the package __init__.

"""Trajectory-CLIP pretraining tower (stage 1 of the TrajMamba pipeline).

The model aligns three views of the same trajectory batch -- the raw
spatio-temporal view, a road-graph text view and a POI text view -- with a
symmetric CLIP-style contrastive objective over L2-normalised embeddings.
``forward`` produces only the trajectory embedding (consumed by the stage-2
distillation and by retrieval); ``loss`` runs all three towers and returns
the pretraining loss.
"""

import time

import numpy as np
import torch
import torch.nn.functional as F
from einops import rearrange, repeat
from torch import nn
from torch.nn.utils.rnn import pad_sequence

from .encode import FourierEncode
from .feature_layout import FEATURE_COL_GROUPS
from .helpers import (
    cal_tensor_geo_distance,
    get_batch_mask,
    pack_input,
    pad_input,
    tokenize_timestamp,
)
from .mamba2_core import TrajMixerModel2


class Attention(nn.Module):
    """Additive (Bahdanau-style) scoring over a candidate dimension.

    Scores every ``(state, candidate)`` pair, masks padded candidates with a
    large negative constant and returns a softmax mixture of shape (B, L, N).
    """

    def __init__(self, hid_dim):
        super().__init__()
        self.dim = hid_dim
        self.attn = nn.Linear(hid_dim * 2, hid_dim)
        self.v = nn.Linear(hid_dim, 1, bias=False)

    def forward(self, hidden, encoder_outputs, neighbors_mask, batch_mask):
        n_cand = encoder_outputs.shape[2]
        # broadcast the single per-token state against every candidate
        query = hidden.unsqueeze(2).repeat(1, 1, n_cand, 1)  # (B,L,D) -> (B,L,N,D)
        pair = torch.cat([query, encoder_outputs], dim=-1)
        energy = torch.tanh(self.attn(pair))
        logits = self.v(energy).squeeze(-1)  # (B,L,N)
        pad = batch_mask.unsqueeze(-1) | neighbors_mask
        # the constant keeps masked slots off the softmax support.
        masked = logits.masked_fill(pad, -1e10)
        return F.softmax(masked, dim=-1)  # (B,L,N)


class TrajClip(nn.Module):
    """Contrastive pretraining over the trajectory / road / POI views.

    Parameters
    ----------
    embed_size : int
        Width of the learnable embedding modules.
    d_model : int
        Width of the sequence backbones.
    road_embed : np.array
        Pretrained road embedding matrix, shape (n_roads, E).
    road_neighbors : dict
        Road adjacency with keys ``road_neighbors_sets`` /
        ``road_neighbors_num`` / ``road_neighbors_weight`` (per-slot length
        weight and transfer weight), stored frozen.
    poi_embed : np.array
        Pretrained POI embedding matrix, shape (n_pois, E).
    poi_coors : np.array
        Coordinates of every POI, shape (n_pois, 2).
    spatial_border : list
        City coordinate bounds: [[x_min, y_min], [x_max, y_max]].
    high_order_feature_border : list
        Value bounds of the high-order feature columns.
    use_higher_features : bool, optional
        Whether the trajectory tower consumes higher-order features.
        Defaults to True.
    n_layer : int, optional
        Stacked Traj-Mamba blocks in the trajectory tower. Defaults to 4.
    d_state : int, optional
        Traj-SSM state size. Defaults to 128.
    headdim : int, optional
        Traj-SSM head dimension. Defaults to 64.
    d_inner : int, optional
        Inner width of the Traj-Mamba blocks; 0 means 2*d_model.
    road_weight : int, optional
        Loss weight of the road view. Defaults to 1.
    poi_weight : int, optional
        Loss weight of the POI view. Defaults to 1.
    pois_dist_thres : float, optional
        POI neighbourhood radius in metres.
    poi_max_neighbors : int, optional
        Neighbour cap per POI.
    road_transW_lambda : float, optional
        Blend of the learned road-neighbour attention into the static
        transfer weight.
    poi_distW_lambda : float, optional
        Blend of the learned POI-neighbour attention into the static
        distance weight.
    """

    def __init__(
        self,
        embed_size,
        d_model,
        road_embed,
        road_neighbors,
        poi_embed,
        poi_coors,
        spatial_border,
        high_order_feature_border,
        device,
        use_higher_features=True,
        n_layer=4,
        d_state=128,
        headdim=64,
        d_inner=0,
        use_S4_form=False,
        add_bcdt_item=False,
        road_weight=1,
        poi_weight=1,
        pois_dist_thres=300,
        poi_max_neighbors=10,
        road_transW_lambda=1.0,
        poi_distW_lambda=0.5,
        **kwargs,
    ):
        super().__init__()
        if d_model % 2 != 0:
            raise ValueError(f"d_model must be even, got d_model={d_model}")
        # frozen road adjacency: neighbour ids, neighbour counts and the
        # (length, transfer) weight pair per neighbour slot, kept out of
        # gradient updates via requires_grad=False
        road_nbr_ids = torch.from_numpy(road_neighbors["road_neighbors_sets"])
        road_nbr_counts = torch.from_numpy(road_neighbors["road_neighbors_num"])
        road_nbr_weights = torch.from_numpy(
            road_neighbors["road_neighbors_weight"]
        ).float()
        self.road_neighbors = nn.Parameter(road_nbr_ids, requires_grad=False)
        self.road_neighbors_num = nn.Parameter(road_nbr_counts, requires_grad=False)
        self.road_neighbors_weight = nn.Parameter(road_nbr_weights, requires_grad=False)

        # frozen POI coordinates (e.g. 12439 POIs for chengdu); the neighbour
        # structures are materialised from them right away.
        self.poi_coors = nn.Parameter(
            torch.as_tensor(poi_coors, dtype=torch.float32), requires_grad=False
        )
        self.pois_dist_thres = pois_dist_thres
        self.poi_max_neighbors = poi_max_neighbors
        self.construct_poi_neighbors()

        # the aux-feature switch must be set before the towers read it
        self.use_higher_features = use_higher_features
        # the normalisation ranges are constants of the dataset: keep them out
        # of gradient updates, like every other frozen tensor in this class
        self.spatial_border = nn.Parameter(
            torch.tensor(spatial_border), requires_grad=False
        )
        self.high_order_feature_border = nn.Parameter(
            torch.tensor(high_order_feature_border), requires_grad=False
        )
        self.road_weight = road_weight
        self.poi_weight = poi_weight

        half = d_model // 2
        self.traj_view = nn.ModuleDict(
            dict(
                spatial_embed_layer=nn.Sequential(
                    nn.Linear(len(FEATURE_COL_GROUPS["spatial"]), embed_size),
                    nn.LeakyReLU(),
                    nn.Linear(embed_size, half),
                ),
                temporal_embed_modules=nn.ModuleList(
                    [FourierEncode(embed_size) for _ in range(5)]
                ),
                fine_temporal_embed_layer=nn.Sequential(
                    nn.LeakyReLU(), nn.Linear(embed_size * 2, half)
                ),
                coarse_temporal_embed_layer=nn.Sequential(
                    nn.LeakyReLU(), nn.Linear(embed_size * 3, half)
                ),
                road_index_embed_layer=nn.Sequential(
                    nn.Embedding(road_embed.shape[0], embed_size),
                    nn.LayerNorm(embed_size),
                    nn.Linear(embed_size, half),
                ),
                seq_encoder=TrajMixerModel2(
                    d_model=d_model,
                    n_layer=n_layer,
                    d_intermediate=0,
                    aux_feature_size=(
                        len(FEATURE_COL_GROUPS["high_order_features"])
                        if self.use_higher_features
                        else 0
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

        self.road_transW_lambda = road_transW_lambda
        # text matrix of the road view: pretrained weights, kept frozen
        road_text_matrix = nn.Embedding(*road_embed.shape)
        road_text_matrix.weight = nn.Parameter(
            torch.from_numpy(road_embed).float(), requires_grad=False
        )
        self.road_view = nn.ModuleDict(
            dict(
                text_embed_mat=road_text_matrix,
                text_embed_layer=nn.Sequential(
                    nn.LayerNorm(road_embed.shape[1]),
                    nn.Linear(road_embed.shape[1], d_model),
                ),
                road_neighbors_att=Attention(d_model),
                neighbors_weight_layer=nn.Linear(d_model, d_model, bias=False),
                OD_weight_layer=nn.Linear(d_model, d_model, bias=False),
                merge_norm=nn.Sequential(
                    nn.BatchNorm1d(d_model), nn.ReLU(inplace=True)
                ),
                seq_encoder=TrajMixerModel2(
                    d_model=d_model,
                    n_layer=2,
                    d_intermediate=0,
                    aux_feature_size=0,
                    d_inner=max(d_inner, d_model),
                    block_type="Mamba2",
                    device=device,
                    dtype=torch.float32,
                ),
            )
        )

        self.poi_distW_lambda = poi_distW_lambda
        # text matrix of the POI view: pretrained weights, kept frozen
        poi_text_matrix = nn.Embedding(*poi_embed.shape)
        poi_text_matrix.weight = nn.Parameter(
            torch.from_numpy(poi_embed).float(), requires_grad=False
        )
        self.poi_view = nn.ModuleDict(
            dict(
                text_embed_mat=poi_text_matrix,
                text_embed_layer=nn.Sequential(
                    nn.LayerNorm(poi_embed.shape[1]),
                    nn.Linear(poi_embed.shape[1], d_model),
                ),
                poi_neighbors_att=Attention(d_model),
                nearpoint_weight_layer=nn.Linear(d_model, d_model, bias=False),
                OD_weight_layer=nn.Linear(d_model, d_model, bias=False),
                merge_norm=nn.Sequential(
                    nn.BatchNorm1d(d_model), nn.ReLU(inplace=True)
                ),
                index_embed_layer=nn.Sequential(
                    nn.Embedding(poi_embed.shape[0], embed_size),
                    nn.LayerNorm(embed_size),
                    nn.Linear(embed_size, d_model),
                ),
                seq_encoder=TrajMixerModel2(
                    d_model=d_model,
                    n_layer=2,
                    d_intermediate=0,
                    aux_feature_size=0,
                    d_inner=max(d_inner, d_model),
                    block_type="Mamba2",
                    device=device,
                    dtype=torch.float32,
                ),
            )
        )

        self.logit_scale = nn.Parameter(torch.ones([]) * np.log(1 / 0.07))
        self.cross_entropy = nn.CrossEntropyLoss()

    def _encode_trajectory(
        self,
        norm_spatial,
        temporal,
        road,
        aux_features,
        valid_lens,
        valid_indices,
        seq_idx,
        cu_seqlens,
    ):
        """Fuse road-index, spatial and (fine/coarse) temporal features, run the
        varlen Traj-Mamba encoder and return the length-averaged embedding (B, E).

        Temporal values lower than 0 act as a feature mask and zero out both
        temporal parts.  ``seq_idx`` / ``cu_seqlens`` drive the packed
        variable-length kernels; ``valid_indices`` selects packed rows.
        """
        B = norm_spatial.size(0)
        L = norm_spatial.size(1)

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
        fine_temporal = fine_temporal.masked_fill(temporal[..., :1] < 0, 0)
        coarse_temporal = coarse_temporal.masked_fill(temporal[..., :1] < 0, 0)

        road_emb = self.traj_view["road_index_embed_layer"](road)

        traj_h = torch.cat(
            [road_emb + coarse_temporal, spatial_emb + fine_temporal], dim=-1
        )

        traj_h = rearrange(traj_h, "b s ... -> (b s) ...")[valid_indices]
        aux_features = rearrange(aux_features, "b s ... -> (b s) ...")[valid_indices]
        traj_h = self.traj_view["seq_encoder"](
            traj_h, aux_features.unsqueeze(0), cu_seqlens[-1], seq_idx, cu_seqlens
        )
        traj_h = pad_input(traj_h, valid_indices, B, L).sum(1) / valid_lens.unsqueeze(
            -1
        )

        return traj_h

    def _unpack_batch(self, input_seq, valid_lens):
        """Slice the packed batch columns, build the varlen pack metadata and
        normalise the spatial / high-order features.

        Returns ``(B, L, batch_mask, batch_rows, seq_idx, valid_indices,
        cu_seqlens, spatial, temporal, road, norm_spatial, norm_high, prep_s)``
        where ``prep_s`` is the wall time the column slicing took.
        """
        B = input_seq.shape[0]
        L = input_seq.shape[1]
        # padding mask of the valid lengths / row indices for gather writes
        batch_mask = get_batch_mask(B, L, valid_lens)
        batch_rows = torch.arange(end=B, dtype=torch.int32, device=valid_lens.device)
        seq_idx, valid_indices = pack_input(
            repeat(batch_rows, "B -> B L", L=L), ~batch_mask
        )
        cu_seqlens = F.pad(torch.cumsum(valid_lens, dim=0, dtype=torch.int32), (1, 0))

        s_time = time.time()
        spatial = input_seq[:, :, FEATURE_COL_GROUPS["spatial"]]  # (B, L, 2)
        temporal = input_seq[:, :, FEATURE_COL_GROUPS["temporal"]]  # (B, L, 2)
        road = input_seq[:, :, FEATURE_COL_GROUPS["road"]].long()  # (B,L)
        spatial_lo, spatial_span = (
            self.spatial_border[0].unsqueeze(0).unsqueeze(0),
            (self.spatial_border[1] - self.spatial_border[0]).unsqueeze(0).unsqueeze(0),
        )
        norm_spatial = (spatial - spatial_lo) / spatial_span
        high_order_features = input_seq[:, :, FEATURE_COL_GROUPS["high_order_features"]]
        high_lo = self.high_order_feature_border[0].unsqueeze(0).unsqueeze(0)
        high_span = (
            (self.high_order_feature_border[1] - self.high_order_feature_border[0])
            .unsqueeze(0)
            .unsqueeze(0)
        )
        norm_high = (high_order_features - high_lo) / high_span
        prep_s = time.time() - s_time
        return (
            B,
            L,
            batch_mask,
            batch_rows,
            seq_idx,
            valid_indices,
            cu_seqlens,
            spatial,
            temporal,
            road,
            norm_spatial,
            norm_high,
            prep_s,
        )

    def cal_traj_h(
        self,
        norm_spatial,
        temporal,
        road,
        aux_features,
        valid_lens,
        valid_indices=None,
        seq_idx=None,
        cu_seqlens=None,
    ):
        """Encode trajectories from their spatio-temporal columns (public view entry).

        Parameters
        ----------
        norm_spatial : FloatTensor
            Normalised spatial features, shape (B, L, F_s).
        temporal : FloatTensor
            Temporal features, shape (B, L, F_t).
        road : LongTensor
            Road indices, shape (B, L).
        valid_lens : LongTensor
            Valid length of every trajectory in the batch.
        aux_features : FloatTensor
            High-order features, shape (B, L, F_h) or None.

        Returns
        -------
        FloatTensor
            Trajectory embeddings, shape (B, E).
        """
        return self._encode_trajectory(
            norm_spatial,
            temporal,
            road,
            aux_features,
            valid_lens,
            valid_indices,
            seq_idx,
            cu_seqlens,
        )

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
        (
            *_,
            batch_mask,
            batch_rows,
            seq_idx,
            valid_indices,
            cu_seqlens,
            spatial,
            temporal,
            road,
            norm_spatial,
            norm_high,
            prep_s,
        ) = self._unpack_batch(input_seq, valid_lens)

        traj_h = self.cal_traj_h(
            norm_spatial,
            temporal,
            road,
            norm_high,
            valid_lens,
            valid_indices,
            seq_idx.unsqueeze(0),
            cu_seqlens,
        )

        return traj_h

    def loss(self, input_seq, valid_lens):
        """Symmetric CLIP loss between the trajectory view and the two text views.

        Also reports the wall time the input-column preparation took.

        Returns
        -------
        tuple
            (pretraining loss FloatTensor, input-preparation seconds float)
        """
        (
            B,
            L,
            batch_mask,
            batch_rows,
            seq_idx,
            valid_indices,
            cu_seqlens,
            spatial,
            temporal,
            road,
            norm_spatial,
            norm_high,
            prep_s,
        ) = self._unpack_batch(input_seq, valid_lens)

        # Trajectory (spatio-temporal) view.
        traj_h = self.cal_traj_h(
            norm_spatial,
            temporal,
            road,
            norm_high,
            valid_lens,
            valid_indices,
            seq_idx.unsqueeze(0),
            cu_seqlens,
        )

        # progress ratio of every point against its trajectory's final timestamp
        time_ratio = temporal[..., 1] / temporal[..., 1][
            batch_rows, valid_lens - 1
        ].unsqueeze(
            -1
        )  # (B,L)
        # Road view.
        road_h = self.cal_road_h(
            road,
            valid_lens,
            time_ratio,
            batch_rows,
            valid_indices,
            seq_idx.unsqueeze(0),
            cu_seqlens,
            batch_mask=batch_mask,
        )
        # POI view.
        poi_h = self.cal_poi_h(
            spatial,
            valid_lens,
            time_ratio,
            batch_rows,
            valid_indices,
            seq_idx.unsqueeze(0),
            cu_seqlens,
            batch_mask=batch_mask,
        )

        # CLIP loss: L2-normalise the three views, scale the pair similarities
        # by the learned temperature, then average the two softmax
        # cross-entropies over matching rows and matching columns.
        traj_u, road_u, poi_u = (
            u / u.norm(dim=1, keepdim=True) for u in (traj_h, road_h, poi_h)
        )
        scale = self.logit_scale.exp()
        logits_r = scale * traj_u @ road_u.t()
        logits_p = scale * traj_u @ poi_u.t()

        labels = torch.arange(B).long().to(input_seq.device)

        def pair_nll(logits):
            """Row-major plus column-major softmax CE of one logit matrix."""
            return F.cross_entropy(logits, labels) + F.cross_entropy(logits.t(), labels)

        loss_road = pair_nll(logits_r) / 2
        loss_poi = pair_nll(logits_p) / 2
        loss = self.road_weight * loss_road + self.poi_weight * loss_poi

        return loss, prep_s

    def cal_road_h(
        self,
        road,
        valid_lens,
        time_ratio,
        batch_arr,
        valid_indices=None,
        seq_idx=None,
        cu_seqlens=None,
        batch_mask=None,
    ):
        """Road-view embedding: neighbour-attended road text plus an OD blend."""
        B, L = road.shape
        # projected text embedding of every visited road
        road_text = self.road_view["text_embed_layer"](
            self.road_view["text_embed_mat"](road)
        )  # (B,L,D)

        nbr_num = self.road_neighbors_num[road]  # (B,L)
        N = nbr_num.max()  # widest neighbour set inside this batch
        pad_nbr = torch.arange(end=N, device=valid_lens.device).unsqueeze(0).unsqueeze(
            0
        ) >= nbr_num.unsqueeze(
            -1
        )  # (B, L, N)
        nbr_text = self.road_view["text_embed_layer"](
            self.road_view["text_embed_mat"](self.road_neighbors[road][:, :, :N])
        )  # (B,L,N,D)
        nbr_weight = self.road_view["road_neighbors_att"](
            road_text, nbr_text, pad_nbr, batch_mask
        )  # (B,L,N)
        static_w = self.road_neighbors_weight[road][:, :, :N]
        nbr_weight = nbr_weight + self.road_transW_lambda * static_w[..., 1]
        nbr_mix = torch.matmul(nbr_weight.unsqueeze(2), nbr_text).squeeze(
            2
        )  # (B,L,1,N) (B,L,N,D) -> (B,L,D)

        # interpolate the origin and destination road texts by the progress ratio
        od_mix = (1 - time_ratio).unsqueeze(-1) * road_text[:, 0, :].unsqueeze(
            1
        ) + time_ratio.unsqueeze(-1) * road_text[batch_arr, valid_lens - 1].unsqueeze(
            1
        )  # (B,L,D)

        merged = self.road_view["neighbors_weight_layer"](nbr_mix) + self.road_view[
            "OD_weight_layer"
        ](od_mix)

        road_h = road_text + self.road_view["merge_norm"](
            merged.permute(0, 2, 1)
        ).permute(
            0, 2, 1
        )  # (B,L,D)

        packed = rearrange(road_h, "b s ... -> (b s) ...")[valid_indices]
        packed = self.road_view["seq_encoder"](
            packed, None, cu_seqlens[-1], seq_idx, cu_seqlens
        )
        road_h = pad_input(packed, valid_indices, B, L).sum(1) / valid_lens.unsqueeze(
            -1
        )

        return road_h

    def cal_poi_h(
        self,
        spatial,
        valid_lens,
        time_ratio,
        batch_arr,
        valid_indices=None,
        seq_idx=None,
        cu_seqlens=None,
        batch_mask=None,
    ):
        """POI-view embedding: nearest-POI index/text features, neighbour attention, OD blend."""
        B, L, _ = spatial.shape

        # id of the POI closest to every visited point
        nearest_poi = (
            ((self.poi_coors.unsqueeze(0).unsqueeze(0) - spatial.unsqueeze(2)) ** 2)
            .sum(-1)
            .argmin(dim=-1)
        )  # (B,L)

        poi_index_e = self.poi_view["index_embed_layer"](nearest_poi)
        poi_text = self.poi_view["text_embed_layer"](
            self.poi_view["text_embed_mat"](nearest_poi)
        )

        # attend over the neighbour POIs' text features
        nbr_num = self.poi_neighbors_num[nearest_poi]  # (B,L)
        N = nbr_num.max()  # widest neighbour set inside this batch
        pad_nbr = torch.arange(end=N, device=valid_lens.device).unsqueeze(0).unsqueeze(
            0
        ) >= nbr_num.unsqueeze(
            -1
        )  # (B, L, N)
        nbr_text = self.poi_view["text_embed_layer"](
            self.poi_view["text_embed_mat"](self.poi_neighbors[nearest_poi][:, :, :N])
        )  # (B,L,N,D)
        nbr_weight = self.poi_view["poi_neighbors_att"](
            poi_text, nbr_text, pad_nbr, batch_mask
        )  # (B,L,N)
        nbr_weight = (
            nbr_weight
            + self.poi_distW_lambda * self.poi_neighbors_distW[nearest_poi][:, :, :N]
        )
        near_mix = torch.matmul(nbr_weight.unsqueeze(2), nbr_text).squeeze(
            2
        )  # (B,L,1,N) (B,L,N,D) -> (B,L,D)

        # interpolate the origin and destination POI texts by the progress ratio
        od_mix = (1 - time_ratio).unsqueeze(-1) * poi_text[:, 0, :].unsqueeze(
            1
        ) + time_ratio.unsqueeze(-1) * poi_text[batch_arr, valid_lens - 1].unsqueeze(
            1
        )  # (B,L,D)

        merged = self.poi_view["nearpoint_weight_layer"](near_mix) + self.poi_view[
            "OD_weight_layer"
        ](od_mix)

        poi_h = (
            poi_index_e
            + poi_text
            + self.poi_view["merge_norm"](merged.permute(0, 2, 1)).permute(0, 2, 1)
        )
        packed = rearrange(poi_h, "b s ... -> (b s) ...")[valid_indices]
        packed = self.poi_view["seq_encoder"](
            packed, None, cu_seqlens[-1], seq_idx, cu_seqlens
        )
        poi_h = pad_input(packed, valid_indices, B, L).sum(1) / valid_lens.unsqueeze(-1)

        return poi_h

    def construct_poi_neighbors(self):
        """Materialise POI neighbour ids / counts / distance weights from poi_coors.

        Reads ``poi_coors``, ``pois_dist_thres`` and ``poi_max_neighbors``; fills
        ``poi_neighbors``, ``poi_neighbors_num`` and ``poi_neighbors_distW``.
        """
        pair_dist = cal_tensor_geo_distance(
            self.poi_coors.unsqueeze(0), self.poi_coors.unsqueeze(1)
        )
        pair_dist = pair_dist.fill_diagonal_(
            np.inf
        )  # exclude the POI itself from its neighbours
        nbr_ids, nbr_dists, nbr_counts = [], [], []
        for i in range(len(self.poi_coors)):
            keep = torch.where(pair_dist[i] <= self.pois_dist_thres)[0]
            if len(keep) > self.poi_max_neighbors:
                # keep only the closest poi_max_neighbors neighbours
                near_dists, order = torch.topk(
                    pair_dist[i][keep], self.poi_max_neighbors, largest=False
                )
                nbr_ids.append(keep[order])
                nbr_dists.append(near_dists)
                nbr_counts.append(self.poi_max_neighbors)
            else:
                nbr_ids.append(keep)
                nbr_dists.append(pair_dist[i][keep])
                nbr_counts.append(len(keep))

        self.poi_neighbors = nn.Parameter(
            pad_sequence(nbr_ids, batch_first=True), requires_grad=False
        )
        self.poi_neighbors_num = nn.Parameter(
            torch.tensor(nbr_counts), requires_grad=False
        )
        assert self.poi_neighbors_num.min() > 0, "pois_dist_thres set Too small!"

        # softmin-style decay of the weight with neighbour distance
        nbr_w = pad_sequence(nbr_dists, batch_first=True)
        nbr_w = torch.exp(-nbr_w / nbr_w.max(dim=-1, keepdim=True).values)
        nbr_w = nbr_w.masked_fill(
            get_batch_mask(
                self.poi_neighbors.shape[0],
                self.poi_max_neighbors,
                self.poi_neighbors_num,
            ),
            0,
        )
        self.poi_neighbors_distW = nn.Parameter(
            (nbr_w / nbr_w.sum(dim=-1, keepdim=True)).float(), requires_grad=False
        )

    def forward_w_processtime_cal(self, input_seq, valid_lens):
        """``forward`` plus wall-time accounting: (embedding, encode seconds, input-prep seconds)."""
        start_time = time.time()
        (
            *_,
            batch_mask,
            batch_rows,
            seq_idx,
            valid_indices,
            cu_seqlens,
            spatial,
            temporal,
            road,
            norm_spatial,
            norm_high,
            prep_s,
        ) = self._unpack_batch(input_seq, valid_lens)

        traj_h = self.cal_traj_h(
            norm_spatial,
            temporal,
            road,
            norm_high,
            valid_lens,
            valid_indices,
            seq_idx.unsqueeze(0),
            cu_seqlens,
        )
        end_time = time.time()

        return traj_h, (end_time - start_time - prep_s), prep_s

    def forward_on_search_mode(self, input_seq, valid_lens):
        return self.forward_w_processtime_cal(input_seq, valid_lens)
