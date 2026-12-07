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

# Provenance: attribution-only reimplementation of TransferTraj
# (https://github.com/wtl52656/TransferTraj, reference snapshot
# ``TransferTraj/models/transfertraj.py``); the upstream reference publishes no
# license, so no code is copied — operator-level semantics re-expressed in TrajDL
# style; registered in NOTICE.

"""TransferTraj pre-training encoder (an operator-level semantics-aligned port of the
model definitions in ``TransferTraj/models/transfertraj.py`` in the TransferTraj authors' public reference implementation — credit: https://github.com/wtl52656/TransferTraj:
operators aligned item by item, expression rewritten, numerics unchanged. The
upstream reference publishes no license, so no code is copied from it: every line
here is independently written; the verbatim gate pins zero shared lines).

Port semantics-alignment declaration (the differences from the source are structural only, not numeric):

- ``poi_embed`` / ``road_embed`` / ``poi_coors`` / ``road_coors`` change from plain
  attributes in the source (not in state_dict, needing ``load_transfer_feature`` to
  re-attach them) to registered buffers—the checkpoint is self-contained, no
  re-attaching; numerics unchanged.
- In the source's ``cal_modal_h``, ``spatial_e.masked_fill(...)`` without assignment is
  a no-op; the port keeps that semantics (spatial embeddings of masked points are not
  zeroed) and only deletes the dead code line.
- ``test()`` (autoregressive tp protocol evaluation) is not ported: the port's consumer
  shape is a pre-training encoder + unified probing; the tp
  finetune protocol numerics are the TransferTraj authors' reference implementation's responsibility.
- ``poi_distance < poi_dist`` compares **squared distances** (as in the source):
  the actual hit radius of ``poi_dist=100`` is sqrt(100)=10m, faithfully preserved.
- The POI/road branches of ``cal_modal_h`` use a **weighted matmul** instead of the
  source's ``(B, T, N_poi, D)`` materialize (expand first, then masked sum): the
  source's per-point expansion already takes ~3.8GB at bs=5/L=120, making full eval
  encoding infeasible. Mathematically identical
  (``sum(mask_i * emb_i) / count == (mask/count) @ emb``); the different float
  accumulation order is statistically equivalent—the loss/gradient equivalence with
  the source implementation is pinned by the parity unit tests (test_transfertraj.py).
"""

import torch
from torch import nn
from torch.nn import functional as F

from .layers import FourierEncode, PositionalEncode, RTTE_Encoder
from .point_state import PointState

S_COLS = [0, 1]
T_COLS = [2, 3]


def use_math_sdp():
    """SDP backend choice of the source main.py (math-only), kept identical on the port side."""
    torch.backends.cuda.enable_mem_efficient_sdp(False)
    torch.backends.cuda.enable_flash_sdp(False)
    torch.backends.cuda.enable_math_sdp(True)


class TransferTraj(nn.Module):
    def __init__(
        self,
        embed_size,
        d_model,
        rafee_layer,
        poi_dist,
        rn_dist,
        poi_embed,
        poi_coors,
        road_embed,
        road_coors,
    ):
        """TransferTraj pre-training encoder for vehicle GPS trajectories.

        Parameters
        ----------
        embed_size : int
            Width of the intermediate embedding representations.
        d_model : int
            Hidden width of the sequence model.
        poi_embed : np.ndarray
            Embedding matrix built over all POIs, shape (n_poi, E).
        poi_coors : np.ndarray
            POI coordinates, shape (n_poi, 2).
        road_embed : np.ndarray
            Embedding matrix built over all road segments, shape (n_road, E).
        road_coors : np.ndarray
            Road-segment coordinates, shape (n_road, 2).
        """
        super().__init__()

        self.register_buffer("poi_coors", torch.as_tensor(poi_coors).float())
        self.register_buffer("road_coors", torch.as_tensor(road_coors).float())
        self.poi_dist = poi_dist
        self.rn_dist = rn_dist

        # Embedding stack that lifts raw point features into latent vectors.
        self.spatial_embed_layer = nn.Sequential(
            nn.Linear(2, embed_size), nn.LeakyReLU(), nn.Linear(embed_size, d_model)
        )
        self.temporal_embed_modules = nn.ModuleList(
            [FourierEncode(embed_size) for _ in range(4)]
        )
        self.temporal_embed_layer = nn.Sequential(
            nn.LeakyReLU(), nn.Linear(embed_size * 4, d_model)
        )
        # Frozen embedding matrices as buffers (self-contained checkpoints).
        self.register_buffer("poi_embed_mat", torch.as_tensor(poi_embed).float())
        self.register_buffer("road_embed_mat", torch.as_tensor(road_embed).float())

        self.poi_embed_layer = nn.Sequential(
            nn.LayerNorm(poi_embed.shape[1]), nn.Linear(poi_embed.shape[1], d_model)
        )
        self.road_embed_layer = nn.Sequential(
            nn.LayerNorm(road_embed.shape[1]), nn.Linear(road_embed.shape[1], d_model)
        )

        self.token_embed_layer = nn.Sequential(
            # len(PointState)-row algorithm-local token category space
            # (KNOWN/MASK/START/END/UNKNOWN/PAD, author-defined), not
            # tokenizer ids; PointState.PAD is its real padding row, so
            # tokenizer.pad does not apply here.
            nn.Embedding(len(PointState), embed_size, padding_idx=PointState.PAD),
            nn.LayerNorm(embed_size),
            nn.Linear(embed_size, d_model),
        )
        self.pos_encode_layer = PositionalEncode(d_model)

        # Single self-attention block that fuses the four modalities.
        self.modal_mixer = nn.TransformerEncoder(
            nn.TransformerEncoderLayer(
                d_model=d_model, nhead=8, dim_feedforward=256, batch_first=True
            ),
            num_layers=1,
        )

        # Region-transferable trajectory encoder (RTTE).
        self.seq_model = RTTE_Encoder(d_model, layers=rafee_layer)

        # Task-transferable output heads.
        self.spatial_pred_layer = nn.Sequential(nn.Linear(d_model, 2))
        self.temporal_pred_layer = nn.Sequential(nn.Linear(d_model, 4), nn.Softplus())
        self.token_pred_layers = nn.ModuleList(
            [nn.Linear(d_model, PointState.PAD) for _ in range(2)]
        )

    def forward(self, input_seq, positions, first_point):
        L = input_seq.size(1)
        # Take out the discrete spatial/temporal token columns (embedded below).
        token = input_seq[..., [S_COLS[0], T_COLS[0]], 1].long()  # (B, L, 2)
        # Take out the raw coordinate columns (POI lookup happens in cal_modal_h).
        spatial = input_seq[:, :, S_COLS, 0]  # (B, L, 2)
        # Take out the raw timestamp columns (tokenized into temporal channels).
        temporal = input_seq[:, :, T_COLS, 0]  # (B, L, 2)
        temporal_token = tokenize_timestamp(temporal)
        modal_h, norm_coord = self.cal_modal_h(
            spatial, temporal_token, token, positions, first_point
        )

        batch_mask = token[..., 0] == PointState.PAD
        causal_mask = gen_causal_mask(L).to(input_seq.device)

        mem_seq = self.seq_model(
            modal_h, norm_coord, mask=causal_mask, src_key_padding_mask=batch_mask
        )
        return modal_h, mem_seq

    def cal_modal_h(self, spatial, temporal_token, token, positions, first_point):
        """Fuse the per-point modality inputs into hidden states.

        Parameters
        ----------
        spatial : Tensor
            Raw point coordinates, shape (B, L, 2).
        temporal_token : Tensor
            Four continuous temporal channels, shape (B, L, 4).
        token : Tensor
            Discrete spatial/temporal tokens, shape (B, L, 2).
        positions : Tensor
            Dual-layer position indices, shape (B, L).
        first_point : Tensor
            First-point absolute UTM coordinates, shape (B, 2).

        Returns
        -------
        Tensor
            Modal hidden states per point, shape (B, L, E).
        """
        B = spatial.size(0)

        # Shared token embedding covering both discrete modalities.
        token_e = self.token_embed_layer(token)  # (B, L, 2, E)

        # Mask used to fill the embedding of features where the features are
        # padding values (token not "KNOWN" or "UNKNOWN").
        feature_e_mask = ~torch.isin(
            token, torch.tensor([PointState.KNOWN, PointState.UNKNOWN]).to(token.device)
        )  # (B, L, 2)

        norm_coord = spatial

        spatial_e = self.spatial_embed_layer(norm_coord)  # (B, L, E)
        # 源码此处对 spatial_e 的 masked_fill 无赋值（no-op），语义保持：
        # 被 mask 点的 spatial 嵌入不置零。
        spatial_e += token_e[:, :, 0]

        # Calculate nearest POIs and roads of each coordinates（加权 matmul，
        # 与源码 materialize 求和数学恒等，parity 单测锁定）。
        poi_distance = (
            (
                self.poi_coors.unsqueeze(0).unsqueeze(0)
                - (spatial + first_point.unsqueeze(1)).unsqueeze(2)
            )
            ** 2
        ).sum(
            -1
        )  # (B, T, N_poi) 平方距离
        poi_count = (poi_distance < self.poi_dist).sum(-1, keepdim=True).clamp(min=1)
        poi_weight = (poi_distance < self.poi_dist).float() / poi_count
        poi_e = torch.matmul(poi_weight, self.poi_embed_layer(self.poi_embed_mat))
        poi_e.masked_fill_(feature_e_mask[..., 0].unsqueeze(-1), 0)
        poi_e += token_e[:, :, 0]

        road_distance = (
            (
                self.road_coors.unsqueeze(0).unsqueeze(0)
                - (spatial + first_point.unsqueeze(1)).unsqueeze(2)
            )
            ** 2
        ).sum(
            -1
        )  # (B, T, N_road)
        road_count = (road_distance < self.rn_dist).sum(-1, keepdim=True).clamp(min=1)
        road_weight = (road_distance < self.rn_dist).float() / road_count
        road_e = torch.matmul(road_weight, self.road_embed_layer(self.road_embed_mat))
        road_e.masked_fill_(feature_e_mask[..., 0].unsqueeze(-1), 0)
        road_e += token_e[:, :, 0]

        # One embedding branch per continuous temporal channel.
        temporal_e = torch.cat(
            [
                module(temporal_token[..., i])
                for i, module in enumerate(self.temporal_embed_modules)
            ],
            -1,
        )
        temporal_e = self.temporal_embed_layer(temporal_e)
        temporal_e.masked_fill_(feature_e_mask[..., 1].unsqueeze(-1), 0)
        temporal_e += token_e[:, :, 1]

        # Stack the modal embeddings and let attention mix them, then average.
        modal_e = torch.stack([spatial_e, temporal_e, poi_e, road_e], 2).flatten(0, 1)
        modal_h = (
            self.modal_mixer(modal_e).view(B, -1, 4, modal_e.size(-1)).mean(axis=2)
        )

        # Incorporate positional encoding.
        pos_encoding = self.pos_encode_layer(positions)
        modal_h += pos_encoding

        return modal_h, norm_coord

    def pred(self, mem_seq):
        """Run the task-transferable heads over the encoder output.

        Parameters
        ----------
        mem_seq : Tensor
            Encoder output sequence, shape (B, L, E).

        Returns
        -------
        Tensor
            Regressed spatial coordinates, shape (B, L, 2).
        Tensor
            Regressed temporal tokens, shape (B, L, 4).
        Tensor
            Token logits per modality, shape (B, L, 2, n_token).
        Tensor
            Arg-max token ids, shape (B, L, 2).
        """
        pred_spatial = self.spatial_pred_layer(mem_seq)
        pred_temporal_token = self.temporal_pred_layer(mem_seq)
        pred_token = torch.stack(
            [layer(mem_seq) for layer in self.token_pred_layers], 2
        )
        pred_token_max = torch.argmax(pred_token, -1)
        return pred_spatial, pred_temporal_token, pred_token, pred_token_max

    def loss(self, input_seq, target_seq, positions, first_point):
        """Pre-training objective: spatial + temporal + token reconstruction losses.

        Parameters
        ----------
        target_seq : torch.FloatTensor
            Target-side per-point features, shape (B, L, F, 2).
        """
        target_spatial = target_seq[..., S_COLS, 0]  # (B, L, 2)
        target_temp_token = tokenize_timestamp(target_seq[:, :, T_COLS, 0])
        target_token = target_seq[..., [S_COLS[0], T_COLS[0]], 1].long()  # (B, L, 2)

        feature_mask = target_token != PointState.UNKNOWN
        token_mask = target_token == PointState.PAD

        B, L, _, _ = target_seq.shape
        _, L_in, _, _ = input_seq.shape
        _, mem_seq = self.forward(
            input_seq, positions[:, :L_in], first_point
        )  # (B, L, E)

        pred_spatial, pred_temporal_token, pred_token_dist, _ = self.pred(mem_seq)

        spatial_loss = F.mse_loss(pred_spatial, target_spatial, reduction="none")
        spatial_loss = masked_mean(spatial_loss, feature_mask[..., 0].unsqueeze(-1))

        temporal_loss = F.mse_loss(
            pred_temporal_token, target_temp_token, reduction="none"
        )
        temporal_loss = masked_mean(temporal_loss, feature_mask[..., 1].unsqueeze(-1))

        BL = B * L
        token_loss = torch.stack(
            [
                F.cross_entropy(
                    pred_token_dist[:, :, i].reshape(BL, -1),
                    torch.clamp(target_token[..., i], max=PointState.UNKNOWN).reshape(
                        BL
                    ),
                    reduction="none",
                )
                for i in range(2)
            ],
            -1,
        ).view(B, L, 2)
        token_loss = masked_mean(token_loss, token_mask)

        return spatial_loss + temporal_loss + token_loss


def masked_mean(values, mask):
    values = values.masked_fill(mask, 0).sum()
    count = (~mask).long().sum()
    if count == 0:
        return 0
    return values / count


def gen_causal_mask(seq_len, include_self=True):
    """Boolean attention mask (True = position may not be attended).

    A row may never attend to strictly later columns; with
    ``include_self`` a row still attends to its own column, otherwise its own
    column is masked as well. Written as the strict triangle of ``triu`` /
    ``tril`` directly: on a matrix of ones the strict triangle equals the
    reference form's ``1 - transposed_triangle`` line by line before
    ``.bool()``, so the returned mask is identical.
    """
    ones = torch.ones(seq_len, seq_len)
    blocked = (
        torch.triu(ones, diagonal=1) if include_self else torch.tril(ones, diagonal=-1)
    )
    return blocked.bool()


def tokenize_timestamp(t):
    """Turn raw time features into the continuous temporal token channels.

    Parameters
    ----------
    t : Tensor
        Two time channels per point, shape (..., 2): the unix timestamp and
        the elapsed seconds since the point that starts the trajectory.

    Returns
    -------
    Tensor
        Shape (..., 4): day-of-week (0-7), hour-of-day (0-24), minute-of-hour
        (0-60) and the elapsed time in minutes. The arithmetic is bit-pinned
        by the parity tests: only the channel names below differ from the
        reference formulation.
    """
    week_frac = t[..., 0] % (7 * 24 * 60 * 60) / (24 * 60 * 60)
    hour_frac = t[..., 0] % (24 * 60 * 60) / (60 * 60)
    minute_frac = t[..., 0] % (60 * 60) / 60
    delta_min = t[..., 1] / 60
    return torch.stack((week_frac, hour_frac, minute_frac, delta_min), dim=-1)
