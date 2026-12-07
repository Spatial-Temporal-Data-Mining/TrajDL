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

# Provenance: Apache-2.0 port of UniTraj (https://github.com/Yasoz/UniTraj),
# upstream face ``utils/unitraj.py``; attribution registered in NOTICE.

"""UniTraj (NeurIPS'25 trajectory foundation model): MAE-style point-wise masked reconstruction.

RoPE Transformer encoder (cls token + PatchShuffle masking) + MAE decoder
(mask-token fill-in restoration) + point-wise interval embedding via
Linear(1→d). Ported from
``UniTraj/utils/unitraj.py`` in the UniTraj authors' public reference implementation (operator-by-operator aligned):
- the [T, B, C] layout with the token dimension at dim0 is kept as-is;
- timm's trunc_normal_ is replaced by torch.nn.init.trunc_normal_ (both are
  truncated normal; with std=0.02 the truncation bounds a=-2/b=2 never bind,
  so the two distributions are equivalent; initialization RNG does not
  participate in parity—parity loads the source state_dict).
"""

import numpy as np
import torch
from einops import rearrange, repeat
from einops.layers.torch import Rearrange
from torch import nn


class RotaryEmbedding(nn.Module):
    """RoPE"""

    def __init__(self, embedding_dim, max_seq_len=512):
        super().__init__()
        self.embedding_dim = embedding_dim
        inv_freq = 1.0 / (
            10000 ** (torch.arange(0, embedding_dim, 2).float() / embedding_dim)
        )
        positions = torch.arange(max_seq_len).float()
        sinusoid_input = torch.einsum("i , j -> i j", positions, inv_freq)
        self.register_buffer(
            "sin", sinusoid_input.sin(), persistent=False
        )  # [max_seq_len, embedding_dim//2]
        self.register_buffer("cos", sinusoid_input.cos(), persistent=False)

    def forward(self, seq_len):
        sin = self.sin[:seq_len, :].unsqueeze(0).unsqueeze(0)
        cos = self.cos[:seq_len, :].unsqueeze(0).unsqueeze(0)
        return sin, cos


class FeedForward(nn.Module):
    def __init__(self, embedding_dim, hidden_dim, dropout=0.0):
        super().__init__()
        self.net = nn.Sequential(
            nn.LayerNorm(embedding_dim),
            nn.Linear(embedding_dim, hidden_dim),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(hidden_dim, embedding_dim),
            nn.Dropout(dropout),
        )

    def forward(self, x):
        return self.net(x)


class Attention(nn.Module):
    """Attention with RoPE"""

    def __init__(
        self, embedding_dim, num_heads=8, head_dim=64, dropout=0.0, max_seq_len=512
    ):
        super().__init__()
        inner_dim = head_dim * num_heads
        project_out = not (num_heads == 1 and head_dim == embedding_dim)

        self.num_heads = num_heads
        self.head_dim = head_dim
        self.scale = head_dim**-0.5

        self.norm = nn.LayerNorm(embedding_dim)
        self.attend = nn.Softmax(dim=-1)
        self.dropout = nn.Dropout(dropout)

        self.to_qkv = nn.Linear(embedding_dim, inner_dim * 3, bias=False)
        self.to_out = (
            nn.Sequential(nn.Linear(inner_dim, embedding_dim), nn.Dropout(dropout))
            if project_out
            else nn.Identity()
        )

        if head_dim % 2 != 0:
            raise ValueError(f"head_dim must be even for RoPE, got head_dim={head_dim}")
        self.rotary_emb = RotaryEmbedding(head_dim, max_seq_len=max_seq_len)

    def forward(self, x):
        _, n, _ = x.shape
        x = self.norm(x)

        qkv = self.to_qkv(x).chunk(3, dim=-1)  # [b, n, inner_dim]
        q, k, v = (rearrange(t, "b n (h d) -> b h n d", h=self.num_heads) for t in qkv)

        sin, cos = self.rotary_emb(n)  # [1, 1, n, head_dim//2]

        q1, q2 = q[..., : self.head_dim // 2], q[..., self.head_dim // 2 :]
        k1, k2 = k[..., : self.head_dim // 2], k[..., self.head_dim // 2 :]

        # apply rope
        q_rotated = torch.cat([q1 * cos - q2 * sin, q2 * cos + q1 * sin], dim=-1)
        k_rotated = torch.cat([k1 * cos - k2 * sin, k2 * cos + k1 * sin], dim=-1)

        # attention scores
        attn_scores = torch.matmul(q_rotated, k_rotated.transpose(-1, -2)) * self.scale
        attn_probs = self.attend(attn_scores)
        attn_probs = self.dropout(attn_probs)

        out = torch.matmul(attn_probs, v)  # [b, num_heads, n, head_dim]
        out = rearrange(out, "b h n d -> b n (h d)")
        return self.to_out(out)


class Transformer(nn.Module):
    def __init__(
        self,
        embedding_dim,
        depth,
        num_heads,
        head_dim,
        feedforward_dim,
        dropout=0.0,
        max_seq_len=512,
    ):
        super().__init__()
        self.layers = nn.ModuleList([])
        for _ in range(depth):
            self.layers.append(
                nn.ModuleList(
                    [
                        Attention(
                            embedding_dim,
                            num_heads=num_heads,
                            head_dim=head_dim,
                            dropout=dropout,
                            max_seq_len=max_seq_len,
                        ),
                        FeedForward(embedding_dim, feedforward_dim, dropout=dropout),
                    ]
                )
            )

    def forward(self, x):
        for attn_layer, ff_layer in self.layers:
            x = attn_layer(x) + x
            x = ff_layer(x) + x
        return x


def take_indices(sequence, indices):
    """sequence [T, B, C], indices [T, B] -> [T, B, C]"""
    return torch.gather(
        sequence, 0, repeat(indices, "t b -> t b c", c=sequence.shape[-1])
    )


def random_indices(size: int, rng: np.random.RandomState | None = None):
    """Random permutation: the forward/backward index pair.

    Parameters
    ----------
    size : int
        Number of positions to permute.
    rng : np.random.RandomState, optional
        Shuffle source. ``None`` consumes the global ``np.random`` stream
        (the source implementation's behavior, kept for bit-parity);
        otherwise the permutation is drawn from ``rng``, so
        ``np.random.RandomState(seed)`` replays the legacy global stream.
    """
    forward_indices = np.arange(size)
    if rng is None:
        np.random.shuffle(forward_indices)
    else:
        rng.shuffle(forward_indices)
    backward_indices = np.argsort(forward_indices)
    return forward_indices, backward_indices


def specified_mask_indices(
    size: int, mask_indices, rng: np.random.RandomState | None = None
):
    """Specified masked-point set: the mask stays put, the rest is shuffled.

    Parameters
    ----------
    size : int
        Number of positions in total.
    mask_indices : list
        Positions appended (unshuffled) after the remaining ones.
    rng : np.random.RandomState, optional
        Shuffle source for the non-masked positions. ``None`` consumes the
        global ``np.random`` stream (the source implementation's behavior,
        kept for bit-parity); otherwise the permutation is drawn from
        ``rng``, so ``np.random.RandomState(seed)`` replays the legacy
        global stream.
    """
    forward_indices = np.arange(size)
    mask = np.isin(forward_indices, mask_indices, invert=True)
    remaining_indices = forward_indices[mask]
    if rng is None:
        np.random.shuffle(remaining_indices)
    else:
        rng.shuffle(remaining_indices)
    forward_indices = np.concatenate([remaining_indices, mask_indices])
    backward_indices = np.argsort(forward_indices)
    return forward_indices, backward_indices


class PatchShuffle(nn.Module):
    def __init__(self, mask_ratio):
        super().__init__()
        self.mask_ratio = mask_ratio

    def forward(self, patches: torch.Tensor, mask_indices=None, rng=None):
        """Shuffle the time axis and cut off the masked tail.

        Parameters
        ----------
        patches : torch.Tensor
            Input patches, shape [T, B, C].
        mask_indices : list, optional
            Per-batch positions to keep masked, ``List[List[int]]``.
        rng : np.random.RandomState, optional
            ``None`` draws from the global ``np.random`` stream (source
            behavior), otherwise from ``rng``.

        Returns
        -------
        tuple
            (patches truncated to keep only the unmasked part,
            forward_indices, backward_indices)
        """
        T, B, _ = patches.shape
        remain_T = int(T * (1 - self.mask_ratio))

        if mask_indices is not None:
            indices = [
                specified_mask_indices(T, mask_indices[i], rng=rng) for i in range(B)
            ]
            remain_T = T - len(mask_indices[0])
        else:
            indices = [random_indices(T, rng=rng) for _ in range(B)]

        forward_indices = torch.as_tensor(
            np.stack([i[0] for i in indices], axis=-1), dtype=torch.long
        ).to(patches.device)
        backward_indices = torch.as_tensor(
            np.stack([i[1] for i in indices], axis=-1), dtype=torch.long
        ).to(patches.device)

        patches = take_indices(patches, forward_indices)
        patches = patches[:remain_T]

        return patches, forward_indices, backward_indices


class Encoder(nn.Module):
    def __init__(
        self,
        trajectory_length=200,
        patch_size=2,
        embedding_dim=128,
        num_layers=8,
        num_heads=4,
        mask_ratio=0.5,
    ):
        super().__init__()
        self.num_tokens = trajectory_length // patch_size
        self.max_seq_len = 512
        self.cls_token = nn.Parameter(torch.zeros(1, 1, embedding_dim))
        self.shuffle = PatchShuffle(mask_ratio)
        self.tokenizer = nn.Conv1d(2, embedding_dim, patch_size, patch_size)
        self.transformer = Transformer(
            embedding_dim,
            depth=num_layers,
            num_heads=num_heads,
            head_dim=embedding_dim // num_heads,
            feedforward_dim=embedding_dim * 4,
            dropout=0.0,
            max_seq_len=self.max_seq_len,
        )
        self.layer_norm = nn.LayerNorm(embedding_dim)
        self._init_weights()

    def _init_weights(self):
        nn.init.trunc_normal_(self.cls_token, std=0.02)

    def forward(self, trajectory, interval_embedding, mask_indices=None, rng=None):
        """Encode the trajectory into patch features with the cls token prepended.

        Parameters
        ----------
        trajectory : torch.Tensor
            Input trajectories, shape [B, 2, L].
        interval_embedding : torch.Tensor
            Interval embeddings, shape [B, L', C].
        mask_indices : list, optional
            Per-batch positions to keep masked, ``List[List[int]]``.
        rng : np.random.RandomState, optional
            ``None`` draws the patch permutation from the global
            ``np.random`` stream (source behavior), otherwise from ``rng``.

        Returns
        -------
        tuple
            (features [num_tokens+1, B, C], backward_indices)
        """
        # apply tokenizer to trajectory
        tokens = self.tokenizer(trajectory)  # [B, embedding_dim, num_tokens]
        tokens = rearrange(tokens, "b c l -> l b c")  # [num_tokens, B, embedding_dim]

        # add interval embedding
        interval_embedding = rearrange(interval_embedding, "b l c -> l b c")
        tokens = tokens + interval_embedding

        # shuffle tokenizer and masking
        tokens, _forward_indices, backward_indices = self.shuffle(
            tokens, mask_indices, rng=rng
        )

        # add first token for downstream tasks
        tokens = torch.cat(
            [self.cls_token.expand(-1, tokens.shape[1], -1), tokens], dim=0
        )
        tokens = rearrange(tokens, "t b c -> b t c")  # [B, num_tokens+1, embedding_dim]

        features = self.transformer(tokens)
        features = self.layer_norm(features)
        features = rearrange(features, "b t c -> t b c")

        return features, backward_indices


class Decoder(nn.Module):
    def __init__(
        self,
        trajectory_length=200,
        patch_size=2,
        embedding_dim=192,
        num_layers=4,
        num_heads=2,
    ):
        super().__init__()
        self.num_tokens = trajectory_length // patch_size
        self.max_seq_len = 512
        self.mask_token = nn.Parameter(torch.zeros(1, 1, embedding_dim))
        self.time_token = nn.Parameter(torch.zeros(1, 1, embedding_dim))

        self.transformer = Transformer(
            embedding_dim,
            depth=num_layers,
            num_heads=num_heads,
            head_dim=embedding_dim // num_heads,
            feedforward_dim=embedding_dim * 4,
            dropout=0.0,
            max_seq_len=self.max_seq_len,
        )

        self.head = nn.Linear(embedding_dim, 2 * patch_size)
        self.token_to_traj = Rearrange(
            "h b (c p) -> b c (h p)", p=patch_size, h=trajectory_length // patch_size
        )

        self._init_weights()

    def _init_weights(self):
        nn.init.trunc_normal_(self.mask_token, std=0.02)
        nn.init.trunc_normal_(self.time_token, std=0.02)

    def forward(self, features, backward_indices, interval_embedding):
        """Reconstruct the trajectory and its mask from the encoded features.

        Parameters
        ----------
        features : torch.Tensor
            Encoder output, shape [T, B, C].
        backward_indices : torch.Tensor
            Unshuffle indices, shape [T-1, B].
        interval_embedding : torch.Tensor
            Interval embeddings, shape [B, L', C].

        Returns
        -------
        tuple
            (reconstructed trajectory [B, 2, L], mask [B, 2, L])
        """
        T, B = features.shape[0], features.shape[1]

        backward_indices = torch.cat(
            [
                torch.zeros(
                    1, backward_indices.shape[1], dtype=backward_indices.dtype
                ).to(backward_indices.device),
                backward_indices + 1,
            ],
            dim=0,
        )  # [num_tokens+1, B]

        num_masked = backward_indices.shape[0] - features.shape[0]
        features = torch.cat(
            [
                features,
                self.mask_token.expand(num_masked, B, -1),
            ],
            dim=0,
        )  # [num_tokens+1, B, embedding_dim]

        features = take_indices(features, backward_indices)

        interval_embedding = torch.cat(
            [self.time_token.expand(features.shape[1], 1, -1), interval_embedding],
            dim=1,
        )

        interval_embedding = rearrange(interval_embedding, "b t c -> t b c")
        features = features + interval_embedding

        features = rearrange(features, "t b c -> b t c")
        features = self.transformer(features)
        features = rearrange(features, "b t c -> t b c")
        features = features[1:]

        patches = self.head(features)  # [num_tokens, B, 2 * patch_size]

        mask = torch.zeros_like(patches)
        mask[T - 1 :] = 1
        mask = take_indices(mask, backward_indices[1:] - 1)

        traj = self.token_to_traj(patches)
        mask = self.token_to_traj(mask)

        return traj, mask


class UniTraj(nn.Module):
    def __init__(
        self,
        trajectory_length=32,
        patch_size=2,
        embedding_dim=128,
        encoder_layers=8,
        encoder_heads=4,
        decoder_layers=4,
        decoder_heads=2,
        mask_ratio=0.5,
    ):
        super().__init__()

        self.encoder = Encoder(
            trajectory_length,
            patch_size,
            embedding_dim,
            encoder_layers,
            encoder_heads,
            mask_ratio,
        )
        self.decoder = Decoder(
            trajectory_length, patch_size, embedding_dim, decoder_layers, decoder_heads
        )
        self.interval_embedding = nn.Linear(1, embedding_dim)

    def forward(self, trajectory, intervals=None, mask_indices=None, rng=None):
        """Run encoder and decoder to predict the trajectory and its mask.

        Parameters
        ----------
        trajectory : torch.Tensor
            Input trajectories, shape [B, 2, L].
        intervals : torch.Tensor, optional
            Interval features ``[B, L]``, or None.
        mask_indices : list, optional
            Per-batch positions to keep masked, ``List[List[int]]``.
        rng : np.random.RandomState, optional
            ``None`` draws the patch permutation from the global
            ``np.random`` stream (source behavior), otherwise from ``rng``.

        Returns
        -------
        tuple
            (predicted_trajectory [B, 2, L], mask [B, 2, L])
        """
        if intervals is not None:
            intervals = intervals.unsqueeze(-1)  # [B, L, 1]
            interval_embeddings = self.interval_embedding(intervals)
        else:
            intervals_pooled = torch.zeros(
                (trajectory.shape[0], self.encoder.num_tokens), device=trajectory.device
            )
            interval_embeddings = self.interval_embedding(
                intervals_pooled.unsqueeze(-1)
            )

        mask_indices = mask_indices.cpu().numpy() if mask_indices is not None else None
        features, backward_indices = self.encoder(
            trajectory, interval_embeddings, mask_indices, rng=rng
        )
        predicted_trajectory, mask = self.decoder(
            features, backward_indices, interval_embeddings
        )
        return predicted_trajectory, mask
