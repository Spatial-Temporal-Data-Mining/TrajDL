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

from typing import Optional, Union

import torch
from torch import nn

from ...tokenizers import AbstractTokenizer
from ...utils import load_tokenizer
from .base import BaseTokenEmbeddingLayer, SimpleEmbedding
from .position import FourierEncode, SinusoidalPE


class PositionalEncoding(SinusoidalPE):
    """WS5 compat shim delegating to ``embeddings.position.SinusoidalPE``.

    Keeps the legacy ``PositionalEncoding(embedding_dim, max_len)`` call
    surface (positional and keyword) and the ``pe`` state_dict key; this is
    the ctle-PE row of the WS5 preset table and carries no math itself.
    """

    def __init__(self, embedding_dim: int, max_len: int):
        super().__init__(
            dim=embedding_dim,
            max_len=max_len,
            layout="interleaved",
            store="table",
            buffer_name="pe",
            table_shape="row_major",
            forward_mode="return",
            freq_variant="exp_neg_ratio",
        )


class TemporalEncoding(FourierEncode):
    """WS5 compat shim delegating to ``embeddings.position.FourierEncode``.

    Keeps the legacy ``TemporalEncoding(embedding_dim)`` call surface and the
    ``omega`` / ``bias`` state_dict keys.  Disclosed delta (pinned by
    ``py_tests/algorithms/embeddings/test_position.py``): the legacy class
    unsqueezed unconditionally so a rank-3 ``(B, T, 1)`` feed broadcast to
    rank-4; the shared module guards on ``x.dim() < 3``.  No live caller
    feeds rank-3, so the shim intentionally inherits the shared ``forward``.
    """

    def __init__(self, embedding_dim: int):
        super().__init__(embed_size=embedding_dim)


class CTLETokenEmbedding(BaseTokenEmbeddingLayer):
    def __init__(
        self,
        embedding_type: str,
        tokenizer: AbstractTokenizer,
        embedding_dim: int,
        max_len: int,
    ):
        super().__init__()
        self._embedding_type = embedding_type

        if embedding_type == "pe":
            self.emb = PositionalEncoding(embedding_dim=embedding_dim, max_len=max_len)
        elif embedding_type == "tp":
            self.emb = TemporalEncoding(embedding_dim=embedding_dim)
        else:
            raise ValueError("`embedding_type` only support {'pe', 'tp'}")

        self.loc_emb = SimpleEmbedding(tokenizer=tokenizer, embedding_dim=embedding_dim)

    @property
    def embedding_type(self) -> str:
        return self._embedding_type

    def forward(self, masked_tokens: torch.LongTensor, ts_src: torch.LongTensor):
        """
        masked_tokens: shape is (B, T)
        ts_src: shape is (B, T)

        """
        # (B, T, C)
        loc_emb = self.loc_emb(masked_tokens)

        # (1, T, C) if embedding_type == "pe"
        # (B, T, C) if embedding_type == "tp"
        extra_emb = (
            self.emb(masked_tokens) if self.embedding_type == "pe" else self.emb(ts_src)
        )

        # (B, T, C)
        return extra_emb + loc_emb


class CTLETokenEmbeddingWithTransformer(BaseTokenEmbeddingLayer):
    def __init__(
        self,
        embedding_type: str,
        embedding_dim: int,
        max_len: int,
        num_layers: int,
        n_heads: int,
        tokenizer: Union[str, AbstractTokenizer],
        hidden_size: int,
        dropout: float = 0.1,
    ):
        super().__init__()

        tokenizer = load_tokenizer(tokenizer=tokenizer)

        self.mask_value = tokenizer.mask
        self.pad_value = tokenizer.pad

        self.emb = CTLETokenEmbedding(
            embedding_type=embedding_type,
            tokenizer=tokenizer,
            embedding_dim=embedding_dim,
            max_len=max_len,
        )

        # 做一个多头注意力机制的编码层
        encoder_layer = nn.TransformerEncoderLayer(
            d_model=embedding_dim,
            nhead=n_heads,
            dim_feedforward=hidden_size,
            dropout=dropout,
            batch_first=True,
        )
        # 多头注意力机制的编码层
        self.encoder = nn.TransformerEncoder(
            encoder_layer,
            num_layers=num_layers,
            norm=nn.LayerNorm(embedding_dim, eps=1e-6),
        )

    def forward(
        self,
        loc_src: torch.LongTensor,
        ts_src: torch.LongTensor,
        mask: Optional[torch.BoolTensor] = None,
        downstream_len: Optional[int] = None,
        detach: bool = False,
    ):
        """
        Pretrain mode (``downstream_len=None``): ``mask`` marks the MLM-hidden
        positions, full self-attention over visible tokens.

        Downstream mode (``downstream_len=P``): replicates the author's
        ``CTLE.forward(downstream=True, pre_len=P)`` — the last ``P``
        positions (the prediction targets) are encoded with causal visibility
        among themselves and are invisible to the history positions, so the
        predictor's decoder can teacher-force on target embeddings.
        """
        masked_tensor = loc_src.clone()
        if mask is not None:
            masked_tensor[mask] = self.mask_value

        # (B, T, C)
        emb = self.emb(masked_tensor, ts_src)

        src_mask = None
        if downstream_len is not None:
            seq_len = loc_src.size(1)
            blocked = torch.zeros(seq_len, seq_len, dtype=torch.bool)
            blocked[:, seq_len - downstream_len :] = True
            blocked[seq_len - downstream_len :, seq_len - downstream_len :] = (
                torch.triu(
                    torch.ones(downstream_len, downstream_len, dtype=torch.bool),
                    diagonal=1,
                )
            )
            src_mask = (
                torch.zeros(seq_len, seq_len)
                .masked_fill(blocked, float("-inf"))
                .to(loc_src.device)
            )

        # (B, T, C)
        out = self.encoder(
            emb,
            mask=src_mask,
            src_key_padding_mask=masked_tensor == self.pad_value,
        )
        if downstream_len is not None and detach:
            out = out.detach()
        return out
