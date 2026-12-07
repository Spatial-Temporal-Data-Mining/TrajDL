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

from typing import Optional

import torch
from torch import nn
from torch.nn.utils.rnn import pack_padded_sequence

from ...utils import load_tokenizer


def _seq2seq_forward(
    encoder: nn.LSTM,
    decoder: nn.LSTM,
    lstm_input: torch.Tensor,
    valid_len: torch.LongTensor,
    pre_len: int,
) -> torch.Tensor:
    """Teacher-forced seq2seq pass over precomputed LSTM inputs.

    Replicates the baseline CTLE/ERPP ``seq2seq_forward``: the encoder
    consumes the packed history, the decoder is fed the last history
    embedding followed by the first ``pre_len - 1`` target embeddings.
    """
    # Hot path: the history lengths stay columnar — the
    # legacy ``.tolist()`` silently normalized them to a CPU int64 list, so
    # the columnar form replays that contract explicitly (detach, dtype
    # ``long``, host device): pack_padded_sequence accepts a CPU int64 tensor
    # and raises its own error for non-positive lengths. The decoder feed is
    # gathered with tensor indexing instead of per-row list slicing of a
    # materialized .tolist().
    his_len = valid_len - pre_len
    lengths = his_len.detach().to(dtype=torch.long, device="cpu")
    packed = pack_padded_sequence(
        lstm_input, lengths, batch_first=True, enforce_sorted=False
    )
    _, hc = encoder(packed)
    # Row i of the teacher-forcing feed = the embedding at index his_len[i]-1
    # (the last history point) followed by the first pre_len - 1 target
    # embeddings; pack_padded_sequence above has already rejected any
    # non-positive his_len, so the gather index is in range.  The index is
    # normalized to int64 like the legacy Python-int list it replaces
    # (gather() demands int64, and .tolist() of any int width yields ints).
    gather_idx = (
        (his_len.to(dtype=torch.long, device=lstm_input.device) - 1)
        .view(-1, 1, 1)
        .expand(-1, 1, lstm_input.shape[-1])
    )
    trg_embed = torch.cat(
        [lstm_input.gather(1, gather_idx), lstm_input[:, -pre_len:-1]], dim=1
    )
    decoder_out, _ = decoder(trg_embed, hc)
    return decoder_out


class ErppNextLocPredictor(nn.Module):
    """ERPP-style next location predictor (KDD'16).

    Algorithm-agnostic predictor for the downstream next-location task:
    the LSTM encoder/decoder consume ``embedding_layer(loc)`` concatenated
    with a scalar hour feature ``ts % 86400 / 86400``, so it can be paired
    with any embedding layer exposing ``forward(x)`` (SimpleEmbedding,
    TaleEmbedding, ...).

    Parameters
    ----------
    embedding_layer : nn.Module, optional
        Any module mapping token ids (B, T) to embeddings (B, T, D). May be
        ``None`` at construction time when the training framework injects its
        own embedding module (e.g. ``TaleEmbedding``) afterwards; ``forward``
        raises if it is still unset.
    embedding_dim : int
        Dimension of the embedding layer output.
    lstm_hidden_size : int
    fc_hidden_size : int
    output_size : int, optional
        Number of candidate locations. Derived from ``tokenizer`` when omitted.
    tokenizer : str, optional
        Path of the tokenizer file; used to derive ``output_size`` from the
        tokenizer's vocabulary size when ``output_size`` is not given
        explicitly. Kept as a plain path string so LightningCLI yaml can
        reference it without nested class instantiation.
    num_layers : int, optional
        LSTM depth, by default 2.
    dropout : float, optional
        LSTM dropout, by default 0.1.

    ``time_linear`` and ``sos`` are never used in ``forward``; they exist
    so that state dicts are 1:1 compatible with the baseline
    ``ErppLocPredictor`` for parity fixtures.
    """

    def __init__(
        self,
        embedding_layer: Optional[nn.Module] = None,
        *,
        embedding_dim: int = 128,
        lstm_hidden_size: int = 512,
        fc_hidden_size: int = 512,
        output_size: Optional[int] = None,
        tokenizer: Optional[str] = None,
        num_layers: int = 2,
        dropout: float = 0.1,
    ):
        super().__init__()
        if output_size is None:
            if tokenizer is None:
                raise ValueError("either output_size or tokenizer must be provided")
            output_size = len(load_tokenizer(tokenizer))

        self.embedding_layer = embedding_layer
        if embedding_layer is not None:
            self.add_module("embedding_layer", embedding_layer)

        self.encoder = nn.LSTM(
            embedding_dim + 1,
            lstm_hidden_size,
            num_layers,
            dropout=dropout,
            batch_first=True,
        )
        self.decoder = nn.LSTM(
            embedding_dim + 1,
            lstm_hidden_size,
            num_layers,
            dropout=dropout,
            batch_first=True,
        )
        self.mlp = nn.Sequential(
            nn.Tanh(), nn.Linear(lstm_hidden_size, fc_hidden_size), nn.Tanh()
        )
        self.event_linear = nn.Linear(fc_hidden_size, output_size)
        self.time_linear = nn.Linear(fc_hidden_size, 1)
        self.sos = nn.Parameter(
            torch.zeros(embedding_dim + 1).float(), requires_grad=True
        )

    def forward(
        self,
        full_seq: torch.LongTensor,
        valid_len: torch.LongTensor,
        pre_len: int,
        timestamp: torch.LongTensor,
        **embed_kwargs,
    ) -> torch.Tensor:
        """Predict the next ``pre_len`` locations.

        Parameters
        ----------
        full_seq : torch.LongTensor
            Token ids of shape (B, T); each row is the zero-padded history
            concatenated with the ``pre_len`` target locations.
        valid_len : torch.LongTensor
            Original sequence lengths of shape (B,).
        pre_len : int
            Number of future locations to predict.
        timestamp : torch.LongTensor
            Timestamps in seconds matching ``full_seq``, shape (B, T).
        **embed_kwargs
            Forwarded to ``embedding_layer`` verbatim. Embeddings with
            extra inputs (e.g. CTLE's ``ts_src`` / ``downstream`` /
            ``pre_len``) receive them here; plain lookup embeddings
            (SimpleEmbedding, TaleEmbedding) are called without extras.

        Returns
        -------
        torch.Tensor
            Logits of shape (B, pre_len, output_size).
        """
        if self.embedding_layer is None:
            raise RuntimeError(
                "embedding_layer is not set; either pass one to the constructor "
                "or let the training framework inject it"
            )
        event_embedding = self.embedding_layer(full_seq, **embed_kwargs)  # (B, T, D)
        hours = (timestamp % (24 * 60 * 60)).float() / (24 * 60 * 60)  # (B, T)
        lstm_input = torch.cat([event_embedding, hours.unsqueeze(-1)], dim=-1)
        decoder_out = _seq2seq_forward(
            self.encoder, self.decoder, lstm_input, valid_len, pre_len
        )
        return self.event_linear(self.mlp(decoder_out))
