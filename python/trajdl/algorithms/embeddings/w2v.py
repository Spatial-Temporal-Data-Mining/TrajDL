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

# Provenance: MIT port (line-for-line) of TALE (https://github.com/Logan-Lin/TALE),
# upstream face ``embed/w2v.py``; attribution registered in NOTICE.

"""Word2vec (NS / HS) building blocks, ported line-for-line from the TALE
baseline (``embed/w2v.py`` in the TALE authors' public repository, Logan-Lin/TALE).

The port exists so the ns/hs baselines of the TALE benchmark can be trained
with a TrajDL-native trainer whose numbers are comparable to the author's
(±1 std); gensim's implementation differs structurally (SGD with linear
decay vs SparseAdam constant lr, per-pair vs per-center aggregated losses,
unclipped negative table) and empirically lands ~0.7x downstream acc.

Parity with the baseline is pinned by fixtures in
``py_tests/algorithms/parity``; do not "clean up" the quirks below
(``.squeeze()`` on possibly-batch-1 tensors, ``sample_table_size=1e8``,
vocab-sized ``w_embeddings``).
"""

from collections import Counter
from typing import List

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F

from .tale import HuffmanTree


def gen_token_freq(sentences: List[List[int]]) -> np.ndarray:
    freq = Counter()
    for sentence in sentences:
        freq.update(sentence)
    freq = np.array(sorted(freq.items()))
    return freq


def gen_neg_sample_table(
    freq_array: np.ndarray, sample_table_size: int = 10**8, clip_ratio: float = 1e-3
) -> np.ndarray:
    sample_table: List[int] = []
    pow_freq = freq_array[:, 1] ** 0.75

    words_pow = pow_freq.sum()
    ratio = pow_freq / words_pow
    ratio = np.clip(ratio, a_min=0, a_max=clip_ratio)
    ratio = ratio / ratio.sum()

    count = np.round(ratio * sample_table_size)
    for word_index, c in enumerate(count):
        sample_table += [freq_array[word_index, 0]] * int(c)
    sample_table = np.array(sample_table)
    return sample_table


class W2VData:
    def __init__(self, sentences: List[List[int]], indi_context: bool):
        self.indi_context = indi_context
        self.word_freq = gen_token_freq(sentences)  # (num_vocab, 2)


class NSData(W2VData):
    """
    Data supporter for negative sampling.
    """

    def __init__(
        self, sentences: List[List[int]], indi_context: bool, sample: float = 1e-3
    ):
        super().__init__(sentences, indi_context)
        self.sentences = sentences

        # Initialize negative sampling table.
        self.sample_table = gen_neg_sample_table(self.word_freq, clip_ratio=sample)

    def gen_pos_pairs(self, window_size: int) -> List[list]:
        pos_pairs = []
        for sentence in self.sentences:
            for i in range(0, len(sentence) - (2 * window_size + 1) + 1):
                target = sentence[i + window_size]
                context = (
                    sentence[i : i + window_size]
                    + sentence[i + window_size + 1 : i + 2 * window_size + 1]
                )
                if self.indi_context:
                    pos_pairs += [[target, [c]] for c in context]
                else:
                    pos_pairs.append([target, context])
        return pos_pairs

    def get_neg_v_sampling(self, batch_size: int, num_neg: int) -> np.ndarray:
        neg_v = np.random.choice(self.sample_table, size=(batch_size, num_neg))
        return neg_v


class HSData(W2VData):
    """
    Data supporter for Hierarchical Softmax.
    """

    def __init__(self, sentences: List[List[int]], indi_context: bool):
        super().__init__(sentences, indi_context)
        self.sentences = sentences
        self.huffman_tree = HuffmanTree(self.word_freq)

    def get_path_pairs(self, window_size: int) -> List[list]:
        path_pairs = []
        for sentence in self.sentences:
            for i in range(0, len(sentence) - (2 * window_size + 1) + 1):
                target = sentence[i + window_size]
                pos_path = self.huffman_tree.id2pos[target]
                neg_path = self.huffman_tree.id2neg[target]
                context = (
                    sentence[i : i + window_size]
                    + sentence[i + window_size + 1 : i + 2 * window_size + 1]
                )
                if self.indi_context:
                    path_pairs += [[[c], pos_path, neg_path] for c in context]
                else:
                    path_pairs.append([context, pos_path, neg_path])
        return path_pairs


class HS(nn.Module):
    """
    A Hierarchical Softmax variation of Word2Vec. Can only operate in CBOW mode.
    """

    def __init__(self, num_vocab: int, embed_dimension: int):
        super().__init__()
        self.num_vocab = num_vocab
        self.embed_dimension = embed_dimension

        # Input embedding.
        self.u_embeddings = nn.Embedding(num_vocab, embed_dimension, sparse=True)
        # Output embedding. Here is actually the embedding of inner nodes.
        # This table is indexed by 1-based local Huffman inner-node ids, not
        # by tokenizer ids, so tokenizer.pad does not apply. Row 0 is the store
        # reserved padding slot (ids >= 1 because id_offset = max(word id) and
        # _merge_node assigns ids above it; _get_all_pos_neg rebases by
        # id_offset, and paths are padded with 0). padding_idx=0 keeps that
        # reserved row zeroed as defense-in-depth on top of masked_fill, and
        # matches the baseline port line-for-line; do not "fix" it to
        # tokenizer.pad and do not drop the argument (baseline parity port).
        self.w_embeddings = nn.Embedding(
            num_vocab, embed_dimension, padding_idx=0, sparse=True
        )

        initrange = 0.5 / self.embed_dimension
        self.u_embeddings.weight.data.uniform_(-initrange, initrange)
        self.w_embeddings.weight.data.uniform_(-0, 0)

    def forward(self, pos_u, pos_w, neg_w, **kwargs):
        """Score a CBOW batch and return the hierarchical-softmax loss terms.

        Parameters
        ----------
        pos_u : torch.Tensor
            Positive input tokens, shape (batch_size, window_size * 2).
        pos_w : torch.Tensor
            Positive output tokens, shape (batch_size, num_pos).
        neg_w : torch.Tensor
            Negative output tokens, shape (batch_size, num_neg).
        **kwargs : dict
            ``sum`` (default True): return the negated summed score instead
            of the raw score tensors.

        Returns
        -------
        torch.Tensor or tuple[torch.Tensor, torch.Tensor]
            Negated ``sum(score) + sum(neg_score)`` when summing, otherwise
            the ``(score, neg_score)`` log-sigmoid tensors with padding
            slots masked to 0.
        """
        pos_u_embed = self.u_embeddings(
            pos_u
        )  # (batch_size, window_size * 2, embed_size)
        pos_u_embed = pos_u_embed.sum(1, keepdim=True)  # (batch_size, 1, embed_size)

        pos_w_mask = torch.where(
            pos_w == 0, torch.ones_like(pos_w), torch.zeros_like(pos_w)
        ).bool()  # (batch_size, num_pos)
        pos_w_embed = self.w_embeddings(pos_w)  # (batch_size, num_pos, embed_size)
        score = torch.mul(pos_u_embed, pos_w_embed).sum(dim=-1)  # (batch_size, num_pos)
        score = F.logsigmoid(-1 * score)  # (batch_size, num_pos)
        score = score.masked_fill(pos_w_mask, torch.tensor(0.0).to(pos_u.device))

        neg_w_mask = torch.where(
            neg_w == 0, torch.ones_like(neg_w), torch.zeros_like(neg_w)
        ).bool()
        neg_w_embed = self.w_embeddings(neg_w)
        neg_score = torch.mul(pos_u_embed, neg_w_embed).sum(
            dim=-1
        )  # (batch_size, num_neg)
        neg_score = F.logsigmoid(neg_score)
        neg_score = neg_score.masked_fill(
            neg_w_mask, torch.tensor(0.0).to(pos_u.device)
        )
        if kwargs.get("sum", True):
            return -1 * (torch.sum(score) + torch.sum(neg_score))
        else:
            return score, neg_score


class NS(nn.Module):
    """
    A negative sampling variation of Word2Vec. Can operate in both Skip-Gram and CBOW mode.
    """

    def __init__(self, num_vocab: int, embed_dimension: int, cbow: bool = False):
        super().__init__()
        self.num_vocab = num_vocab
        self.embed_dimension = embed_dimension
        self.cbow = cbow

        # Input embedding.
        self.u_embeddings = nn.Embedding(num_vocab, embed_dimension, sparse=True)
        # Output embedding.
        self.v_embeddings = nn.Embedding(num_vocab, embed_dimension, sparse=True)

        initrange = 0.5 / self.embed_dimension
        self.u_embeddings.weight.data.uniform_(-initrange, initrange)
        self.v_embeddings.weight.data.uniform_(-0, 0)

    def forward(self, pos_u, pos_v, neg_v):
        if self.cbow:
            embed_u = self.u_embeddings(pos_v).sum(
                1, keepdim=True
            )  # (batch_size, 1, embed_size)
            embed_v = self.v_embeddings(pos_u)  # (batch_size, embed_size)
            score = torch.mul(
                embed_u, embed_v.unsqueeze(1)
            ).squeeze()  # (batch_size, embed_size)
            score = score.sum(dim=-1)  # (batch_size)
            score = F.logsigmoid(score)

            neg_embed_v = self.v_embeddings(neg_v)  # (batch_size, num_neg, embed_size)
            neg_score = torch.mul(
                embed_u, neg_embed_v
            )  # (batch_size, num_neg, embed_size)
            neg_score = neg_score.sum(-1)  # (batch_size, num_neg)
            neg_score = F.logsigmoid(-1 * neg_score)
            return -1 * (torch.sum(score) + torch.sum(neg_score))
        else:
            embed_u = self.u_embeddings(pos_u)  # (batch_size, embed_size)
            embed_v = self.v_embeddings(
                pos_v
            )  # (batch_size, N, embed_size), N = 2*window_size
            score = torch.mul(
                embed_u.unsqueeze(1), embed_v
            ).squeeze()  # (batch_size, N, embed_size)
            score = torch.sum(score, dim=-1)  # (batch_size, N)
            score = F.logsigmoid(score)

            neg_embed_v = self.v_embeddings(neg_v)  # (batch_size, num_neg, embed_size)
            neg_score = torch.bmm(neg_embed_v, embed_u.unsqueeze(2)).squeeze()
            neg_score = F.logsigmoid(-1 * neg_score)
            return -1 * (torch.sum(score) + torch.sum(neg_score))
