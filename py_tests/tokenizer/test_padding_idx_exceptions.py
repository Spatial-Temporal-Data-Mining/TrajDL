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
"""Regression anchors for the padding_idx adjudication.

The adjudication keeps three non-tokenizer ``padding_idx`` sites (w2v HS
inner-node table, TALE forest inner-node table, transfertraj category-token
table). These micro-tests pin the invariants that make those registrations
sound; if any invariant breaks, the corresponding exception must be
re-adjudicated instead of silently rotting.
"""

import numpy as np
import pytest
import torch
from trajdl.algorithms.embeddings.base import SimpleEmbedding
from trajdl.algorithms.embeddings.tale import SliceHuffmanForest
from trajdl.algorithms.embeddings.w2v import HS, HSData
from trajdl.common.enum import TokenEnum
from trajdl.tokenizers import LocSeqTokenizer
from trajdl.trajdl_rust import LocSeq


def _vocab_head_tokenizer() -> LocSeqTokenizer:
    # A:3 > B:2 > C:1 — the frequency-descending order is what puts a real
    # business token at id 0 and the special tokens at the tail.
    seqs = [LocSeq.from_list(seq=["A", "B", "C", "A", "B", "A"], entity_id="u0")]
    return LocSeqTokenizer.fit(splits=[seqs])


def test_tokenizer_id0_is_business_token_and_pad_at_tail():
    """Why a hardcoded padding_idx=0 on a tokenizer-keyed table is a bug:
    id 0 is the highest-frequency business token, PAD sits at the vocab tail.
    """
    tok = _vocab_head_tokenizer()
    assert tok.id_to_token(0) == "A"
    assert tok.vocab[TokenEnum.PAD_TOKEN.value] == len(tok) - 1
    assert tok.pad == len(tok) - 1
    assert tok.pad != 0
    # The same table that must never be padded at 0: SimpleEmbedding uses
    # padding_idx=tokenizer.pad and its pad row stays zero while the row for
    # id 0 (a real token) remains trainable.
    emb = SimpleEmbedding(tok, embedding_dim=4)
    assert emb.embedding.padding_idx == tok.pad
    assert torch.all(emb.embedding.weight[tok.pad] == 0)
    x = torch.LongTensor([[0, tok.pad]])
    loss = emb(x).sum()
    loss.backward()
    grad = emb.embedding.weight.grad
    # grad is dense here: every non-padded row (including the pad index row)
    # receives gradient from the lookup; what padding_idx guarantees is that
    # the optimizer-side row stays at zero after an in-place write.
    assert grad is not None
    assert torch.all(grad[tok.pad] == 0)  # padding_idx zeroes the pad row's grad
    assert grad[0].abs().sum() > 0  # id 0 is a real token: trainable
    emb.embedding.weight.data[tok.pad] = torch.ones(4)
    torch.optim.SGD(emb.parameters(), lr=1.0).step()
    assert torch.all(emb.embedding.weight[tok.pad] == 1.0)  # pad row untouched


def test_w2v_hs_local_inner_node_ids_start_at_one():
    """Row 0 of HS.w_embeddings is a reserved padding slot: every local
    inner-node id emitted into pos/neg paths is >= 1.
    """
    hs = HSData([[5, 3, 8, 3, 5, 1]], indi_context=False)
    ids = [i for v in hs.huffman_tree.id2pos.values() for i in v]
    ids += [i for v in hs.huffman_tree.id2neg.values() for i in v]
    assert ids, "paths should not be empty"
    assert min(ids) >= 1
    assert max(ids) <= hs.huffman_tree.num_words - 1


def test_w2v_hs_row0_zeroed_and_gradient_free():
    """padding_idx=0 is load-bearing in the node-id space: the reserved row
    0 stays zeroed, gradient-free, while a real node row stays trainable.
    """
    torch.manual_seed(0)
    model = HS(num_vocab=6, embed_dimension=4)
    assert model.w_embeddings.padding_idx == 0
    assert torch.all(model.w_embeddings.weight[0] == 0)

    pos_u = torch.LongTensor([[1, 2]])
    pos_w = torch.LongTensor([[0, 1]])  # one pad slot + one real inner node
    neg_w = torch.LongTensor([[0, 2]])
    model(pos_u, pos_w, neg_w).backward()

    grad = model.w_embeddings.weight.grad.to_dense()
    assert torch.all(grad[0] == 0)
    assert grad[1:].abs().sum() > 0


def test_tale_forest_global_inner_node_ids_start_at_one():
    """Global forest ids are 1-based; 0 stays the store reserved padding slot
    used by TaleEmbedding.inner_emb (padding_idx=0).
    """
    forest = SliceHuffmanForest(
        [[1, 2, 1, 2]], [[0, 3600, 7200, 10800]], slice_len=240, influ_len=60
    )
    gids = []
    lookup_errors = []
    for poi in (1, 2):
        for minute in (0, 30, 60, 90):
            try:
                pos_flat, _, neg_flat, _, _, _ = forest.lookup(poi, minute)
            except KeyError as exc:
                lookup_errors.append((poi, minute, exc))
                continue
            gids.extend(pos_flat.tolist())
            gids.extend(neg_flat.tolist())
    if not gids:
        pytest.fail(
            f"forest lookups produced no node ids; all lookups failed: {lookup_errors!r}"
        )
    assert min(gids) >= 1
    assert max(gids) <= forest.num_inner_nodes - 1


def test_transfertraj_category_token_pad_row_is_the_pad_token():
    """The 6-row table is an algorithm-local category space (author-defined),
    not tokenizer ids: padding_idx must equal PointState.PAD and stay zeroed.
    """
    from trajdl.algorithms.transfertraj.model import TransferTraj
    from trajdl.algorithms.transfertraj.point_state import PointState

    rng = np.random.RandomState(0)
    torch.manual_seed(0)
    module = TransferTraj(
        embed_size=16,
        d_model=32,
        rafee_layer=1,
        poi_dist=100.0,
        rn_dist=100.0,
        poi_embed=rng.randn(20, 64),
        poi_coors=rng.uniform(0, 5000, (20, 2)),
        road_embed=rng.randn(10, 64),
        road_coors=rng.uniform(0, 5000, (10, 2)),
    )
    embedding = module.token_embed_layer[0]
    assert embedding.num_embeddings == len(PointState) == 6
    assert embedding.padding_idx == PointState.PAD == 5
    assert torch.all(embedding.weight[PointState.PAD] == 0)
