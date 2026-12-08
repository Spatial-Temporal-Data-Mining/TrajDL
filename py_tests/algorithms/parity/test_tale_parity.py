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

"""L1 parity tests against the TALE baseline via code-form goldens.

Structural case tables live under ./fixtures/tale/ (JSON); the author-side
tensor goldens live in ``gold_tale`` (code-form goldens captured once by a
contributor-layer parity fixture generator, the project's only place that
imports the baseline).  This module must never reference the baseline.
"""

import json
from pathlib import Path

import numpy as np
import pytest
import torch
from trajdl import LocSeq
from trajdl.algorithms.embeddings.tale import (
    HuffmanTree,
    SliceHuffmanForest,
    TaleEmbedding,
    gen_all_slots,
)
from trajdl.algorithms.embeddings.w2v import HS as TrajdlHS
from trajdl.algorithms.embeddings.w2v import NS as TrajdlNS
from trajdl.tokenizers import LocSeqTokenizer

from py_tests.algorithms.parity import gold_tale

pytestmark = pytest.mark.slow

FIXTURE_DIR = Path(__file__).parent / "fixtures" / "tale"

# Printed by the TALE fixture generator when capturing the embedding-loss
# golden (scalar cross-check alongside the captured expected_loss tensor)
EXPECTED_LOSS = 58.2619094849

# Printed by the TALE fixture generator when capturing the w2v training
# goldens (scalar cross-checks alongside the captured expected_loss tensors)
EXPECTED_NS_LOSS = 99.8132019043
EXPECTED_HS_LOSS = 54.0654792786
SEED = 42  # Same seed the generator used for model initialization


@pytest.fixture(scope="module")
def fixture_tokenizer() -> LocSeqTokenizer:
    """Same deterministic tokenizer the generator used (ids cover 0..29)."""
    return LocSeqTokenizer.fit(
        splits=[[LocSeq.from_list([str(i) for i in range(30)], entity_id="u")]],
        count_start_end_token=True,
    )


def test_gen_all_slots_parity():
    cases = json.loads((FIXTURE_DIR / "gen_all_slots_cases.json").read_text())
    assert len(cases) > 0
    for case in cases:
        slices, props = gen_all_slots(
            case["minute"], case["slice_len"], case["influ_len"]
        )
        assert slices == case["expected"]["slices"], case
        assert props == case["expected"]["props"], case


def test_huffman_tree_parity():
    cases = json.loads((FIXTURE_DIR / "huffman_tree.json").read_text())
    assert len(cases) > 0
    for case in cases:
        freq_counter = {int(k): v for k, v in case["freq_counter"].items()}
        tree = HuffmanTree(np.array(sorted(freq_counter.items())))
        expected = case["expected"]

        assert tree.num_words == expected["num_words"]
        assert tree.id_offset == expected["id_offset"]
        assert tree.num_inner_nodes == expected["num_inner_nodes"]
        for field in ("id2code", "id2path", "id2pos", "id2neg"):
            actual = {int(k): v for k, v in getattr(tree, field).items()}
            assert actual == {int(k): v for k, v in expected[field].items()}, (
                field,
                case["freq_counter"],
            )


@pytest.fixture(scope="module")
def forest_cases():
    return json.loads((FIXTURE_DIR / "slice_huffman_forest.json").read_text())


def test_slice_huffman_forest_parity(forest_cases):
    for case in forest_cases:
        forest = SliceHuffmanForest(
            case["sentences"], case["timestamps"], case["slice_len"], case["influ_len"]
        )
        expected = case["expected"]

        assert forest.visit2slice == {
            (poi, minute): slices for poi, minute, slices in expected["visit2slice"]
        }
        assert forest.visit2prop == {
            (poi, minute): props for poi, minute, props in expected["visit2prop"]
        }
        assert forest.slice2offset == {
            int(k): v for k, v in expected["slice2offset"].items()
        }
        assert forest.num_inner_nodes == expected["num_inner_nodes"]
        assert forest.num_slots == max(int(k) for k in expected["slice2offset"]) + 1
        for slot, pos_map in expected["slice2tree_pos"].items():
            tree = forest.slice2tree[int(slot)]
            assert {int(k): v for k, v in tree.id2pos.items()} == {
                int(k): v for k, v in pos_map.items()
            }
            assert {int(k): v for k, v in tree.id2neg.items()} == {
                int(k): v for k, v in expected["slice2tree_neg"][slot].items()
            }


def _pair_row_as_lists(row):
    """Author-shaped view of one flat gen_path_pairs row (C12 flat+offsets
    forest outlet; fixture rows stay in the baseline list shape).
    """
    context = row[0]
    context = context.tolist() if hasattr(context, "tolist") else list(context)
    pos_flat, pos_offsets, neg_flat, neg_offsets, slices, props = row[1:]
    n = int(len(slices))
    return [
        context,
        [pos_flat[pos_offsets[k] : pos_offsets[k + 1]].tolist() for k in range(n)],
        [neg_flat[neg_offsets[k] : neg_offsets[k + 1]].tolist() for k in range(n)],
        slices.tolist(),
        props.tolist(),
    ]


def test_gen_path_pairs_parity(forest_cases):
    # fixture 5 is built from the (240, 0) configuration of fixture 3
    case = next(
        c for c in forest_cases if c["slice_len"] == 240 and c["influ_len"] == 0
    )
    forest = SliceHuffmanForest(
        case["sentences"], case["timestamps"], case["slice_len"], case["influ_len"]
    )

    pairs_cases = json.loads((FIXTURE_DIR / "gen_path_pairs_cases.json").read_text())
    assert len(pairs_cases) > 0
    for pairs_case in pairs_cases:
        pairs = forest.gen_path_pairs(
            pairs_case["sentences"],
            pairs_case["timestamps"],
            pairs_case["window_size"],
            pairs_case["indi_context"],
        )
        assert [_pair_row_as_lists(r) for r in pairs] == pairs_case["expected_pairs"], (
            pairs_case["window_size"],
            pairs_case["indi_context"],
        )


def test_tale_embedding_loss_parity(fixture_tokenizer: LocSeqTokenizer):
    fixture = gold_tale.tale_embedding_loss_fixture()
    forest = SliceHuffmanForest(fixture["sentences"], fixture["timestamps"], 240, 0)
    assert forest.num_inner_nodes == fixture["weights"]["inner_emb.weight"].shape[0]
    assert forest.num_slots == fixture["weights"]["slot_emb.weight"].shape[0]

    model = TaleEmbedding(
        fixture_tokenizer, embedding_dim=fixture["embedding_dim"], forest=forest
    )
    model.load_state_dict(fixture["weights"], strict=True)
    model.eval()

    loss = model.compute_pretrain_loss(fixture["batch"])
    assert abs(loss.item() - EXPECTED_LOSS) < 1e-5
    assert torch.allclose(loss, fixture["expected_loss"], atol=1e-5)

    loss.backward()
    for name, param in [
        ("token_emb.embedding.weight", model.token_emb.embedding.weight),
        ("inner_emb.weight", model.inner_emb.weight),
        ("slot_emb.weight", model.slot_emb.weight),
    ]:
        expected_grad = fixture["expected_grads"][name]
        if expected_grad.is_sparse:
            expected_grad = expected_grad.to_dense()
        assert torch.allclose(param.grad, expected_grad, atol=1e-5), name

    # baseline padding_idx=0: the padding row of the output embedding never
    # receives gradient
    assert torch.all(model.inner_emb.weight.grad[0] == 0)


def test_w2v_ns_training_parity():
    fixture = gold_tale.w2v_ns_training_fixture()
    torch.manual_seed(SEED)
    model = TrajdlNS(
        num_vocab=fixture["num_vocab"], embed_dimension=fixture["embedding_dim"]
    )
    batch = fixture["batch"]

    loss = model(batch["pos_u"], batch["pos_v"], batch["neg_v"])
    assert abs(loss.item() - EXPECTED_NS_LOSS) < 1e-5
    assert torch.allclose(loss, fixture["expected_loss"], atol=1e-5)

    loss.backward()
    for name in ("u", "v"):
        param = model.u_embeddings.weight if name == "u" else model.v_embeddings.weight
        expected_grad = fixture["expected_grads"][name]
        if expected_grad.is_sparse:
            expected_grad = expected_grad.to_dense()
        grad = param.grad.to_dense() if param.grad.is_sparse else param.grad
        assert torch.allclose(grad, expected_grad, atol=1e-5), name

    # 复现 3 步 SparseAdam（常量 lr）训练：u_embeddings 矩阵必须与 fixture 一致
    optimizer = torch.optim.SparseAdam(model.parameters(), lr=1e-3)
    for b in fixture["training_batches"]:
        optimizer.zero_grad()
        loss = model(b["pos_u"], b["pos_v"], b["neg_v"])
        loss.backward()
        optimizer.step()
    assert torch.allclose(
        model.u_embeddings.weight, fixture["expected_u_matrix"], atol=1e-5
    )


def test_w2v_hs_training_parity():
    fixture = gold_tale.w2v_hs_training_fixture()
    torch.manual_seed(SEED)
    model = TrajdlHS(
        num_vocab=fixture["num_vocab"], embed_dimension=fixture["embedding_dim"]
    )
    batch = fixture["batch"]

    loss = model(batch["pos_u"], batch["pos_w"], batch["neg_w"])
    assert abs(loss.item() - EXPECTED_HS_LOSS) < 1e-5
    assert torch.allclose(loss, fixture["expected_loss"], atol=1e-5)

    loss.backward()
    for name in ("u", "w"):
        param = model.u_embeddings.weight if name == "u" else model.w_embeddings.weight
        expected_grad = fixture["expected_grads"][name]
        if expected_grad.is_sparse:
            expected_grad = expected_grad.to_dense()
        grad = param.grad.to_dense() if param.grad.is_sparse else param.grad
        assert torch.allclose(grad, expected_grad, atol=1e-5), name

    optimizer = torch.optim.SparseAdam(model.parameters(), lr=1e-3)
    for b in fixture["training_batches"]:
        optimizer.zero_grad()
        loss = model(b["pos_u"], b["pos_w"], b["neg_w"])
        loss.backward()
        optimizer.step()
    assert torch.allclose(
        model.u_embeddings.weight, fixture["expected_u_matrix"], atol=1e-5
    )
