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

"""L1 parity tests for the CTLE family against code-form goldens.

The golden inputs/weights live in ``gold_ctle.py`` (frozen inline arrays +
per-tensor digest pins; the erpp predictor weights are digest + corner-slice
form B); positional_encoding is a pure-constant payload regenerated in-repo
by ``fixture_generators`` with a pinned digest.  The expected output slices
below are the author-side values captured at fixture-generation time; this
module must never reference the reference implementation itself.
"""

import pytest
import torch
from trajdl import LocSeq
from trajdl.algorithms.ctle import MaskedLM
from trajdl.algorithms.embeddings.base import SimpleEmbedding
from trajdl.algorithms.embeddings.ctle import (
    CTLETokenEmbedding,
    CTLETokenEmbeddingWithTransformer,
    PositionalEncoding,
    TemporalEncoding,
)
from trajdl.algorithms.loc_pred.erpp import ErppNextLocPredictor
from trajdl.tokenizers.locseq import LocSeqTokenizer

from py_tests.algorithms.parity import gold_ctle
from py_tests.algorithms.parity.fixture_generators import ctle_positional_encoding

pytestmark = pytest.mark.slow

# Embedding_dim / max_len the generator used
DIM, MAX_LEN, NUM_LAYERS, NUM_HEADS, HIDDEN_SIZE = 32, 64, 2, 4, 64

# Printed by the capture run (author-side output slices of the reference
# implementation; the fixture bytes are frozen in gold_ctle.py)
EXPECTED_PE = [
    [0.0, 1.0, 0.0, 1.0],
    [0.8414709568023682, 0.5403023362159729, 0.5331684350967407, 0.8460090756416321],
    [0.9092974066734314, -0.416146844625473, 0.9021307229995728, 0.431462824344635],
]
EXPECTED_TE = [
    [-0.17664186656475067, 0.1404644399881363, 0.15860112011432648, 0.1582503467798233],
    [
        0.14248855412006378,
        -0.17378851771354675,
        0.10230851918458939,
        -0.17671315371990204,
    ],
    [
        0.16808079183101654,
        -0.17672179639339447,
        0.12386932969093323,
        -0.16634692251682281,
    ],
]
EXPECTED_TOKEN_EMB = [
    [
        -1.223701000213623,
        -0.8078476190567017,
        -0.48748934268951416,
        -0.45640939474105835,
    ],
    [-0.36677539348602295, 2.367888927459717, -1.3749580383300781, -1.0248688459396362],
    [0.7323152422904968, 1.543548583984375, -0.2852186858654022, -0.07284814119338989],
]
EXPECTED_TRANSFORMER = [
    [
        0.3099077641963959,
        0.26704153418540955,
        -0.03238550201058388,
        3.182138442993164,
        -0.34525102376937866,
        -0.6382349729537964,
        1.6749346256256104,
        0.2714115381240845,
    ],
    [
        0.7765645980834961,
        0.6701759696006775,
        -0.8991612792015076,
        -0.28206849098205566,
        0.7713711857795715,
        0.7156506776809692,
        -0.37850770354270935,
        0.5855559706687927,
    ],
    [
        -0.9870858192443848,
        -0.11129986494779587,
        0.6800941228866577,
        -0.38731956481933594,
        -0.6848983764648438,
        -0.7551840543746948,
        0.3996201753616333,
        0.3142194151878357,
    ],
]
EXPECTED_TRANSFORMER_DOWNSTREAM = [
    [
        0.20286858081817627,
        0.17914286255836487,
        -0.03923382982611656,
        3.225942373275757,
        -0.3535286784172058,
        -0.6472736597061157,
        1.690239667892456,
        0.31595316529273987,
    ],
    [
        0.701475977897644,
        0.6429763436317444,
        -0.9698628187179565,
        -0.1527480185031891,
        0.764732301235199,
        0.7037701606750488,
        -0.37387922406196594,
        0.6868177652359009,
    ],
    [
        -1.099199891090393,
        -0.12595297396183014,
        0.5514386296272278,
        -0.3397637903690338,
        -0.6262580156326294,
        -0.8262509703636169,
        0.39973804354667664,
        0.23662076890468597,
    ],
]
EXPECTED_MASKED_LM = [
    2.8264970779418945,
    -12.793336868286133,
    2.7011501789093018,
    9.95095157623291,
    -1.128899097442627,
]


@pytest.fixture(scope="module")
def tokenizer() -> LocSeqTokenizer:
    """Same deterministic tokenizer the generator used."""
    seqs = [
        LocSeq.from_list([str(i) for i in range(10)]),
        LocSeq.from_list([str(i) for i in range(5, 15)]),
    ]
    return LocSeqTokenizer.fit(splits=[seqs], min_count=1)


def test_positional_encoding_parity():
    # positional_encoding.pt 不再是入库 blob：字节由 fixture_generators 现场
    # 重建并钉住摘要；参考切片（EXPECTED_PE）仍是生成期捕获的作者侧金标
    fixture = ctle_positional_encoding()
    pe = PositionalEncoding(embedding_dim=DIM, max_len=MAX_LEN).eval()
    out = pe(fixture["input_x"])
    assert torch.allclose(out[0, :3, :4], torch.tensor(EXPECTED_PE), atol=1e-6)


def test_temporal_encoding_parity():
    fixture = gold_ctle.temporal_encoding_fixture()
    te = TemporalEncoding(embedding_dim=DIM).eval()
    te.load_state_dict(fixture["weights"])
    out = te(fixture["input_ts"])
    assert torch.allclose(out[0, :3, :4], torch.tensor(EXPECTED_TE), atol=1e-6)


def test_ctle_token_embedding_parity(tokenizer):
    fixture = gold_ctle.ctle_token_embedding_fixture()
    emb = CTLETokenEmbedding(
        embedding_type="tp", tokenizer=tokenizer, embedding_dim=DIM, max_len=MAX_LEN
    ).eval()
    emb.load_state_dict(
        {
            "loc_emb.embedding.weight": fixture["weights"]["embedding.weight"],
            "emb.omega": fixture["weights"]["omega"],
            "emb.bias": fixture["weights"]["bias"],
        }
    )
    out = emb(masked_tokens=fixture["input_loc"], ts_src=fixture["input_ts"])
    assert torch.allclose(out[0, :3, :4], torch.tensor(EXPECTED_TOKEN_EMB), atol=1e-6)


def test_ctle_transformer_parity(tokenizer):
    fixture = gold_ctle.ctle_transformer_fixture()
    ctle = CTLETokenEmbeddingWithTransformer(
        embedding_type="tp",
        embedding_dim=DIM,
        max_len=MAX_LEN,
        num_layers=NUM_LAYERS,
        n_heads=NUM_HEADS,
        tokenizer=tokenizer,
        hidden_size=HIDDEN_SIZE,
    ).eval()
    ctle.load_state_dict(fixture["weights"])

    out = ctle(loc_src=fixture["input_loc"], ts_src=fixture["input_ts"], mask=None)
    assert torch.allclose(out[0, :3, :8], torch.tensor(EXPECTED_TRANSFORMER), atol=1e-5)

    # downstream 模式（作者 CTLE.forward(downstream=True, pre_len=3) 语义）
    out_down = ctle(
        loc_src=fixture["input_loc"],
        ts_src=fixture["input_ts"],
        mask=None,
        downstream_len=3,
    )
    assert torch.allclose(
        out_down[0, :3, :8], torch.tensor(EXPECTED_TRANSFORMER_DOWNSTREAM), atol=1e-5
    )


def test_masked_lm_parity():
    fixture = gold_ctle.masked_lm_fixture()
    mlm = MaskedLM(input_size=DIM, output_size=20).eval()
    mlm.load_state_dict(fixture["weights"])
    logits = mlm.linear(mlm.dropout(fixture["input_emb"]))[fixture["mask"]]
    assert torch.allclose(logits[0, :5], torch.tensor(EXPECTED_MASKED_LM), atol=1e-5)


def test_erpp_predictor_gold_contract(tokenizer):
    """Form-B contract for the erpp predictor gold (see gold_ctle.ERPP_WEIGHT_GOLD).

    The recorded predictor weights were 124153 elements (above the inline
    threshold), so gold_ctle freezes them as exact shape/dtype/sha256 + corner
    slices, not loadable bytes.  This test keeps the two live halves of that
    contract: the ported architecture must still expose exactly the recorded
    state-dict surface (keys in order, shapes, dtypes), and it must consume the
    recorded seq2seq inputs in the recorded layout.  The author-side forward
    output captured at generation time is archived as gold_ctle.ERPP_RECORDED_OUTPUT;
    replaying it against a fresh reference-implementation capture is the
    contributor-zone rerun path, documented in the contributor-zone parity
    README.
    """
    inputs = gold_ctle.erpp_predictor_inputs()
    embedding = SimpleEmbedding(tokenizer, embedding_dim=DIM)
    predictor = ErppNextLocPredictor(
        embedding_layer=embedding,
        embedding_dim=DIM,
        lstm_hidden_size=HIDDEN_SIZE,
        fc_hidden_size=HIDDEN_SIZE,
        output_size=30,
        num_layers=2,
    ).eval()

    state = predictor.state_dict()
    assert list(state) == list(
        gold_ctle.ERPP_WEIGHT_GOLD
    ), "erpp state-dict surface drifted from the recorded gold keys"
    for key, spec in gold_ctle.ERPP_WEIGHT_GOLD.items():
        assert tuple(state[key].shape) == spec["shape"], key
        assert str(state[key].dtype) == spec["dtype"], key

    # the recorded batch layout must still flow through the ported model
    out = predictor(
        inputs["full_seq"],
        inputs["valid_len"],
        inputs["pre_len"],
        inputs["ts_src"],
    )
    assert tuple(out.shape) == (3, gold_ctle.ERPP_PRE_LEN, 30)
