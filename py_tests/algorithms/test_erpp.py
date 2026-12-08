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

import pytest
import torch
from trajdl import LocSeq
from trajdl.algorithms.embeddings.base import SimpleEmbedding
from trajdl.algorithms.loc_pred.erpp import ErppNextLocPredictor
from trajdl.tokenizers import LocSeqTokenizer


def _tokenizer() -> LocSeqTokenizer:
    seqs = [LocSeq.from_list(["a", "b", "c", "a"], entity_id="u")]
    return LocSeqTokenizer.fit(splits=[seqs], count_start_end_token=True)


def _build_predictor(tokenizer):
    embedding = SimpleEmbedding(tokenizer, embedding_dim=8)
    return ErppNextLocPredictor(
        embedding_layer=embedding,
        embedding_dim=8,
        lstm_hidden_size=16,
        fc_hidden_size=16,
        output_size=len(tokenizer),
    )


def test_erpp_forward_shape():
    tokenizer = _tokenizer()
    model = _build_predictor(tokenizer)

    full_seq = torch.randint(0, len(tokenizer), (2, 8))
    valid_len = torch.tensor([7, 5])
    timestamp = torch.randint(0, 3 * 86400, (2, 8))

    logits = model(full_seq, valid_len, pre_len=3, timestamp=timestamp)

    assert logits.shape == (2, 3, len(tokenizer))
    assert torch.isfinite(logits).all()


def test_erpp_embedding_participates_in_backward():
    tokenizer = _tokenizer()
    model = _build_predictor(tokenizer)

    full_seq = torch.randint(0, len(tokenizer), (2, 8))
    valid_len = torch.tensor([7, 5])
    timestamp = torch.randint(0, 3 * 86400, (2, 8))

    logits = model(full_seq, valid_len, pre_len=3, timestamp=timestamp)
    logits.sum().backward()

    grad = model.embedding_layer.embedding.weight.grad
    assert grad is not None
    assert grad.abs().sum() > 0


def test_erpp_frozen_embedding_gets_no_grad():
    tokenizer = _tokenizer()
    model = _build_predictor(tokenizer)
    model.embedding_layer.freeze_parameters()

    full_seq = torch.randint(0, len(tokenizer), (2, 8))
    valid_len = torch.tensor([7, 5])
    timestamp = torch.randint(0, 3 * 86400, (2, 8))

    logits = model(full_seq, valid_len, pre_len=3, timestamp=timestamp)
    logits.sum().backward()

    assert model.embedding_layer.embedding.weight.grad is None


def test_erpp_state_dict_keys_align_with_baseline():
    tokenizer = _tokenizer()
    model = _build_predictor(tokenizer)

    keys = set(model.state_dict().keys())
    for prefix in ("embedding_layer.", "encoder.", "decoder.", "mlp.", "event_linear."):
        assert any(k.startswith(prefix) for k in keys)
    assert "time_linear.weight" in keys
    assert "sos" in keys


def test_erpp_output_size_from_tokenizer():
    tokenizer = _tokenizer()
    model = ErppNextLocPredictor(
        embedding_layer=SimpleEmbedding(tokenizer, embedding_dim=8),
        embedding_dim=8,
        lstm_hidden_size=16,
        fc_hidden_size=16,
        tokenizer=tokenizer,
    )
    assert model.event_linear.out_features == len(tokenizer)


def test_erpp_requires_output_size_or_tokenizer():
    try:
        ErppNextLocPredictor(embedding_dim=8)
    except ValueError as e:
        assert "output_size or tokenizer" in str(e)
    else:
        raise AssertionError("expected ValueError when output_size/tokenizer missing")


def test_erpp_deferred_embedding_layer_injection():
    tokenizer = _tokenizer()
    model = ErppNextLocPredictor(
        embedding_dim=8,
        lstm_hidden_size=16,
        fc_hidden_size=16,
        tokenizer=tokenizer,
    )
    assert model.embedding_layer is None

    full_seq = torch.randint(0, len(tokenizer), (2, 8))
    valid_len = torch.tensor([7, 5])
    timestamp = torch.randint(0, 3 * 86400, (2, 8))

    with pytest.raises(RuntimeError, match="embedding_layer is not set"):
        model(full_seq, valid_len, pre_len=3, timestamp=timestamp)

    model.embedding_layer = SimpleEmbedding(tokenizer, embedding_dim=8)
    logits = model(full_seq, valid_len, pre_len=3, timestamp=timestamp)
    assert logits.shape == (2, 3, len(tokenizer))
