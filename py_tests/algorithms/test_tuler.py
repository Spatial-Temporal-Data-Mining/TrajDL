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

import inspect
import random
import re

import lightning as L
import pytest
import torch
from trajdl import LocSeq
from trajdl.algorithms.tuler import TULER
from trajdl.common.samples import TULERSample
from trajdl.tokenizers import LocSeqTokenizer


def test_tuler(locseq_tokenizer):
    for _ in range(10):
        for rnn_type in ["lstm", "gru"]:
            for freeze in [True, False]:
                num_users = random.randint(2, 32)
                batch_size, max_seq_length = random.randint(1, 32), random.randint(
                    1, 12
                )

                src = torch.randint(
                    low=0, high=len(locseq_tokenizer), size=(batch_size, max_seq_length)
                )

                seq_len = [random.randint(1, max_seq_length) for _ in range(batch_size)]
                seq_len[0] = max_seq_length
                seq_len.sort(reverse=True)

                labels = torch.randint(low=0, high=num_users, size=(batch_size,))

                model = TULER(
                    tokenizer=locseq_tokenizer,
                    num_users=num_users,
                    embedding_dim=12,
                    hidden_dim=12,
                    rnn_type=rnn_type,
                    freeze_embedding=freeze,
                )

                batch = TULERSample(
                    src=src,
                    seq_len=seq_len,
                    labels=labels,
                )
                assert model(batch).shape == (batch_size, num_users)
                assert isinstance(
                    model.training_step(batch=batch, batch_idx=0).item(),
                    float,
                )
                assert isinstance(
                    model.validation_step(batch=batch, batch_idx=0).item(),
                    float,
                )

    with pytest.raises(
        ValueError, match=re.escape("`rnn_type` only support {'lstm', 'gru'}")
    ):
        TULER(
            tokenizer=locseq_tokenizer,
            num_users=3,
            embedding_dim=12,
            hidden_dim=12,
            rnn_type="test",
        )


# ---------------------------------------------------------------------------
# Golden-value anchors for the compute_loss API refactor (GAP-21 / AC-7):
# ``compute_loss`` must not carry the forbidden ``return_prediction`` flag
# per the algorithm contract; inference goes through
# ``forward`` exclusively. The GOLDEN_* constants below were captured on the
# pre-refactor implementation at commit 57747f5 by running this exact micro
# model + batch (fixed seed, eval mode -> dropout off, CPU). They pin that
# removing the flag does not shift any validation numerics (tol 1e-6).
# ---------------------------------------------------------------------------

GOLDEN_LOSS = 1.8186603784561157
GOLDEN_BATCH_SIZE = 6
GOLDEN_VAL_STEP_LOSS = 1.8186603784561157
GOLDEN_METRICS = {
    "acc": 16.666666666666668,
    "acc_topk": 66.66666666666667,
    "macro_f1": 5.5555555555555545,
}

_TOLERANCE = 1e-6

# Fixed string-location corpus so the golden values never depend on the
# Gowalla-backed session fixtures.
_GOLDEN_SEQS = {
    "u0": ["101", "102", "103", "104", "105", "106", "107", "108"],
    "u1": ["110", "111", "112", "113", "114", "115", "116", "117"],
    "u2": ["120", "121", "122", "123", "124", "125", "126", "127"],
    "u3": ["101", "110", "120", "105", "114", "123", "108", "117"],
}


def _build_golden_model_and_batch():
    locseqs = [LocSeq.from_list(seq=v, entity_id=k) for k, v in _GOLDEN_SEQS.items()]
    tokenizer = LocSeqTokenizer.fit(splits=[locseqs], count_start_end_token=True)
    vocab = len(tokenizer)

    # 6 sequences of max length 5; pack_padded_sequence wants descending lengths
    src = (
        torch.tensor(
            [
                [1, 2, 3, 4, 5],
                [6, 7, 8, 9, 10],
                [2, 4, 6, 8, 10],
                [11, 3, 5, 7, 9],
                [12, 1, 2, 3, 4],
                [10, 9, 8, 7, 6],
            ]
        )
        % vocab
    )
    seq_len = [5, 5, 4, 4, 3, 2]
    labels = torch.tensor([0, 3, 1, 2, 5, 4])
    batch = TULERSample(src=src, seq_len=seq_len, labels=labels)

    L.seed_everything(20261012)
    model = TULER(
        tokenizer=tokenizer,
        num_users=6,
        embedding_dim=8,
        hidden_dim=8,
        rnn_type="lstm",
        freeze_embedding=False,
    )
    model.eval()
    return model, batch


def test_compute_loss_signature_has_no_return_prediction_flag():
    # The algorithm contract forbids the return_prediction flag in compute_loss.
    params = inspect.signature(TULER.compute_loss).parameters
    assert "return_prediction" not in params


def test_validation_numerics_match_golden_values():
    model, batch = _build_golden_model_and_batch()

    # Loss-only contract shape: (loss, batch_size), no third element.
    loss, batch_size = model.compute_loss(batch)
    assert abs(loss.item() - GOLDEN_LOSS) < _TOLERANCE
    assert batch_size == GOLDEN_BATCH_SIZE

    # validation_step must reproduce the pre-refactor numerics exactly.
    model.metrics.reset()
    with torch.no_grad():
        returned = model.validation_step(batch, 0)
    assert abs(returned.item() - GOLDEN_VAL_STEP_LOSS) < _TOLERANCE
    for key, expected in GOLDEN_METRICS.items():
        assert abs(model.metrics.value()[key] - expected) < _TOLERANCE


def test_tuler_word2vec_pickle_wiring(tmp_path, locseq_tokenizer):
    """embedding_path 走 gensim pickle 读取：TULER 必须把 allow_gensim_pickle
    透传给 Word2VecEmbedding（默认拒绝点名 kwarg，opt-in 时告警放行）。
    """
    from gensim.models import Word2Vec

    model_path = tmp_path / "tiny_w2v.model"
    Word2Vec(
        sentences=[list("abcdef")],
        vector_size=12,
        window=2,
        min_count=1,
        sg=1,
        workers=1,
        seed=42,
        epochs=1,
    ).save(str(model_path))

    kwargs = dict(
        tokenizer=locseq_tokenizer,
        num_users=4,
        embedding_dim=12,
        hidden_dim=12,
        embedding_path=str(model_path),
    )
    with pytest.raises(ValueError, match="allow_gensim_pickle"):
        TULER(**kwargs)
    with pytest.warns(RuntimeWarning, match="arbitrary code"):
        model = TULER(**kwargs, allow_gensim_pickle=True)
    assert model.embedding.embedding_dim == 12
