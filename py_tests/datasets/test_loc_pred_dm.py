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

import torch
from torch.nn.utils.rnn import pack_padded_sequence
from trajdl import LocSeq
from trajdl.algorithms.embeddings.base import SimpleEmbedding
from trajdl.algorithms.loc_pred import ErppNextLocPredictor
from trajdl.datasets import LocSeqDataset
from trajdl.datasets.modules import NextLocPredDataModule
from trajdl.tokenizers import LocSeqTokenizer


def _tokenizer() -> LocSeqTokenizer:
    seqs = [LocSeq.from_list(["a", "b", "c", "d"], entity_id="u")]
    return LocSeqTokenizer.fit(splits=[seqs], count_start_end_token=True)


def _dataset():
    locs = [["a", "b", "c", "d", "a", "b"], ["c", "d", "a", "b"]]
    tss = [[0, 60, 120, 180, 240, 300], [10, 70, 130, 190]]
    seqs = [
        LocSeq.from_list(loc, entity_id=f"u{i}", ts_seq=ts)
        for i, (loc, ts) in enumerate(zip(locs, tss))
    ]
    return LocSeqDataset.init_from_seqs(seqs)


def test_next_loc_pred_dm_collate_layout():
    tokenizer = _tokenizer()
    ids = {tok: tokenizer.token_to_id(tok) for tok in ["a", "b", "c", "d"]}
    pad = tokenizer.pad

    dm = NextLocPredDataModule(tokenizer=tokenizer, pre_len=3)
    batch = dm.collate_function(_dataset())

    assert batch.pre_len == 3
    assert batch.valid_len.tolist() == [6, 4]
    # targets are the last pre_len locations of each sequence
    assert batch.trg_seq.tolist() == [
        [ids["d"], ids["a"], ids["b"]],
        [ids["d"], ids["a"], ids["b"]],
    ]
    # row 0 is the longest sequence: no padding at all
    assert batch.full_seq[0].tolist() == [
        ids["a"],
        ids["b"],
        ids["c"],
        ids["d"],
        ids["a"],
        ids["b"],
    ]
    # row 1: history [c] padded to width 3, then the targets
    assert batch.full_seq[1].tolist() == [
        ids["c"],
        pad,
        pad,
        ids["d"],
        ids["a"],
        ids["b"],
    ]
    assert batch.ts_src[0].tolist() == [0, 60, 120, 180, 240, 300]
    assert batch.ts_src[1].tolist() == [10, 0, 0, 70, 130, 190]


def test_next_loc_pred_dm_batch_feeds_predictor():
    tokenizer = _tokenizer()
    dm = NextLocPredDataModule(tokenizer=tokenizer, pre_len=3)
    batch = dm.collate_function(_dataset())

    model = ErppNextLocPredictor(
        embedding_layer=SimpleEmbedding(tokenizer, embedding_dim=8),
        embedding_dim=8,
        lstm_hidden_size=16,
        fc_hidden_size=16,
        output_size=len(tokenizer),
    )
    logits = model(
        batch.full_seq,
        batch.valid_len,
        pre_len=batch.pre_len,
        timestamp=batch.ts_src,
    )
    assert logits.shape == (2, 3, len(tokenizer))

    # cross-entropy against the targets, as the frameworks compute it
    loss = torch.nn.functional.cross_entropy(
        logits.reshape(-1, logits.size(-1)), batch.trg_seq.reshape(-1)
    )
    loss.backward()
    assert torch.isfinite(loss)


def test_next_loc_pred_dm_packed_history_lengths_match_valid_len():
    tokenizer = _tokenizer()
    dm = NextLocPredDataModule(tokenizer=tokenizer, pre_len=3)
    batch = dm.collate_function(_dataset())

    his_len = (batch.valid_len - batch.pre_len).tolist()
    # every history length must be packable (positive) as the predictor does
    packed = pack_padded_sequence(
        torch.zeros(2, batch.full_seq.shape[1], 4),
        his_len,
        batch_first=True,
        enforce_sorted=False,
    )
    assert packed.batch_sizes[0] == 2
