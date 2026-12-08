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

"""Hot-path columnar rewrites are equivalent to their pre-rewrite (.tolist()) forms.

The per-forward / per-collate ``.tolist()``
materializations on the six hottest length-column consumption sites. Each
test keeps a verbatim copy of the legacy body (the one that went through
``.tolist()``) and asserts bit-identical outputs against the current
columnar implementation, so the ratchet shrink can never drift semantics.
"""

import numpy as np
import pytest
import torch
from torch import nn
from torch.nn.utils.rnn import pack_padded_sequence
from trajdl.datasets.modules.blue import TIME_OFFSET_FEATURES, blue_collate

# ---------------------------------------------------------------------------
# _seq2seq_forward (erpp): tensor-direct pack + gather decoder feed
# ---------------------------------------------------------------------------


def _erpp_predictor():
    from trajdl import LocSeq
    from trajdl.algorithms.embeddings.base import SimpleEmbedding
    from trajdl.algorithms.loc_pred import ErppNextLocPredictor
    from trajdl.tokenizers import LocSeqTokenizer

    seqs = [LocSeq.from_list(["a", "b", "c", "a"], entity_id="u")]
    tokenizer = LocSeqTokenizer.fit(splits=[seqs], count_start_end_token=True)
    torch.manual_seed(7)
    model = ErppNextLocPredictor(
        embedding_layer=SimpleEmbedding(tokenizer, embedding_dim=8),
        embedding_dim=8,
        lstm_hidden_size=16,
        fc_hidden_size=16,
        output_size=len(tokenizer),
    ).eval()
    return model


def _legacy_erpp_forward(model, full_seq, valid_len, pre_len, timestamp):
    """Pre-rewrite body of ErppNextLocPredictor.forward: the length column
    went through .tolist() before pack_padded_sequence and the decoder feed
    was per-row list slicing of the materialized lengths.
    """
    event_embedding = model.embedding_layer(full_seq)
    hours = (timestamp % (24 * 60 * 60)).float() / (24 * 60 * 60)
    lstm_input = torch.cat([event_embedding, hours.unsqueeze(-1)], dim=-1)
    his_len = (valid_len - pre_len).tolist()
    packed = pack_padded_sequence(
        lstm_input, his_len, batch_first=True, enforce_sorted=False
    )
    _, hc = model.encoder(packed)
    trg_embed = torch.stack(
        [
            torch.cat(
                [lstm_input[i, start - 1 : start], lstm_input[i, -pre_len:-1]], dim=0
            )
            for i, start in enumerate(his_len)
        ],
        dim=0,
    )
    decoder_out, _ = model.decoder(trg_embed, hc)
    return model.event_linear(model.mlp(decoder_out))


def test_seq2seq_forward_matches_legacy():
    model = _erpp_predictor()
    full_seq = torch.LongTensor([[1, 2, 3, 4, 1, 0, 0, 0], [2, 3, 1, 4, 3, 2, 1, 0]])
    valid_len = torch.LongTensor([5, 7])
    timestamp = torch.arange(2 * 8, dtype=torch.long).reshape(2, 8) * 3600
    for pre_len in (1, 2, 3):
        with torch.no_grad():
            ref = _legacy_erpp_forward(model, full_seq, valid_len, pre_len, timestamp)
            new = model(full_seq, valid_len, pre_len=pre_len, timestamp=timestamp)
        assert torch.equal(ref, new)


def test_seq2seq_forward_zero_history_rejected_like_legacy():
    # valid_len == pre_len: pack_padded_sequence raises on both the list and
    # the tensor length path; the rewrite must keep failing the same way.
    model = _erpp_predictor()
    full_seq = torch.LongTensor([[1, 2, 3, 4], [2, 3, 1, 4]])
    valid_len = torch.LongTensor([3, 4])
    timestamp = torch.arange(2 * 4, dtype=torch.long).reshape(2, 4) * 3600
    with torch.no_grad():
        with pytest.raises(RuntimeError):
            _legacy_erpp_forward(model, full_seq, valid_len, 3, timestamp)
        with pytest.raises(RuntimeError):
            model(full_seq, valid_len, pre_len=3, timestamp=timestamp)


# ---------------------------------------------------------------------------
# GruLocPredictor.forward: tensor-direct pack
# ---------------------------------------------------------------------------


def _legacy_gru_forward(predictor, full_seq, valid_len, pre_len):
    """Pre-rewrite body of GruLocPredictor.forward (post pre_len checks)."""
    his_len = (valid_len - pre_len).tolist()
    emb = predictor.dropout(predictor.embedding_layer(full_seq))
    packed = pack_padded_sequence(emb, his_len, batch_first=True, enforce_sorted=False)
    _, hidden = predictor.rnn(packed)
    logits = predictor.out_linear(hidden.squeeze(0))
    return logits.unsqueeze(1)


def _gru_predictor():
    from trajdl.algorithms.loc_pred.gru import GruLocPredictor

    torch.manual_seed(5)
    embedding = nn.Embedding(9, 8)
    predictor = GruLocPredictor(
        embedding_layer=embedding,
        embedding_dim=8,
        hidden_size=6,
        output_size=9,
        dropout=0.0,
    ).eval()
    return predictor


def test_gru_forward_matches_legacy():
    predictor = _gru_predictor()
    full_seq = torch.LongTensor([[1, 2, 3, 0], [1, 2, 3, 4], [2, 0, 0, 0]])
    valid_len = torch.LongTensor([3, 4, 2])
    with torch.no_grad():
        ref = _legacy_gru_forward(predictor, full_seq, valid_len, 1)
        new = predictor(full_seq, valid_len, 1, None)
    assert torch.equal(ref, new)


# ---------------------------------------------------------------------------
# blue_collate: flat-buffer copy instead of .tolist() + extend
# ---------------------------------------------------------------------------


def _legacy_blue_collate(batch, mbr, with_label=False):
    """Pre-rewrite body of trajdl.datasets.modules.blue.blue_collate."""
    import torch
    from trajdl.datasets.modules.blue import TIME_OFFSET_FEATURES

    b = len(batch)
    lens = np.array([len(item["gps"]) for item in batch])
    max_len = int(lens.max())

    traj_x = torch.zeros((b, max_len, 6), dtype=torch.float32)
    mask_y = torch.zeros((b, max_len), dtype=torch.float32)
    time_x = torch.zeros((b, max_len, TIME_OFFSET_FEATURES), dtype=torch.float32)
    patch_s3, patch_s2 = [], []

    lon_span = mbr["max_lon"] - mbr["min_lon"]
    lat_span = mbr["max_lat"] - mbr["min_lat"]

    for k, item in enumerate(batch):
        n = lens[k]
        gps = torch.as_tensor(item["gps"], dtype=torch.float32).clone()
        gps[:, 0] = (gps[:, 0] - mbr["min_lon"]) / lon_span
        gps[:, 1] = (gps[:, 1] - mbr["min_lat"]) / lat_span
        feats = torch.stack(
            [
                gps[:, 0],
                gps[:, 1],
                torch.as_tensor(item["fwd_dist"], dtype=torch.float32) / 1000,
                torch.as_tensor(item["bk_dist"], dtype=torch.float32) / 1000,
                torch.as_tensor(item["fwd_az"], dtype=torch.float32) / 180,
                torch.as_tensor(item["bk_az"], dtype=torch.float32) / 180,
            ],
            dim=1,
        )
        traj_x[k, :n] = feats
        mask_y[k, :n] = 1.0
        time_x[k, :n] = torch.as_tensor(item["time_fea"], dtype=torch.float32)
        patch_s3.extend(item["patch_len_s3"].tolist())
        patch_s2.extend(item["patch_len_s2"].tolist())

    data = dict(
        x=traj_x,
        mask_y=mask_y,
        time_x=time_x,
        traj_len_s5=torch.as_tensor(lens, dtype=torch.long),
        patch_len_s3=torch.as_tensor(patch_s3, dtype=torch.long),
        traj_len_s3=torch.as_tensor(
            [int(i["traj_len_s3"]) for i in batch], dtype=torch.long
        ),
        patch_len_s2=torch.as_tensor(patch_s2, dtype=torch.long),
        traj_len_s2=torch.as_tensor(
            [int(i["traj_len_s2"]) for i in batch], dtype=torch.long
        ),
    )
    if with_label:
        return data, torch.as_tensor([i["label"] for i in batch], dtype=torch.long)
    return data


def _blue_batch(rng):
    batch = []
    for i in range(4):
        n = int(rng.integers(3, 9))
        batch.append(
            {
                "gps": rng.uniform(-8.65, -8.56, size=(n, 2)),
                "fwd_dist": rng.uniform(0, 500, size=n),
                "bk_dist": rng.uniform(0, 500, size=n),
                "fwd_az": rng.uniform(-180, 180, size=n),
                "bk_az": rng.uniform(-180, 180, size=n),
                "time_fea": rng.uniform(0, 1, size=(n, TIME_OFFSET_FEATURES)),
                # row views of the flat store buffers, exactly as produced
                # by BlueFeatureStore.__getitem__
                "patch_len_s3": np.full(int(rng.integers(1, 4)), 3, dtype=np.int64),
                "traj_len_s3": np.int64(rng.integers(2, 6)),
                "patch_len_s2": np.full(int(rng.integers(1, 3)), 2, dtype=np.int64),
                "traj_len_s2": np.int64(rng.integers(2, 4)),
                "label": i % 3,
            }
        )
    return batch


def test_blue_collate_matches_legacy():
    mbr = dict(min_lon=-8.69, min_lat=41.13, max_lon=-8.55, max_lat=41.19)
    batch = _blue_batch(np.random.default_rng(3))
    ref = _legacy_blue_collate(batch, mbr)
    new = blue_collate(batch, mbr)
    assert sorted(ref) == sorted(new)
    for key in ref:
        assert torch.equal(ref[key], new[key]), key

    ref_data, ref_label = _legacy_blue_collate(batch, mbr, with_label=True)
    new_data, new_label = blue_collate(batch, mbr, with_label=True)
    for key in ref_data:
        assert torch.equal(ref_data[key], new_data[key]), key
    assert torch.equal(ref_label, new_label)


# ---------------------------------------------------------------------------
# transfertraj pretrain collate: vectorized padding scatter
# ---------------------------------------------------------------------------


def test_padding_scatter_matches_legacy_loop():
    # loop-scoped pin of the vectorized backfill: identical padded contents
    # for ragged lengths, including the all-minimal and single-row batches.
    rng = np.random.default_rng(9)
    for lens_list in ([5], [1, 1, 1], [3, 7, 2, 7], [4, 1, 6]):
        lens = np.array(lens_list, dtype=np.int64)
        n_batch = len(lens)
        total = int(lens.sum())
        value_in = rng.uniform(size=(total, 4))
        token_in = rng.integers(0, 4, size=(total, 4)).astype(np.float64)
        max_len = int(lens.max())

        legacy = np.full((n_batch, max_len, 4, 2), -1.0)
        new = np.full((n_batch, max_len, 4, 2), -1.0)
        off = 0
        for i, valid_len in enumerate(lens.tolist()):
            e = off + valid_len
            legacy[i, :valid_len, :, 0] = value_in[off:e]
            legacy[i, :valid_len, :, 1] = token_in[off:e]
            off = e

        row_ids = np.repeat(np.arange(n_batch, dtype=np.int64), lens)
        within = np.arange(total, dtype=np.int64) - np.repeat(
            np.concatenate(([0], np.cumsum(lens)[:-1])), lens
        )
        new[row_ids, within, :, 0] = value_in
        new[row_ids, within, :, 1] = token_in
        assert np.array_equal(legacy, new)


# ---------------------------------------------------------------------------
# Device/dtype normalization contract (GPU ENV4 docs-build fallout, [6])
#
# The legacy ``.tolist()`` silently normalized the length column to host
# Python ints of any width. The columnar rewrite replays that contract
# explicitly, and both legs need a pin the CPU-only test tree cannot give
# for free: the docs build on CUDA caught the missing DEVICE leg (erpp/gru
# died with "'lengths' argument should be a 1D CPU int64 tensor, but got 1D
# cuda:0 Long tensor"), and gather() demands int64 INDEXES, which catches the
# DTYPE leg (a narrower int column) even on CPU. Same-device legacy-vs-new
# comparisons only — CPU/GPU reduction orders differ, bit-level cross-device
# equality is not the contract (test_blue_parity.py precedent).
# ---------------------------------------------------------------------------

requires_cuda = pytest.mark.skipif(
    not torch.cuda.is_available(), reason="CUDA device required"
)


@pytest.mark.parametrize("width", [16, 32])
def test_erpp_forward_matches_legacy_for_narrow_int_lengths(width):
    # .tolist() yielded Python ints for ANY int width; the tensor path must
    # normalize dtype itself (gather() always demands int64 indexes).
    dtype = getattr(torch, f"int{width}")
    model = _erpp_predictor()
    full_seq = torch.LongTensor([[1, 2, 3, 4, 1, 0, 0, 0], [2, 3, 1, 4, 3, 2, 1, 0]])
    valid_len = torch.tensor([5, 7], dtype=dtype)
    timestamp = torch.arange(2 * 8, dtype=torch.long).reshape(2, 8) * 3600
    with torch.no_grad():
        ref = _legacy_erpp_forward(model, full_seq, valid_len, 2, timestamp)
        new = model(full_seq, valid_len, pre_len=2, timestamp=timestamp)
    assert torch.equal(ref, new)


@pytest.mark.parametrize("width", [16, 32])
def test_gru_forward_matches_legacy_for_narrow_int_lengths(width):
    dtype = getattr(torch, f"int{width}")
    predictor = _gru_predictor()
    full_seq = torch.LongTensor([[1, 2, 3, 0], [1, 2, 3, 4], [2, 0, 0, 0]])
    valid_len = torch.tensor([3, 4, 2], dtype=dtype)
    with torch.no_grad():
        ref = _legacy_gru_forward(predictor, full_seq, valid_len, 1)
        new = predictor(full_seq, valid_len, 1, None)
    assert torch.equal(ref, new)


@requires_cuda
def test_erpp_forward_matches_legacy_on_cuda():
    # The exact form that broke the GPU docs build: int64 length tensor living
    # on the device. Legacy normalized it via .tolist(); the columnar form
    # must normalize explicitly and stay numerically identical on-device.
    model = _erpp_predictor().to("cuda")
    full_seq = torch.tensor(
        [[1, 2, 3, 4, 1, 0, 0, 0], [2, 3, 1, 4, 3, 2, 1, 0]], device="cuda"
    )
    valid_len = torch.tensor([5, 7], device="cuda")
    timestamp = torch.arange(2 * 8, dtype=torch.long).reshape(2, 8).mul(3600).to("cuda")
    with torch.no_grad():
        ref = _legacy_erpp_forward(model, full_seq, valid_len, 2, timestamp)
        new = model(full_seq, valid_len, pre_len=2, timestamp=timestamp)
    assert torch.equal(ref, new)


@requires_cuda
def test_gru_forward_matches_legacy_on_cuda():
    predictor = _gru_predictor().to("cuda")
    full_seq = torch.tensor([[1, 2, 3, 0], [1, 2, 3, 4], [2, 0, 0, 0]], device="cuda")
    valid_len = torch.tensor([3, 4, 2], device="cuda")
    with torch.no_grad():
        ref = _legacy_gru_forward(predictor, full_seq, valid_len, 1)
        new = predictor(full_seq, valid_len, 1, None)
    assert torch.equal(ref, new)
