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

"""Collate 零拷贝重写的逐位等价性测试。

每个 collate 与其旧的逐行实现（本文件内参照实现：逐行 encode_locseq /
ListScalar / 逐值 as_py / pad_sequence）输出逐位对比。
"""

import numpy as np
import pyarrow as pa
import pytest
import torch
from torch.nn.utils.rnn import pad_sequence
from trajdl import LocSeq
from trajdl.datasets import LocSeqDataset
from trajdl.datasets.modules.ctle import CTLEDataModule
from trajdl.datasets.modules.gmvsae import GMVSAEDataModule
from trajdl.datasets.modules.loc_pred import NextLocPredDataModule
from trajdl.datasets.modules.stlstm import STLSTMDataModule
from trajdl.datasets.modules.t2vec import T2VECDataModule
from trajdl.datasets.modules.tuler import TULERDataModule
from trajdl.tokenizers import SimpleTokenizer
from trajdl.tokenizers.bucketizers import Bucketizer

SEQS = [
    ["a", "b", "a", "c"],
    ["b", "a"],
    ["a", "c", "b", "a", "b", "a"],
    ["c", "b"],
]
TS_SEQS = [[10, 20, 30, 40], [5, 9], [1, 2, 3, 4, 5, 6], [7, 14]]
USER_MAP = {"u0": 3, "u1": 1, "u2": 2, "u3": 0}


@pytest.fixture
def tokenizer():
    return SimpleTokenizer.from_vocab(init_vocab={"a": 0, "b": 1, "c": 2, "d": 3})


@pytest.fixture
def ds(tokenizer):
    seqs = [
        LocSeq.from_list(s, entity_id=f"u{i}", ts_seq=t)
        for i, (s, t) in enumerate(zip(SEQS, TS_SEQS))
    ]
    return LocSeqDataset.init_from_seqs(seqs)


def _with_feature_table(ds, ts_delta, dis_delta):
    ft = pa.table({"ts_delta": ts_delta, "dis_delta": dis_delta})
    ds.set_feature_table(ft)
    return ds


def _pad_rows(rows, pad_value):
    return pad_sequence(rows, batch_first=True, padding_value=pad_value)


# ---------- CTLE ----------


def test_ctle_collate_equivalence(tokenizer, ds):
    module = CTLEDataModule(tokenizer=tokenizer, train_table=ds)
    from trajdl.common.samples import CtlePretrainSample

    batch = module.collate_function(ds)
    assert isinstance(batch, CtlePretrainSample)
    loc_src, ts_src, mask = batch.loc_src, batch.ts_src, batch.mask

    ref_loc = _pad_rows(
        [tokenizer.encode_locseq(s, return_as="pt") for s in ds.seq], tokenizer.pad
    )
    ref_ts = _pad_rows(
        [torch.LongTensor(ds.ts_seq[i].as_py()) for i in range(len(ds))], 0
    )
    assert torch.equal(loc_src, ref_loc)
    assert torch.equal(ts_src, ref_ts)
    assert mask.shape == loc_src.shape
    assert mask.dtype == torch.bool


# ---------- GMVSAE ----------


def test_gmvsae_collate_equivalence(tokenizer, ds):
    module = GMVSAEDataModule(tokenizer=tokenizer, train_table=ds)
    batch = module.collate_function(ds)

    enc_rows, be_rows, enc_lens = [], [], []
    for s in ds.seq:
        enc_rows.append(tokenizer.encode_locseq(s, return_as="pt"))
        be_rows.append(
            tokenizer.encode_locseq(s, add_bos=True, add_eos=True, return_as="pt")
        )
        enc_lens.append(len(enc_rows[-1]))
    ref_enc = _pad_rows(enc_rows, tokenizer.pad)
    ref_be = _pad_rows(be_rows, tokenizer.pad)

    assert torch.equal(batch.encoder_seq, ref_enc)
    assert torch.equal(batch.decoder_seq, ref_be[:, :-1])
    assert torch.equal(batch.decoder_labels, ref_be[:, 1:])
    assert batch.encoder_lengths == enc_lens
    assert batch.decoder_lengths == [n + 1 for n in enc_lens]


# ---------- TULER ----------


def test_tuler_collate_equivalence(tokenizer, ds):
    module = TULERDataModule(tokenizer=tokenizer, train_table=ds, user_map=USER_MAP)
    sample = module.collate_function(ds)

    idx_sorted = np.argsort([len(loc_seq) for loc_seq in ds.seq])[::-1]
    rows, ref_seq_len, ref_labels = [], [], []
    for idx in idx_sorted:
        rows.append(tokenizer.encode_locseq(ds.seq[idx], return_as="pt"))
        ref_seq_len.append(rows[-1].shape[0])
        ref_labels.append(USER_MAP[ds.entity_id[idx].as_py()])
    ref_src = _pad_rows(rows, tokenizer.pad)

    assert torch.equal(sample.src, ref_src)
    assert sample.seq_len == ref_seq_len
    assert torch.equal(sample.labels, torch.LongTensor(ref_labels))


# ---------- STLSTM ----------


def test_stlstm_collate_equivalence(tokenizer, ds):
    ts_delta = [
        [0.0, 12.5, 25.0, 49.9],
        [3.3, 7.7],
        [50.0, 25.0, 0.0, 12.5, 25.0, 50.0],
        [1.0, 2.0],
    ]
    dis_delta = [
        [100.0, 0.0, 55.5, 12.3],
        [70.0, 70.0],
        [99.0, 1.0, 2.0, 3.0, 4.0, 5.0],
        [10.0, 20.0],
    ]
    ds = _with_feature_table(ds, ts_delta, dis_delta)

    ts_bucketizer = Bucketizer(lower_bound=0.0, upper_bound=50.0, num_buckets=10)
    loc_bucketizer = Bucketizer(lower_bound=0.0, upper_bound=100.0, num_buckets=10)
    module = STLSTMDataModule(
        tokenizer=tokenizer,
        train_table=ds,
        ts_bucketizer=ts_bucketizer,
        loc_bucketizer=loc_bucketizer,
    )
    sample = module.collate_function(ds)

    # 参照实现：旧的逐行逻辑
    ref_loc, ref_td_u, ref_td_l, ref_sd_u, ref_sd_l, ref_lens, ref_labels = (
        [],
        [],
        [],
        [],
        [],
        [],
        [],
    )
    for seq, tsd, disd in zip(
        ds.seq, ds.iter_feature("ts_delta"), ds.iter_feature("dis_delta")
    ):
        seq_ids = tokenizer.encode_locseq(seq, return_as="pt")
        ref_loc.append(seq_ids[:-1])
        ref_td_u.append(
            ts_bucketizer.get_bucket_indices(
                ts_bucketizer.upper_bound - torch.Tensor(tsd)
            )[:-1]
        )
        ref_td_l.append(
            ts_bucketizer.get_bucket_indices(
                torch.Tensor(tsd) - ts_bucketizer.lower_bound
            )[:-1]
        )
        ref_sd_u.append(
            loc_bucketizer.get_bucket_indices(
                loc_bucketizer.upper_bound - torch.Tensor(disd)
            )[:-1]
        )
        ref_sd_l.append(
            loc_bucketizer.get_bucket_indices(
                torch.Tensor(disd) - loc_bucketizer.lower_bound
            )[:-1]
        )
        ref_lens.append(len(ref_loc[-1]))
        ref_labels.append(seq_ids[1:])

    assert torch.equal(sample.loc_seq, _pad_rows(ref_loc, tokenizer.pad))
    assert torch.equal(sample.td_upper_seq, _pad_rows(ref_td_u, 0))
    assert torch.equal(sample.td_lower_seq, _pad_rows(ref_td_l, 0))
    assert torch.equal(sample.sd_upper_seq, _pad_rows(ref_sd_u, 0))
    assert torch.equal(sample.sd_lower_seq, _pad_rows(ref_sd_l, 0))
    assert torch.equal(sample.labels, _pad_rows(ref_labels, tokenizer.pad))
    assert sample.valid_lengths == ref_lens


# ---------- NextLocPred ----------


def test_loc_pred_collate_equivalence(tokenizer, ds):
    module = NextLocPredDataModule(tokenizer=tokenizer, train_table=ds, pre_len=2)
    sample = module.collate_function(ds)

    encoded = [
        tokenizer.encode_locseq(ds.seq[i], return_as="py") for i in range(len(ds))
    ]
    ts_lists = [ds.ts_seq[i].as_py() for i in range(len(ds))]
    his_width = max(len(row) for row in encoded) - 2

    ref_full, ref_ts, ref_trg, ref_valid = [], [], [], []
    for ids, ts in zip(encoded, ts_lists):
        his_len = len(ids) - 2
        pad_width = his_width - his_len
        ref_full.append(ids[:his_len] + [tokenizer.pad] * pad_width + ids[his_len:])
        ref_ts.append(ts[:his_len] + [0] * pad_width + ts[his_len:])
        ref_trg.append(ids[his_len:])
        ref_valid.append(len(ids))

    assert torch.equal(sample.full_seq, torch.tensor(ref_full, dtype=torch.long))
    assert torch.equal(sample.ts_src, torch.tensor(ref_ts, dtype=torch.long))
    assert torch.equal(sample.trg_seq, torch.tensor(ref_trg, dtype=torch.long))
    assert torch.equal(sample.valid_len, torch.tensor(ref_valid, dtype=torch.long))
    assert sample.pre_len == 2


def test_loc_pred_rejects_short_sequences(tokenizer, ds):
    module = NextLocPredDataModule(tokenizer=tokenizer, train_table=ds, pre_len=7)
    with pytest.raises(ValueError, match="pre_len"):
        module.collate_function(ds)


# ---------- T2VEC（views 的 list-of-lists 路径） ----------


def test_t2vec_collate_equivalence(tokenizer, ds):
    ds_trg = LocSeqDataset.init_from_seqs(
        [LocSeq.from_list(s, entity_id=f"u{i}") for i, s in enumerate(SEQS)]
    )
    module = T2VECDataModule(tokenizer=tokenizer)
    batch = [(ds.get_view(i), ds_trg.get_view(i)) for i in range(len(ds))]
    sample = module.collate_fn(batch)

    ref_src, ref_lens, ref_trg = [], [], []
    for degraded, original in batch:
        src = tokenizer.encode_locseq(degraded.seq, return_as="pt")
        ref_src.append(src)
        ref_lens.append(src.shape[0])
        ref_trg.append(
            tokenizer.encode_locseq(
                original.seq, add_bos=True, add_eos=True, return_as="pt"
            )
        )

    assert torch.equal(sample.src, _pad_rows(ref_src, tokenizer.pad))
    assert sample.lengths == ref_lens
    assert torch.equal(sample.target, _pad_rows(ref_trg, tokenizer.pad))


# ---------- DeepMove _RowStore（预编码视图） ----------


def test_deepmove_row_store_equivalence(tokenizer, ds, deepmove_row_store):
    from trajdl.datasets.arrow.convert import flat_values_offsets

    store = deepmove_row_store(ds, tokenizer)
    for r in range(len(ds)):
        ref_loc = np.asarray(
            tokenizer.encode_locseq(ds.seq[r], return_as="py"), dtype=np.int64
        )
        np.testing.assert_array_equal(store.loc(r), ref_loc)
        ref_tim = np.asarray(ds.ts_seq[r].as_py(), dtype=np.int64) % 100
        np.testing.assert_array_equal(store.tim(r), ref_tim)

    # offsets 与 ts 列一致
    _, ts_offsets = flat_values_offsets(ds.ts_seq)
    np.testing.assert_array_equal(store.tim_offsets, ts_offsets)


def test_bucketizer_path_roundtrip(tokenizer, ds, tmp_path):
    # STLSTM setup 走 load_bucketizer：确认 JSON 路径与实例路径等价（原 pickle
    # 来源已由 P3 的 JSON save 面取代）
    ts_bucketizer = Bucketizer(lower_bound=0.0, upper_bound=50.0, num_buckets=10)
    p = tmp_path / "ts_bucketizer.json"
    ts_bucketizer.save(p)
    ds = _with_feature_table(
        ds,
        [
            [0.0, 12.5, 25.0, 49.9],
            [3.3, 7.7],
            [50.0, 25.0, 0.0, 12.5, 25.0, 50.0],
            [1.0, 2.0],
        ],
        [
            [100.0, 0.0, 55.5, 12.3],
            [70.0, 70.0],
            [99.0, 1.0, 2.0, 3.0, 4.0, 5.0],
            [10.0, 20.0],
        ],
    )
    module_a = STLSTMDataModule(
        tokenizer=tokenizer,
        train_table=ds,
        val_table=ds,
        ts_bucketizer=ts_bucketizer,
        loc_bucketizer=Bucketizer(lower_bound=0.0, upper_bound=100.0, num_buckets=10),
    )
    module_b = STLSTMDataModule(
        tokenizer=tokenizer,
        train_table=ds,
        val_table=ds,
        ts_bucketizer=str(p),
        loc_bucketizer=Bucketizer(lower_bound=0.0, upper_bound=100.0, num_buckets=10),
    )
    module_a.setup("fit")
    module_b.setup("fit")
    a = module_a.collate_function(module_a.train_ds)
    b = module_b.collate_function(module_b.train_ds)
    assert torch.equal(a.td_upper_seq, b.td_upper_seq)
    assert torch.equal(a.td_lower_seq, b.td_lower_seq)
