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

"""Tests for W2VDataModule and the columnar W2VPairTable."""

from itertools import zip_longest

import pytest
import torch
from trajdl import LocSeq
from trajdl.algorithms.embeddings.w2v import HS, NS
from trajdl.datasets import LocSeqDataset
from trajdl.datasets.modules.w2v import W2VDataModule, W2VPairTable
from trajdl.tokenizers import LocSeqTokenizer


def _w2v_test_tokenizer() -> LocSeqTokenizer:
    seqs = [LocSeq.from_list(["a", "b", "c", "a"], entity_id="u")]
    return LocSeqTokenizer.fit(splits=[seqs], count_start_end_token=True)


def _write_train_ds(tmp_path, n_seqs: int = 35) -> str:
    seqs = [
        LocSeq.from_list(
            ["a", "b", "c", "a"], entity_id=f"u{i}", ts_seq=[0, 3600, 7200, 10800]
        )
        for i in range(n_seqs)
    ]
    path = tmp_path / "train_ds"
    LocSeqDataset.init_from_seqs(seqs).save(str(path))
    return str(path)


def _legacy_ns_collate(rows):
    # 列式化前 W2VDataModule._collate 的参考实现（ns 分支）
    pos_u, pos_v = zip(*rows)
    return {
        "pos_u": torch.LongTensor(pos_u),
        "pos_v": torch.LongTensor(list(pos_v)),
    }


def _legacy_hs_collate(rows):
    # 列式化前 W2VDataModule._collate 的参考实现（hs 分支）
    context, pos_w, neg_w = zip(*rows)
    return {
        "pos_u": torch.LongTensor(list(context)),
        "pos_w": torch.LongTensor(list(zip_longest(*pos_w, fillvalue=0))).t(),
        "neg_w": torch.LongTensor(list(zip_longest(*neg_w, fillvalue=0))).t(),
    }


def _assert_same_batch(new, legacy):
    assert set(new.keys()) == set(legacy.keys())
    for key in legacy:
        assert new[key].dtype == legacy[key].dtype, key
        assert new[key].shape == legacy[key].shape, key
        assert torch.equal(new[key], legacy[key]), key


@pytest.fixture
def small_sample_table(monkeypatch):
    # 真实样本表固定 1e8 项（~2 GB / ~5 s）；单测只覆盖 pair 行→列式→成批，
    # 不涉及负采样表本身，换成小表避免拖垮测试环境。
    from trajdl.algorithms.embeddings import w2v as w2v_module

    real = w2v_module.gen_neg_sample_table

    def _small(freq_array, sample_table_size=10**8, clip_ratio=1e-3):
        return real(freq_array, sample_table_size=1000, clip_ratio=clip_ratio)

    monkeypatch.setattr(w2v_module, "gen_neg_sample_table", _small)


# ---------------------------------------------------------------------------
# W2VPairTable（列式 pair 表，等价于旧逐批 collate）
# ---------------------------------------------------------------------------


def test_w2v_pair_table_ns_batch_equivalence():
    rows = [[2, [0, 1]], [3, [1, 2]], [4, [2, 3]], [5, [3, 4]]]
    table = W2VPairTable.from_ns_pairs(rows, ctx_width=2)
    assert len(table) == 4
    for idxs in ([0], [2, 0, 1], list(range(4))):
        _assert_same_batch(
            table.batch(idxs), _legacy_ns_collate([rows[i] for i in idxs])
        )


def test_w2v_pair_table_hs_batch_equivalence():
    # 路径长度不一：批内裁剪宽度与 zip_longest 的批内最大宽度一致
    rows = [
        [[0, 1], [1, 2, 3, 4], [5, 6]],
        [[1, 2], [7, 8], [9, 10, 11]],
        [[0, 2], [12], [13, 14]],
    ]
    table = W2VPairTable.from_hs_pairs(rows, ctx_width=2, path_width=4)
    assert len(table) == 3
    for idxs in ([1], [2, 0], list(range(3))):
        _assert_same_batch(
            table.batch(idxs), _legacy_hs_collate([rows[i] for i in idxs])
        )
    # 单行子集：宽度收敛到该行的路径长度
    single = table.batch([1])
    assert single["pos_w"].shape == (1, 2)
    assert single["neg_w"].shape == (1, 3)


def test_w2v_pair_table_batch_empty():
    ns = W2VPairTable("ns", ctx_width=2)
    batch = ns.batch([])
    assert batch["pos_u"].shape == (0,)
    assert batch["pos_v"].shape == (0, 2)
    hs = W2VPairTable("hs", ctx_width=2, path_width=3)
    batch = hs.batch([])
    assert batch["pos_u"].shape == (0, 2)
    assert batch["pos_w"].shape == (0, 0)
    assert batch["neg_w"].shape == (0, 0)


# ---------------------------------------------------------------------------
# W2VDataModule（setup → 列式表 → DataLoader 行级成批）
# ---------------------------------------------------------------------------


def test_w2v_data_module_ns_pair_level_batching(tmp_path, small_sample_table):
    tokenizer = _w2v_test_tokenizer()
    dm = W2VDataModule(
        tokenizer=tokenizer,
        ds_path=_write_train_ds(tmp_path),
        method="ns",
        window_size=1,
        train_batch_size=64,
        num_cpus=0,
    )
    dm.setup("fit")

    # 35 条序列 x 每条 2 个中心 = 70 行扁平 pair，batch=64 行 → [64, 6]
    assert len(dm.pairs) == 70
    assert [b["pos_u"].shape[0] for b in dm.train_dataloader()] == [64, 6]

    _assert_same_batch(
        dm.pairs.batch(list(range(70))),
        _legacy_ns_collate(dm.w2v_data.gen_pos_pairs(1)),
    )


def test_w2v_data_module_hs_pair_level_batching(tmp_path):
    tokenizer = _w2v_test_tokenizer()
    dm = W2VDataModule(
        tokenizer=tokenizer,
        ds_path=_write_train_ds(tmp_path),
        method="hs",
        window_size=1,
        train_batch_size=64,
        num_cpus=0,
    )
    dm.setup("fit")

    assert len(dm.pairs) == 70
    assert [b["pos_u"].shape[0] for b in dm.train_dataloader()] == [64, 6]

    _assert_same_batch(
        dm.pairs.batch(list(range(70))),
        _legacy_hs_collate(dm.w2v_data.get_path_pairs(1)),
    )


def test_w2v_data_module_individual_context(tmp_path, small_sample_table):
    tokenizer = _w2v_test_tokenizer()
    dm = W2VDataModule(
        tokenizer=tokenizer,
        ds_path=_write_train_ds(tmp_path, n_seqs=3),
        method="ns",
        window_size=1,
        indi_context=True,
        num_cpus=0,
    )
    dm.setup("fit")

    # 每条序列 2 个中心 x 2 个邻居 = 4 行，每条自成一个 context（宽 1）
    assert len(dm.pairs) == 12
    batch = dm.pairs.batch(list(range(12)))
    assert batch["pos_u"].shape == (12,)
    assert batch["pos_v"].shape == (12, 1)
    _assert_same_batch(batch, _legacy_ns_collate(dm.w2v_data.gen_pos_pairs(1)))


# ---------------------------------------------------------------------------
# 逐位 loss / 梯度等价（两种成批路径喂同一模型）
# ---------------------------------------------------------------------------


def _dense(t):
    return t.to_dense() if t.is_sparse else t


def _assert_same_grads(model, loss_a, loss_b):
    model.zero_grad()
    loss_a.backward()
    grads = [
        (n, _dense(p.grad).clone())
        for n, p in model.named_parameters()
        if p.grad is not None
    ]
    model.zero_grad()
    loss_b.backward()
    for n, grad in grads:
        p = dict(model.named_parameters())[n]
        assert torch.equal(_dense(p.grad), grad), n


def test_w2v_ns_loss_table_vs_legacy_batches(tmp_path, small_sample_table):
    tokenizer = _w2v_test_tokenizer()
    dm = W2VDataModule(
        tokenizer=tokenizer,
        ds_path=_write_train_ds(tmp_path, n_seqs=3),
        method="ns",
        window_size=1,
        num_cpus=0,
    )
    dm.setup("fit")

    n = len(dm.pairs)
    rows = dm.w2v_data.gen_pos_pairs(1)
    table_batch = dm.pairs.batch(list(range(n)))
    legacy_batch = _legacy_ns_collate(rows)

    model = NS(num_vocab=len(tokenizer), embed_dimension=8)
    neg = torch.arange(n * 5, dtype=torch.long).reshape(n, 5) % len(tokenizer)
    loss_table = model(table_batch["pos_u"], table_batch["pos_v"], neg)
    loss_legacy = model(legacy_batch["pos_u"], legacy_batch["pos_v"], neg)
    assert torch.equal(loss_table, loss_legacy)
    _assert_same_grads(model, loss_table, loss_legacy)


def test_w2v_hs_loss_table_vs_legacy_batches(tmp_path):
    tokenizer = _w2v_test_tokenizer()
    dm = W2VDataModule(
        tokenizer=tokenizer,
        ds_path=_write_train_ds(tmp_path, n_seqs=3),
        method="hs",
        window_size=1,
        num_cpus=0,
    )
    dm.setup("fit")

    n = len(dm.pairs)
    rows = dm.w2v_data.get_path_pairs(1)
    table_batch = dm.pairs.batch(list(range(n)))
    legacy_batch = _legacy_hs_collate(rows)

    model = HS(num_vocab=len(tokenizer), embed_dimension=8)
    loss_table = model(table_batch["pos_u"], table_batch["pos_w"], table_batch["neg_w"])
    loss_legacy = model(
        legacy_batch["pos_u"], legacy_batch["pos_w"], legacy_batch["neg_w"]
    )
    assert torch.equal(loss_table, loss_legacy)
    _assert_same_grads(model, loss_table, loss_legacy)
