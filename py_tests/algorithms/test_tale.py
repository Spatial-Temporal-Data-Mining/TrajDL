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

import pickle

import numpy as np
import pytest
import torch
import torch.nn.functional as F
from trajdl import LocSeq
from trajdl.algorithms.embeddings.base import SimpleEmbedding
from trajdl.algorithms.embeddings.tale import (
    HuffmanTree,
    SliceHuffmanForest,
    SliceHuffmanForestReference,
    TaleEmbedding,
    gen_all_slots,
)
from trajdl.algorithms.tale import TaleTrainingFramework
from trajdl.common.samples import NextLocPredSample, TALEPretrainSample
from trajdl.datasets import LocSeqDataset
from trajdl.datasets.modules import TaleDataModule
from trajdl.tokenizers import LocSeqTokenizer

# ---------------------------------------------------------------------------
# gen_all_slots
# ---------------------------------------------------------------------------


@pytest.mark.parametrize(
    "minute,expected_slice",
    [(0, 0), (100, 0), (239.9, 0), (240, 1), (720, 3), (1439, 5), (1440, 0), (1500, 0)],
)
def test_gen_all_slots_no_influence(minute, expected_slice):
    slices, props = gen_all_slots(minute, 240, 0)
    assert slices == [expected_slice]
    assert props == [1.0]


def test_gen_all_slots_with_influence():
    # span [95, 125] against 60-minute slots: the boundary at 120 splits it
    slices, props = gen_all_slots(110, 60, 30)
    assert slices == [1, 2]
    assert props == pytest.approx([5 / 6, 1 / 6])
    assert sum(props) == pytest.approx(1.0)


def test_gen_all_slots_cross_day_boundary():
    # minute 1435 with a 60-minute influence span crosses midnight
    slices, props = gen_all_slots(1435, 240, 60)
    assert slices == [5, 0]
    assert props == pytest.approx([35 / 60, 25 / 60])


def test_gen_all_slots_early_morning_baseline_quirk():
    # Baseline behavior: the slot boundary at minute 0 is missed because
    # baseline range() truncates negative minutes toward zero, so the whole
    # span collapses into the previous day's last slot. Must not be "fixed".
    slices, props = gen_all_slots(0, 240, 60)
    assert slices == [5]
    assert props == [1.0]


# ---------------------------------------------------------------------------
# HuffmanTree
# ---------------------------------------------------------------------------


def test_huffman_tree_four_equal_freqs():
    # ids ascending with equal frequencies: merge order 1+2 -> 3+4 -> root
    tree = HuffmanTree(np.array(sorted({1: 1, 2: 1, 3: 1, 4: 1}.items())))
    assert tree.num_words == 4
    assert tree.id_offset == 4
    assert tree.num_inner_nodes == 3
    assert tree.id2code == {1: [0, 1], 2: [0, 0], 3: [1, 1], 4: [1, 0]}
    assert tree.id2path == {1: [7, 5], 2: [7, 5], 3: [7, 6], 4: [7, 6]}
    assert tree.id2pos == {1: [1], 2: [], 3: [3, 2], 4: [3]}
    assert tree.id2neg == {1: [3], 2: [3, 1], 3: [], 4: [2]}


def test_huffman_tree_freq_order_tie_break():
    # freq {1: 2, 2: 1, 3: 1}: the two 1-freq leaves merge first
    tree = HuffmanTree(np.array(sorted({1: 2, 2: 1, 3: 1}.items())))
    assert tree.id_offset == 3
    assert tree.num_inner_nodes == 2
    assert tree.id2code == {1: [0], 2: [1, 1], 3: [1, 0]}
    assert tree.id2pos == {1: [], 2: [2, 1], 3: [2]}
    assert tree.id2neg == {1: [2], 2: [], 3: [1]}


def test_huffman_tree_single_leaf():
    tree = HuffmanTree(np.array([[7, 5]]))
    assert tree.num_words == 1
    assert tree.id_offset == 7
    assert tree.num_inner_nodes == 0
    assert tree.id2code[7] == []
    assert tree.id2path[7] == []
    assert tree.id2pos[7] == []
    assert tree.id2neg[7] == []


# ---------------------------------------------------------------------------
# SliceHuffmanForest
# ---------------------------------------------------------------------------


def _lookup_as_lists(result):
    """Rebuild the legacy ``List[List[int]]`` lookup shape from the forest's
    flat+offsets outlet (C12). Test-side only: ``py_tests/`` is outside the
    ratchet zone, the tests keep asserting the author-shaped structure.
    """
    pos_flat, pos_offsets, neg_flat, neg_offsets, slices, props = result
    n = int(len(slices))
    return (
        [pos_flat[pos_offsets[k] : pos_offsets[k + 1]].tolist() for k in range(n)],
        [neg_flat[neg_offsets[k] : neg_offsets[k + 1]].tolist() for k in range(n)],
        slices.tolist(),
        props.tolist(),
    )


def _pair_row_as_lists(row):
    """Author-shaped ``[context, pos_paths, neg_paths, slices, props]`` view
    of one flat gen_path_pairs row.
    """
    context = row[0]
    context = context.tolist() if hasattr(context, "tolist") else list(context)
    pos_paths, neg_paths, slices, props = _lookup_as_lists(tuple(row[1:]))
    return [context, pos_paths, neg_paths, slices, props]


def test_forest_structure_single_slot():
    forest = SliceHuffmanForest(
        [[1, 2, 1]], [[0, 3600, 7200]], slice_len=240, influ_len=0
    )
    assert forest.num_slots == 1
    assert forest.slice2offset == {0: 0}
    assert forest.num_inner_nodes == 2

    tree = forest.slice2tree[0]
    assert tree.id2pos == {1: [1], 2: []}
    assert tree.id2neg == {1: [], 2: [1]}

    assert forest.visit2slice[(1, 0)] == [0]
    assert forest.visit2prop[(2, 60)] == [1.0]

    pos_paths, neg_paths, slices, props = _lookup_as_lists(forest.lookup(1, 0))
    assert pos_paths == [[1]]
    assert neg_paths == [[]]
    assert slices == [0]
    assert props == [1.0]

    pos_paths, _, _, _ = _lookup_as_lists(forest.lookup(2, 60))
    assert pos_paths == [[]]


def test_forest_lookup_spans_two_slots():
    # 23:50 with a 60-minute influence span covers slots 5 and 0
    ts = 23 * 3600 + 50 * 60
    forest = SliceHuffmanForest([[1, 1]], [[0, ts]], slice_len=240, influ_len=60)
    pos_paths, neg_paths, slices, props = _lookup_as_lists(forest.lookup(1, 1430))
    assert slices == [5, 0]
    assert props == pytest.approx([40 / 60, 20 / 60])
    # every slot of the visit contributes its POI to slice2poi, so both
    # slot trees exist and are single-leaf (empty paths)
    assert pos_paths == [[], []]
    assert neg_paths == [[], []]
    assert forest.slice2offset == {5: 0, 0: 0}
    assert forest.num_inner_nodes == 1
    assert forest.num_slots == 6


def test_gen_path_pairs_combined_context():
    forest = SliceHuffmanForest(
        [[1, 2, 1]], [[0, 3600, 7200]], slice_len=240, influ_len=0
    )
    rows = forest.gen_path_pairs(
        [[1, 2, 1]], [[0, 3600, 7200]], window_size=1, indi_context=False
    )
    assert len(rows) == 1
    assert _pair_row_as_lists(rows[0]) == [[1, 1], [[]], [[1]], [0], [1.0]]


def test_gen_path_pairs_individual_context():
    forest = SliceHuffmanForest(
        [[1, 2, 1]], [[0, 3600, 7200]], slice_len=240, influ_len=0
    )
    rows = forest.gen_path_pairs(
        [[1, 2, 1]], [[0, 3600, 7200]], window_size=1, indi_context=True
    )
    assert len(rows) == 2
    assert rows[0][0] == [1]
    assert rows[1][0] == [1]
    assert (
        _pair_row_as_lists(rows[0])[1:]
        == _pair_row_as_lists(rows[1])[1:]
        == [
            [[]],
            [[1]],
            [0],
            [1.0],
        ]
    )


def test_gen_path_pairs_window_too_large():
    forest = SliceHuffmanForest(
        [[1, 2, 1]], [[0, 3600, 7200]], slice_len=240, influ_len=0
    )
    assert (
        forest.gen_path_pairs(
            [[1, 2, 1]], [[0, 3600, 7200]], window_size=2, indi_context=False
        )
        == []
    )


# ---------------------------------------------------------------------------
# TaleEmbedding
# ---------------------------------------------------------------------------


def test_tale_embedding_init_and_forward(locseq_tokenizer):
    forest = SliceHuffmanForest(
        [[1, 2, 1]], [[0, 3600, 7200]], slice_len=240, influ_len=0
    )
    emb = TaleEmbedding(locseq_tokenizer, embedding_dim=4, forest=forest)
    assert emb.embedding_dim == 4
    assert emb.inner_emb.num_embeddings == forest.num_inner_nodes
    assert emb.inner_emb.padding_idx == 0
    assert emb.slot_emb.num_embeddings == forest.num_slots
    # inner / slot embeddings start zeroed, token embeddings are uniform
    assert torch.all(emb.inner_emb.weight == 0)
    assert torch.all(emb.slot_emb.weight == 0)

    out = emb(torch.LongTensor([[1, 2]]))
    assert out.shape == (1, 2, 4)


def test_tale_embedding_pretrain_loss(locseq_tokenizer):
    forest = SliceHuffmanForest(
        [[1, 2, 1]], [[0, 3600, 7200]], slice_len=240, influ_len=0
    )
    emb = TaleEmbedding(locseq_tokenizer, embedding_dim=4, forest=forest)
    with torch.no_grad():
        emb.token_emb.embedding.weight[1] = torch.tensor([1.0, 0.0, 0.0, 0.0])
        emb.token_emb.embedding.weight[2] = torch.tensor([0.0, 1.0, 1.0, 0.0])
        emb.inner_emb.weight[1] = torch.tensor([0.0, 0.0, 2.0, 0.0])
        emb.slot_emb.weight[0] = torch.tensor([0.0, 0.0, 0.0, 3.0])

    # row A: context = 2 * [1,0,0,0]; pos path padded to zero, neg path [1]
    # and slot 0 are orthogonal to the context.
    # row B: context = 2 * [0,1,1,0]; pos path [1] gives dot product 4, the
    # padded neg path and slot 0 contribute nothing.
    batch = {
        "pos_u": torch.LongTensor([[1, 1], [2, 2]]),
        "pos_w": torch.LongTensor([[0], [1]]),
        "neg_w": torch.LongTensor([[1], [0]]),
        "pos_s": torch.LongTensor([0, 0]),
        "prob": torch.tensor([1.0, 0.5]),
    }
    loss = emb.compute_pretrain_loss(batch)

    row_a = 0.0 + F.logsigmoid(torch.tensor(0.0)) + F.logsigmoid(torch.tensor(0.0))
    row_b = F.logsigmoid(torch.tensor(-4.0)) + 0.0 + F.logsigmoid(torch.tensor(0.0))
    expected = -1 * (row_a * 1.0 + row_b * 0.5)
    assert loss.item() == pytest.approx(expected.item(), abs=1e-6)

    loss.backward()
    # padding row of the output embedding never receives gradient
    assert torch.all(emb.inner_emb.weight.grad[0] == 0)
    assert emb.token_emb.embedding.weight.grad is not None
    assert emb.slot_emb.weight.grad is not None


# ---------------------------------------------------------------------------
# TaleTrainingFramework
# ---------------------------------------------------------------------------


class _DummyPredictor(torch.nn.Module):
    def forward(self, full_seq, valid_len, pre_len, ts_src):
        return torch.zeros(full_seq.shape[0], pre_len, 10)


@pytest.fixture()
def tale_forest_path(tmp_path):
    forest = SliceHuffmanForest(
        [[1, 2, 1]], [[0, 3600, 7200]], slice_len=240, influ_len=0
    )
    path = tmp_path / "forest.npz"
    forest.save(path)
    return str(path)


def test_tale_framework_pretrain(tale_forest_path, locseq_tokenizer):
    framework = TaleTrainingFramework(
        tokenizer=locseq_tokenizer,
        embedding_dim=8,
        forest_path=tale_forest_path,
        mode="pretrain",
    )
    assert framework.predictor is None
    assert framework.tale_emb.embedding_dim == 8

    batch = {
        "pos_u": torch.LongTensor([[1, 1]]),
        "pos_w": torch.LongTensor([[1]]),
        "neg_w": torch.LongTensor([[0]]),
        "pos_s": torch.LongTensor([0]),
        "prob": torch.tensor([1.0]),
    }
    sample = TALEPretrainSample(**batch)
    loss, batch_size = framework.compute_loss(sample)
    assert loss.item() == pytest.approx(
        framework.tale_emb.compute_pretrain_loss(batch).item()
    )
    assert batch_size == 1
    assert isinstance(framework.training_step(sample, batch_idx=0).item(), float)
    assert isinstance(framework.validation_step(sample, batch_idx=0).item(), float)


def test_tale_framework_train_mode_requires_predictor(
    tale_forest_path, locseq_tokenizer
):
    with pytest.raises(ValueError, match="predictor"):
        TaleTrainingFramework(
            tokenizer=locseq_tokenizer,
            embedding_dim=8,
            forest_path=tale_forest_path,
            mode="train",
        )


def test_tale_framework_train_compute_loss(tale_forest_path, locseq_tokenizer):
    framework = TaleTrainingFramework(
        tokenizer=locseq_tokenizer,
        embedding_dim=8,
        forest_path=tale_forest_path,
        mode="train",
        predictor=_DummyPredictor(),
        pre_len=2,
    )
    batch = NextLocPredSample(
        full_seq=torch.LongTensor([[1, 2, 3]]),
        valid_len=torch.LongTensor([3]),
        trg_seq=torch.LongTensor([[4, 5]]),
        ts_src=torch.LongTensor([[[1, 2], [3, 4]]]),
        pre_len=2,
    )
    loss, batch_size = framework.compute_loss(batch)
    assert isinstance(loss.item(), float)
    assert batch_size == 1


def test_tale_framework_init_from_pretrained_ckpt(
    tale_forest_path, locseq_tokenizer, tmp_path
):
    common = dict(
        tokenizer=locseq_tokenizer,
        embedding_dim=8,
        forest_path=tale_forest_path,
    )
    pretrain_model = TaleTrainingFramework(mode="pretrain", **common)
    with torch.no_grad():
        pretrain_model.tale_emb.token_emb.embedding.weight.add_(1.0)
    expected = pretrain_model.tale_emb.token_emb.embedding.weight.detach().clone()

    ckpt_dir = tmp_path / "checkpoints"
    ckpt_dir.mkdir()
    torch.save(
        {"state_dict": pretrain_model.state_dict()},
        ckpt_dir / "model-epoch=000-val_loss=1.000000.ckpt",
    )

    model = TaleTrainingFramework(mode="train", predictor=_DummyPredictor(), **common)
    model.init_from_pretrained_ckpt(str(ckpt_dir))
    assert torch.equal(model.tale_emb.token_emb.embedding.weight, expected)


# ---------------------------------------------------------------------------
# TaleDataModule
# ---------------------------------------------------------------------------


def _tale_test_tokenizer() -> LocSeqTokenizer:
    # A tiny deterministic tokenizer; real-world hub dataset fixtures cannot
    # be used here because OOV locations all collapse into UNK and degenerate
    # the forest's trees.
    seqs = [LocSeq.from_list(["a", "b", "c", "a"], entity_id="u")]
    return LocSeqTokenizer.fit(splits=[seqs], count_start_end_token=True)


def _write_forest(tmp_path):
    tokenizer = _tale_test_tokenizer()
    encoded = tokenizer.encode_locseq(loc_seq=["a", "b", "c", "a"], return_as="py")
    ts = [0, 3600, 7200, 10800]
    forest = SliceHuffmanForest([encoded], [ts], slice_len=240, influ_len=0)
    path = tmp_path / "forest.npz"
    forest.save(path)
    return tokenizer, forest, encoded, ts, str(path)


def test_tale_data_module_collate(tmp_path):
    tokenizer, forest, encoded, ts, forest_path = _write_forest(tmp_path)

    seqs = [LocSeq.from_list(["a", "b", "c", "a"], entity_id="u1", ts_seq=ts)]
    ds = LocSeqDataset.init_from_seqs(seqs)
    dm = TaleDataModule(
        tokenizer=tokenizer,
        forest_path=forest_path,
        window_size=1,
        indi_context=False,
    )
    batch = dm.collate_function(ds)

    # two (context, slot) rows: centers are the 2nd and 3rd visits
    assert batch.pos_u.shape == (2, 2)
    assert batch.pos_u.tolist() == [
        [encoded[0], encoded[2]],
        [encoded[1], encoded[3]],
    ]
    assert batch.pos_s.tolist() == [0, 0]
    assert batch.prob.tolist() == [1.0, 1.0]

    assert batch.pos_w.shape[0] == 2
    assert batch.neg_w.shape[0] == 2
    assert batch.pos_w.shape[1] >= 1
    assert batch.neg_w.shape[1] >= 1
    for row, center in enumerate([encoded[1], encoded[2]]):
        pos_path, neg_path, _, _ = _lookup_as_lists(
            forest.lookup(center, (row + 1) * 60)
        )
        pos_padded = pos_path[0] + [0] * (batch.pos_w.shape[1] - len(pos_path[0]))
        neg_padded = neg_path[0] + [0] * (batch.neg_w.shape[1] - len(neg_path[0]))
        assert batch.pos_w[row].tolist() == pos_padded
        assert batch.neg_w[row].tolist() == neg_padded

    model = TaleTrainingFramework(
        tokenizer=tokenizer,
        embedding_dim=8,
        forest_path=forest_path,
        mode="pretrain",
    )
    assert torch.isfinite(model.compute_loss(batch)[0])


def test_tale_data_module_collate_individual_context(tmp_path):
    tokenizer, _, encoded, ts, forest_path = _write_forest(tmp_path)

    seqs = [LocSeq.from_list(["a", "b", "c", "a"], entity_id="u1", ts_seq=ts)]
    ds = LocSeqDataset.init_from_seqs(seqs)
    dm = TaleDataModule(
        tokenizer=tokenizer,
        forest_path=forest_path,
        window_size=1,
        indi_context=True,
    )
    batch = dm.collate_function(ds)
    assert batch.pos_u.shape == (4, 1)
    # each center contributes its left then right neighbor as its own row
    assert batch.pos_u[:, 0].tolist() == [
        encoded[0],
        encoded[2],
        encoded[1],
        encoded[3],
    ]
    assert batch.pos_s.tolist() == [0, 0, 0, 0]
    assert batch.prob.tolist() == [1.0, 1.0, 1.0, 1.0]


def test_tale_data_module_collate_empty(tmp_path):
    forest = SliceHuffmanForest([[1]], [[0]], slice_len=240, influ_len=0)
    path = tmp_path / "forest.npz"
    forest.save(path)

    tokenizer = _tale_test_tokenizer()
    seqs = [LocSeq.from_list(["a", "b"], entity_id="u1", ts_seq=[0, 60])]
    ds = LocSeqDataset.init_from_seqs(seqs)
    dm = TaleDataModule(tokenizer=tokenizer, forest_path=str(path), window_size=1)
    batch = dm.collate_function(ds)
    assert batch.pos_u.shape == (0, 2)
    assert batch.pos_w.shape == (0, 0)
    assert batch.neg_w.shape == (0, 0)
    assert batch.pos_s.shape == (0,)
    assert batch.prob.shape == (0,)


def test_tale_data_module_pair_level_batching(tmp_path):
    # 预训练 DataLoader 以扁平 (context, slot) 行为批单元（batch=64 行），
    # 而不是"64 条序列各自展平后再合并"；与 baseline next_batch 语义一致。
    tokenizer, forest, encoded, ts, forest_path = _write_forest(tmp_path)

    seqs = [
        LocSeq.from_list(["a", "b", "c", "a"], entity_id=f"u{i}", ts_seq=ts)
        for i in range(35)
    ]
    train_path = tmp_path / "train_ds"
    LocSeqDataset.init_from_seqs(seqs).save(str(train_path))
    val_path = tmp_path / "val_ds"
    LocSeqDataset.init_from_seqs(seqs[:2]).save(str(val_path))

    dm = TaleDataModule(
        tokenizer=tokenizer,
        train_ds_path=str(train_path),
        val_ds_path=str(val_path),
        forest_path=forest_path,
        window_size=1,
        indi_context=False,
        train_batch_size=64,
        val_batch_size=64,
        num_cpus=0,
    )
    dm.setup("fit")

    # 35 条序列 x 每条 2 个中心 = 70 行扁平 pair
    assert len(dm.train_pairs) == 70

    assert [b.pos_s.shape[0] for b in dm.train_dataloader()] == [64, 6]

    def _canonical(batch, i):
        # padding 只出现在行尾（zip_longest 右填充），去掉尾部 0 后比较
        pos_w = batch.pos_w[i].tolist()
        neg_w = batch.neg_w[i].tolist()
        while pos_w and pos_w[-1] == 0:
            pos_w.pop()
        while neg_w and neg_w[-1] == 0:
            neg_w.pop()
        return (
            tuple(batch.pos_u[i].tolist()),
            batch.pos_s[i].item(),
            batch.prob[i].item(),
            tuple(pos_w),
            tuple(neg_w),
        )

    rows = {
        _canonical(b, i) for b in dm.train_dataloader() for i in range(b.pos_s.shape[0])
    }

    # 与序列级 collate（整语料一次展平）的行内容完全一致
    full = dm.collate_function(LocSeqDataset.init_from_seqs(seqs))
    expected = {_canonical(full, i) for i in range(full.pos_s.shape[0])}
    assert rows == expected

    val_steps = [b.pos_s.shape[0] for b in dm.val_dataloader()]
    assert sum(val_steps) == 4  # 2 条验证序列 x 2 行


# ---------------------------------------------------------------------------
# TALEPairTable（列式 pair 表，等价于旧 zip_longest collate）
# ---------------------------------------------------------------------------


def _legacy_collate(rows):
    # 旧 _collate_pair_rows 的参考实现（#116 修复时的语义）
    from itertools import zip_longest

    context, pos_w, neg_w, pos_s, prob = zip(*rows)
    return {
        "pos_u": torch.LongTensor(context),
        "pos_w": torch.LongTensor(list(zip_longest(*pos_w, fillvalue=0))).t(),
        "neg_w": torch.LongTensor(list(zip_longest(*neg_w, fillvalue=0))).t(),
        "pos_s": torch.LongTensor(pos_s),
        "prob": torch.tensor(prob).float(),
    }


def _flat_pair_rows(dm, ds):
    sentences = [
        dm.tokenizer.encode_locseq(loc_seq=ds.seq[i], return_as="py")
        for i in range(len(ds))
    ]
    timestamps = [ds.ts_seq[i].as_py() for i in range(len(ds))]
    flat = []
    for row in dm._gen_path_pairs(sentences, timestamps):
        context = row[0]
        pos_flat, pos_off, neg_flat, neg_off, slices, props = row[1:]
        for k in range(int(len(slices))):
            flat.append(
                (
                    context,
                    pos_flat[pos_off[k] : pos_off[k + 1]],
                    neg_flat[neg_off[k] : neg_off[k + 1]],
                    slices[k],
                    props[k],
                )
            )
    return flat


def test_tale_pair_table_batch_equivalence(tmp_path):
    tokenizer, _, _, ts, forest_path = _write_forest(tmp_path)
    seqs = [
        LocSeq.from_list(["a", "b", "c", "a"], entity_id=f"u{i}", ts_seq=ts)
        for i in range(6)
    ]
    train_path = tmp_path / "train_ds"
    LocSeqDataset.init_from_seqs(seqs).save(str(train_path))
    dm = TaleDataModule(
        tokenizer=tokenizer,
        train_ds_path=str(train_path),
        forest_path=forest_path,
        window_size=1,
        num_cpus=0,
    )
    dm.setup("fit")

    flat = _flat_pair_rows(dm, dm.train_ds)
    assert len(flat) == len(dm.train_pairs) == 12

    # 测试森林里部分叶子路径全为 1（neg 为空）；旧 collate 在"批内全部 neg 为空"
    # 时退化成 (0,) 而非 (k, 0)（真实语料树 ≥2 叶不会出现），严格等价断言只在
    # 非退化子集上做；退化情形由 test_tale_pair_table_single_leaf_paths 锁定。
    nonempty = [i for i in range(len(flat)) if len(flat[i][1]) and len(flat[i][2])]
    assert len(nonempty) >= 4

    for idxs in ([nonempty[0]], nonempty[:3], list(range(12))):
        legacy = _legacy_collate([flat[i] for i in idxs])
        new = dm.train_pairs.batch(idxs)
        for name in ("pos_u", "pos_w", "neg_w", "pos_s", "prob"):
            left, right = legacy[name], getattr(new, name)
            assert right.dtype == left.dtype, name
            assert right.shape == left.shape, name
            assert torch.equal(right, left), name


def test_tale_pretrain_loss_table_vs_legacy_batches(tmp_path):
    tokenizer, _, _, ts, forest_path = _write_forest(tmp_path)
    seqs = [LocSeq.from_list(["a", "b", "c", "a"], entity_id="u1", ts_seq=ts)]
    train_path = tmp_path / "train_ds"
    LocSeqDataset.init_from_seqs(seqs).save(str(train_path))
    dm = TaleDataModule(
        tokenizer=tokenizer,
        train_ds_path=str(train_path),
        forest_path=forest_path,
        window_size=1,
        num_cpus=0,
    )
    dm.setup("fit")

    table_batch = dm.train_pairs.batch(list(range(len(dm.train_pairs))))
    legacy_sample = TALEPretrainSample(
        **_legacy_collate(_flat_pair_rows(dm, dm.train_ds))
    )

    model = TaleTrainingFramework(
        tokenizer=tokenizer,
        embedding_dim=8,
        forest_path=forest_path,
        mode="pretrain",
    )
    assert torch.equal(
        model.compute_loss(table_batch)[0], model.compute_loss(legacy_sample)[0]
    )

    model.zero_grad()
    model.compute_loss(table_batch)[0].backward()
    grads = {
        n: p.grad.clone()
        for n, p in model.tale_emb.named_parameters()
        if p.grad is not None
    }
    model.zero_grad()
    model.compute_loss(legacy_sample)[0].backward()
    for n, p in model.tale_emb.named_parameters():
        if p.grad is not None:
            assert torch.equal(grads[n], p.grad), n


def test_tale_pair_table_single_leaf_paths(tmp_path):
    # 单叶树：路径为空（Lmax=0），行仍然生成，pos_w/neg_w 批宽为 0
    tokenizer = _tale_test_tokenizer()
    encoded = tokenizer.encode_locseq(loc_seq=["a", "a", "a"], return_as="py")
    # 用编码后的序列与时间戳构建森林，保证 (poi, minute) 与 dm 侧编码对齐
    forest = SliceHuffmanForest([encoded], [[0, 60, 120]], slice_len=240, influ_len=0)
    path = tmp_path / "forest.npz"
    forest.save(path)

    seqs = [LocSeq.from_list(["a", "a", "a"], entity_id="u1", ts_seq=[0, 60, 120])]
    ds = LocSeqDataset.init_from_seqs(seqs)
    dm = TaleDataModule(tokenizer=tokenizer, forest_path=str(path), window_size=1)
    batch = dm.collate_function(ds)
    assert batch.pos_u.shape[0] == 1  # 唯一窗口中心，visit2slice 覆盖 minute 60
    assert batch.pos_w.shape == (1, 0)
    assert batch.neg_w.shape == (1, 0)

    model = TaleTrainingFramework(
        tokenizer=tokenizer,
        embedding_dim=8,
        forest_path=str(path),
        mode="pretrain",
    )
    assert torch.isfinite(model.compute_loss(batch)[0])


# ---------------------------------------------------------------------------
# GruLocPredictor (author-protocol downstream head)
# ---------------------------------------------------------------------------


def _gru_test_predictor(locseq_tokenizer, embedding_layer=None):
    from trajdl.algorithms.loc_pred.gru import GruLocPredictor

    return GruLocPredictor(
        embedding_layer=embedding_layer,
        embedding_dim=8,
        hidden_size=8,
        tokenizer=locseq_tokenizer,
        dropout=0.0,
    )


def test_gru_loc_predictor_forward_shape(locseq_tokenizer):
    emb = SimpleEmbedding(locseq_tokenizer, 8)
    predictor = _gru_test_predictor(locseq_tokenizer, embedding_layer=emb).eval()

    v = len(locseq_tokenizer)
    full_seq = torch.LongTensor([[1, 2, 3, 0], [1, 2, 3, 4]])
    valid_len = torch.LongTensor([3, 4])
    ts_src = torch.zeros(2, 4, dtype=torch.long)

    logits = predictor(full_seq, valid_len, 1, ts_src)
    assert logits.shape == (2, 1, v)


def test_gru_loc_predictor_packing_ignores_padding(locseq_tokenizer):
    # Padded batch rows must give the same outputs as the unpadded sequences.
    emb = SimpleEmbedding(locseq_tokenizer, 8)
    predictor = _gru_test_predictor(locseq_tokenizer, embedding_layer=emb).eval()

    with torch.no_grad():
        long_row = torch.LongTensor([[1, 2, 3, 4]])
        short_row = torch.LongTensor([[1, 2, 3, 0]])
        padded = torch.LongTensor([[1, 2, 3, 4], [1, 2, 3, 0]])
        ts = torch.zeros(2, 4, dtype=torch.long)

        batch_logits = predictor(padded, torch.LongTensor([4, 3]), 1, ts)
        long_logits = predictor(long_row, torch.LongTensor([4]), 1, ts[:1])
        short_logits = predictor(short_row, torch.LongTensor([3]), 1, ts[:1])

    assert torch.allclose(batch_logits[0], long_logits[0], atol=1e-6)
    assert torch.allclose(batch_logits[1], short_logits[0], atol=1e-6)


def test_gru_loc_predictor_rejects_pre_len_ne_1(locseq_tokenizer):
    predictor = _gru_test_predictor(locseq_tokenizer)
    with pytest.raises(ValueError, match="pre_len"):
        predictor(
            torch.LongTensor([[1, 2, 3]]),
            torch.LongTensor([3]),
            2,
            torch.zeros(1, 3, dtype=torch.long),
        )


def test_gru_loc_predictor_preserves_embedding_weights(locseq_tokenizer):
    # The author's weight_init never touches the pretrained embedding.
    emb = SimpleEmbedding(locseq_tokenizer, 8)
    with torch.no_grad():
        emb.embedding.weight.fill_(0.25)
    _gru_test_predictor(locseq_tokenizer, embedding_layer=emb)
    assert torch.all(emb.embedding.weight == 0.25)


def test_tale_framework_freeze_embedding(tale_forest_path, locseq_tokenizer):
    common = dict(
        tokenizer=locseq_tokenizer,
        embedding_dim=8,
        forest_path=tale_forest_path,
        mode="train",
    )
    unfrozen = TaleTrainingFramework(predictor=_DummyPredictor(), **common)
    assert unfrozen.tale_emb.token_emb.embedding.weight.requires_grad

    frozen = TaleTrainingFramework(
        predictor=_DummyPredictor(), freeze_embedding=True, **common
    )
    assert not frozen.tale_emb.token_emb.embedding.weight.requires_grad
    # train 模式不加载 forest，预训练专用的 inner_emb/slot_emb 不存在
    assert not hasattr(frozen.tale_emb, "inner_emb")
    assert not hasattr(frozen.tale_emb, "slot_emb")


def test_tale_framework_freeze_predictor_own_embedding(
    tale_forest_path, locseq_tokenizer
):
    # ns/hs 基线路径：predictor 自带独立嵌入层（非 tale_emb），
    # freeze_embedding 必须一并冻结它（作者协议"下游只训预测头"语义）
    from trajdl.algorithms.loc_pred.gru import GruLocPredictor

    def _build(freeze):
        emb = SimpleEmbedding(locseq_tokenizer, 8)
        predictor = GruLocPredictor(
            embedding_layer=emb,
            embedding_dim=8,
            hidden_size=8,
            tokenizer=locseq_tokenizer,
            dropout=0.0,
        )
        return TaleTrainingFramework(
            tokenizer=locseq_tokenizer,
            embedding_dim=8,
            forest_path=tale_forest_path,
            mode="train",
            predictor=predictor,
            freeze_embedding=freeze,
        )

    unfrozen = _build(freeze=False)
    assert unfrozen.predictor.embedding_layer.embedding.weight.requires_grad

    frozen = _build(freeze=True)
    assert not frozen.predictor.embedding_layer.embedding.weight.requires_grad
    assert not frozen.tale_emb.token_emb.embedding.weight.requires_grad


# ---------------------------------------------------------------------------
# Rust 森林 vs Python oracle（SliceHuffmanForestReference）等价性
# ---------------------------------------------------------------------------


def _assert_forests_equal(ref, new):
    assert new.num_slots == ref.num_slots
    assert new.num_inner_nodes == ref.num_inner_nodes
    assert new.visit2slice == ref.visit2slice
    assert new.visit2prop == ref.visit2prop
    assert new.slice2offset == ref.slice2offset
    for slot, tree in ref.slice2tree.items():
        view = new.slice2tree[slot]
        assert view.id2pos == tree.id2pos
        assert view.id2neg == tree.id2neg
    for poi, minute in ref.visit2slice:
        assert _lookup_as_lists(new.lookup(poi, minute)) == ref.lookup(poi, minute)


def test_forest_rust_matches_reference_random():
    rng = np.random.default_rng(1234)
    for influ_len in (0, 7):
        sentences = [
            rng.integers(0, 12, size=int(rng.integers(3, 30))).tolist()
            for _ in range(40)
        ]
        # 高频打平：小词表 + 小时间跨度， Counter 频次大量相同
        timestamps = [
            rng.integers(0, 4 * 86400, size=len(s)).tolist() for s in sentences
        ]
        ref = SliceHuffmanForestReference(
            sentences, timestamps, slice_len=240, influ_len=influ_len
        )
        new = SliceHuffmanForest(
            sentences, timestamps, slice_len=240, influ_len=influ_len
        )
        _assert_forests_equal(ref, new)

        # gen_path_pairs：训练句 + 含未覆盖 (poi, minute) 的 held-out 句
        heldout = [
            [11, 5, 7, 3, 9, 1],
            [0, 2, 4, 6, 8, 10, 1, 3],
        ]
        heldout_ts = [4 * 86400 + i * 100 for i in range(len(heldout[0]))]
        heldout_ts2 = [4 * 86400 + 500 + i * 100 for i in range(len(heldout[1]))]
        for window_size in (1, 2):
            for indi_context in (False, True):
                assert [
                    _pair_row_as_lists(r)
                    for r in new.gen_path_pairs(
                        heldout,
                        [heldout_ts, heldout_ts2],
                        window_size,
                        indi_context,
                        skip_missing=True,
                    )
                ] == ref.gen_path_pairs(
                    heldout,
                    [heldout_ts, heldout_ts2],
                    window_size,
                    indi_context,
                    skip_missing=True,
                )


def test_forest_rust_matches_reference_corner():
    # 空语料 / 单叶树
    for sentences, timestamps in [([], []), ([[5]], [[12345]])]:
        ref = SliceHuffmanForestReference(
            sentences, timestamps, slice_len=240, influ_len=0
        )
        new = SliceHuffmanForest(sentences, timestamps, slice_len=240, influ_len=0)
        _assert_forests_equal(ref, new)
        assert (
            new.gen_path_pairs([[5] * 8], [[0] * 8], 2, False, skip_missing=True) == []
        )


def test_forest_save_load_roundtrip_arrays(tmp_path):
    # save() 容器只携带数组（无逐节点对象），load() 往返后行为一致
    sentences = [[1, 2, 1, 3], [2, 2, 0, 4, 1]]
    timestamps = [[0, 3600, 7200, 9000], [100, 3700, 7300, 11000, 15000]]
    forest = SliceHuffmanForest(sentences, timestamps, slice_len=240, influ_len=0)
    path = tmp_path / "forest.npz"
    forest.save(path)
    with open(path, "rb") as f:
        assert f.read(4) == b"PK\x03\x04"  # 开放 zip 容器，非 pickle
    restored = SliceHuffmanForest.load(path)
    # 状态面 introspection：只允许 int 标量与一维 numpy 数组（无逐节点对象）
    state = vars(restored)
    assert state, "restored forest must carry the flat state members"
    for name, value in state.items():
        if isinstance(value, int):
            continue
        assert isinstance(value, np.ndarray), name
        assert value.ndim == 1, name
        assert value.dtype in (np.dtype("int64"), np.dtype("float64")), name
    assert _lookup_as_lists(restored.lookup(1, 0)) == _lookup_as_lists(
        forest.lookup(1, 0)
    )
    assert [
        _pair_row_as_lists(r)
        for r in restored.gen_path_pairs(sentences, timestamps, 1, False)
    ] == (
        [
            _pair_row_as_lists(r)
            for r in forest.gen_path_pairs(sentences, timestamps, 1, False)
        ]
    )


# ---------------------------------------------------------------------------
# Forest persistence: open npz container, equivalence gates, pickle refusal
# ---------------------------------------------------------------------------

_PERSIST_SENTENCES = [[1, 2, 1, 3, 2], [2, 2, 0, 4, 1, 3]]
_PERSIST_TIMESTAMPS = [
    [0, 3600, 7200, 9000, 4000],
    [100, 3700, 7300, 11000, 15000, 16000],
]


def test_forest_container_matches_frozen_manifest(tmp_path):
    # 容器契约：成员集合 = format/schema_version + 3 标量 + 12 CSR 数组，
    # dtype/ndim 与 manifest 一致，且 np.load(allow_pickle=False) 可读
    from trajdl.algorithms.embeddings.tale import (
        FOREST_ARRAY_MEMBERS,
        FOREST_FORMAT,
        FOREST_SCALAR_MEMBERS,
        FOREST_SCHEMA_VERSION,
    )

    forest = SliceHuffmanForest(
        _PERSIST_SENTENCES, _PERSIST_TIMESTAMPS, slice_len=240, influ_len=0
    )
    path = tmp_path / "forest.npz"
    forest.save(path)
    with np.load(path, allow_pickle=False) as archive:
        expected = {"format", "schema_version", *FOREST_SCALAR_MEMBERS}
        expected.update(FOREST_ARRAY_MEMBERS)
        assert set(archive.files) == expected
        assert str(archive["format"][()]) == FOREST_FORMAT
        assert str(archive["schema_version"][()]) == FOREST_SCHEMA_VERSION
        for name in FOREST_SCALAR_MEMBERS:
            assert archive[name].ndim == 0, name
            assert archive[name].dtype.kind in "iu", name
        for name, (dtype, ndim) in FOREST_ARRAY_MEMBERS.items():
            assert archive[name].dtype == np.dtype(dtype), name
            assert archive[name].ndim == ndim, name


def test_forest_save_load_matches_reference_parity_oracle(tmp_path):
    # 等价闸门前半：save→load 复原的森林相对纯 Python parity oracle
    # 的每槽 code/path 表逐位一致（_assert_forests_equal）
    ref = SliceHuffmanForestReference(
        _PERSIST_SENTENCES, _PERSIST_TIMESTAMPS, slice_len=240, influ_len=0
    )
    forest = SliceHuffmanForest(
        _PERSIST_SENTENCES, _PERSIST_TIMESTAMPS, slice_len=240, influ_len=0
    )
    path = tmp_path / "forest.npz"
    forest.save(path)
    loaded = SliceHuffmanForest.load(path)
    _assert_forests_equal(ref, loaded)
    assert loaded.max_pos_path_width() == forest.max_pos_path_width()
    assert loaded.max_neg_path_width() == forest.max_neg_path_width()


def test_forest_load_loss_grad_equivalence_pickle_vs_npz(tmp_path):
    # 等价闸门后半：同一森林经旧 pickle 与新 npz 两条加载路径后，
    # 一个 pretrain step 的 loss 与全部梯度 torch.equal（seeded, CPU）
    tokenizer = _tale_test_tokenizer()
    encoded = tokenizer.encode_locseq(loc_seq=["a", "b", "c", "a"], return_as="py")
    ts = [0, 3600, 7200, 10800]
    forest = SliceHuffmanForest([encoded], [ts], slice_len=240, influ_len=0)
    pkl_path = tmp_path / "forest_legacy.pkl"
    with open(pkl_path, "wb") as f:
        pickle.dump(forest, f)
    npz_path = tmp_path / "forest.npz"
    forest.save(npz_path)
    with pytest.warns(DeprecationWarning):
        old_forest = SliceHuffmanForest.load(pkl_path, allow_legacy_pickle_forest=True)
    new_forest = SliceHuffmanForest.load(npz_path)

    batch = {
        "pos_u": torch.LongTensor([[1, 1]]),
        "pos_w": torch.LongTensor([[1]]),
        "neg_w": torch.LongTensor([[0]]),
        "pos_s": torch.LongTensor([0]),
        "prob": torch.tensor([1.0]),
    }

    def run_step(fst):
        torch.manual_seed(42)  # 同一森林 → 同形状 → 两条路径共享 RNG 流
        emb = TaleEmbedding(tokenizer, embedding_dim=8, forest=fst)
        loss = emb.compute_pretrain_loss(batch)
        loss.backward()
        grads = {
            name: param.grad.clone()
            for name, param in emb.named_parameters()
            if param.grad is not None
        }
        return loss, grads

    loss_old, grads_old = run_step(old_forest)
    loss_new, grads_new = run_step(new_forest)
    assert torch.equal(loss_old, loss_new)
    assert grads_old
    assert set(grads_old) == set(grads_new)
    for name in grads_old:
        assert torch.equal(grads_old[name], grads_new[name]), name


def test_forest_load_refuses_legacy_pickle_by_default(tmp_path):
    forest = SliceHuffmanForest(
        _PERSIST_SENTENCES, _PERSIST_TIMESTAMPS, slice_len=240, influ_len=0
    )
    path = tmp_path / "forest.pkl"
    with open(path, "wb") as f:
        pickle.dump(forest, f)
    with pytest.raises(ValueError, match="allow_legacy_pickle_forest"):
        SliceHuffmanForest.load(path)
    with pytest.raises(ValueError, match="arbitrary code"):
        SliceHuffmanForest.load(path)
    # 拒读消息点名 RCE 风险
    with pytest.raises(ValueError, match="remote code execution"):
        SliceHuffmanForest.load(path)


def test_forest_load_legacy_opt_in_warns_and_type_checks(tmp_path):
    forest = SliceHuffmanForest(
        _PERSIST_SENTENCES, _PERSIST_TIMESTAMPS, slice_len=240, influ_len=0
    )
    path = tmp_path / "forest.pkl"
    with open(path, "wb") as f:
        pickle.dump(forest, f)
    with pytest.warns(DeprecationWarning):
        restored = SliceHuffmanForest.load(path, allow_legacy_pickle_forest=True)
    ref = SliceHuffmanForestReference(
        _PERSIST_SENTENCES, _PERSIST_TIMESTAMPS, slice_len=240, influ_len=0
    )
    _assert_forests_equal(ref, restored)

    bogus = tmp_path / "not_a_forest.pkl"
    with open(bogus, "wb") as f:
        pickle.dump({"not": "a forest"}, f)
    with pytest.raises(ValueError, match="does not hold"):
        SliceHuffmanForest.load(bogus, allow_legacy_pickle_forest=True)


def test_forest_load_npz_manifest_deviations_rejected(tmp_path):
    forest = SliceHuffmanForest(
        _PERSIST_SENTENCES, _PERSIST_TIMESTAMPS, slice_len=240, influ_len=0
    )
    src = tmp_path / "forest.npz"
    forest.save(src)
    with np.load(src, allow_pickle=False) as archive:
        members = {name: archive[name] for name in archive.files}

    # 缺成员
    dropped = dict(members)
    dropped.pop("pos_flat")
    path = tmp_path / "missing.npz"
    with open(path, "wb") as f:
        np.savez(f, **dropped)
    with pytest.raises(ValueError, match="deviate from the manifest"):
        SliceHuffmanForest.load(path)

    # 多成员
    extra = dict(members)
    extra["surprise"] = np.zeros(1, dtype=np.int64)
    path = tmp_path / "extra.npz"
    with open(path, "wb") as f:
        np.savez(f, **extra)
    with pytest.raises(ValueError, match="deviate from the manifest"):
        SliceHuffmanForest.load(path)

    # dtype 偏离 manifest（int64 → float64）
    retyped = dict(members)
    retyped["pos_flat"] = retyped["pos_flat"].astype(np.float64)
    path = tmp_path / "retyped.npz"
    with open(path, "wb") as f:
        np.savez(f, **retyped)
    with pytest.raises(ValueError, match="pos_flat"):
        SliceHuffmanForest.load(path)

    # 外来 format 标记
    foreign = dict(members)
    foreign["format"] = np.array("some_other_forest")
    path = tmp_path / "foreign.npz"
    with open(path, "wb") as f:
        np.savez(f, **foreign)
    with pytest.raises(ValueError, match="format tag"):
        SliceHuffmanForest.load(path)

    # 未来 schema 版本
    future = dict(members)
    future["schema_version"] = np.array("99")
    path = tmp_path / "future.npz"
    with open(path, "wb") as f:
        np.savez(f, **future)
    with pytest.raises(ValueError, match="schema version"):
        SliceHuffmanForest.load(path)


def test_tale_data_module_refuses_legacy_pickle_forest(tmp_path):
    tokenizer = _tale_test_tokenizer()
    forest = SliceHuffmanForest([[1]], [[0]], slice_len=240, influ_len=0)
    path = tmp_path / "forest.pkl"
    with open(path, "wb") as f:
        pickle.dump(forest, f)
    with pytest.raises(ValueError, match="allow_legacy_pickle_forest"):
        TaleDataModule(tokenizer=tokenizer, forest_path=str(path))
    # dataclass 信任字段放行（带 DeprecationWarning）
    with pytest.warns(DeprecationWarning):
        dm = TaleDataModule(
            tokenizer=tokenizer,
            forest_path=str(path),
            allow_legacy_pickle_forest=True,
        )
    assert dm.forest is not None


def test_tale_framework_refuses_legacy_pickle_forest(tmp_path, locseq_tokenizer):
    forest = SliceHuffmanForest(
        [[1, 2, 1]], [[0, 3600, 7200]], slice_len=240, influ_len=0
    )
    path = tmp_path / "forest.pkl"
    with open(path, "wb") as f:
        pickle.dump(forest, f)
    with pytest.raises(ValueError, match="allow_legacy_pickle_forest"):
        TaleTrainingFramework(
            tokenizer=locseq_tokenizer,
            embedding_dim=8,
            forest_path=str(path),
            mode="pretrain",
        )
