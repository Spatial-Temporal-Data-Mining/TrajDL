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

"""DeepMove 单元测试。

模型与 baseline 的逐位对齐由 ``py_tests/algorithms/parity/`` 的 L1 fixtures
保证；本文件只测 TrajDL 实现自身的行为（形状、向量化参考实现、协议组装、
框架步骤）。
"""

from pathlib import Path

import lightning
import numpy as np
import pandas as pd
import pytest
import torch
import torch.nn.functional as F
from lightning.pytorch.callbacks import ModelCheckpoint
from lightning.pytorch.loggers import CSVLogger
from trajdl import LocSeq
from trajdl.algorithms.deepmove import (
    DeepMoveAttention,
    DeepMoveTrainingFramework,
    TrajPreAttnAvgLongUser,
    TrajPreLocalAttnLong,
    TrajPreSimple,
    markov,
)
from trajdl.common.samples import DeepMoveSample
from trajdl.datasets import LocSeqDataset
from trajdl.datasets.modules.deepmove import DeepMoveDataModule
from trajdl.tokenizers import LocSeqTokenizer

# ---------------------------------------------------------------------------
# helpers
# ---------------------------------------------------------------------------

COMMON = dict(
    loc_size=20,
    tim_size=48,
    loc_emb_size=8,
    tim_emb_size=4,
    hidden_size=16,
    rnn_type="LSTM",
    dropout_p=0.0,
)

PAD = 0
B, T = 4, 5
HIST_LENS = (5, 6, 7, 8)


def _make_batch(long_history: bool, seed: int = 0) -> DeepMoveSample:
    """可 padding 的合成批：history 长度不一 + 会话定长，含重复 tim48 组。"""
    rng = np.random.RandomState(seed)
    L = max(HIST_LENS) + T if long_history else T
    src = np.full((B, L), PAD, dtype=np.int64)
    src_tim = np.zeros((B, L), dtype=np.int64)
    src_mask = np.zeros((B, L), dtype=bool)
    for i, hl in enumerate(HIST_LENS):
        sess_start = hl if long_history else 0
        n = hl + T if long_history else T
        if long_history:
            src[i, :hl] = rng.randint(1, 20, size=hl)
        src[i, sess_start : sess_start + T] = rng.randint(1, 20, size=T)
        src_tim[i, :n] = rng.randint(0, 48, size=n)
        src_mask[i, :n] = True

    if long_history:
        Hh = max(HIST_LENS)
        hist_loc = np.full((B, Hh), PAD, dtype=np.int64)
        hist_tim = np.zeros((B, Hh), dtype=np.int64)
        hist_mask = np.zeros((B, Hh), dtype=bool)
        groups, group_starts = [], []
        G = 0
        for i, hl in enumerate(HIST_LENS):
            hist_loc[i, :hl] = src[i, :hl]
            hist_mask[i, :hl] = True
            ft = src_tim[i, :hl].copy()
            ft[1:3] = ft[0]  # 强制相邻同 tim48 → mean-pool 组
            src_tim[i, :hl] = ft  # src 的 history 段与 hist 字段保持一致
            hist_tim[i, :hl] = ft
            new_g = np.ones(hl, dtype=bool)
            new_g[1:] = ft[1:] != ft[:-1]
            groups.append(np.cumsum(new_g) - 1)
            starts = np.flatnonzero(new_g)
            group_starts.append(starts)
            G = max(G, len(starts))
        hist_group = np.zeros((B, Hh), dtype=np.int64)
        hist_group_len = np.zeros((B, G), dtype=np.int64)
        hist_group_mask = np.zeros((B, G), dtype=bool)
        hist_tim_group = np.zeros((B, G), dtype=np.int64)
        for i, hl in enumerate(HIST_LENS):
            starts = group_starts[i]
            hist_group[i, :hl] = groups[i]
            hist_group_len[i, : len(starts)] = np.bincount(groups[i])
            hist_group_mask[i, : len(starts)] = True
            hist_tim_group[i, : len(starts)] = hist_tim[i, :hl][starts]
    else:
        Hh = G = 1
        hist_loc = np.zeros((B, Hh), dtype=np.int64)
        hist_tim = np.zeros((B, Hh), dtype=np.int64)
        hist_mask = np.zeros((B, Hh), dtype=bool)
        hist_group = np.zeros((B, Hh), dtype=np.int64)
        hist_group_len = np.zeros((B, G), dtype=np.int64)
        hist_group_mask = np.zeros((B, G), dtype=bool)
        hist_tim_group = np.zeros((B, G), dtype=np.int64)

    return DeepMoveSample(
        src=torch.from_numpy(src),
        src_tim=torch.from_numpy(src_tim),
        src_mask=torch.from_numpy(src_mask),
        src_hist_len=torch.tensor([hl if long_history else 0 for hl in HIST_LENS]),
        target=torch.from_numpy(rng.randint(1, 20, size=(B, T)).astype(np.int64)),
        target_mask=torch.ones(B, T, dtype=torch.bool),
        hist_loc=torch.from_numpy(hist_loc),
        hist_mask=torch.from_numpy(hist_mask),
        hist_group=torch.from_numpy(hist_group),
        hist_group_len=torch.from_numpy(hist_group_len),
        hist_group_mask=torch.from_numpy(hist_group_mask),
        hist_tim_group=torch.from_numpy(hist_tim_group),
        uid=torch.arange(B),
    )


# ---------------------------------------------------------------------------
# samples
# ---------------------------------------------------------------------------


def test_deepmove_sample_to_device():
    s = _make_batch(long_history=True)
    moved = s.to(torch.device("cpu"))
    assert isinstance(moved, DeepMoveSample)
    assert torch.equal(moved.src, s.src)
    assert moved.batch_size == s.batch_size


# ---------------------------------------------------------------------------
# models
# ---------------------------------------------------------------------------


@pytest.mark.parametrize(
    "factory,long_history",
    [
        (lambda: TrajPreSimple(**COMMON), False),
        (
            lambda: TrajPreAttnAvgLongUser(
                uid_size=5, uid_emb_size=4, attn_type="dot", **COMMON
            ),
            True,
        ),
        (
            lambda: TrajPreAttnAvgLongUser(
                uid_size=5, uid_emb_size=4, attn_type="general", **COMMON
            ),
            True,
        ),
        (
            lambda: TrajPreAttnAvgLongUser(
                uid_size=5, uid_emb_size=4, attn_type="concat", **COMMON
            ),
            True,
        ),
        (lambda: TrajPreLocalAttnLong(attn_type="dot", **COMMON), True),
        (lambda: TrajPreLocalAttnLong(attn_type="concat", **COMMON), True),
    ],
)
def test_model_forward_backward(factory, long_history):
    torch.manual_seed(0)
    model = factory()
    s = _make_batch(long_history, seed=1)
    out = model(s)
    assert out.shape == (B, T, COMMON["loc_size"])
    assert torch.isfinite(out).all()
    nll = F.nll_loss(
        out.reshape(-1, out.size(-1)),
        s.target.reshape(-1),
        ignore_index=PAD,
        reduction="none",
    ).view(B, T)
    loss = (nll * s.target_mask).sum(1).mean()
    loss.backward()
    assert torch.isfinite(loss)


def test_attention_vectorized_matches_loop():
    """向量化 attention ≡ 作者双层循环参考（含 -inf mask 语义）。"""
    for method in ("dot", "general", "concat"):
        torch.manual_seed(3)
        attn = DeepMoveAttention(method, hidden_size=8)
        Tq, Tk = 4, 7
        query = torch.randn(1, Tq, 8)
        key = torch.randn(1, Tk, 8)
        mask = torch.ones(1, Tk, dtype=torch.bool)
        mask[0, -2:] = False

        energies = torch.zeros(Tq, Tk)
        for i in range(Tq):
            for j in range(Tk):
                q, k = query[0, i], key[0, j]
                if method == "dot":
                    e = q @ k
                elif method == "general":
                    e = q @ (attn.attn(k))
                else:
                    e = attn.other @ attn.attn(torch.cat((q, k)))
                energies[i, j] = e
        energies = energies.masked_fill(~mask[0], float("-inf"))
        expected = F.softmax(energies, dim=-1)

        got = attn(query, key, mask)
        assert torch.allclose(got[0], expected, atol=1e-6), method
        # masked 位置权重为 0，整行归一
        assert torch.all(got[0][:, -2:] == 0)
        assert torch.allclose(got[0].sum(-1), torch.ones(Tq), atol=1e-6)


def test_attention_rejects_unknown_method():
    with pytest.raises(ValueError, match="attn method"):
        DeepMoveAttention("baddot", hidden_size=8)


def test_pool_history_matches_loop():
    """scatter mean-pool ≡ 逐组循环（loc 组内均值、tim 取组首记录）。"""
    torch.manual_seed(5)
    model = TrajPreAttnAvgLongUser(
        uid_size=5, uid_emb_size=4, attn_type="dot", **COMMON
    )
    s = _make_batch(long_history=True, seed=2)
    pooled = model._pool_history(s)  # (B, G, hidden)

    Hh = s.hist_loc.size(1)
    G = s.hist_group_len.size(1)
    expected = torch.zeros(B, G, COMMON["hidden_size"])
    for i in range(B):
        rows = []
        for j in range(Hh):
            if s.hist_mask[i, j]:
                g = int(s.hist_group[i, j])
                # DeepMoveSample 不携带逐记录 hist_tim；组首 tim 即该记录所属组的 tim
                rows.append((int(s.hist_loc[i, j]), int(s.hist_tim_group[i, g])))
        # 重放组边界（与 _make_batch 的构造一致：按顺序相邻同 tim48）
        g = 0
        bucket = []
        for idx, (loc, tim) in enumerate(rows):
            if idx > 0 and tim != rows[idx - 1][1]:
                g += 1
            bucket.append(g)
        for gg in range(G):
            members = [rows[k] for k in range(len(rows)) if bucket[k] == gg]
            if not members:
                continue  # 该行不存在第 gg 组（批内 padding）
            emb = model.emb_loc(torch.tensor([m[0] for m in members], dtype=torch.long))
            mean = emb.mean(dim=0)
            tim_first = model.emb_tim(torch.tensor([members[0][1]], dtype=torch.long))[
                0
            ]
            expected[i, gg] = torch.tanh(model.fc_attn(torch.cat((mean, tim_first))))
    valid = s.hist_group_mask
    assert torch.allclose(pooled[valid], expected[valid], atol=1e-6)


def test_markov_hand_computed():
    train = {
        0: [[1, 2], [2, 3], [2, 3], [3, 4]],
        1: [[1, 2], [1, 2], [1, 3]],
    }
    test = {0: [[1, 2], [2, 3]], 1: [[1, 2], [1, 3]]}
    avg, user_acc = markov(train, test, seed=1)
    # 转移 argmax 均不落在 topk 末列（无随机化），结果可手算
    assert user_acc == {0: pytest.approx(1.0), 1: pytest.approx(0.5)}
    assert avg == pytest.approx(0.75)


def test_markov_deterministic_with_seed():
    train = {0: [[1, 2], [2, 3]]}
    test = {0: [[1, 2], [2, 3]]}
    _, acc1 = markov(train, test, seed=1)
    _, acc2 = markov(train, test, seed=1)
    assert acc1 == acc2


# ---------------------------------------------------------------------------
# data module
# ---------------------------------------------------------------------------

# 2 users；行 = 会话。u0: train 3 行(0-2) / test 2 行(3-4)；u1: train 2 行(5-6) /
# test 1 行(7)。tim48 含重复（触发 mean-pool 组）且整体不按时间有序。
SESSION_ROWS = [
    # (user, locs, tim48)
    ("u0", ["a", "b", "c", "d"], [3, 3, 3, 7]),
    ("u0", ["e", "f", "g"], [7, 12, 12]),
    ("u0", ["h", "i"], [1, 2]),
    ("u0", ["j", "k"], [9, 9]),
    ("u0", ["l", "m", "n"], [5, 6, 6]),
    ("u1", ["a", "c", "e"], [4, 4, 10]),
    ("u1", ["b", "d"], [2, 30]),
    ("u1", ["f", "g", "h"], [11, 12, 13]),
]


def _write_deepmove_data(tmp_path):
    train_rows = [r for i, r in enumerate(SESSION_ROWS) if i in (0, 1, 2, 5, 6)]
    test_rows = [r for i, r in enumerate(SESSION_ROWS) if i in (3, 4, 7)]

    def _emit(name, rows):
        seqs = [
            LocSeq.from_list(
                seq=locs,
                ts_seq=[i * 100 + t for i, t in enumerate(tim48)],
            )
            for _, locs, tim48 in rows
        ]
        LocSeqDataset.init_from_seqs(seqs).save(str(tmp_path / name))
        pd.DataFrame({"user_id": [u for u, _, _ in rows]}).to_parquet(
            tmp_path / f"{name}_meta.parquet", index=False
        )

    _emit("train_ds", train_rows)
    _emit("test_ds", test_rows)

    tokenizer = LocSeqTokenizer.fit(
        splits=[
            [locs for _, locs, _ in train_rows],
            [locs for _, locs, _ in test_rows],
        ],
        min_count=0,
    )
    return tokenizer


def _make_dm(tmp_path, tokenizer, model_mode="attn_avg_long_user", **kwargs):
    return DeepMoveDataModule(
        tokenizer=tokenizer,
        train_ds_path=str(tmp_path / "train_ds"),
        test_ds_path=str(tmp_path / "test_ds"),
        train_batch_size=2,
        val_batch_size=2,
        num_cpus=0,
        model_mode=model_mode,
        **kwargs,
    )


def _ids(locs, tokenizer):
    return [tokenizer.token_to_id(x) for x in locs]


def test_dm_index_attn_modes(tmp_path):
    tokenizer = _write_deepmove_data(tmp_path)
    dm = _make_dm(tmp_path, tokenizer)
    dm.setup("fit")

    # train：每用户跳过 c=0 → (3-1)+(2-1)=3（行号按各自 split 文件重编号；
    # 元组 = (sess_rows, hist_train_rows, hist_own_rows, uid)）
    assert dm._train_index == [
        ((1,), (), (0,), 0),
        ((2,), (), (0, 1), 0),
        ((4,), (), (3,), 1),
    ]
    # test：全部会话，history = 全部 train 行 + 之前的 test 行
    assert dm._test_index == [
        ((0,), (0, 1, 2), (), 0),
        ((1,), (0, 1, 2), (0,), 0),
        ((2,), (3, 4), (), 1),
    ]
    assert dm.uid_size == 2


def test_dm_sample_assembly_and_grouping(tmp_path):
    tokenizer = _write_deepmove_data(tmp_path)
    dm = _make_dm(tmp_path, tokenizer)
    dm.setup("fit")

    # train 第 1 个样本：sess = s_b[:-1]，hist = s_a 展平（tim48 [3,3,3,7]）
    s = dm._train_sample_ds[0]
    assert s["sess_loc"].tolist() == _ids(["e", "f"], tokenizer)
    assert s["target"].tolist() == _ids(["f", "g"], tokenizer)
    assert s["hist_tim"].tolist() == [3, 3, 3, 7]
    assert s["hist_loc"].tolist() == _ids(["a", "b", "c", "d"], tokenizer)
    # 组：[3,3,3]→组0，[7]→组1（组字段由 collate 前的 _pad_grouped_history 生成）
    dm._pad_grouped_history(s)
    assert s["hist_group"].tolist() == [0, 0, 0, 1]
    assert s["hist_group_len"].tolist() == [3, 1]
    assert s["hist_tim_group"].tolist() == [3, 7]

    # train 第 2 个样本：hist = s_a+s_b 展平；末 run（12,12）只计首记录
    # （作者 history_count 缺少末次 flush）→ 尾部记录落入 dummy 组
    s = dm._train_sample_ds[1]
    assert s["hist_tim"].tolist() == [3, 3, 3, 7, 7, 12, 12]
    dm._pad_grouped_history(s)
    assert s["hist_group"].tolist() == [0, 0, 0, 1, 1, 2, 3]
    assert s["hist_group_len"].tolist() == [3, 2, 1, 0]
    assert s["hist_tim_group"].tolist() == [3, 7, 12, 0]

    # test 第 2 个样本：hist = train 全部 + 前一个 test（s_a..s_d）
    s = dm._test_sample_ds[1]
    assert s["hist_tim"].tolist() == [3, 3, 3, 7, 7, 12, 12, 1, 2, 9, 9]
    assert s["sess_loc"].tolist() == _ids(["l", "m"], tokenizer)
    assert s["target"].tolist() == _ids(["m", "n"], tokenizer)


def test_dm_collate_right_padding(tmp_path):
    tokenizer = _write_deepmove_data(tmp_path)
    dm = _make_dm(tmp_path, tokenizer)
    dm.setup("fit")

    samples = [dm._train_sample_ds[0], dm._train_sample_ds[1]]
    batch = dm.collate_function(samples)
    assert isinstance(batch, DeepMoveSample)
    assert batch.batch_size == 2

    # 样本0: hist 4 + sess 2 = 6；样本1: hist 7 + sess 1 = 8 → L = 8
    assert batch.src.shape == (2, 8)
    assert batch.src_mask.sum(1).tolist() == [6, 8]
    assert batch.src_hist_len.tolist() == [4, 7]
    # 右 padding：样本0 第 7 列为 pad
    assert batch.src[0, -1].item() == tokenizer.pad
    assert not batch.src_mask[0, -1].item()
    # target：sess locs[1:]，样本1 只有 1 个 target → 右 padding
    assert batch.target.shape == (2, 2)
    assert batch.target_mask[:, 0].all()
    assert not batch.target_mask[1, 1].item()
    assert batch.target[1, 1].item() == tokenizer.pad

    # hist 组字段的批内 padding：G = 4（样本1 末 run 不 flush → dummy 组）
    assert batch.hist_group_len.shape == (2, 4)
    assert batch.hist_group_len[0].tolist() == [3, 1, 0, 0]
    assert batch.hist_group_len[1].tolist() == [3, 2, 1, 0]
    assert batch.hist_group_mask[0].tolist() == [True, True, False, False]
    assert batch.hist_group_mask[1].tolist() == [True, True, True, False]
    assert batch.hist_tim_group[1].tolist() == [3, 7, 12, 0]


def test_dm_simple_mode(tmp_path):
    tokenizer = _write_deepmove_data(tmp_path)
    dm = _make_dm(tmp_path, tokenizer, model_mode="simple")
    dm.setup("fit")

    # train 同样跳过 c=0
    assert len(dm._train_index) == 3
    s = dm._train_sample_ds[0]
    assert s["hist_loc"].size == 0
    batch = dm.collate_function([dm._train_sample_ds[i] for i in range(2)])
    assert batch.src_hist_len.tolist() == [0, 0]
    assert batch.src.shape[1] == max(
        dm._train_sample_ds[i]["sess_loc"].size for i in range(2)
    )


def test_dm_simple_long_mode(tmp_path):
    tokenizer = _write_deepmove_data(tmp_path)
    dm = _make_dm(tmp_path, tokenizer, model_mode="simple_long")
    dm.setup("fit")

    # 每用户整个 split 拼成单流单样本
    assert dm._train_index == [((0, 1, 2), (), (), 0), ((3, 4), (), (), 1)]
    assert dm._test_index == [((0, 1), (), (), 0), ((2,), (), (), 1)]
    s = dm._train_sample_ds[0]
    # u0 train 3 会话共 4+3+2=9 个点 → src 8、target 8
    assert s["sess_loc"].size == 8
    assert s["target"].size == 8
    assert s["hist_loc"].size == 0


def test_dm_dataloaders(tmp_path):
    tokenizer = _write_deepmove_data(tmp_path)
    dm = _make_dm(tmp_path, tokenizer)
    dm.setup("fit")

    train_batches = list(dm.train_dataloader())
    assert all(isinstance(b, DeepMoveSample) for b in train_batches)
    assert sum(b.batch_size for b in train_batches) == 3

    val_batches = list(dm.val_dataloader())
    test_batches = list(dm.test_dataloader())
    assert len(val_batches) == len(test_batches) == 2


def test_dm_unknown_model_mode(tmp_path):
    tokenizer = _write_deepmove_data(tmp_path)
    with pytest.raises(ValueError, match="model_mode"):
        _make_dm(tmp_path, tokenizer, model_mode="unknown")


# ---------------------------------------------------------------------------
# framework
# ---------------------------------------------------------------------------


def _make_framework(tokenizer, model_mode="attn_avg_long_user"):
    fw = DeepMoveTrainingFramework(
        tokenizer=tokenizer,
        model_mode=model_mode,
        loc_emb_size=8,
        tim_emb_size=4,
        uid_emb_size=4,
        hidden_size=16,
        dropout_p=0.0,
    )
    fw.model = fw._build_model(uid_size=2)
    return fw


def test_framework_build_model_modes(tmp_path):
    tokenizer = _write_deepmove_data(tmp_path)
    for mode, cls in [
        ("simple", TrajPreSimple),
        ("simple_long", TrajPreSimple),
        ("attn_avg_long_user", TrajPreAttnAvgLongUser),
        ("attn_local_long", TrajPreLocalAttnLong),
    ]:
        fw = _make_framework(tokenizer, model_mode=mode)
        assert isinstance(fw.model, cls)
    with pytest.raises(ValueError, match="model_mode"):
        fw = _make_framework(tokenizer)
        fw.hparams["model_mode"] = "unknown"
        fw._build_model(uid_size=2)


def test_framework_per_session_loss():
    """每会话 NLL 均值 → 会话等权；pad 位置不参与。"""
    tokenizer = LocSeqTokenizer.fit(
        splits=[[LocSeq.from_list(["a", "b"], entity_id="u")]], min_count=0
    )
    fw = _make_framework(tokenizer)

    log_probs = F.log_softmax(
        torch.tensor(
            [
                [[-1.0, 0.0, 0.0, 0.0], [0.0, -1.0, 0.0, 0.0], [0.0, 0.0, -1.0, 0.0]],
                [[0.0, 0.0, 0.0, -1.0], [0.0, 0.0, -1.0, 0.0], [0.0, -1.0, 0.0, 0.0]],
            ]
        ),
        dim=-1,
    )
    target = torch.tensor([[1, 0, tokenizer.pad], [3, 2, 1]])
    target_mask = torch.tensor([[True, True, False], [True, True, True]])
    sample = DeepMoveSample(
        src=torch.zeros(2, 3, dtype=torch.long),
        src_tim=torch.zeros(2, 3, dtype=torch.long),
        src_mask=torch.ones(2, 3, dtype=torch.bool),
        src_hist_len=torch.zeros(2, dtype=torch.long),
        target=target,
        target_mask=target_mask,
        hist_loc=torch.zeros(2, 1, dtype=torch.long),
        hist_mask=torch.zeros(2, 1, dtype=torch.bool),
        hist_group=torch.zeros(2, 1, dtype=torch.long),
        hist_group_len=torch.zeros(2, 1, dtype=torch.long),
        hist_group_mask=torch.zeros(2, 1, dtype=torch.bool),
        hist_tim_group=torch.zeros(2, 1, dtype=torch.long),
        uid=torch.zeros(2, dtype=torch.long),
    )
    per_session = fw._per_session_loss(log_probs, sample)
    expected0 = (-log_probs[0, 0, 1] + -log_probs[0, 1, 0]) / 2
    expected1 = (-log_probs[1, 0, 3] + -log_probs[1, 1, 2] + -log_probs[1, 2, 1]) / 3
    assert per_session[0] == pytest.approx(expected0.item(), abs=1e-6)
    assert per_session[1] == pytest.approx(expected1.item(), abs=1e-6)


def test_framework_steps(tmp_path):
    tokenizer = _write_deepmove_data(tmp_path)
    dm = _make_dm(tmp_path, tokenizer)
    dm.setup("fit")
    fw = _make_framework(tokenizer)

    batch = dm.collate_function([dm._train_sample_ds[i] for i in range(2)])
    loss = fw.training_step(batch, batch_idx=0)
    assert loss.dim() == 0
    assert torch.isfinite(loss)
    loss.backward()

    val_batch = dm.collate_function([dm._test_sample_ds[i] for i in range(3)])
    fw.validation_step(val_batch, batch_idx=0)
    assert len(fw._val_hits) == 2
    assert all(t > 0 for _, t in fw._val_hits.values())
    fw.on_validation_epoch_end()
    assert fw._val_hits == {}

    # The test loop uses its own accumulators and finalizes with the test_
    # prefix (test metrics in callback_metrics no longer reuse/overwrite the
    # val_* chain); full trainer behavior: see the two test_metric_* cases below
    fw.test_step(val_batch, batch_idx=0)
    assert (
        fw._val_hits == {}
    )  # val accumulators reset and no longer written by test_step
    assert len(fw._test_hits) == 2
    fw.on_test_epoch_end()
    assert fw._test_hits == {}


# ---------------------------------------------------------------------------
# test-epoch metric chain (H1: test_acc1 key + accumulator lifecycle)
# ---------------------------------------------------------------------------


def _write_repetitive_data(tmp_path):
    """Strongly repetitive cyclic pattern data (…a,b,c,a,b,c…): next-loc is fully determined by the previous loc.

    This data makes the "0 < acc1" assertion independent of initialization
    luck: the argmax<->target mapping is deterministic given the init, and on
    a cyclic pattern it always coincides with some targets (verified with a
    fixed seed).
    It also provides a cross-stage numerical invariant: both loaders are the
    test split, shuffle=False, dropout_p=0, eval mode; after test restores the
    last-fit-epoch weights the computation is bitwise identical on CPU, so a
    correct implementation must give test_acc1 == val_acc1(at end of fit).
    """
    cyc = ["a", "b", "c"]

    def _emit(name, users):
        seqs, uids, locs = [], [], []
        for u, sessions in users.items():
            for si, k in enumerate(sessions):
                # ts is decoupled from loc and temporally shuffled to rule out time-feature leakage
                ts = [(j * 7 + si) % 48 for j in range(3 * k)]
                seqs.append(LocSeq.from_list(seq=cyc * k, entity_id=u, ts_seq=ts))
                uids.append(u)
                locs.append(cyc * k)
        LocSeqDataset.init_from_seqs(seqs).save(str(tmp_path / name))
        pd.DataFrame({"user_id": uids}).to_parquet(
            tmp_path / f"{name}_meta.parquet", index=False
        )
        return locs

    train_locs = _emit("train_ds", {"u0": [1, 2], "u1": [2, 1], "u2": [1], "u3": [1]})
    test_locs = _emit("test_ds", {"u0": [2], "u1": [1], "u2": [1]})
    return LocSeqTokenizer.fit(splits=[train_locs, test_locs], min_count=0)


def _make_repetitive_dm(tmp_path, tokenizer):
    return DeepMoveDataModule(
        tokenizer=tokenizer,
        train_ds_path=str(tmp_path / "train_ds"),
        test_ds_path=str(tmp_path / "test_ds"),
        train_batch_size=2,
        val_batch_size=2,
        num_cpus=0,
        model_mode="attn_avg_long_user",
    )


def _fit_model(tmp_path, tokenizer, ckpt_dir, seed=0, max_epochs=4):
    """Fit a tiny model; returns (trainer, dm, model, csv_path).

    - save_top_k=-1: keep one checkpoint per epoch so the test stage can
      restore early/late weights on demand
    - CSVLogger: persists metric rows. Lightning resets
      ``trainer.callback_metrics`` on every stage run, so the val_* rows from
      fit only survive in the CSV — the persistence evidence for "the test
      stage must not emit val_* keys / must not clobber val_acc1" is the CSV
    """
    lightning.seed_everything(seed)
    dm = _make_repetitive_dm(tmp_path, tokenizer)
    model = DeepMoveTrainingFramework(
        tokenizer=tokenizer,
        model_mode="attn_avg_long_user",
        loc_emb_size=8,
        tim_emb_size=4,
        uid_emb_size=4,
        hidden_size=16,
        dropout_p=0.0,
    )
    csv_logger = CSVLogger(str(ckpt_dir), name="logs")
    trainer = lightning.Trainer(
        default_root_dir=str(ckpt_dir),
        accelerator="cpu",
        devices=1,
        max_epochs=max_epochs,
        limit_train_batches=2,
        logger=csv_logger,
        enable_progress_bar=False,
        enable_model_summary=False,
        deterministic="warn",
        callbacks=[
            ModelCheckpoint(
                dirpath=str(ckpt_dir / "checkpoints"),
                save_top_k=-1,
            )
        ],
    )
    trainer.fit(model, datamodule=dm)
    csv_path = Path(csv_logger.log_dir) / "metrics.csv"
    return trainer, dm, model, csv_path


def test_metric_test_epoch_logs_test_prefixed_keys(tmp_path):
    """trainer.test() must log test_acc1 into callback_metrics with values from the test loop.

    Cross-stage invariant under identical data and weights: val and test are
    the same split (Style B), and test restores the last fit-epoch checkpoint
    (epoch=3), so a correct implementation must yield test_acc1 ==
    val_acc1(at end of fit); the old implementation (test finalized into
    val_* keys) left callback_metrics without a test_acc1.
    """
    tokenizer = _write_repetitive_data(tmp_path)
    trainer, dm, model, _ = _fit_model(tmp_path, tokenizer, tmp_path / "ckpt_a")
    val_acc1_after_fit = float(trainer.callback_metrics["val_acc1"])

    last = next(iter((tmp_path / "ckpt_a" / "checkpoints").glob("epoch=3-*.ckpt")))
    trainer.test(model, datamodule=dm, ckpt_path=str(last))

    assert "test_acc1" in trainer.callback_metrics
    acc1 = float(trainer.callback_metrics["test_acc1"])
    assert (
        0.0 < acc1 <= 1.0
    )  # on cyclic data a correct implementation must hit some positions
    assert "test_acc1_micro" in trainer.callback_metrics
    assert 0.0 < float(trainer.callback_metrics["test_acc1_micro"]) <= 1.0
    assert acc1 == pytest.approx(val_acc1_after_fit)


def test_metric_test_epoch_does_not_overwrite_val_acc1(tmp_path):
    """The test stage must not log any val_* keys nor clobber the val_acc1 produced by fit (H1).

    The test deliberately restores the early epoch=1 checkpoint (undertrained;
    its accuracy differs from the last fit epoch — verified under fixed
    seeds). Damage from the old implementation: test finalization wrote the
    "stale-weights" test values into the val_acc1 key — val_acc1 in
    callback_metrics was clobbered to 0.0 and an extra val_acc1 data row was
    appended to the CSV, while the per-epoch val_acc1 rows from fit
    (epochs 0-3) kept the fit values.
    """
    tokenizer = _write_repetitive_data(tmp_path)
    trainer, dm, model, csv_path = _fit_model(tmp_path, tokenizer, tmp_path / "ckpt_b")
    val_acc1_after_fit = float(trainer.callback_metrics["val_acc1"])
    fit_rows = pd.read_csv(csv_path)
    assert fit_rows["val_acc1"].notna().sum() == 4  # one val_acc1 row per fit epoch

    early = next(iter((tmp_path / "ckpt_b" / "checkpoints").glob("epoch=1-*.ckpt")))
    trainer.test(model, datamodule=dm, ckpt_path=str(early))

    # (1) no val_* key may appear in callback_metrics during the test stage (the direct H1 criterion)
    assert not [k for k in trainer.callback_metrics if k.startswith("val_")]
    # (2) val_acc1 rows in the fit CSV log are not overwritten: 4 rows, last still the fit-final value
    post_rows = pd.read_csv(csv_path)
    assert post_rows["val_acc1"].notna().sum() == 4
    assert float(post_rows["val_acc1"].dropna().iloc[-1]) == pytest.approx(
        val_acc1_after_fit
    )
    # (3) test metrics land under their own test_-prefixed keys (values from epoch=1 weights, differ from fit values)
    assert "test_acc1" in trainer.callback_metrics
    test_acc1 = float(trainer.callback_metrics["test_acc1"])
    assert 0.0 <= test_acc1 <= 1.0
    assert test_acc1 != pytest.approx(val_acc1_after_fit)
