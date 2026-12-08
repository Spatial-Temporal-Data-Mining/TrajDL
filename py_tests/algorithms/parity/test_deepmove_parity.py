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

"""L1 parity tests against the DeepMove baseline via code-form goldens.

Structural case tables live under ./fixtures/deepmove/ (JSON); the author-side
tensor goldens live in ``gold_deepmove`` (code-form goldens captured once by
a contributor-layer parity fixture generator, the project's only place that
imports the baseline).  This module must never reference the baseline.
"""

import importlib.util
import json
from pathlib import Path

import pandas as pd
import polars as pl
import pytest
import torch
import torch.nn.functional as F
from trajdl.algorithms.deepmove import (
    DeepMoveAttention,
    TrajPreAttnAvgLongUser,
    TrajPreLocalAttnLong,
    TrajPreSimple,
    markov,
)
from trajdl.common.samples import DeepMoveSample
from trajdl.datasets import LocSeqDataset

from py_tests.algorithms.parity import gold_deepmove

pytestmark = pytest.mark.slow

REPO_ROOT = Path(__file__).resolve().parents[3]
FIXTURE_DIR = Path(__file__).parent / "fixtures" / "deepmove"

VOCAB, TIM_SIZE = 30, 48
LOC_EMB, TIM_EMB, HIDDEN, UID_EMB = 12, 4, 16, 4
COMMON = {
    "loc_size": VOCAB,
    "tim_size": TIM_SIZE,
    "loc_emb_size": LOC_EMB,
    "tim_emb_size": TIM_EMB,
    "hidden_size": HIDDEN,
    "rnn_type": "LSTM",
    "dropout_p": 0.0,
}


def _build_model(model_mode: str):
    if model_mode == "attn_avg":
        return TrajPreAttnAvgLongUser(
            uid_size=7, uid_emb_size=UID_EMB, attn_type="dot", **COMMON
        )
    if model_mode == "simple":
        return TrajPreSimple(**COMMON)
    if model_mode == "local":
        return TrajPreLocalAttnLong(attn_type="dot", **COMMON)
    raise ValueError(model_mode)


def _rebuild_sample(batch: dict) -> DeepMoveSample:
    return DeepMoveSample(**batch)


def test_attn_energy_parity():
    cases = gold_deepmove.attn_energy_cases_fixture()
    assert len(cases) == 3
    for case in cases:
        attn = DeepMoveAttention(case["method"], hidden_size=case["hidden_size"])
        weights = {
            k[len("weight::") :]: v for k, v in case.items() if k.startswith("weight::")
        }
        attn.load_state_dict(weights, strict=True)
        tk = case["key"].size(0)
        got = attn(
            case["query"].unsqueeze(0),
            case["key"].unsqueeze(0),
            torch.ones(1, tk, dtype=torch.bool),
        )[0]
        assert torch.allclose(got, case["expected_weights"], atol=1e-5), case["method"]


@pytest.fixture(scope="module")
def forward_fixture():
    return gold_deepmove.forward_parity_fixture()


def _per_session_loss(log_probs: torch.Tensor, sample: DeepMoveSample) -> torch.Tensor:
    """框架 ``_per_session_loss`` 同式（每会话 NLL 均值）；fixture padding id = 0。"""
    nll = F.nll_loss(
        log_probs.reshape(-1, log_probs.size(-1)),
        sample.target.reshape(-1),
        ignore_index=0,
        reduction="none",
    ).view(sample.target.shape)
    return (nll * sample.target_mask).sum(1) / sample.target_mask.sum(1)


@pytest.mark.parametrize("model_mode", ["attn_avg", "simple", "local"])
def test_forward_parity(forward_fixture, model_mode):
    case = forward_fixture[model_mode]
    model = _build_model(model_mode)
    model.load_state_dict(case["weights"], strict=True)
    model.eval()

    sample = _rebuild_sample(case["batch"])
    got_logits = model(sample)  # 保留计算图供 backward
    got_losses = _per_session_loss(got_logits, sample)

    for idx, tl in enumerate(case["target_lens"]):
        diff = float(
            (case["expected_logits"][idx] - got_logits.detach()[idx, :tl]).abs().max()
        )
        assert diff < 1e-5, (model_mode, idx, diff)
        ldiff = float(
            (case["expected_per_session_loss"][idx] - got_losses.detach()[idx])
            .abs()
            .max()
        )
        assert ldiff < 1e-5, (model_mode, idx, ldiff)

    got_losses.mean().backward()
    expected_grads = case["expected_grads"]
    for pname, p in model.named_parameters():
        if pname not in expected_grads:
            assert p.grad is None or float(p.grad.abs().max()) == 0.0, pname
            continue
        gold = expected_grads[pname]
        if isinstance(gold, dict):
            # Form-B golden: capture pinned by sha256 (GRAD_PROBE_PINS),
            # checked elementwise on its exact first / middle / last rows.
            assert gold["shape"] == tuple(p.shape), (model_mode, pname)
            for row, want in gold["rows"].items():
                gdiff = float((p.grad[row] - want).abs().max())
                assert gdiff < 1e-5, (model_mode, pname, row, gdiff)
            continue
        gdiff = float((p.grad - gold).abs().max())
        assert gdiff < 1e-5, (model_mode, pname, gdiff)


def test_mean_pool_parity():
    fixture = gold_deepmove.mean_pool_fixture()
    model = TrajPreAttnAvgLongUser(
        uid_size=7, uid_emb_size=UID_EMB, attn_type="dot", **COMMON
    )
    model.load_state_dict(fixture["weights"], strict=True)
    sample = DeepMoveSample(
        src=torch.zeros(1, 2, dtype=torch.long),
        src_tim=torch.zeros(1, 2, dtype=torch.long),
        src_mask=torch.ones(1, 2, dtype=torch.bool),
        src_hist_len=torch.zeros(1, dtype=torch.long),
        target=torch.zeros(1, 1, dtype=torch.long),
        target_mask=torch.ones(1, 1, dtype=torch.bool),
        hist_loc=fixture["history_loc"].unsqueeze(0),
        hist_mask=torch.ones(1, fixture["history_loc"].size(0), dtype=torch.bool),
        hist_group=fixture["hist_group"],
        hist_group_len=fixture["hist_group_len"],
        hist_group_mask=fixture["hist_group_mask"],
        hist_tim_group=fixture["hist_tim_group"],
        uid=torch.zeros(1, dtype=torch.long),
    )
    got = model._pool_history(sample)[0]
    n_real = int(fixture["hist_group_mask"][0].sum())
    assert torch.allclose(got[:n_real], fixture["expected_pooled"], atol=1e-6)


def test_markov_parity():
    fixture = json.loads((FIXTURE_DIR / "markov.json").read_text())
    train_locs = {int(u): s for u, s in fixture["train_locs"].items()}
    test_locs = {int(u): s for u, s in fixture["test_locs"].items()}
    avg, user_acc = markov(train_locs, test_locs, seed=1)
    assert abs(avg - fixture["expected_avg"]) < 1e-12
    assert set(user_acc) == {int(u) for u in fixture["expected_user_acc"]}
    for u, acc in fixture["expected_user_acc"].items():
        assert user_acc[int(u)] == acc, u


@pytest.fixture(scope="module")
def dm_samples():
    spec = importlib.util.spec_from_file_location(
        "deepmove_benchmark_samples",
        REPO_ROOT / "scripts" / "benchmark" / "deepmove" / "scripts" / "samples.py",
    )
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def test_protocol_session_chain_parity(dm_samples):
    fixture = json.loads((FIXTURE_DIR / "protocol.json").read_text())
    rows = pd.DataFrame(
        fixture["checkin_rows"], columns=["user_id", "poi_id", "local_time"]
    )
    rows["local_time"] = pd.to_datetime(rows["local_time"])
    all_pois = set(rows["poi_id"])

    for uid, expected in fixture["expected_sessions"].items():
        user_rows = rows[rows["user_id"] == uid].reset_index(drop=True)
        sessions = dm_samples.build_user_sessions(
            user_rows, global_popular=set(all_pois)
        )
        got_flat = [[int(p), int(t)] for sess in sessions for p, t in sess]
        exp_flat = [[p, t] for sess in expected for p, t in sess]
        assert got_flat == exp_flat, uid


def test_protocol_tim48_parity(dm_samples):
    fixture = json.loads((FIXTURE_DIR / "protocol.json").read_text())
    for case in fixture["tim48_cases"]:
        got = dm_samples.tim48(pd.Timestamp(case["tmd"]))
        assert got == case["expected_tim48"], case["tmd"]


def test_protocol_split_parity(dm_samples):
    fixture = json.loads((FIXTURE_DIR / "protocol.json").read_text())
    for case in fixture["split_cases"]:
        n = case["n"]
        tr, te = dm_samples.split_user_sessions(list(range(n)))
        assert len(tr) == case["expected_train_len"]
        assert len(tr) + len(te) == n
        assert tr == list(range(case["expected_train_len"]))


def _fake_hub_checkins() -> pl.DataFrame:
    """2 users × 6 sessions × 6 checkins：会话内间隔 30min（>10min 不丢）、
    会话间 7d（>72h 开新会话）；POI 每用户访问 12 次（>1）且全局 24 次
    （>10）→ 全部通过过滤；6 会话 ≥ 5、单会话 6 条 ≥ 5 → 保留并 4/2 切分。
    """
    fmt = "%a %b %d %H:%M:%S %z %Y"
    user_ids, poi_ids, utc_times, tz_offsets = [], [], [], []
    for uid in ("u1", "u2"):
        t = pd.Timestamp("2013-04-01 10:00:00", tz="UTC")
        for _ in range(6):
            for k in range(6):
                user_ids.append(uid)
                poi_ids.append(f"P{k % 3}")
                utc_times.append(t.strftime(fmt))
                tz_offsets.append(-240)
                t += pd.Timedelta(minutes=30)
            t += pd.Timedelta(days=7)
    return pl.DataFrame(
        {
            "user_id": user_ids,
            "poi_id": poi_ids,
            "utc_time": utc_times,
            "tz_offset_min": tz_offsets,
        }
    )


def test_hub_preprocess_meta_scalar_user_id(dm_samples, tmp_path, monkeypatch):
    """回归（外部调度容器 hub 分支实测）：polars 单键 group_by 迭代 yield 1-元组，
    不 unpack 会把 meta 的 user_id 写成 list 列，DataModule 读回 set() 时
    抛 ``unhashable type: 'numpy.ndarray'``。
    """

    class _FakeHubDataset:
        def load(self, return_as="pl"):
            return _fake_hub_checkins()

    monkeypatch.setattr(dm_samples, "FoursquareNYCDataset", _FakeHubDataset)
    dm_samples.preprocess_foursquare_nyc(tmp_path)

    train_meta = pd.read_parquet(tmp_path / "train_ds_meta.parquet")
    test_meta = pd.read_parquet(tmp_path / "test_ds_meta.parquet")
    assert len(train_meta) == 8
    assert len(test_meta) == 4
    for meta in (train_meta, test_meta):
        assert set(meta["user_id"]) == {"u1", "u2"}
        assert all(isinstance(v, str) for v in meta["user_id"])

    assert len(LocSeqDataset.load(str(tmp_path / "train_ds"))) == 8
    assert len(LocSeqDataset.load(str(tmp_path / "test_ds"))) == 4
