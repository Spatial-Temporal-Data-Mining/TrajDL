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

"""UniTE 下游评估 runner（evaluate.py）的端到端单测（合成数据）。"""

import importlib.util
import math
import sys
from pathlib import Path

import pytest
import torch
from trajdl.evaluation import (
    EMBEDDING_SOURCES,
    DegenerateCorpusError,
    UniTEEncoderAdapter,
)

from py_tests.benchmark.open_city_utils import (
    write_feature_table,
    write_token_split,
    write_traj_split,
)

REPO_ROOT = Path(__file__).resolve().parents[2]
COMMON_SCRIPTS = REPO_ROOT / "scripts" / "benchmark" / "common" / "scripts"

PRODUCT_ADAPTERS = {
    "t2vec",
    "ctle",
    "gmvsae",
    "tale",
    "trajcl",
    "transfertraj",
    "unitraj",
}


@pytest.fixture(scope="module")
def evaluate_module():
    spec = importlib.util.spec_from_file_location(
        "unite_evaluate", COMMON_SCRIPTS / "evaluate.py"
    )
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def test_evaluate_consumes_product_registry(evaluate_module):
    """runner 直接消费 ``trajdl.evaluation.EMBEDDING_SOURCES``（7 个产品内置 adapter）。"""
    assert evaluate_module.EMBEDDING_SOURCES is EMBEDDING_SOURCES
    assert PRODUCT_ADAPTERS <= set(EMBEDDING_SOURCES)
    assert not hasattr(evaluate_module, "_load_module")


@pytest.fixture(scope="module")
def ctle_ckpt(tmp_path_factory):
    from trajdl import LocSeq
    from trajdl.algorithms.ctle import CTLETrainingFramework
    from trajdl.tokenizers import LocSeqTokenizer

    root = tmp_path_factory.mktemp("eval_ctle")
    locseqs = [
        LocSeq.from_list(seq=[f"a{i}", f"b{i}", "a0", "b1"], ts_seq=[0, 60, 120, 180])
        for i in range(3)
    ]
    tokenizer = LocSeqTokenizer.fit(splits=[locseqs], count_start_end_token=True)
    torch.manual_seed(0)
    model = CTLETrainingFramework(
        embedding_type="tp",
        embedding_dim=8,
        max_len=16,
        num_layers=1,
        n_heads=4,
        tokenizer=tokenizer,
        hidden_size=16,
    )
    ckpt = root / "ctle.ckpt"
    torch.save(
        {
            "state_dict": model.state_dict(),
            "hyper_parameters": dict(model.hparams),
            "pytorch-lightning_version": __import__(
                "lightning.pytorch", fromlist=["x"]
            ).__version__,
            "epoch": 0,
            "global_step": 0,
        },
        ckpt,
    )
    return ckpt


@pytest.fixture(scope="module")
def converted_dir(tmp_path_factory):
    """train/test 两个 split：locseq + feature_table + trajectory（search 几何）。"""
    root = tmp_path_factory.mktemp("converted")

    train = root / "train"
    train.mkdir()
    write_token_split(
        train, [[f"a{i}", f"b{i}", "a0", "b1", f"a{i}", "b0"] for i in range(3)]
    )
    write_feature_table(train, drivers=[1, 2, 1], minutes=[10.0, 12.0, 9.0])

    test = root / "test"
    test.mkdir()
    write_token_split(
        test, [[f"a{i}", f"b{i}", "a0", "b1", f"a{i}", "b0", "a0"] for i in range(3)]
    )
    write_feature_table(test, drivers=[1, 2, 3], minutes=[11.0, 13.0, 8.0])

    # search 几何：A/B 近锚点互为最近邻，C 远角为负样本；
    # train 轨迹 3 行（与 token 行对齐；重复行不改变 min/max 统计）
    base = [(104.1 + 1e-5 * j, 30.1 + 1e-5 * j) for j in range(8)]
    perturbed = [(lng + 1e-4, lat + 1e-4) for lng, lat in base]
    far = [(104.9 + 1e-5 * j, 30.9 + 1e-5 * j) for j in range(8)]
    write_traj_split(train, [[(104.0, 30.0), (105.0, 31.0)] * 4 for _ in range(3)])
    write_traj_split(test, [base, perturbed, far])
    return root


def test_probe_encoding_uses_task_samples(evaluate_module, converted_dir):
    """防泄漏回归：destination/tte 的编码输入必须是截断后的任务样本。

    UniTE task.py:23 口径 = 编码前 valid_len - pre_length 个点；若 runner
    误用原始 split 序列，末 5 点（含目的地 / 行程时长）会泄进 embedding。
    """
    recorded = []

    class RecordingAdapter(UniTEEncoderAdapter):
        input_kind = "tokens"
        dim = 4

        def encode(self, batch):
            recorded.append(batch)
            return torch.zeros(len(batch), 4)

        @classmethod
        def from_args(cls, args):
            return cls()

    adapter = RecordingAdapter()
    evaluate_module.run_probe_task(
        adapter, "destination", converted_dir, "road", device="cpu"
    )
    # train 3 行 × 6 点 → 截尾后 1 点；test 3 行 × 7 点 → 截尾后 2 点
    assert [len(s) for s in recorded[0].tokens] == [1, 1, 1]
    assert [len(ts) for ts in recorded[0].timestamps] == [1, 1, 1]
    assert [len(s) for s in recorded[1].tokens] == [2, 2, 2]


@pytest.mark.parametrize("task", ["classification", "destination", "tte", "search"])
def test_evaluate_end_to_end(
    evaluate_module, ctle_ckpt, converted_dir, task, tmp_path, monkeypatch
):
    out_json = tmp_path / f"eval_{task}.json"
    monkeypatch.setattr(
        sys,
        "argv",
        [
            "evaluate.py",
            "--adapter",
            "ctle",
            "--ckpt",
            str(ctle_ckpt),
            "--converted-dir",
            str(converted_dir),
            "--branch",
            "road",
            "--task",
            task,
            "--output-json",
            str(out_json),
        ],
    )
    evaluate_module.main()
    assert out_json.exists()
    metrics = __import__("json").loads(out_json.read_text())
    key = "hit@1" if task == "search" else ("acc@1" if task != "tte" else "mae")
    assert key in metrics
    if task == "search":
        # hit@1 语义正确即可（地理近邻 ≠ 随机 encoder 的 embedding 近邻，
        # hit=1 的性质断言在 RetrievalHead 与 downstream_tasks 单测里）
        assert 0.0 <= metrics["hit@1"] <= 1.0


def test_search_task_skip_on_degenerate_corpus(
    evaluate_module, tmp_path, capsys, monkeypatch
):
    """小 N 冒烟档位：DegenerateCorpusError → 声明式跳过（逐字 stdout + nan 指标）。

    复刻 unite/transfertraj 链在 USE_SMALL_DATASET 小 N 下的 search 死点：
    runner 不中断链路，打印跳过声明并返回 nan hit@1。
    """

    def _degenerate(*args, **kwargs):
        raise DegenerateCorpusError("search task degenerate: 0 of 1 test trips")

    monkeypatch.setattr(
        "trajdl.evaluation.tasks.build_search_inputs", _degenerate, raising=True
    )
    metrics = evaluate_module.run_search_task(None, tmp_path, "grid")
    out = capsys.readouterr().out
    assert "[UNIT-EVAL] task=search SKIPPED (degenerate small corpus)" in out
    assert math.isnan(metrics["hit@1"])


def test_search_task_generic_valueerror_not_swallowed(
    evaluate_module, tmp_path, monkeypatch
):
    """同一缝上的普通 ValueError 不属于退化边界，必须照常抛出（不被 except 吞掉）。"""

    def _boom(*args, **kwargs):
        raise ValueError("unrelated failure")

    monkeypatch.setattr(
        "trajdl.evaluation.tasks.build_search_inputs", _boom, raising=True
    )
    with pytest.raises(ValueError, match="unrelated failure"):
        evaluate_module.run_search_task(None, tmp_path, "grid")
