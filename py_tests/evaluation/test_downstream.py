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

"""下游评估框架（evaluation/downstream.py）的合成数据单测。"""

import numpy as np
import pytest
import torch
from trajdl.evaluation.downstream import (
    DownstreamAdapter,
    EmbeddingBatch,
    FinetuneHead,
    FullTrajectory,
    ProbingHead,
    RetrievalHead,
    TruncateLastK,
    classification_metrics,
    regression_metrics,
    retrieval_hit_rate,
)


@pytest.fixture(autouse=True)
def _single_thread_torch():
    # 多核容器上 tiny tensor 的训练会被线程同步开销主导，单线程快一个量级
    torch.set_num_threads(1)
    yield


@pytest.fixture(scope="module")
def cls_data():
    """三类高斯团簇，线性可分。"""
    rng = np.random.default_rng(0)
    centers = np.array([[1, 0], [-1, 0], [0, 1]], dtype=np.float64)
    xs, ys = [], []
    for c in range(3):
        xs.append(centers[c] + rng.normal(scale=0.3, size=(200, 2)))
        ys.append(np.full(200, c))
    x = np.concatenate(xs)
    y = np.concatenate(ys)
    # 类内连续排列 → 打乱后再切 train/eval，避免 eval 集类纯
    perm = rng.permutation(len(y))
    return x[perm], y[perm]


def test_classification_metrics_exact(cls_data):
    _, y = cls_data
    # 手工构造 scores：真类得分最高
    scores = np.full((len(y), 3), -1.0)
    scores[np.arange(len(y)), y] = 1.0
    m = classification_metrics(y, scores, ks=(1, 5))
    assert m["acc@1"] == 1.0
    assert m["macro_f1"] == pytest.approx(1.0)

    # 全部预测成 0 类 → acc@1 = 类 0 的占比
    scores0 = np.stack([np.ones(len(y)), np.zeros(len(y)), np.zeros(len(y))], axis=1)
    m0 = classification_metrics(y, scores0, ks=(1,))
    assert m0["acc@1"] == pytest.approx((y == 0).mean())


def test_probing_head_classification(cls_data):
    emb, y = cls_data
    head = ProbingHead(
        "classification", max_epochs=150, lr=5e-2, batch_size=600, device="cpu"
    )
    adapter = DownstreamAdapter(
        name="driver_classification", head=head, input_policy=FullTrajectory()
    )
    metrics = adapter.run(emb[:500], y[:500], emb[500:], y[500:])
    assert metrics["acc@1"] > 0.95
    assert "macro_f1" in metrics


def test_probing_head_regression():
    rng = np.random.default_rng(1)
    x = rng.normal(size=(400, 4)).astype(np.float64)
    y = (x @ np.array([1.0, -2.0, 0.5, 3.0]) + 0.1 * rng.normal(size=400)).astype(
        np.float64
    )
    head = ProbingHead(
        "regression", max_epochs=300, lr=5e-2, batch_size=400, device="cpu"
    )
    m = head.fit(x[:300], y[:300]).evaluate(x[300:], y[300:])
    assert m["mae"] < 0.2
    assert m["rmse"] < 0.3
    assert m["mape"] >= 0.0


def test_probing_head_fc_unite_protocol(cls_data):
    """UniTE FCPredictor 口径（hidden=256 的 Linear→BN→ReLU→Linear 头）。"""
    emb, y = cls_data
    head = ProbingHead(
        "classification",
        hidden_size=256,
        max_epochs=100,
        lr=5e-2,
        batch_size=600,
        device="cpu",
    )
    m = head.fit(emb[:500], y[:500]).evaluate(emb[500:], y[500:], ks=(1,))
    assert m["acc@1"] > 0.95
    assert isinstance(head.model[1], torch.nn.BatchNorm1d)


def test_retrieval_hit_rate():
    rng = np.random.default_rng(2)
    db = rng.normal(size=(100, 8)).astype(np.float32)
    gt = np.arange(20)  # query[i] 的 GT 是 db[i]
    query = db[:20] + rng.normal(scale=0.01, size=(20, 8)).astype(np.float32)
    m = retrieval_hit_rate(query, db, gt, ks=(1, 5))
    assert m["hit@1"] == 1.0

    # 打乱 query → hit@1 < 1（概率 1）
    query_shuffled = rng.normal(size=(20, 8)).astype(np.float32)
    m0 = RetrievalHead().evaluate(query_shuffled, db, gt, ks=(1,))
    assert m0["hit@1"] < 1.0


def test_retrieval_metric_variants():
    rng = np.random.default_rng(4)
    db = rng.normal(size=(50, 4)).astype(np.float32)
    gt = np.arange(10)
    query = db[:10] + rng.normal(scale=0.01, size=(10, 4)).astype(np.float32)
    for metric in ("l2", "l1", "cosine"):
        m = retrieval_hit_rate(query, db, gt, ks=(1,), metric=metric)
        assert m["hit@1"] == 1.0, metric
    with pytest.raises(ValueError):
        retrieval_hit_rate(query, db, gt, metric="dot")


def test_adapter_retrieval_and_policy():
    rng = np.random.default_rng(3)
    db = rng.normal(size=(50, 4)).astype(np.float32)
    query = db[:10]
    adapter = DownstreamAdapter(
        name="search",
        head=RetrievalHead(),
        input_policy=FullTrajectory(),
        metrics_ks=(1,),
    )
    m = adapter.run_retrieval(query, db, np.arange(10))
    assert m["hit@1"] == 1.0


def test_adapter_metadata_and_validation(cls_data):
    emb, y = cls_data
    adapter = DownstreamAdapter(
        name="destination",
        head=ProbingHead("classification"),
        input_policy=TruncateLastK(k=5),
        run_mode="wo_finetune",
    )
    assert adapter.input_policy.name == "truncate_last_k"
    assert adapter.input_policy.k == 5
    with pytest.raises(ValueError):
        DownstreamAdapter(name="x", head=ProbingHead("classification"), run_mode="bad")
    with pytest.raises(TypeError):
        DownstreamAdapter(name="x", head=RetrievalHead()).run(
            emb[:10], y[:10], emb[10:], y[10:]
        )


def test_probing_head_requires_fit(cls_data):
    emb, y = cls_data
    head = ProbingHead("classification", num_classes=3)
    with pytest.raises(RuntimeError):
        head.scores(emb[:4])
    head.fit(emb[:10], y[:10])
    assert head.scores(emb[:4]).shape == (4, 3)


# ---------------------------------------------------------------------------
# L3：FinetuneHead（encoder + head 联合微调）
# ---------------------------------------------------------------------------


class _FakeEncoder(torch.nn.Module):
    """可训练 encoder 假体：coords (2,) 载体 → Linear embedding。

    ``.model`` 属性遵循 adapter 鸭子类型约定（FinetuneHead 依赖它做
    train/eval 切换与参数收集）。
    """

    def __init__(self, dim: int = 8):
        super().__init__()
        self.model = torch.nn.Linear(2, dim)

    def encode(self, batch):
        x = torch.as_tensor(
            np.stack(
                [np.asarray(c, dtype=np.float32).reshape(-1) for c in batch.coords]
            )
        )
        return self.model(x)


def _carrier(x: np.ndarray):
    coords = tuple(np.asarray(row, dtype=np.float64).reshape(1, 2) for row in x)
    return EmbeddingBatch(coords=coords)


def test_embedding_batch_sequence_indexing():
    coords = tuple(np.full((1, 2), float(i)) for i in range(5))
    batch = EmbeddingBatch(coords=coords)
    assert len(batch[1:3]) == 2
    assert len(batch[[0, 2, 4]]) == 3
    assert len(batch[torch.tensor([1, 3])]) == 2
    assert np.array_equal(batch[[2]].coords[0], np.full((1, 2), 2.0))


def test_finetune_head_joint_training(cls_data):
    from trajdl.evaluation.downstream import FinetuneHead

    x, y = cls_data
    source = _FakeEncoder(dim=8)
    weight_before = source.model.weight.detach().clone()

    head = FinetuneHead(
        source,
        task="classification",
        num_classes=3,
        device="cpu",
        hidden_size=16,
        max_epochs=30,
        lr=1e-2,
        batch_size=64,
        seed=42,
    )
    head.fit(_carrier(x), y)

    # 梯度确实回流编码器（联合训练，非冻结 probe）
    assert not torch.equal(weight_before, source.model.weight.detach())
    # 训练后 encoder 应处于 eval 态（scores 内部切换）
    metrics = head.evaluate(_carrier(x), y)
    assert not source.model.training
    assert metrics["acc@1"] > 0.9
    assert "macro_f1" in metrics


def test_finetune_head_regression(cls_data):
    from trajdl.evaluation.downstream import FinetuneHead

    x, y = cls_data
    source = _FakeEncoder(dim=8)
    head = FinetuneHead(
        source,
        task="regression",
        device="cpu",
        max_epochs=5,
        lr=1e-2,
        batch_size=64,
        seed=0,
    )
    head.fit(_carrier(x), y.astype(np.float64))
    scores = head.scores(_carrier(x[:10]))
    assert scores.shape == (10,)


def test_adapter_run_finetune(cls_data):
    x, y = cls_data
    adapter = DownstreamAdapter(
        name="fake_full",
        head=FinetuneHead(
            _FakeEncoder(dim=8),
            task="classification",
            num_classes=3,
            device="cpu",
            max_epochs=10,
            lr=1e-2,
            batch_size=64,
        ),
        run_mode="full",
    )
    metrics = adapter.run_finetune(_carrier(x), y, _carrier(x[:50]), y[:50])
    assert metrics["acc@1"] > 0.9
    with pytest.raises(TypeError):
        DownstreamAdapter(name="x", head=ProbingHead("classification")).run_finetune(
            _carrier(x), y, _carrier(x), y
        )


# ---------------------------------------------------------------------------
# regression_metrics: MAPE 的 skip_zero 开关
# ---------------------------------------------------------------------------


def test_regression_metrics_skip_zero_default_keeps_unite_basis():
    out = regression_metrics(np.array([0.0, 2.0]), np.array([1.0, 3.0]))
    assert out["mape"] == pytest.approx(50.0)  # 仅 2.0 一点参与


def test_regression_metrics_skip_zero_false_includes_zeros():
    with np.errstate(divide="ignore", invalid="ignore"):
        out = regression_metrics(
            np.array([0.0, 2.0]), np.array([1.0, 3.0]), skip_zero=False
        )
    assert np.isinf(out["mape"])


def test_regression_metrics_all_zero_returns_nan():
    assert np.isnan(regression_metrics(np.zeros(3), np.ones(3))["mape"])
