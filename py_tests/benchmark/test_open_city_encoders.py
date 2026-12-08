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

"""UniTE encoder adapter（``trajdl.evaluation.adapters``）的契约 + 合成数据单测。

接口契约（参数化覆盖全部注册 adapter，新算法接入自动纳管）：

1. 注册器完整性与 ``input_kind`` 声明
2. 结构化实现协议：``isinstance(adapter, EmbeddingSource)``
3. 行为契约：shape/dtype、padding 不变性（或锁定的池化口径特征）、确定性
4. ``encode_batched`` 分块与全量一致

用小尺寸真实模型 + 手工保存的 Lightning ckpt 锁定语义。语义锁定断言
（batch 一致性 / 确定性）按 CPU 口径设计：所有 adapter 显式 ``device="cpu"``
（GPU 上的数值行为由外部调度容器验证，不进单测）。
"""

import json
from pathlib import Path
from types import SimpleNamespace

import lightning.pytorch as pl
import numpy as np
import pytest
import torch
from trajdl import (
    Coordinate,
    CoordinateSystem,
    LocSeq,
    RectangleBoundary,
    SimpleGridSystem,
    Trajectory,
)
from trajdl.algorithms.ctle import CTLETrainingFramework
from trajdl.algorithms.t2vec import T2VEC
from trajdl.evaluation import (
    EMBEDDING_SOURCES,
    CtleEncoder,
    EmbeddingBatch,
    EmbeddingSource,
    GmvsaeEncoder,
    T2vecEncoder,
    TaleEncoder,
    TrajclEncoder,
    TransferTrajEncoder,
    register_embedding_source,
)
from trajdl.tokenizers import LocSeqTokenizer, T2VECTokenizer


def _save_manual_ckpt(model: torch.nn.Module, path: Path) -> None:
    """手工保存 Lightning 兼容 ckpt（免跑真实训练）。"""
    torch.save(
        {
            "state_dict": model.state_dict(),
            "hyper_parameters": dict(model.hparams),
            "pytorch-lightning_version": pl.__version__,
            "epoch": 0,
            "global_step": 0,
        },
        path,
    )


@pytest.fixture(scope="module")
def t2vec_ckpt(tmp_path_factory):
    root = tmp_path_factory.mktemp("t2vec")
    boundary = RectangleBoundary(
        min_point=Coordinate.Wgs84(104.0, 30.0), max_point=Coordinate.Wgs84(104.1, 30.1)
    )
    web_grid = SimpleGridSystem(
        boundary=boundary.to_web_mercator(), step_x=100.0, step_y=100.0
    )
    trajs = [
        Trajectory.from_numpy(
            np.array([[104.01, 30.01], [104.02, 30.02], [104.03, 30.01]]),
            CoordinateSystem.Wgs84,
            entity_id=str(i),
        )
        for i in range(4)
    ]
    tokenizer = T2VECTokenizer.fit(
        web_grid=web_grid,
        gps_boundary=boundary,
        splits=[trajs],
        max_vocab_size=100,
        min_freq=1,
        with_kd_tree=False,
    )

    knn_indices = root / "knn_indices.npy"
    knn_distances = root / "knn_distances.npy"
    np.save(knn_indices, np.zeros((len(tokenizer), 1), dtype=np.int64))
    np.save(knn_distances, np.ones((len(tokenizer), 1), dtype=np.float32))

    torch.manual_seed(0)
    model = T2VEC(
        embedding_dim=8,
        hidden_size=8,
        tokenizer=tokenizer,
        knn_indices_path=str(knn_indices),
        knn_distances_path=str(knn_distances),
        num_layers=1,
    )
    ckpt = root / "t2vec.ckpt"
    _save_manual_ckpt(model, ckpt)
    return ckpt


@pytest.fixture(scope="module")
def ctle_ckpt(tmp_path_factory):
    root = tmp_path_factory.mktemp("ctle")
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
    _save_manual_ckpt(model, ckpt)
    return ckpt


@pytest.fixture(scope="module")
def gmvsae_ckpt(tmp_path_factory):
    from trajdl.algorithms.gmvsae import GMVSAE

    root = tmp_path_factory.mktemp("gmvsae")
    locseqs = [
        LocSeq.from_list(seq=[f"a{i}", f"b{i}", "a0"], ts_seq=[0, 60, 120])
        for i in range(3)
    ]
    tokenizer = LocSeqTokenizer.fit(splits=[locseqs], count_start_end_token=True)
    torch.manual_seed(0)
    model = GMVSAE(
        tokenizer=tokenizer,
        embedding_dim=8,
        hidden_size=8,
        mem_num=4,
        mode="pretrain",
        num_neg_samples=2,
    )
    ckpt = root / "gmvsae.ckpt"
    _save_manual_ckpt(model, ckpt)
    return ckpt


@pytest.fixture(scope="module")
def tale_adapter(tmp_path_factory):
    from trajdl.algorithms.embeddings.tale import TaleEmbedding

    root = tmp_path_factory.mktemp("tale")
    locseqs = [
        LocSeq.from_list(seq=["a0", "b0", "a1"], ts_seq=[0, 60, 120]),
        LocSeq.from_list(seq=["b1", "a0"], ts_seq=[0, 60]),
    ]
    tokenizer = LocSeqTokenizer.fit(splits=[locseqs], count_start_end_token=True)

    emb = TaleEmbedding(tokenizer, 8, forest=None)
    sd = {f"tale_emb.token_emb.{k}": v for k, v in emb.token_emb.state_dict().items()}
    ckpt = root / "tale.ckpt"
    torch.save({"state_dict": sd}, ckpt)
    return (
        TaleEncoder(ckpt, tokenizer_path=tokenizer, embedding_dim=8, device="cpu"),
        emb,
    )


@pytest.fixture(scope="module")
def trajcl_adapter(tmp_path_factory):
    from trajdl.algorithms.trajcl.model import TrajCLLightning
    from trajdl.tokenizers.trajcl import TrajCLTokenizer

    root = tmp_path_factory.mktemp("trajcl")
    boundary = RectangleBoundary(
        min_point=Coordinate.Wgs84(104.0, 30.0), max_point=Coordinate.Wgs84(104.1, 30.1)
    )
    web_grid = SimpleGridSystem(
        boundary=boundary.to_web_mercator(), step_x=100.0, step_y=100.0
    )
    tokenizer = TrajCLTokenizer.fit(web_grid)
    cell_path = root / "cell_embeddings.pt"
    torch.save(torch.rand(len(tokenizer), 8), cell_path)

    torch.manual_seed(0)
    model = TrajCLLightning(
        tokenizer=tokenizer,
        embedding_dim=8,
        hidden_dim=16,
        num_heads=4,
        num_layers=1,
        attn_dropout=0.0,
        pos_dropout=0.0,
        proj_dim=8,
        queue_size=16,
        temperature=0.07,
        cell_embeddings_path=str(cell_path),
        freeze_embedding=False,
    )
    ckpt = root / "trajcl.ckpt"
    _save_manual_ckpt(model, ckpt)
    tokenizer_path = root / "tokenizer.json"
    tokenizer.save_pretrained(str(tokenizer_path))
    return TrajclEncoder(ckpt, tokenizer_path, cell_path, device="cpu")


# ---------------------------------------------------------------------------
# 接口契约（注册器 / 协议结构 / from_args）
# ---------------------------------------------------------------------------


class _LegacyTag:
    """普通 python 对象：不在 torch weights_only 反序列化白名单里，用于构造旧式 ckpt。"""


def _fill_transfertraj_assets(root: Path) -> None:
    """落 assets 四件套 + config.json（TransferTrajEncoder 的 --assets-dir 面）。"""
    rng = np.random.RandomState(0)
    n_poi, n_road, embed_dim = 20, 10, 64
    np.save(root / "poi_embed.npy", rng.randn(n_poi, embed_dim))
    np.save(root / "road_embed.npy", rng.randn(n_road, embed_dim))
    np.save(root / "poi_coors.npy", rng.uniform(0, 5000, (n_poi, 2)).astype(np.float32))
    np.save(
        root / "road_coors.npy", rng.uniform(0, 5000, (n_road, 2)).astype(np.float32)
    )
    (root / "config.json").write_text(json.dumps({"city": "chengdu", "utm_zone": 48}))


def _new_transfertraj_lightning(root: Path):
    from trajdl.algorithms.transfertraj.lightning import TransferTrajLightning

    torch.manual_seed(0)
    return TransferTrajLightning(
        embed_size=16,
        d_model=32,
        rafee_layer=1,
        poi_dist=100.0,
        rn_dist=100.0,
        poi_embed_path=str(root / "poi_embed.npy"),
        poi_coors_path=str(root / "poi_coors.npy"),
        road_embed_path=str(root / "road_embed.npy"),
        road_coors_path=str(root / "road_coors.npy"),
        learning_rate=1e-3,
    )


@pytest.fixture(scope="module")
def transfertraj_adapter(tmp_path_factory):
    root = tmp_path_factory.mktemp("transfertraj")
    _fill_transfertraj_assets(root)
    model = _new_transfertraj_lightning(root)
    ckpt = root / "transfertraj.ckpt"
    _save_manual_ckpt(model, ckpt)
    return TransferTrajEncoder(ckpt, root, device="cpu")


def test_registry_contract():
    # import trajdl.evaluation 即完成 7 个产品内置 adapter 的注册
    assert set(EMBEDDING_SOURCES) == {
        "t2vec",
        "ctle",
        "gmvsae",
        "tale",
        "trajcl",
        "transfertraj",
        "unitraj",
    }
    kinds = {name: cls.input_kind for name, cls in EMBEDDING_SOURCES.items()}
    assert kinds == {
        "t2vec": "coords",
        "ctle": "tokens",
        "gmvsae": "tokens",
        "tale": "tokens",
        "trajcl": "coords",
        "transfertraj": "coords",
        "unitraj": "coords",
    }
    # 产品内置 adapter 住在 trajdl.evaluation.adapters（不再按路径加载 scripts 副本）
    assert {cls.__module__ for cls in EMBEDDING_SOURCES.values()} == {
        "trajdl.evaluation.adapters"
    }
    with pytest.raises(ValueError):
        register_embedding_source("t2vec")(T2vecEncoder)


def test_protocol_structural(
    t2vec_ckpt,
    ctle_ckpt,
    gmvsae_ckpt,
    tale_adapter,
    trajcl_adapter,
    transfertraj_adapter,
):
    """全部注册 adapter 必须结构化实现 EmbeddingSource（可 isinstance 断言）。"""
    instances = {
        "t2vec": T2vecEncoder(t2vec_ckpt, device="cpu"),
        "ctle": CtleEncoder(ctle_ckpt, device="cpu"),
        "gmvsae": GmvsaeEncoder(gmvsae_ckpt, device="cpu"),
        "tale": tale_adapter[0],
        "trajcl": trajcl_adapter,
        "transfertraj": transfertraj_adapter,
    }
    for name, enc in instances.items():
        assert isinstance(enc, EmbeddingSource), name
        assert enc.source_name == name
        assert enc.dim > 0


def test_from_args(t2vec_ckpt):
    args = SimpleNamespace(ckpt=str(t2vec_ckpt), device="cpu")
    enc = EMBEDDING_SOURCES["t2vec"].from_args(args)
    assert isinstance(enc, T2vecEncoder) and enc.dim == 8

    # 缺构造参数在触达文件 IO 前就报错（from_args 的参数校验先于构造）
    with pytest.raises(ValueError):
        EMBEDDING_SOURCES["tale"].from_args(
            SimpleNamespace(ckpt="x", tokenizer=None, embedding_dim=None, device="cpu")
        )
    with pytest.raises(ValueError):
        EMBEDDING_SOURCES["trajcl"].from_args(
            SimpleNamespace(
                ckpt="x", tokenizer=None, cell_embeddings=None, device="cpu"
            )
        )
    with pytest.raises(ValueError):
        EMBEDDING_SOURCES["transfertraj"].from_args(
            SimpleNamespace(ckpt="x", assets_dir=None, device="cpu")
        )


# ---------------------------------------------------------------------------
# 行为契约（逐 adapter）
# ---------------------------------------------------------------------------


def test_t2vec_encoder(t2vec_ckpt):
    enc = T2vecEncoder(t2vec_ckpt, device="cpu")
    assert enc.dim == 8
    # coords 载荷：adapter 内部用 fit 时的自有网格离散化（原版 t2vec 协议）
    coords = [
        np.array([[104.01, 30.01], [104.02, 30.02]]),
        np.array([[104.01, 30.01]]),
        np.array([[104.01, 30.02], [104.02, 30.01], [104.03, 30.01]]),
    ]
    out = enc.encode(EmbeddingBatch(coords=coords))
    assert isinstance(out, torch.Tensor)
    assert out.shape == (3, 8) and out.dtype == torch.float32
    # GRU last hidden：batch 内长短混编与单独编码结果一致（padding 不变性）
    alone = enc.encode(EmbeddingBatch(coords=[coords[0]]))
    assert torch.allclose(alone[0], out[0], atol=1e-5)
    # 确定性
    assert torch.equal(out, enc.encode(EmbeddingBatch(coords=coords)))
    # 缺载荷报错
    with pytest.raises(ValueError):
        enc.encode(EmbeddingBatch(tokens=[["a"]]))


def test_ctle_encoder(ctle_ckpt):
    enc = CtleEncoder(ctle_ckpt, device="cpu")
    assert enc.dim == 8
    seqs = [["a0", "b0"], ["a1", "b1", "a0"]]
    ts = [[10, 70], [20, 80, 140]]
    out = enc.encode(EmbeddingBatch(tokens=seqs, timestamps=ts))
    assert out.shape == (2, 8) and out.dtype == torch.float32
    # 确定性
    assert torch.equal(out, enc.encode(EmbeddingBatch(tokens=seqs, timestamps=ts)))

    # UniTE pool_type="mean" 是全长 mean（含 pad 位置输出）：同一序列在
    # 不同 padding 宽度的 batch 里 embedding 会变化——锁定该口径特征
    single = enc.encode(EmbeddingBatch(tokens=[seqs[0]], timestamps=[ts[0]]))
    assert not torch.allclose(single[0], out[0], atol=1e-5)

    # 缺 timestamps 载荷报错
    with pytest.raises(ValueError):
        enc.encode(EmbeddingBatch(tokens=seqs))


@pytest.fixture(scope="module")
def gmvsae_adapter(gmvsae_ckpt):
    return GmvsaeEncoder(gmvsae_ckpt, device="cpu")


def test_gmvsae_encoder(gmvsae_adapter):
    assert gmvsae_adapter.dim == 8
    seqs = [["a0", "b0", "a1"], ["b1"]]
    out = gmvsae_adapter.encode(EmbeddingBatch(tokens=seqs))
    assert out.shape == (2, 8) and out.dtype == torch.float32
    # mean_z 确定性（不走重参数化采样）
    assert torch.equal(out, gmvsae_adapter.encode(EmbeddingBatch(tokens=seqs)))


def test_tale_encoder(tale_adapter):
    enc, emb = tale_adapter
    seqs = [["a0", "b0", "a1"], ["b1", "a0"]]
    out = enc.encode(EmbeddingBatch(tokens=seqs))
    assert out.shape == (2, 8) and out.dtype == torch.float32
    # masked mean：单 token 序列的 embedding = 该 token 的查表向量
    single = enc.encode(EmbeddingBatch(tokens=[["a0"]]))
    ids = enc.tokenizer.encode_locseq(["a0"])
    expected = emb.token_emb(torch.LongTensor([ids]))[0, 0]
    assert torch.allclose(single[0], expected, atol=1e-6)


def test_trajcl_encoder(trajcl_adapter):
    enc = trajcl_adapter
    assert enc.dim == 8
    coords = [
        np.array([[104.01, 30.01], [104.02, 30.02], [104.03, 30.01]]),
        np.array([[104.02, 30.02], [104.03, 30.01]]),
        np.array([[104.01, 30.02], [104.02, 30.01], [104.03, 30.02]]),
    ]
    out = enc.encode(EmbeddingBatch(coords=coords))
    assert out.shape == (3, 8) and out.dtype == torch.float32
    # 批内与拆批结果一致（masked mean 不受 batch 组成影响）
    split = torch.cat(
        [
            enc.encode(EmbeddingBatch(coords=coords[:1])),
            enc.encode(EmbeddingBatch(coords=coords[1:])),
        ],
        dim=0,
    )
    assert torch.allclose(out, split, atol=1e-5)


def test_transfertraj_plain_hparams_loads_weights_only(tmp_path):
    """transfertraj ckpt 的 hyper_parameters 为纯标量时，weights_only=True 直接可读（零告警）。"""
    import warnings

    _fill_transfertraj_assets(tmp_path)
    model = _new_transfertraj_lightning(tmp_path)
    ckpt = tmp_path / "transfertraj.ckpt"
    _save_manual_ckpt(model, ckpt)
    with warnings.catch_warnings():
        warnings.simplefilter("error", RuntimeWarning)
        adapter = TransferTrajEncoder(ckpt, tmp_path, device="cpu")
    assert adapter.dim == 32


def test_transfertraj_legacy_hparams_refused_then_opt_in(tmp_path):
    """hyper_parameters 含任意 python 对象的旧 ckpt：默认拒绝并在 opt-in 时告警放行。"""
    root = tmp_path
    _fill_transfertraj_assets(root)
    model = _new_transfertraj_lightning(root)
    ckpt = root / "legacy.ckpt"
    # 自定义类实例不在 weights_only=True 的白名单里 → 只能走 legacy pickle 协议
    hp = {**dict(model.hparams), "legacy_tag": _LegacyTag()}
    torch.save(
        {
            "state_dict": model.state_dict(),
            "hyper_parameters": hp,
        },
        ckpt,
    )
    with pytest.raises(ValueError, match="allow_legacy_checkpoint"):
        TransferTrajEncoder(ckpt, root, device="cpu")
    with pytest.warns(RuntimeWarning, match="arbitrary"):
        adapter = TransferTrajEncoder(
            ckpt, root, device="cpu", allow_legacy_checkpoint=True
        )
    assert adapter.dim == 32


def test_transfertraj_encoder(transfertraj_adapter):
    enc = transfertraj_adapter
    assert enc.dim == 32
    coords = [
        np.array([[104.01, 30.01], [104.02, 30.02], [104.03, 30.01]]),
        np.array([[104.01, 30.02], [104.02, 30.01]]),
    ]
    ts = [[0, 60, 130], [0, 90]]
    out = enc.encode(EmbeddingBatch(coords=coords, timestamps=ts))
    assert out.shape == (2, 32) and out.dtype == torch.float32
    # SCMoE router 的 randn 噪声在 eval 下仍生效：同 seed 两次编码逐位一致
    torch.manual_seed(0)
    a = enc.encode(EmbeddingBatch(coords=coords, timestamps=ts))
    torch.manual_seed(0)
    b = enc.encode(EmbeddingBatch(coords=coords, timestamps=ts))
    assert torch.equal(a, b)
    # batch 组成不变性不成立（噪声抽取量随张量形状变化），仅断言有限性
    assert torch.isfinite(out).all()
    # 缺 timestamps 载荷报错
    with pytest.raises(ValueError):
        enc.encode(EmbeddingBatch(coords=coords))
    # 缺 coords 载荷报错
    with pytest.raises(ValueError):
        enc.encode(EmbeddingBatch(tokens=[["a"]], timestamps=ts))


def test_encode_batched_matches_full(tale_adapter):
    """encode_batched 分块（含不满块）与全量 encode 逐位一致。"""
    enc, _ = tale_adapter
    seqs = [["a0", "b0"], ["b1", "a0"], ["a1"], ["a0", "a1", "b0"]]
    batch = EmbeddingBatch(tokens=seqs)
    assert torch.equal(enc.encode_batched(batch, batch_size=3), enc.encode(batch))
    assert torch.equal(enc.encode_batched(batch, batch_size=1), enc.encode(batch))


def test_embedding_batch_validation():
    with pytest.raises(ValueError):
        EmbeddingBatch()
    with pytest.raises(ValueError):
        EmbeddingBatch(tokens=[["a"]], timestamps=[[1], [2]])
    batch = EmbeddingBatch(tokens=[["a"], ["b", "c"]], timestamps=[[1], [2, 3]])
    assert len(batch) == 2
    sub = batch[:1]
    assert len(sub) == 1 and sub.tokens == (["a"],) and sub.timestamps == ([1],)
    one = batch[1]
    assert one.tokens == (["b", "c"],)
