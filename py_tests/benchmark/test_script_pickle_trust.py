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

"""脚本层作者 pickle 读取的显式信任开关单测（P6）。

脚本各自读取仓库外作者 pickle（P-PROGRAM 三方面之外的读取一律默认拒绝、
放行必须告警）：

- ``deepmove/scripts/convert.py``     L3 一次性转换边界读作者 foursquare.pk
  （py2 pickle；sha256 pin 先行、失配在 unpickle 之前拒绝）；管线本体
  （samples.py / run.sh）零 pickle——``--author_pk`` 管线分支已退役
- ``trajcl/scripts/generate_test_data.py`` + ``generate_embeddings.py``
  similarity 测试数据：writer 落开放格式 parquet，reader 零旗标读取；
  历史 ``*.pkl`` 路径仍需 ``--i-trust-this-pickle``
- ``unitraj/scripts/gen_dataset_parity_fixtures.py``  worldtrace 样本 pickle

同族 CLI 信任旗标（控制器仲裁的 scope 延伸，P2 store_true 先例）：

- ``common/scripts/evaluate.py``     ``--allow-legacy-checkpoint``（transfertraj
  ckpt 的 torch legacy pickle 协议，适配器默认拒绝）
- ``tale/scripts/eval.py``           ``--allow_gensim_pickle``（w2v predictor 的
  gensim pickle 模型，嵌入层默认拒绝）

锁定四件事：默认拒绝且报错点名信任旗标；旗标放行时 RuntimeWarning；
旗标确实存在于 argparse 面（--help 可发现）；deepmove 转换边界的 sha256
pin 失配在触达 unpickle 之前就拒绝（拒绝顺序机器锁定）。
"""

import hashlib
import importlib.util
import pickle
import subprocess
import sys
from pathlib import Path

import numpy as np
import pytest
from trajdl import CoordinateSystem, Trajectory

REPO_ROOT = Path(__file__).resolve().parents[2]
DEEPMOVE_CONVERT = REPO_ROOT / "scripts/benchmark/deepmove/scripts/convert.py"
TRAJCL_GEN_TEST_DATA = (
    REPO_ROOT / "scripts/benchmark/trajcl/scripts/generate_test_data.py"
)
TRAJCL_GEN_EMB = REPO_ROOT / "scripts/benchmark/trajcl/scripts/generate_embeddings.py"
UNITRAJ_GEN_FIX = (
    REPO_ROOT / "scripts/benchmark/unitraj/scripts/gen_dataset_parity_fixtures.py"
)
COMMON_EVALUATE = REPO_ROOT / "scripts/benchmark/common/scripts/evaluate.py"
TALE_EVAL = REPO_ROOT / "scripts/benchmark/tale/scripts/eval.py"

HELP_FLAGS = {
    DEEPMOVE_CONVERT: "--i_trust_this_pickle",
    TRAJCL_GEN_EMB: "--i-trust-this-pickle",
    COMMON_EVALUATE: "--allow-legacy-checkpoint",
    UNITRAJ_GEN_FIX: "--allow-third-party-pickle",
}


def _load_module(path: Path, name: str):
    spec = importlib.util.spec_from_file_location(name, path)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


# ── argparse 面：旗标可发现（--help 列出旗标）───────────────────────────────


@pytest.mark.parametrize("path", sorted(str(p) for p in HELP_FLAGS))
def test_flag_visible_in_help(path, monkeypatch, capsys):
    path = Path(path)
    mod = _load_module(path, f"trust_smoke_{path.parent.parent.name}_{path.stem}")
    monkeypatch.setattr(sys, "argv", ["prog", "--help"])
    with pytest.raises(SystemExit) as excinfo:
        mod.main()
    assert excinfo.value.code == 0
    assert HELP_FLAGS[path] in capsys.readouterr().out


# ── deepmove convert.py（L3 一次性转换边界）────────────────────────────────


def test_deepmove_author_pk_refused_by_default(tmp_path):
    mod = _load_module(DEEPMOVE_CONVERT, "deepmove_convert_trust")
    pk = tmp_path / "foursquare.pk"
    with pytest.raises(ValueError, match="i_trust_this_pickle"):
        mod.convert(pk, tmp_path / "out")
    # 拒绝发生在触达文件之前
    assert not pk.exists()


def test_deepmove_sha256_mismatch_refused_before_unpickle(tmp_path, monkeypatch):
    """损坏的 released pk：sha256 pin 的拒绝必须先于任何 unpickle。"""
    mod = _load_module(DEEPMOVE_CONVERT, "deepmove_convert_sha")
    pk = tmp_path / "foursquare.pk"
    # 合法 pickle 内容 + 非 released 字节 → 若触达 unpickle 就会成功执行，
    # 故用 recorder 证明 pickle.load 从未被调用。
    pk.write_bytes(pickle.dumps({"data_neural": {}, "vid_list": [], "parameters": {}}))
    reached = []

    def _recording_load(*args, **kwargs):
        reached.append(args)
        raise AssertionError("unpickle reached despite sha256 pin mismatch")

    monkeypatch.setattr(mod.pickle, "load", _recording_load)
    with pytest.raises(ValueError, match="sha256"):
        mod.convert(pk, tmp_path / "out", trust_pickle=True)
    assert not reached


def test_deepmove_shape_check_refuses_wrong_payload(tmp_path, monkeypatch):
    """digest 放行后 payload 形状核对：非作者记录形状的数据拒绝且零落盘。"""
    mod = _load_module(DEEPMOVE_CONVERT, "deepmove_convert_shape")
    pk = tmp_path / "foursquare.pk"
    payload = {
        "data_neural": {0: {"sessions": [[1, 2, 3]], "train": [0], "test": [0]}},
        "vid_list": [1, 2, 3],
        "parameters": {},
    }
    blob = pickle.dumps(payload)
    pk.write_bytes(blob)
    monkeypatch.setattr(mod, "AUTHOR_PK_SHA256", hashlib.sha256(blob).hexdigest())
    out = tmp_path / "out"
    out.mkdir()
    with pytest.raises(ValueError, match="shape"):
        mod.convert(pk, out, trust_pickle=True)
    assert list(out.iterdir()) == []


def test_deepmove_author_pk_granted_warns(tmp_path, monkeypatch):
    mod = _load_module(DEEPMOVE_CONVERT, "deepmove_convert_trust_ok")
    emitted = []
    monkeypatch.setattr(
        mod.samples, "emit_locseqdataset", lambda records, out: emitted.append(records)
    )
    monkeypatch.setattr(mod.samples, "fit_tokenizer", lambda *a, **k: None)
    pk = tmp_path / "foursquare.pk"
    payload = {
        "data_neural": {0: {"sessions": [[1, 2, 3]], "train": [0], "test": [0]}},
        "vid_list": [1, 2, 3],
        "parameters": {},
    }
    blob = pickle.dumps(payload)
    pk.write_bytes(blob)
    monkeypatch.setattr(mod, "AUTHOR_PK_SHA256", hashlib.sha256(blob).hexdigest())
    monkeypatch.setattr(mod, "AUTHOR_USERS", 1)
    monkeypatch.setattr(mod, "AUTHOR_LOCS", 3)
    monkeypatch.setattr(mod, "AUTHOR_TRAIN_SESSIONS", 1)
    monkeypatch.setattr(mod, "AUTHOR_TEST_SESSIONS", 1)
    with pytest.warns(RuntimeWarning, match="arbitrary code"):
        mod.convert(pk, tmp_path / "out", trust_pickle=True)
    assert len(emitted) == 1


# ── trajcl generate_embeddings.load_test_data ──────────────────────────────


def test_trajcl_load_test_data_refused_by_default(tmp_path):
    mod = _load_module(TRAJCL_GEN_EMB, "trajcl_gen_emb_trust")
    with pytest.raises(ValueError, match="i-trust-this-pickle"):
        mod.load_test_data(str(tmp_path / "newsimi_raw.pkl"))


def test_trajcl_load_test_data_granted_warns(tmp_path):
    mod = _load_module(TRAJCL_GEN_EMB, "trajcl_gen_emb_trust_ok")
    pkl = tmp_path / "newsimi_raw.pkl"
    pkl.write_bytes(pickle.dumps([["q1"], ["d1", "d2"]]))
    with pytest.warns(RuntimeWarning, match="arbitrary code"):
        query_list, db_list = mod.load_test_data(str(pkl), trust_pickle=True)
    assert query_list == ["q1"] and db_list == ["d1", "d2"]


def test_trajcl_newsimi_parquet_writer_reader_pair(tmp_path):
    """Tier-B pair：writer 落 parquet 开放格式，reader 零信任旗标即可读回。"""
    gen = _load_module(TRAJCL_GEN_TEST_DATA, "trajcl_gen_test_data_pair")
    emb = _load_module(TRAJCL_GEN_EMB, "trajcl_gen_emb_pair")
    q = [
        Trajectory.from_numpy(
            np.array([[1.0, 2.0], [1.5, 2.5]]),
            CoordinateSystem.Wgs84,
            entity_id="a",
        )
    ]
    db = [
        Trajectory.from_numpy(np.array([[3.0, 4.0]]), CoordinateSystem.Wgs84),
        Trajectory.from_numpy(
            np.array([[5.0, 6.0], [7.0, 8.0]]),
            CoordinateSystem.Wgs84,
            entity_id="d2",
        ),
    ]
    path = tmp_path / "newsimi_raw.parquet"
    gen.save_dataset(q, db, str(path))

    query_list, db_list = emb.load_test_data(str(path))
    assert len(query_list) == 1 and len(db_list) == 2
    np.testing.assert_allclose(
        np.asarray(query_list[0].seq, dtype=np.float64), [[1.0, 2.0], [1.5, 2.5]]
    )
    np.testing.assert_allclose(
        np.asarray(db_list[1].seq, dtype=np.float64), [[5.0, 6.0], [7.0, 8.0]]
    )
    assert str(query_list[0].coord_system) == str(CoordinateSystem.Wgs84)
    assert query_list[0].entity_id == "a"
    assert db_list[0].entity_id is None


# ── unitraj gen_dataset_parity_fixtures.main ───────────────────────────────


def test_unitraj_gen_fixtures_refused_by_default(monkeypatch):
    """转换器面（P1）统一了信任旗标：本生成器不再自带旗标，拒绝来自
    ``load_pickle_frame`` 的 ValueError，且发生在打开文件之前。
    """
    mod = _load_module(UNITRAJ_GEN_FIX, "unitraj_gen_fix_trust")
    missing = "/tmp/unitraj-gen-fix-refuse-does-not-exist.pkl"
    monkeypatch.setattr(sys, "argv", ["prog", missing])
    with pytest.raises(ValueError, match="allow_third_party_pickle"):
        mod.main()
    assert not Path(missing).exists()


# ── tale eval.py 的 gensim 旗标（scope 延伸 #2 的 CLI 面）──────────────────


def test_tale_eval_allow_gensim_pickle_visible_in_help():
    # tale eval.py 是历史 inline-entry 形态（argparse 在 __main__ 块内、无
    # main() 可导入），故走真实子进程 --help：parse_args 在重活之前退出。
    proc = subprocess.run(
        [sys.executable, str(TALE_EVAL), "--help"],
        capture_output=True,
        text=True,
        timeout=600,
    )
    assert proc.returncode == 0
    assert "--allow_gensim_pickle" in proc.stdout
