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

"""simi-dict persistence: open npz container, manifest gates, pickle refusal."""

import pickle

import numpy as np
import pytest
from trajdl.datasets.modules.trajsimi import (
    SIMI_DICT_FORMAT,
    SIMI_DICT_MATRIX_MEMBERS,
    SIMI_DICT_SCHEMA_VERSION,
    load_simi_dict,
    save_simi_dict,
)

_RNG = np.random.default_rng(20261202)
_TRAINS = _RNG.random((4, 4))
_EVALS = _RNG.random((3, 3))
_TESTS = _RNG.random((2, 2))
_MAX = 1.0


class _Exploder:
    """反序列化即执行 ``__reduce__`` 指向的副作用（写下 marker 文件）。"""

    def __init__(self, marker: str):
        self.marker = marker

    def __reduce__(self):
        return (open, (self.marker, "w"))


def test_simi_dict_npz_roundtrip(tmp_path):
    path = tmp_path / "traj_simi_dict_edr.npz"
    save_simi_dict(path, _TRAINS, _EVALS, _TESTS, _MAX)
    with open(path, "rb") as f:
        assert f.read(4) == b"PK\x03\x04"  # 开放 zip 容器，非 pickle
    with np.load(path, allow_pickle=False) as archive:
        # 冻结 manifest：format/schema_version + 3 矩阵(float64 2-D) + max_distance(0-d)
        assert set(archive.files) == {
            "format",
            "schema_version",
            *SIMI_DICT_MATRIX_MEMBERS,
            "max_distance",
        }
        assert str(archive["format"][()]) == SIMI_DICT_FORMAT
        assert str(archive["schema_version"][()]) == SIMI_DICT_SCHEMA_VERSION
        for name in SIMI_DICT_MATRIX_MEMBERS:
            assert archive[name].dtype == np.dtype(np.float64), name
            assert archive[name].ndim == 2, name
    trains, evals, tests, max_distance = load_simi_dict(path)
    assert trains.dtype == np.float64
    assert np.array_equal(trains, _TRAINS)
    assert np.array_equal(evals, _EVALS)
    assert np.array_equal(tests, _TESTS)
    assert max_distance == pytest.approx(_MAX)


def test_simi_dict_save_rejects_bad_inputs(tmp_path):
    path = tmp_path / "x.npz"
    with pytest.raises(ValueError, match="square"):
        save_simi_dict(path, np.ones((3, 4)), _EVALS, _TESTS, _MAX)
    with pytest.raises(ValueError, match="max_distance"):
        save_simi_dict(path, _TRAINS, _EVALS, _TESTS, 0.0)


def test_simi_dict_npz_manifest_deviations_rejected(tmp_path):
    src = tmp_path / "src.npz"
    save_simi_dict(src, _TRAINS, _EVALS, _TESTS, _MAX)
    with np.load(src, allow_pickle=False) as archive:
        members = {name: archive[name] for name in archive.files}

    dropped = dict(members)
    dropped.pop("evals_simi")
    path = tmp_path / "missing.npz"
    with open(path, "wb") as f:
        np.savez(f, **dropped)
    with pytest.raises(ValueError, match="deviate from the manifest"):
        load_simi_dict(path)

    retyped = dict(members)
    retyped["trains_simi"] = retyped["trains_simi"].astype(np.float32)
    path = tmp_path / "retyped.npz"
    with open(path, "wb") as f:
        np.savez(f, **retyped)
    with pytest.raises(ValueError, match="trains_simi"):
        load_simi_dict(path)

    zeroed = dict(members)
    zeroed["max_distance"] = np.float64(0.0)
    path = tmp_path / "zero.npz"
    with open(path, "wb") as f:
        np.savez(f, **zeroed)
    with pytest.raises(ValueError, match="max_distance"):
        load_simi_dict(path)


def test_simi_dict_refuses_legacy_pickle_always(tmp_path):
    """退役后 .pkl 无条件拒绝：报错点名退役与代码执行风险，且无旗标可开。"""
    path = tmp_path / "traj_simi_dict_edr.pkl"
    with open(path, "wb") as f:
        pickle.dump((_TRAINS.tolist(), _EVALS.tolist(), _TESTS.tolist(), _MAX), f)
    with pytest.raises(ValueError, match="retired"):
        load_simi_dict(path)
    with pytest.raises(ValueError, match="remote code execution"):
        load_simi_dict(path)
    # 旧信任旗标参数已随臂拆除（TypeError，而非静默接受）
    with pytest.raises(TypeError, match="unexpected keyword"):
        load_simi_dict(path, allow_legacy_pickle_simi=True)


def test_simi_dict_never_unpickles(tmp_path):
    """齿：植入反序列化即留痕的 pickle，拒绝路径必须零副作用。"""
    path = tmp_path / "evil.pkl"
    with open(path, "wb") as f:
        pickle.dump(_Exploder(str(tmp_path / "unpickled.marker")), f)
    with pytest.raises(ValueError, match="retired"):
        load_simi_dict(path)
    assert not (tmp_path / "unpickled.marker").exists()


def test_simi_dict_data_module_prefers_npz(tmp_path):
    # DataModule 读开放 npz；setup() 的归一化逻辑不在本切片改动范围
    from trajdl.datasets.modules.trajsimi import TrajSimiDataModule

    data_dir = tmp_path
    npz = data_dir / "traj_simi_dict_edr.npz"
    pkl = data_dir / "traj_simi_dict_edr.pkl"
    save_simi_dict(npz, _TRAINS, _EVALS, _TESTS, _MAX)
    with open(pkl, "wb") as f:  # 故意放一份"毒" pkl：npz 优先则不会被读
        pickle.dump((_TRAINS.tolist(), _EVALS.tolist(), _TESTS.tolist(), _MAX), f)
    dm = TrajSimiDataModule(data_dir=str(data_dir), metric="edr", tokenizer=object())
    trains_simi, evals_simi, tests_simi, max_distance = load_simi_dict(npz)
    assert np.array_equal(trains_simi, _TRAINS)
    assert not hasattr(dm, "allow_legacy_pickle_simi")
    with pytest.raises(ValueError, match="retired"):
        load_simi_dict(pkl)
