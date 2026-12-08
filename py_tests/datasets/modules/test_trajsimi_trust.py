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

"""TrajSimiDataModule 的 simi-dict pickle 拒绝单测（owner ruling 7 退役波）。

``traj_simi_dict_{metric}.pkl`` 是作者分发产物（仓库内无任何 writer），读取走
pickle＝执行文件内任意代码。P5 曾以 ``allow_legacy_pickle_simi`` 信任旗标把它
降级为显式 opt-in；owner ruling 7 把这扇门整体拆掉：开放 npz 是
唯一服务面，``data_dir`` 里放着 .pkl 只能报错（报错点名退役与
``save_simi_dict`` 再生路径），任何旗标都打不开它。本文件锁定 **DataModule 经
setup() 走这面拒绝墙** 的端到端形态：植入会在反序列化时执行副作用的 pickle，
断言副作用从未发生（齿：不是"恰好没读"，而是"没有路能读"）。
"""

import pickle

import pytest
from trajdl.datasets.modules.trajsimi import (
    TrajSimiDataModule,
    save_simi_dict,
)


class _Exploder:
    """反序列化即执行 ``__reduce__`` 指向的副作用（写下 marker 文件）。"""

    def __init__(self, marker: str):
        self.marker = marker

    def __reduce__(self):
        return (open, (self.marker, "w"))


def _planted_pkl(tmp_path, name="traj_simi_dict_edr.pkl"):
    """种一份"毒" pkl：合法文件名，任何 unpickle 尝试都会留下 marker 证据。"""
    marker = tmp_path / "unpickled.marker"
    pkl = tmp_path / name
    pkl.write_bytes(pickle.dumps(_Exploder(str(marker))))
    return pkl, marker


class _FakeTrajectoryDataset:
    """替身：setup() 只需要 iter_as_seqs() 返回可数序列。"""

    @classmethod
    def load(cls, path):
        return cls()

    def iter_as_seqs(self):
        return iter([object(), object(), object(), object()])


def _module(tmp_path, tokenizer=None, **kwargs):
    return TrajSimiDataModule(
        data_dir=str(tmp_path),
        metric="edr",
        tokenizer=tokenizer if tokenizer is not None else object(),
        **kwargs,
    )


def test_setup_refuses_planted_pkl_unconditionally(tmp_path, monkeypatch):
    """.pkl 在位 → setup() 拒绝且报错点名退役；unpickle 副作用零发生。"""
    import trajdl.datasets.modules.trajsimi as trajsimi_mod

    monkeypatch.setattr(trajsimi_mod, "TrajectoryDataset", _FakeTrajectoryDataset)
    _planted_pkl(tmp_path)

    dm = _module(tmp_path)
    with pytest.raises(ValueError, match="retired"):
        dm.setup()
    with pytest.raises(ValueError, match="save_simi_dict"):
        dm.setup()
    assert dm.train_simi_matrix is None
    assert not (tmp_path / "unpickled.marker").exists()


def test_setup_accepts_no_trust_flag_anymore(tmp_path):
    """退役是拆臂不是静默接受：旧信任旗标作为参数已不存在（TypeError）。"""
    with pytest.raises(TypeError, match="unexpected keyword"):
        _module(tmp_path, allow_legacy_pickle_simi=True)


def test_setup_refuses_when_neither_format_present(tmp_path, monkeypatch):
    """开放格式不存在 → FileNotFoundError 点名 npz 与 save_simi_dict。"""
    import trajdl.datasets.modules.trajsimi as trajsimi_mod

    monkeypatch.setattr(trajsimi_mod, "TrajectoryDataset", _FakeTrajectoryDataset)
    dm = _module(tmp_path)
    with pytest.raises(FileNotFoundError, match="save_simi_dict"):
        dm.setup()


def test_setup_serves_npz_beside_a_planted_pkl(tmp_path, monkeypatch):
    """npz 在位即服务；同目录"毒" pkl 永远不被触碰（无副作用证据）。"""
    import numpy as np
    import trajdl.datasets.modules.trajsimi as trajsimi_mod

    monkeypatch.setattr(trajsimi_mod, "TrajectoryDataset", _FakeTrajectoryDataset)
    save_simi_dict(
        tmp_path / "traj_simi_dict_edr.npz",
        np.zeros((4, 4)),
        np.zeros((4, 4)),
        np.zeros((4, 4)),
        2.0,
    )
    _planted_pkl(tmp_path)

    dm = _module(tmp_path)
    dm.setup()
    assert dm.train_simi_matrix is not None
    assert len(dm.train_ds) == 2 and len(dm.val_ds) == 0 and len(dm.test_ds) == 2
    assert not (tmp_path / "unpickled.marker").exists()
