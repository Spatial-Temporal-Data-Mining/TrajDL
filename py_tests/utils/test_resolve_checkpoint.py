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

import hashlib

from trajdl.utils.path_params import resolve_checkpoint_hparams


class _FakeModel:
    path_params = ("tokenizer", "embedding_path")


def test_resolves_str_paths(tmp_path):
    ckpt = {
        "hyper_parameters": {
            "tokenizer": "old/tokenizer.json",
            "embedding_path": "old/emb.pt",
            "lr": 0.001,
        }
    }
    result = resolve_checkpoint_hparams(ckpt, tmp_path, _FakeModel)
    assert result["hyper_parameters"]["tokenizer"] == str(
        tmp_path / "old/tokenizer.json"
    )
    assert result["hyper_parameters"]["lr"] == 0.001  # non-path unchanged


def test_resolves_dict_paths(tmp_path):
    ckpt = {
        "hyper_parameters": {
            "tokenizer": {"vocab": "old/v.json", "config": "old/c.json"}
        }
    }
    result = resolve_checkpoint_hparams(ckpt, tmp_path, _FakeModel)
    assert result["hyper_parameters"]["tokenizer"]["vocab"] == str(
        tmp_path / "old/v.json"
    )


def test_absolute_paths_unchanged(tmp_path):
    ckpt = {"hyper_parameters": {"tokenizer": "/abs/path/tok.json"}}
    result = resolve_checkpoint_hparams(ckpt, tmp_path, _FakeModel)
    assert result["hyper_parameters"]["tokenizer"] == "/abs/path/tok.json"


def test_file_not_mutated(tmp_path):
    import torch

    ckpt_path = tmp_path / "model.ckpt"
    ckpt = {"hyper_parameters": {"tokenizer": "rel/tok.json"}, "state_dict": {}}
    torch.save(ckpt, ckpt_path)
    sha_before = hashlib.sha256(ckpt_path.read_bytes()).hexdigest()
    loaded = torch.load(ckpt_path, weights_only=True)
    resolve_checkpoint_hparams(loaded, tmp_path, _FakeModel)
    sha_after = hashlib.sha256(ckpt_path.read_bytes()).hexdigest()
    assert sha_before == sha_after
