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

"""scripts/main.py run_dir 路径解析的回归测试。

背景：#230 yaml sweep 把 ts_bucketizer/loc_bucketizer 从嵌套
{class_path, init_args: {path}} 拍平成纯路径字符串后，_resolve_config_paths
的 bucketizer 分支只调 resolve_nested_path（对字符串入参静默 no-op），
路径未被重写为 run_dir 绝对路径，外部调度容器 fit/test 在 jsonargparse 实例化时
报 No such file or directory（STLSTM 冒烟两次快速失败的真因）。
"""

import importlib.util
from pathlib import Path

import pytest

REPO_SCRIPTS = Path(__file__).resolve().parents[2] / "scripts"


@pytest.fixture(scope="module")
def main_cli():
    spec = importlib.util.spec_from_file_location(
        "trajdl_main_cli", REPO_SCRIPTS / "main.py"
    )
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def _make_cli(mod, config):
    cli = object.__new__(mod.TrajDLCLI)
    cli.config = config
    return cli


def _stlstm_config():
    return {
        "model": {
            "class_path": "trajdl.algorithms.loc_pred.stlstm.STLSTMModule",
            "init_args": {
                "tokenizer": "output/gowalla/tokenizer.json",
                "ts_bucketizer": "output/gowalla/ts_bucketizer.json",
                "loc_bucketizer": "output/gowalla/loc_bucketizer.json",
                "loc_emb_layer": {
                    "class_path": "trajdl.algorithms.embeddings.base.Word2VecEmbedding",
                    "init_args": {
                        "tokenizer": {
                            "class_path": "trajdl.tokenizers.locseq.LocSeqTokenizer.load_pretrained",
                            "init_args": {"path": "output/gowalla/tokenizer.json"},
                        },
                        "model_path": "output/gowalla/word2vec.model",
                    },
                },
            },
        },
        "data": {
            "class_path": "trajdl.datasets.modules.stlstm.STLSTMDataModule",
            "init_args": {
                "tokenizer": "output/gowalla/tokenizer.json",
                "ts_bucketizer": "output/gowalla/ts_bucketizer.json",
                "loc_bucketizer": "output/gowalla/loc_bucketizer.json",
            },
        },
    }


def test_plain_string_bucketizers_resolved(main_cli, tmp_path):
    """#230 sweep 后的契约形态：纯路径字符串必须解析到 run_dir 绝对路径."""
    config = _stlstm_config()
    _make_cli(main_cli, config)._resolve_config_paths(tmp_path)

    model = config["model"]["init_args"]
    for key in ("tokenizer", "ts_bucketizer", "loc_bucketizer"):
        assert model[key] == str(tmp_path / "output/gowalla" / f"{key}.json"), key

    data = config["data"]["init_args"]
    for key in ("tokenizer", "ts_bucketizer", "loc_bucketizer"):
        assert data[key] == str(tmp_path / "output/gowalla" / f"{key}.json")

    emb = config["model"]["init_args"]["loc_emb_layer"]["init_args"]
    assert emb["model_path"] == str(tmp_path / "output/gowalla/word2vec.model")
    assert emb["tokenizer"]["init_args"]["path"] == str(
        tmp_path / "output/gowalla/tokenizer.json"
    )


def test_nested_dict_bucketizers_still_resolved(main_cli, tmp_path):
    """旧嵌套 class_path/init_args 形态保持兼容（resolve_nested_path 分支）."""
    config = {
        "model": {
            "init_args": {
                "ts_bucketizer": {
                    "class_path": "trajdl.tokenizers.slot.Bucketizer.load",
                    "init_args": {"path": "output/gowalla/ts_bucketizer.json"},
                },
            }
        }
    }
    _make_cli(main_cli, config)._resolve_config_paths(tmp_path)

    bucketizer = config["model"]["init_args"]["ts_bucketizer"]
    assert bucketizer["init_args"]["path"] == str(
        tmp_path / "output/gowalla/ts_bucketizer.json"
    )


def test_absolute_paths_untouched(main_cli, tmp_path):
    """已是绝对路径的值不被二次拼接."""
    config = _stlstm_config()
    config["model"]["init_args"]["ts_bucketizer"] = "/data/abs/ts_bucketizer.json"
    _make_cli(main_cli, config)._resolve_config_paths(tmp_path)

    assert (
        config["model"]["init_args"]["ts_bucketizer"] == "/data/abs/ts_bucketizer.json"
    )


def test_callback_dirpath_namespace_list_resolved(main_cli, tmp_path):
    """外部调度容器跑 trjsr 时暴露的回归：LightningCLI 的 trainer.callbacks 元素与
    init_args 是 Namespace（非 dict），isinstance(dict) 守卫曾使 dirpath
    解析静默跳过，ModelCheckpoint 落到相对 CWD 的错误目录.
    """
    from jsonargparse import Namespace

    cb = Namespace(
        class_path="lightning.pytorch.callbacks.ModelCheckpoint",
        init_args=Namespace(dirpath="output/porto/lightning_logs", monitor="val_loss"),
    )
    es = Namespace(
        class_path="lightning.pytorch.callbacks.EarlyStopping",
        init_args=Namespace(monitor="val_loss", patience=3),
    )
    config = {
        "trainer": {
            "default_root_dir": "output/run",
            "callbacks": [cb, es],
        }
    }
    _make_cli(main_cli, config)._resolve_config_paths(tmp_path)

    assert cb.init_args.dirpath == str(tmp_path / "output/porto/lightning_logs")
    assert cb.init_args.monitor == "val_loss"


def test_callback_dirpath_plain_dict_still_resolved(main_cli, tmp_path):
    """yaml 里 callbacks 为纯 dict 列表的历史形态保持兼容."""
    config = {
        "trainer": {
            "callbacks": [
                {
                    "class_path": "lightning.pytorch.callbacks.ModelCheckpoint",
                    "init_args": {"dirpath": "ckpt/dir", "monitor": "val_loss"},
                }
            ]
        }
    }
    _make_cli(main_cli, config)._resolve_config_paths(tmp_path)

    cb = config["trainer"]["callbacks"][0]
    assert cb["init_args"]["dirpath"] == str(tmp_path / "ckpt/dir")
