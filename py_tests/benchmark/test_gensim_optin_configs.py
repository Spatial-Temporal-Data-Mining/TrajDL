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

"""Benchmark 面 gensim w2v 自产产物的显式 opt-in 账本锁（gensim-optin 波）。

P6 把 gensim w2v pickle 读取焊在 ``allow_gensim_pickle=False``（默认拒绝）之后，
benchmark 里所有消费"本仓自产 w2v 模型文件"的流程必须自己放行——writer 全部是
本仓 train 路径（tuler/stlstm 的 pretrain.sh → scripts/word2vec.py；tale 的
w2v 底座 cell → W2VTrainingFramework KeyedVectors 导出或 scripts/word2vec.py），
来源完整，opt-in 是有据的。本测试把这本账钉死：

- 放行面（8 个 yaml init_args + 1 处 shell CLI）：
  tuler 5 个配置的 ``model.init_args.allow_gensim_pickle: true``；
  tale finetune_w2v_{ns,hs}.yaml 与 stlstm gowalla_config.yaml 里
  Word2VecEmbedding 子类的 ``init_args.allow_gensim_pickle: true``；
  tale run.sh 的 w2v eval 调用带 ``--allow_gensim_pickle``。
- 边界（不得放行的面）：t2vec 配置（无 embedding_path → SimpleEmbedding）、
  tale w2v 底座 cell（w2v_*_pretrain + city_*_w2v，只写不读）、tale random
  基线、trajcl（torch.save / torch.load(weights_only=True) 面）都不携带该旗标。
- 库面默认值不变：TULER / T2VEC / Word2VecEmbedding 的
  ``allow_gensim_pickle`` 默认值仍为 False——放行只发生在 benchmark 配置，
  库的默认拒绝语义与 test_t2vec.py / test_tuler.py 的拒绝锁互不侵入。
"""

import inspect
from pathlib import Path

import yaml
from trajdl.algorithms.embeddings.base import Word2VecEmbedding
from trajdl.algorithms.t2vec import T2VEC
from trajdl.algorithms.tuler import TULER

REPO_ROOT = Path(__file__).resolve().parents[2]
BENCH = REPO_ROOT / "scripts" / "benchmark"

W2V_EMBEDDING = "trajdl.algorithms.embeddings.base.Word2VecEmbedding"

# 放行面：tuler 5 个 w2v 嵌入臂配置
TULER_CONFIGS = (
    "tuler/configs/brightkite_config.yaml",
    "tuler/configs/gowalla_config.yaml",
    "tuler/configs/gowalla_bilstm.yaml",
    "tuler/configs/gowalla_gru1.yaml",
    "tuler/configs/gowalla_gru2.yaml",
)
# 放行面：Word2VecEmbedding 子类 spec 藏在 init_args 深处的配置
# （rel -> 该 spec 在有效配置里的按键路径）
EMBEDDING_SPEC_CONFIGS = (
    (
        "tale/configs/finetune_w2v_ns.yaml",
        ("model", "init_args", "predictor", "init_args", "embedding_layer"),
    ),
    (
        "tale/configs/finetune_w2v_hs.yaml",
        ("model", "init_args", "predictor", "init_args", "embedding_layer"),
    ),
    ("stlstm/configs/gowalla_config.yaml", ("model", "init_args", "loc_emb_layer")),
)
# 边界：不得携带旗标的 w2v 相邻面（只写不读 / 无 gensim 读取）
NON_OPTIN_CONFIGS = (
    "t2vec/configs/porto_config.yaml",
    "tale/configs/w2v_ns_pretrain.yaml",
    "tale/configs/w2v_hs_pretrain.yaml",
    "tale/configs/random.yaml",
    "trajcl/configs/porto_config.yaml",
    "trajcl/configs/porto_config_aligned.yaml",
)


def _load(rel):
    return yaml.safe_load((BENCH / rel).read_text(encoding="utf-8"))


# ── 放行面：yaml init_args ───────────────────────────────────────────────────


def test_tuler_w2v_arms_opt_in():
    for rel in TULER_CONFIGS:
        init_args = _load(rel)["model"]["init_args"]
        assert rel.startswith("tuler/") and "embedding_path" in init_args, rel
        assert init_args["allow_gensim_pickle"] is True, rel


def test_w2v_embedding_layer_specs_opt_in():
    for rel, spec_path in EMBEDDING_SPEC_CONFIGS:
        node = _load(rel)
        for key in spec_path:
            node = node[key]
        assert node["class_path"] == W2V_EMBEDDING, rel
        assert node["init_args"]["allow_gensim_pickle"] is True, rel


def test_tale_run_sh_w2v_eval_passes_cli_flag():
    run_sh = (BENCH / "tale/run.sh").read_text(encoding="utf-8")
    w2v_lines = [
        line
        for line in run_sh.splitlines()
        if "--predictor_embedding w2v" in line and "EVAL_EXTRA_ARGS" in line
    ]
    assert len(w2v_lines) == 1, w2v_lines
    assert "--allow_gensim_pickle" in w2v_lines[0]


# ── 边界：不消费 gensim pickle 的面不得携带旗标 ─────────────────────────────


def test_non_consuming_faces_do_not_opt_in():
    for rel in NON_OPTIN_CONFIGS:
        assert "allow_gensim_pickle" not in (BENCH / rel).read_text(
            encoding="utf-8"
        ), rel
    # t2vec 配置连 embedding_path 都没有（SimpleEmbedding 面）
    assert (
        "embedding_path"
        not in _load("t2vec/configs/porto_config.yaml")["model"]["init_args"]
    )


# ── 库面默认值：放行只发生在 benchmark，默认拒绝语义不变 ────────────────────


def test_library_defaults_remain_refusing():
    for factory in (TULER, T2VEC, Word2VecEmbedding):
        param = inspect.signature(factory.__init__).parameters["allow_gensim_pickle"]
        assert param.default is False, factory
