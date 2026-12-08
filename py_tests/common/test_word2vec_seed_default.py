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

"""w2v 底座 ASSET 层钉死单测（WS1 Task 5，ASSET 层恒 42 约定）。

覆盖两件事：

1. ``scripts/word2vec.py`` 的 argparse ``--seed`` 默认值必须为 42（ASSET 层
   恒 42）。解析器构建内联在 ``main()`` 里且 ``parse_args`` 紧跟其后，无法
   只导入 parser；直接 import 又会拉起 gensim/trajdl 重依赖——故走 AST
   静态取 ``add_argument("--seed", ...)`` 的 ``default`` 字面量，零导入、
   零训练、宿主安全；
2. shell 侧 ASSET_SEED 载体与数值校验指纹（ tale run.sh 的 w2v 分支不得再
   跟随 SEED；stlstm / tuler pretrain.sh 的 ``--seed 42`` 字面量必须换成
   ``${ASSET_SEED:-42}`` 且带 ``^[0-9]+$`` fail-fast）。行为面由 ``bash -n``
   （test.sh 常规跑）与本指纹断言共同覆盖，不实际训练 w2v。
"""

import ast
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[2]
WORD2VEC_PY = REPO_ROOT / "scripts" / "word2vec.py"
TALE_RUN_SH = REPO_ROOT / "scripts" / "benchmark" / "tale" / "run.sh"
STLSTM_PRETRAIN_SH = REPO_ROOT / "scripts" / "benchmark" / "stlstm" / "pretrain.sh"
TULER_PRETRAIN_SH = REPO_ROOT / "scripts" / "benchmark" / "tuler" / "pretrain.sh"


def _argparse_default(source: str, flag: str) -> object:
    """从源码 AST 中取出 ``add_argument(flag, ... default=X ...)`` 的字面量默认值。"""
    tree = ast.parse(source)
    for node in ast.walk(tree):
        if (
            isinstance(node, ast.Call)
            and isinstance(node.func, ast.Attribute)
            and node.func.attr == "add_argument"
            and node.args
            and isinstance(node.args[0], ast.Constant)
            and node.args[0].value == flag
        ):
            for kw in node.keywords:
                if kw.arg == "default":
                    return ast.literal_eval(kw.value)
            return None  # 显式声明了该 flag 但没有 default
    raise AssertionError(f"argparse 中未找到 {flag}")


class TestWord2VecSeedDefault:
    """word2vec.py ``--seed`` 默认值 = ASSET 层恒 42。"""

    def test_seed_default_is_asset_layer_42(self):
        assert _argparse_default(WORD2VEC_PY.read_text(), "--seed") == 42


class TestShellAssetSeedCarriers:
    """三个 shell 的 ASSET_SEED 载体与数值 fail-fast 指纹。"""

    def test_tale_run_sh_w2v_follows_asset_seed_not_seed(self):
        src = TALE_RUN_SH.read_text()
        # 修复前活例：w2v 底座跟随 SEED，数据侧方差混入 5-seed 数字
        assert '--seed "${SEED:-42}"' not in src
        assert '--seed "${ASSET_SEED:-42}"' in src
        # 分支入口的数值校验 fail-fast，报错面点名 ASSET_SEED（禁止静默回退）
        assert '[[ "${ASSET_SEED:-42}" =~ ^[0-9]+$ ]]' in src
        assert "ASSET_SEED must be" in src

    def test_pretrain_scripts_use_asset_seed_with_guard(self):
        for sh in (STLSTM_PRETRAIN_SH, TULER_PRETRAIN_SH):
            src = sh.read_text()
            assert "--seed 42" not in src, f"{sh.name}: 字面量应换成 ASSET_SEED 载体"
            assert '--seed "${ASSET_SEED:-42}"' in src, sh.name
            assert '[[ "${ASSET_SEED:-42}" =~ ^[0-9]+$ ]]' in src, sh.name
            assert "ASSET_SEED must be" in src, sh.name
