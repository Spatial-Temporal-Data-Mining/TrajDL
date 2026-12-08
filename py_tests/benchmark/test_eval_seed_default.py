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

"""EVAL_SEED 默认钉 42 单测（WS1 Task 6，SD-2 判据）。

三件事：

1. **SD-2 判据指纹（前置）**：``transfertraj`` 的 ``eval.sh``（UniTE 统一矩阵退役后 SD-2 唯一存活入口——``unite`` 侧 ``eval.sh`` 与两个 eval-only 云平台入口均已随矩阵删除）的评估入口必须携带默认值表达式 ``EVAL_SEED:-42``，且旧的
   留空裸透传指纹 ``${EVAL_SEED:-}"`` 必须消失——留空 / 裸透传导致 OS 熵 = 违规；
2. **数值校验 fail-fast**：Task 6 review 后守卫块已前置于 ckpt 解析（``ls``/``python -c``）与
   评估循环之前，故 ``EVAL_SEED=abc bash <eval.sh>`` 无需任何数据即秒级挂在守卫——
   ``TestEvalShGuardPrecedesHeavyWork`` 直接跑真脚本坐实这一点（免 unitraj 旁路）；
   另从 ``eval.sh`` 抽出 EVAL_SEED 默认 + 守卫 + SEED_ARGS 构造块，灌进临时 bash
   harness（同 ``test_trajcl_seed_chain`` 对 steps 的做法），逐值断言非法值（``abc`` /
   负数 / 浮点 / 空格）立即以点名 ``EVAL_SEED`` 的错误退出，合法值翻译为 ``--seed <N>``；
3. **默认 42 恒透传**：EVAL_SEED 未设时 harness 输出 ``--seed 42``
   （留空不传时 eval 走 OS 熵，属违规形态），验证"评估默认确定性"契约
   的行为变更已生效。
"""

import re
import subprocess
from pathlib import Path

import pytest

REPO_ROOT = Path(__file__).resolve().parents[2]

EVAL_SHS = [
    REPO_ROOT / "scripts" / "benchmark" / "transfertraj" / "eval.sh",
]
EVAL_SH_IDS = ["transfertraj"]

# 两个 eval-only 云平台入口（unite_eval_leakfix / unitraj_unite_eval）随 UniTE
# 统一矩阵退役，SD-2 的云平台面清空，仅余 transfertraj/eval.sh；曾经的
# 平台 wrapper 参数表与配套测随之删除（开源命名卫生的 "dl"+"c" 拼接惯用法见
# 同目录 test_container_output_dir_sentinel.py，本文件已无平台脚本可指涉）。


def _seed_block(eval_sh: Path) -> str:
    """抽取 eval.sh 的 EVAL_SEED 默认 + 守卫 + SEED_ARGS 构造块（真源，不复制粘贴）。"""
    lines = eval_sh.read_text().splitlines()
    start = next(
        i
        for i, line in enumerate(lines)
        if line.startswith('EVAL_SEED="${EVAL_SEED:-42}"')
    )
    end = next(
        i
        for i, line in enumerate(lines)
        if line.startswith("SEED_ARGS=(") and "--seed" in line
    )
    assert start < end, f"守卫块内 SEED_ARGS 出现在 EVAL_SEED 默认之前: {eval_sh}"
    return "\n".join(lines[start : end + 1]) + "\n"


def _run_seed_block(block: str, tmp_path: Path, seed_env: str | None):
    """把守卫块灌进临时 harness 实跑；stdout 末行回显 SEED_ARGS 实际内容。"""
    harness = tmp_path / "seed_block.sh"
    harness.write_text(
        "set -euo pipefail\n" + block + 'echo "SEED_ARGS=[${SEED_ARGS[*]-}]"\n'
    )
    env = {"PATH": "/usr/bin:/bin", "HOME": str(tmp_path)}
    if seed_env is not None:
        env["EVAL_SEED"] = seed_env
    return subprocess.run(
        ["bash", str(harness)],
        capture_output=True,
        text=True,
        env=env,
        timeout=30,
    )


class TestSD2Fingerprint:
    """SD-2 判据指纹：入口默认值表达式 EVAL_SEED:-42。"""

    @pytest.mark.parametrize("eval_sh", EVAL_SHS, ids=EVAL_SH_IDS)
    def test_eval_sh_carries_default_42_fingerprint(self, eval_sh):
        text = eval_sh.read_text()
        assert "EVAL_SEED:-42" in text
        # 旧的留空裸透传（SD-2 违规形态）必须消失
        assert '"${EVAL_SEED:-}"' not in text
        assert re.search(r"EVAL_SEED=\"\$\{EVAL_SEED:-\}\"", text) is None

    @pytest.mark.parametrize("sh", EVAL_SHS, ids=EVAL_SH_IDS)
    @pytest.mark.subprocess
    def test_bash_syntax_ok(self, sh):
        proc = subprocess.run(
            ["bash", "-n", str(sh)], capture_output=True, text=True, timeout=30
        )
        assert proc.returncode == 0, proc.stderr


@pytest.mark.subprocess
class TestEvalSeedGuard:
    """从两 eval.sh 抽取守卫块实跑：数值校验 fail-fast + 默认 42 恒透传。"""

    @pytest.mark.parametrize("eval_sh", EVAL_SHS, ids=EVAL_SH_IDS)
    @pytest.mark.parametrize("bad", ["abc", "-3", "4.2", " ", "0x2a"])
    def test_invalid_value_fails_fast_naming_eval_seed(self, eval_sh, tmp_path, bad):
        proc = _run_seed_block(_seed_block(eval_sh), tmp_path, bad)
        assert proc.returncode != 0
        # 报错面必须点名 EVAL_SEED（禁止裸退出 / 静默回退）
        assert "EVAL_SEED must be a non-negative integer" in proc.stderr

    @pytest.mark.parametrize("eval_sh", EVAL_SHS, ids=EVAL_SH_IDS)
    def test_unset_seed_defaults_to_42(self, eval_sh, tmp_path):
        """核心行为契约：未设 EVAL_SEED 也恒发 --seed 42，eval 不走 OS 熵。"""
        proc = _run_seed_block(_seed_block(eval_sh), tmp_path, None)
        assert proc.returncode == 0, proc.stderr
        assert "SEED_ARGS=[--seed 42]" in proc.stdout

    @pytest.mark.parametrize("eval_sh", EVAL_SHS, ids=EVAL_SH_IDS)
    @pytest.mark.parametrize("good", ["0", "42", "43"])
    def test_valid_seed_translates_to_cli(self, eval_sh, tmp_path, good):
        proc = _run_seed_block(_seed_block(eval_sh), tmp_path, good)
        assert proc.returncode == 0, proc.stderr
        assert f"SEED_ARGS=[--seed {good}]" in proc.stdout


@pytest.mark.subprocess
class TestEvalShGuardPrecedesHeavyWork:
    """守卫已前置于 ckpt 解析（ls|python -c）与评估循环之前：真脚本免桩免数据即秒级失败。

    Task 6 review 前守卫排在 ckpt 解析之后，宿主无数据时脚本会先挂在 ``ls``（拿不到点
    名 EVAL_SEED 的报错）；前移后 ``EVAL_SEED=abc bash <eval.sh>`` 直接死在守卫——存活入口
    transfertraj 真脚本即可测（unite 侧随统一矩阵退役），不再需要 unitraj 旁路。
    """

    @pytest.mark.parametrize("eval_sh", EVAL_SHS, ids=EVAL_SH_IDS)
    def test_non_numeric_seed_aborts_before_any_heavy_work(self, eval_sh, tmp_path):
        proc = subprocess.run(
            ["bash", str(eval_sh)],
            cwd=REPO_ROOT,
            env={
                "PATH": "/usr/bin:/bin",
                "HOME": str(tmp_path),
                # 不给 ADAPTER（transfertraj 硬编码 transfertraj），
                # 默认要走 ckpt ls|python -c；守卫前移后应先于该块触发。
                "RUN_DIR": str(tmp_path / "run"),  # 防御：万一漏网也不碰真实产物
                "EVAL_SEED": "abc",
            },
            capture_output=True,
            text=True,
            timeout=60,
        )
        assert proc.returncode != 0
        assert "EVAL_SEED must be a non-negative integer" in proc.stderr
        # 守卫在 ckpt 解析之前——绝不该走到 ckpt 回显，更不该拉起 evaluate.py（宿主无此件）
        assert "eval ckpt:" not in proc.stdout
        assert "evaluate.py" not in proc.stderr
