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

"""unitraj USE_SMALL_DATASET 接线测试（把 N 翻译成下游参数，WS4 wave-final review）。

背景：unitraj run.sh 数据 staging 段的反面教材形态是手工拼串
``SMALL_ROWS_ARGS=(--max-rows "${USE_SMALL_DATASET}")``：无 int 守卫，负数经
argparse int 解析后 ``rows[:max_rows]`` 静默变成"全量减 N"（0 则空跑），违反
「正整数 + 不允许非法值静默全量跑完」家规。本测锁定迁移到 stage_lib
``small_dataset_args "--max-rows"`` 后的四层行为：

1. 未设 → convert 调用无 ``--max-rows``、无 [Override]/capped-conversion 打点；
2. ``100`` → convert 实收 ``--max-rows 100`` + [Override] 打点（本家 capped
   conversion 提示同屏）；
3. ``-5`` / ``0`` / ``abc`` → rc=1 + 逐字 stderr，且快速失败于任何 python 启动之前
   （负数/零正是原手工拼串放行的静默近全量形态）；
4. 守卫展开：未设时 ``${SMALL_DATASET_ARGS[@]+"${SMALL_DATASET_ARGS[@]}"}`` 在
   ``set -u`` 下不炸（convert 调用照常发生、argv 零变化）。

测试形态 = ``test_blue_small_mode`` / ``test_seed_env_translation`` 同款 PATH
python stub 干跑：stub 逐行落盘实收参数，免数据、免 torch。
"""

import subprocess
from pathlib import Path

import pytest

REPO_ROOT = Path(__file__).resolve().parents[2]
RUN_SH = REPO_ROOT / "scripts" / "benchmark" / "unitraj" / "run.sh"

# Every test here drives run.sh through a fresh bash child (CLI contract).
pytestmark = pytest.mark.subprocess

VERBATIM_OVERRIDE = "[Override] USE_SMALL_DATASET={n}"
VERBATIM_CAPPED = "=== [unitraj] USE_SMALL_DATASET={n} (capped conversion) ==="
VERBATIM_FAIL = "USE_SMALL_DATASET must be a positive integer: '{v}'"


def _dry_run_unitraj(tmp_path: Path, env_extra: dict):
    """免数据干跑 unitraj run.sh：桩 python 逐行落盘实收参数。

    预置 WORK_DIR/data/UniTraj/worldtrace_sample.pkl 让 staging 拷贝块按存在性
    跳过；**不**预置 worldtrace_arrow——convert_to_arrow.py 调用本体要被捕获断言
    argv（set -u 下参数未设时守卫展开的零变化路径也在这条调用上验证）。
    """
    shim_dir = tmp_path / "shim"
    shim_dir.mkdir(exist_ok=True)
    log = tmp_path / "python_args.txt"
    shim = shim_dir / "python"
    shim.write_text("#!/bin/bash\n" f'echo "$@" >> "{log}"\n' "exit 0\n")
    shim.chmod(0o755)

    work = tmp_path / "work"
    uni = work / "data" / "UniTraj"
    uni.mkdir(parents=True, exist_ok=True)  # 循环复用 tmp_path 时幂等
    (uni / "worldtrace_sample.pkl").write_bytes(b"stub")

    data_dir = tmp_path / "data_dir"
    data_dir.mkdir(exist_ok=True)  # 循环复用 tmp_path 时幂等
    (data_dir / "worldtrace_sample.pkl").write_bytes(b"stub")
    log.unlink(missing_ok=True)  # 循环复用 tmp_path 时清掉上一轮实收参数

    env = {
        "PATH": f"{shim_dir}:/usr/bin:/bin",
        "HOME": str(tmp_path),
        "WORK_DIR": str(work),
        "DATA_DIR": str(data_dir),
        "STAGES": "pretrain",
    }
    env.update(env_extra)

    proc = subprocess.run(
        ["bash", str(RUN_SH)],
        cwd=REPO_ROOT,
        env=env,
        capture_output=True,
        text=True,
        timeout=120,
    )
    calls = log.read_text().splitlines() if log.exists() else []
    return proc, calls


def _convert_call(calls):
    conv = [c for c in calls if "convert_to_arrow.py" in c]
    assert len(conv) == 1, calls
    return conv[0]


class TestUnitrajSmallModeShellWiring:
    """USE_SMALL_DATASET 已设置/未设/非法值在 unitraj run.sh 消费点的行为。"""

    def test_unset_zero_behavior_change(self, tmp_path):
        proc, calls = _dry_run_unitraj(tmp_path, {})
        assert proc.returncode == 0, proc.stderr
        assert "[Override] USE_SMALL_DATASET" not in proc.stdout
        assert "capped conversion" not in proc.stdout
        # 守卫展开：未设时 convert 调用照常发生且 argv 不含 --max-rows
        assert "--max-rows" not in _convert_call(calls)

    def test_set_translates_convert_argv(self, tmp_path):
        proc, calls = _dry_run_unitraj(tmp_path, {"USE_SMALL_DATASET": "100"})
        assert proc.returncode == 0, proc.stderr
        # 库层 [Override] 打点 + 本家 capped-conversion 提示同屏（不重复 Override）
        assert VERBATIM_OVERRIDE.format(n=100) in proc.stdout
        assert VERBATIM_CAPPED.format(n=100) in proc.stdout
        assert proc.stdout.count("USE_SMALL_DATASET") >= 2
        # ① 转换 argv：--max-rows 100（small_dataset_args 库形态）
        assert "--max-rows 100" in _convert_call(calls)
        # --max-rows 只进 convert 调用，不泄漏进训练调用
        fits = [c for c in calls if "main.py fit" in c]
        assert len(fits) == 1, calls
        assert "--max-rows" not in fits[0]

    def test_negative_zero_nonnumeric_fail_fast_before_anything(self, tmp_path):
        """-5 / 0 / abc 三种非法值：rc=1 + 逐字 stderr + 任何 python 启动之前。

        -5 与 0 正是原手工拼串放行的静默形态（argparse int 通过 →
        rows[:-5] 近全量 / rows[:0] 空跑），库层正整数守卫必须把它们挡在
        一切 python 之前。
        """
        for bad in ("-5", "0", "abc"):
            proc, calls = _dry_run_unitraj(tmp_path, {"USE_SMALL_DATASET": bad})
            assert proc.returncode == 1, (bad, proc.stdout, proc.stderr)
            assert VERBATIM_FAIL.format(v=bad) in proc.stderr, (bad, proc.stderr)
            assert calls == [], f"{bad}: 非法值必须快速失败于任何 python 启动之前"
