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

"""``scripts/benchmark/common/stage_lib.sh`` 行为单测（WS3 Task 1）。

手段 = ``bash -c`` 驱动：脚本头固定为 ``set -euo pipefail`` + ``REPO_ROOT`` +
``source stage_lib.sh``（与 run.sh 头部三行定式同形），body 里逐函数调用并
echo 断言面。monitor 三件套（start_monitor/stop_monitor/print_peak_resources/
cleanup_monitor）在 init_run 之后用函数桩覆盖，捕获 stage_start/stage_stop 的
调用与顺序；banner / ``[Override]`` / 耗时 / skip 各输出形态逐个钉死 regex。

行为契约（与现行 14 家 run.sh 逐字对照）：

- ``[Override] SEED=<n>``（stdout）与 ``Error: SEED must be a non-negative
  integer, got '<n>'``（stderr, rc=1）逐字保真；
- ``seed_args`` / ``max_epochs_args`` / ``small_dataset_args`` 直接写全局数组
  （SEED_ARGS / MAX_EPOCHS_ARGS / SMALL_DATASET_ARGS），**不走 stdout 捕获**——
  未设时零输出空数组；``small_dataset_args`` 非正整数 stderr + exit 1（消息逐字
  ``USE_SMALL_DATASET must be a positive integer: '<value>'``）；
- ``has_stage`` 与 13 家现行定义逐字节相同；
- 横幅 ``=== [${ALGO}] Step ${N}/${M}: <显示名> ===``，ALGO 为小写目录名，
  M 从调用时刻的 STAGES 逗号数懒导出（不在 init_run 快照）；
- ``finish_run`` 标准 OUTPUT_DIR 守卫模板：未设静默 rc=0，已设 cp（**不带
  ``|| true``**，源缺失即非零）。
"""

import os
import re
import subprocess
from pathlib import Path

import pytest

REPO_ROOT = Path(__file__).resolve().parents[2]
STAGE_LIB = REPO_ROOT / "scripts" / "benchmark" / "common" / "stage_lib.sh"

# monitor 三件套 + cleanup 的函数桩：覆盖 monitor.sh 的真实实现，把调用打成
# 单行 STUB:<fn>:<args>，供顺序与 presence 断言。now_sec 保留真实实现
# （stage_start/stage_stop 的计时基线依赖它）。
MONITOR_STUBS = """
start_monitor() { echo "STUB:start_monitor:$1"; }
stop_monitor() { echo "STUB:stop_monitor"; }
print_peak_resources() { echo "STUB:print_peak_resources:$1:$2"; }
cleanup_monitor() { echo "STUB:cleanup_monitor"; }
"""

# 外部 shell 里可能泄漏的环境变量，测试内一律清空
_LEAKED_ENV_KEYS = (
    "SEED",
    "MAX_EPOCHS",
    "USE_SMALL_DATASET",
    "STAGES",
    "WORK_DIR",
    "OUTPUT_DIR",
)


def run_bash(body: str, env_extra: dict | None = None) -> subprocess.CompletedProcess:
    """用 run.sh 同款头部三行跑一段 bash，返回 CompletedProcess。"""
    script = (
        "set -euo pipefail\n"
        f'REPO_ROOT="{REPO_ROOT}"\n'
        f'source "{STAGE_LIB}"\n'
        f"{body}"
    )
    base_env = {k: v for k, v in os.environ.items() if k not in _LEAKED_ENV_KEYS}
    if env_extra:
        base_env.update({k: str(v) for k, v in env_extra.items()})
    return subprocess.run(
        ["bash", "-c", script],
        capture_output=True,
        text=True,
        env=base_env,
    )


def stdout_lines(proc: subprocess.CompletedProcess) -> list[str]:
    return proc.stdout.splitlines()


# ── source 语义：只定义函数零副作用 ───────────────────────────────────────────


@pytest.mark.subprocess
class TestSourcePurity:
    def test_source_alone_is_silent_and_side_effect_free(self, tmp_path):
        body = "echo SOURCED\n" 'echo "CWD=$(pwd)"\n'
        proc = run_bash(body)
        assert proc.returncode == 0, proc.stderr
        # 只剩自身两行 echo，无任何库输出（欢迎横幅只属 init_run，source 时零副作用）
        assert stdout_lines(proc) == ["SOURCED", f"CWD={os.getcwd()}"]


# ── init_run ─────────────────────────────────────────────────────────────────


@pytest.mark.subprocess
class TestInitRun:
    def test_sets_dirs_cwd_and_welcome_banner(self, tmp_path):
        work = tmp_path / "work"
        body = (
            "init_run t2vec\n"
            'echo "BENCHMARK_DIR=${BENCHMARK_DIR}"\n'
            'echo "WORK_DIR=${WORK_DIR}"\n'
            'echo "CWD=$(pwd)"\n'
        )
        proc = run_bash(body, env_extra={"WORK_DIR": work})
        assert proc.returncode == 0, proc.stderr
        benchmark_dir = str(REPO_ROOT / "scripts" / "benchmark" / "t2vec")
        lines = stdout_lines(proc)
        # 欢迎横幅：小写目录名标签，与 t2vec/run.sh:52-54 逐字同形（三行全精确断言）
        assert lines[0] == "=== [t2vec] Starting benchmark run ==="
        assert lines[1] == f"Working directory: {benchmark_dir}"
        assert lines[2] == f"Run directory: {work}"
        assert f"BENCHMARK_DIR={benchmark_dir}" in proc.stdout
        assert f"WORK_DIR={work}" in proc.stdout
        assert f"CWD={benchmark_dir}" in proc.stdout  # init_run cd 进了 benchmark 目录
        assert work.is_dir()  # WORK_DIR 已 mkdir

    def test_default_workdir_is_tmp_algo_dl(self, tmp_path):
        body = "init_run t2vec\n" 'echo "WORK_DIR=${WORK_DIR}"\n'
        proc = run_bash(body)
        assert proc.returncode == 0, proc.stderr
        assert "WORK_DIR=/tmp/t2vec_dl" in proc.stdout

    def test_unknown_family_fails_fast(self, tmp_path):
        body = "init_run no_such_family_xyz\n" 'echo "NOT_REACHED"\n'
        proc = run_bash(body)
        assert proc.returncode == 1
        assert "no_such_family_xyz" in proc.stderr
        assert "NOT_REACHED" not in proc.stdout


# ── has_stage（13 家逐字节定义，含 blue 的无引号调用形）───────────────────────


@pytest.mark.subprocess
class TestHasStage:
    @pytest.mark.parametrize(
        "name,expected",
        [
            ("preprocess", True),
            ("training", True),
            ("evaluation", False),
            # 逗号包裹的反子串陷阱：'train' 是 'training' 的前缀但不是成员
            ("train", False),
            ("pre", False),
        ],
    )
    def test_truth_table(self, name, expected):
        body = (
            'STAGES="preprocess,training"\n'
            f"if has_stage {name!r}; then echo HIT; else echo MISS; fi\n"
        )
        proc = run_bash(body)
        assert proc.returncode == 0, proc.stderr
        assert ("HIT" in proc.stdout) is expected

    def test_unquoted_call_form_like_blue(self):
        # blue/run.sh:104 形如 `if has_stage preprocess; then`（无引号）
        body = (
            'STAGES="preprocess,training"\n'
            "if has_stage preprocess; then echo HIT; fi\n"
            "if has_stage downstream; then echo MISS; fi\n"
        )
        proc = run_bash(body)
        assert proc.returncode == 0, proc.stderr
        assert "HIT" in proc.stdout
        assert "MISS" not in proc.stdout


# ── stage_start / stage_stop ─────────────────────────────────────────────────


@pytest.mark.subprocess
class TestStageStartStop:
    def test_banner_sequence_and_monitor_trio(self, tmp_path):
        body = (
            "init_run t2vec\n"
            f"{MONITOR_STUBS}\n"
            'STAGES="preprocess,training,evaluation"\n'
            'stage_start preprocess "Preprocessing"\n'
            'stage_stop preprocess "Preprocessing"\n'
            'stage_start training "Training"\n'
            'stage_stop training "Training"\n'
        )
        proc = run_bash(body, env_extra={"WORK_DIR": tmp_path / "work"})
        assert proc.returncode == 0, proc.stderr
        lines = stdout_lines(proc)
        # STAGES 三成员 → M=3；两对 start/stop → N=1,2
        assert "=== [t2vec] Step 1/3: Preprocessing ===" in lines
        assert "=== [t2vec] Step 2/3: Training ===" in lines
        # monitor 三件套按 stage 归属被调
        assert "STUB:start_monitor:preprocess" in lines
        assert "STUB:stop_monitor" in lines
        assert "STUB:print_peak_resources:preprocess:Preprocessing" in lines
        assert "STUB:start_monitor:training" in lines
        assert "STUB:print_peak_resources:training:Training" in lines
        # 顺序：banner → start_monitor → stop_monitor → print_peak → 耗时行
        i_banner = lines.index("=== [t2vec] Step 1/3: Preprocessing ===")
        i_start = lines.index("STUB:start_monitor:preprocess")
        i_stop = lines.index("STUB:stop_monitor")
        i_peak = lines.index("STUB:print_peak_resources:preprocess:Preprocessing")
        assert i_banner < i_start < i_stop < i_peak
        # stage_start 前导空行（现行各家 `echo ""` 形态）
        assert lines[i_banner - 1] == ""
        # 耗时行钉 regex
        m = re.search(
            r"^  \[t2vec\] Preprocessing elapsed: \d+s$", proc.stdout, re.MULTILINE
        )
        assert m, proc.stdout

    def test_stage_total_is_lazy_not_snapshot(self, tmp_path):
        # STAGES 在 init_run 之后才设（各家默认值行的时序）→ M 懒取自调用时刻
        body = (
            "init_run t2vec\n"
            f"{MONITOR_STUBS}\n"
            'STAGES="training,evaluation"\n'
            'stage_start training "Training"\n'
            'stage_stop training "Training"\n'
            'stage_start evaluation "Evaluation"\n'
            'stage_stop evaluation "Evaluation"\n'
        )
        proc = run_bash(body, env_extra={"WORK_DIR": tmp_path / "work"})
        assert proc.returncode == 0, proc.stderr
        lines = stdout_lines(proc)
        assert "=== [t2vec] Step 1/2: Training ===" in lines
        assert "=== [t2vec] Step 2/2: Evaluation ===" in lines


# ── stage_skipped ────────────────────────────────────────────────────────────


@pytest.mark.subprocess
class TestStageSkipped:
    def test_skipped_banner_shape(self, tmp_path):
        body = (
            "init_run t2vec\n"
            f"{MONITOR_STUBS}\n"
            'STAGES="preprocess,training,evaluation"\n'
            'stage_skipped 1 "Preprocessing"\n'
        )
        proc = run_bash(body, env_extra={"WORK_DIR": tmp_path / "work"})
        assert proc.returncode == 0, proc.stderr
        lines = stdout_lines(proc)
        assert "=== [t2vec] Step 1/3: Preprocessing (skipped) ===" in lines
        # 不碰 monitor
        assert not any(ln.startswith("STUB:") for ln in lines)

    def test_skipped_syncs_counter(self, tmp_path):
        body = (
            "init_run t2vec\n"
            f"{MONITOR_STUBS}\n"
            'STAGES="preprocess,training,evaluation"\n'
            'stage_skipped 1 "Preprocessing"\n'
            'stage_start training "Training"\n'
            'stage_stop training "Training"\n'
        )
        proc = run_bash(body, env_extra={"WORK_DIR": tmp_path / "work"})
        assert proc.returncode == 0, proc.stderr
        lines = stdout_lines(proc)
        # skip 消耗了 1 号步 → 下一个 stage_start 是 2/3（unite/transfertraj 语义）
        assert "=== [t2vec] Step 2/3: Training ===" in lines

    def test_counter_beyond_selected_total_is_clamped(self, tmp_path):
        # partial STAGES + skip 分支会消耗未选中的步号，横幅分母不得出现
        # Step 2/1 / Step 3/2 这类 counter>total 的荒谬形态（WS3 T4 裁定）。
        body = (
            "init_run t2vec\n"
            f"{MONITOR_STUBS}\n"
            'STAGES="training"\n'
            'stage_skipped 1 "Preprocessing"\n'
            'stage_start training "Training"\n'
            'stage_stop training "Training"\n'
        )
        proc = run_bash(body, env_extra={"WORK_DIR": tmp_path / "work"})
        assert proc.returncode == 0, proc.stderr
        lines = stdout_lines(proc)
        assert "=== [t2vec] Step 1/1: Preprocessing (skipped) ===" in lines
        assert "=== [t2vec] Step 2/2: Training ===" in lines


# ── finish_run（标准守卫模板，cp 不带 || true）────────────────────────────────


@pytest.mark.subprocess
class TestFinishRun:
    def test_unset_output_dir_is_silent_success(self, tmp_path):
        body = "init_run t2vec\n" "finish_run\n" 'echo "TAIL_OK"\n'
        proc = run_bash(body, env_extra={"WORK_DIR": tmp_path / "work"})
        assert proc.returncode == 0, proc.stderr
        assert "Syncing" not in proc.stdout
        assert "TAIL_OK" in proc.stdout

    def test_set_output_dir_copies_artifacts(self, tmp_path):
        work = tmp_path / "work"
        out = tmp_path / "out"
        (work / "output" / "porto").mkdir(parents=True)
        (work / "output" / "porto" / "metrics.json").write_text("{}\n")
        body = "init_run t2vec\n" "finish_run\n"
        proc = run_bash(body, env_extra={"WORK_DIR": work, "OUTPUT_DIR": out})
        assert proc.returncode == 0, proc.stderr
        assert (
            f"=== [t2vec] Syncing artifacts to {out} ==="
            == stdout_lines(proc)[-1]  # 与 t2vec/run.sh:113 逐字同形
        )
        assert (out / "output" / "porto" / "metrics.json").read_text() == "{}\n"

    def test_missing_source_fails_nonzero(self, tmp_path):
        # ${WORK_DIR}/output 不存在 → cp 失败必须冒泡（无 `|| true` 吞错）。
        # REACHED 哨兵正对照：rc≠0 只能由 finish_run 的 cp 产生，而非脚本早已死亡。
        body = (
            "init_run t2vec\n" 'echo "REACHED"\n' "finish_run\n" 'echo "NOT_REACHED"\n'
        )
        proc = run_bash(
            body,
            env_extra={"WORK_DIR": tmp_path / "empty", "OUTPUT_DIR": tmp_path / "out"},
        )
        assert proc.returncode != 0
        assert "REACHED\n" in proc.stdout  # 正对照：脚本活着抵达 finish_run
        assert "NOT_REACHED" not in proc.stdout


# ── seed_args（写全局数组 SEED_ARGS，不走 stdout 捕获）────────────────────────


@pytest.mark.subprocess
class TestSeedArgs:
    def test_unset_seed_empty_array_zero_output(self):
        body = (
            "seed_args\n"
            'echo "LEN=${#SEED_ARGS[@]}"\n'
            'printf "<%s>" ${SEED_ARGS[@]+"${SEED_ARGS[@]}"}; echo\n'
        )
        proc = run_bash(body)
        assert proc.returncode == 0, proc.stderr
        # LEN + printf 两行之外零输出（无 Override、无任何杂印）；printf 空数组实输出 <>
        assert proc.stdout == "LEN=0\n<>\n"

    def test_valid_seed_array_and_verbatim_override(self):
        body = (
            "seed_args\n"
            'echo "LEN=${#SEED_ARGS[@]}"\n'
            'printf "<%s>" "${SEED_ARGS[@]}"; echo\n'
        )
        proc = run_bash(body, env_extra={"SEED": "42"})
        assert proc.returncode == 0, proc.stderr
        # [Override] 逐字（各家 run.sh 的 `echo "[Override] SEED=${SEED}"`），且先于数组落盘行
        assert proc.stdout == "[Override] SEED=42\nLEN=2\n<--seed_everything><42>\n"

    def test_invalid_seed_stderr_and_rc1_before_any_output(self):
        body = "seed_args\n" 'echo "NOT_REACHED"\n'
        proc = run_bash(body, env_extra={"SEED": "abc"})
        assert proc.returncode == 1
        # fail-fast 消息逐字（各家 run.sh 的 stderr 行）
        assert (
            proc.stderr.rstrip("\n").splitlines()[-1]
            == "Error: SEED must be a non-negative integer, got 'abc'"
        )
        assert "NOT_REACHED" not in proc.stdout
        assert "[Override]" not in proc.stdout

    def test_extra_dotlist_appended(self):
        # trajcl 形：seed_args --data.aug_seed "${SEED}"
        body = (
            'seed_args --data.aug_seed "${SEED}"\n'
            'echo "LEN=${#SEED_ARGS[@]}"\n'
            'printf "<%s>" "${SEED_ARGS[@]}"; echo\n'
        )
        proc = run_bash(body, env_extra={"SEED": "7"})
        assert proc.returncode == 0, proc.stderr
        assert proc.stdout == (
            "[Override] SEED=7\n"
            "LEN=4\n"
            "<--seed_everything><7><--data.aug_seed><7>\n"
        )


# ── max_epochs_args（写全局数组 MAX_EPOCHS_ARGS）─────────────────────────────


@pytest.mark.subprocess
class TestMaxEpochsArgs:
    def test_unset_empty_array_zero_output(self):
        body = (
            'max_epochs_args "--trainer.max_epochs"\n'
            'echo "LEN=${#MAX_EPOCHS_ARGS[@]}"\n'
            'printf "<%s>" ${MAX_EPOCHS_ARGS[@]+"${MAX_EPOCHS_ARGS[@]}"}; echo\n'
        )
        proc = run_bash(body)
        assert proc.returncode == 0, proc.stderr
        assert proc.stdout in ("LEN=0\n<>\n", "LEN=0\n\n")

    def test_set_emits_flag_pair(self):
        body = (
            'max_epochs_args "--trainer.max_epochs"\n'
            'echo "LEN=${#MAX_EPOCHS_ARGS[@]}"\n'
            'printf "<%s>" "${MAX_EPOCHS_ARGS[@]}"; echo\n'
        )
        proc = run_bash(body, env_extra={"MAX_EPOCHS": "2"})
        assert proc.returncode == 0, proc.stderr
        assert proc.stdout == "LEN=2\n<--trainer.max_epochs><2>\n"


# ── small_dataset_args（写全局数组 SMALL_DATASET_ARGS）──────────


@pytest.mark.subprocess
class TestSmallDatasetArgs:
    def test_unset_empty_array_zero_output(self):
        body = (
            'small_dataset_args "--max_samples"\n'
            'echo "LEN=${#SMALL_DATASET_ARGS[@]}"\n'
            'printf "<%s>" ${SMALL_DATASET_ARGS[@]+"${SMALL_DATASET_ARGS[@]}"}; echo\n'
        )
        proc = run_bash(body)
        assert proc.returncode == 0, proc.stderr
        # LEN + printf 两行之外零输出（未设 = 正式路径零行为变化，无 Override）
        assert proc.stdout == "LEN=0\n<>\n"

    def test_empty_string_treated_as_unset_no_override(self):
        # 空串与未设同义（`[ -n ]` 判空，冒烟参数家规："未设或为空串时为空数组"）
        body = (
            'small_dataset_args "--max_samples"\n'
            'echo "LEN=${#SMALL_DATASET_ARGS[@]}"\n'
            'printf "<%s>" ${SMALL_DATASET_ARGS[@]+"${SMALL_DATASET_ARGS[@]}"}; echo\n'
        )
        proc = run_bash(body, env_extra={"USE_SMALL_DATASET": ""})
        assert proc.returncode == 0, proc.stderr
        assert proc.stdout == "LEN=0\n<>\n"
        assert "[Override]" not in proc.stdout

    @pytest.mark.parametrize("n", ["100", "1"])
    def test_valid_value_array_and_verbatim_override(self, n):
        body = (
            'small_dataset_args "--max_samples"\n'
            'echo "LEN=${#SMALL_DATASET_ARGS[@]}"\n'
            'printf "<%s>" "${SMALL_DATASET_ARGS[@]}"; echo\n'
        )
        proc = run_bash(body, env_extra={"USE_SMALL_DATASET": n})
        assert proc.returncode == 0, proc.stderr
        # [Override] 行逐字，且先于数组落盘行（与 seed_args 同位置）
        assert proc.stdout == (
            f"[Override] USE_SMALL_DATASET={n}\nLEN=2\n<--max_samples><{n}>\n"
        )

    @pytest.mark.parametrize("bad", ["0", "-3", "abc", "1.5"])
    def test_invalid_value_stderr_and_exit1_before_any_output(self, bad):
        body = 'small_dataset_args "--max_samples"\n' 'echo "NOT_REACHED"\n'
        proc = run_bash(body, env_extra={"USE_SMALL_DATASET": bad})
        assert proc.returncode == 1
        # fail-fast 消息逐字（stderr 行，值单引号包裹逐字回显）
        assert (
            proc.stderr.rstrip("\n").splitlines()[-1]
            == f"USE_SMALL_DATASET must be a positive integer: '{bad}'"
        )
        assert "NOT_REACHED" not in proc.stdout
        assert "[Override]" not in proc.stdout


# ── USE_SMALL_DATASET 超长数字串契约（scan-backlog 钉桩，零行为改动）──────────


class TestSmallDatasetLongNumeric:
    """钉死该契约：>int64 位数的十进制正整数串，shell 层**不加长度预检**，
    由消费方兜底（原文：「USE_SMALL_DATASET 超长数字串（>int64）由消费方 int()
    兜底报错，shell 层不加长度预检（正整数守卫已覆盖判定语义，长度预检属重复建设）」）。

    真实现行消费行为分两支，本类两支都钉：

    1. shell 正整数守卫 ``^[1-9][0-9]*$`` 对 30 位数字串判"合法"——逐字透传进
       SMALL_DATASET_ARGS / 环境变量，不报错、不截断、不预检；
    2. python 消费方两分支：
       - 纯 python 切片族（ctle/tale/deepmove 的 ``[: int(v)]``、blue/unitraj
         converter 的比较截断）：``int()`` 任意精度解析**成功**，切片/head 语义
         = "N ≥ 语料规模 → 全量"，无报错；
       - polars 消费族（t2vec/gmvsae 的 ``df.limit(n)``、unite/tuler 的
         ``head(n)``）：int() 同样成功，但 polars 把 n 收窄到 i64 时抛
         ``OverflowError: int too big to convert``——响亮失败，即契约点名的
         "兜底报错"落点。
    """

    HUGE = "1" + "0" * 29  # 10**29，> int64 max（9.22e18）

    @pytest.mark.subprocess
    def test_shell_guard_accepts_and_passes_through_verbatim(self):
        body = (
            'small_dataset_args "--max_samples"\n'
            'echo "LEN=${#SMALL_DATASET_ARGS[@]}"\n'
            'printf "<%s>" "${SMALL_DATASET_ARGS[@]}"; echo\n'
        )
        proc = run_bash(body, env_extra={"USE_SMALL_DATASET": self.HUGE})
        assert proc.returncode == 0, proc.stderr
        # 30 位串与 100 走同一条合法路径：Override 逐字 + 数组逐字透传（无长度预检、
        # 无截断、无告警——长度语义完全交给消费方，见类 docstring 的契约原文）
        assert proc.stdout == (
            f"[Override] USE_SMALL_DATASET={self.HUGE}\n"
            f"LEN=2\n<--max_samples><{self.HUGE}>\n"
        )

    def test_pure_python_consumer_int_parses_ok_semantically_full(self):
        """纯 python 切片族消费方：int() 任意精度成功（不抛 ValueError/OverflowError），
        ``rows[:10**29]`` 语义 = 全量。契约里的"int() 兜底报错"在这一支不成立
        ——真实钉住的形态是"int() 成功 + 全量语义"，只有 polars 支才落到报错。
        """
        n = int(self.HUGE)
        assert n == 10**29
        rows = list(range(5))
        assert rows[:n] == rows  # 截断退化为全量，静默但语义确定

    def test_polars_consumer_raises_overflow_loudly(self):
        """polars 消费族（t2vec/gmvsae 的 limit、unite 的 head）：>int64 触发
        OverflowError（int() 之后的 i64 收窄处响亮失败）。
        """
        import polars as pl

        df = pl.DataFrame({"a": [1, 2, 3]})
        with pytest.raises(OverflowError, match="int too big"):
            df.limit(int(self.HUGE))
        with pytest.raises(OverflowError, match="int too big"):
            df.head(int(self.HUGE))


# ── monitor.sh 幂等重 source 守卫（WS3 T6 修复轮：trajmamba 双源泄漏）────────


@pytest.mark.subprocess
class TestMonitorResourceGuard:
    def test_double_source_keeps_single_monitor_log(self, tmp_path):
        # init_run 已 source monitor.sh；家族侧再显式 source（trajmamba 形态）
        # 必须命中守卫零副作用——MONITOR_LOG 不换、不再 mktemp 孤儿文件。
        body = (
            "init_run t2vec\n"
            "first=$MONITOR_LOG\n"
            f'source "{REPO_ROOT}/scripts/benchmark/common/monitor.sh"\n'
            'echo "SAME=$([[ "$first" == "$MONITOR_LOG" ]] && echo yes || echo no)"\n'
            'echo "GUARD=${_MONITOR_LIB_SOURCED:-unset}"\n'
        )
        proc = run_bash(body, env_extra={"WORK_DIR": tmp_path / "work"})
        assert proc.returncode == 0, proc.stderr
        lines = stdout_lines(proc)
        assert "SAME=yes" in lines
        assert "GUARD=1" in lines
