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

"""``lightning_logs/version_N`` 挑选器统一 + 开场清理守卫的牙齿（2026-12-05）。

被钉住的缺陷形态：默认 logger（2026-12-05 撤销 yaml 级 logger 显式化后的家规）把产物落
在 ``<default_root_dir>/lightning_logs/version_N``,N 在同一输出目录里每次 fit 自增。六
个家族曾把挑选器写死成 ``lightning_logs/version_0/checkpoints``——同一 WORK_DIR 复跑失败
阶段时，脚本会静默拿上一轮的 ckpt 去评估，产出**错误指标**（比报错危险得多，判据同
tale/run.sh 的陈旧树守卫）。

三层牙齿：

1. 形制门禁：``scripts/benchmark/`` 下任何 ``*.sh`` 都不得写死具体版本号
   （``lightning_logs/version_<digits>``）——只许 ``version_*`` 通配或走 stage_lib 挑选器。
   正向见证 = 现役树全绿；负向见证 = tmp 里的假 run.sh 必须被抓到。
2. 功能牙齿：驱动**真件**——``bash -c`` 装载 ``common/stage_lib.sh``（与各 run.sh 头部三行
   同形，各 run.sh 正是 source 同一件后调用这些函数，无复刻），在 tmp 里造 mtime 有序的
   ``version_0``/``version_1`` 假树，断言 ``pick_latest_ckpt_folder`` / ``pick_latest_last_ckpt``
   选中最新一轮，且多 version 在场时 stderr 有 LOUD 告警（在场目录 + 实际选中项）、非致命。
3. 清理守卫牙齿：``clean_stale_artifacts`` 只删 ``<产物根>/output/**/lightning_logs``
   （兄弟数据/资产必须存活）、幂等复跑无害，且产物根未设/空串/相对路径/文件系统根一律拒绝
   执行——拒绝时一个字节都不能少。

另有普查牙齿：每家 ``run.sh`` 开场（第一个 stage_start 之前）就调用清理守卫（唯一豁免
blue,理由随件登记在 blue/run.sh），以及九个历史写死点确实改走共享挑选器。
"""

import os
import re
import subprocess
import time
from pathlib import Path

import pytest

REPO_ROOT = Path(__file__).resolve().parents[2]
BENCH = REPO_ROOT / "scripts" / "benchmark"
STAGE_LIB = BENCH / "common" / "stage_lib.sh"

# 写死具体版本号 = 违例（version_* 通配形态合法：它跟随自增，不会锁定到某一张旧树）
HARDCODED_LOGGER_VERSION = re.compile(r"lightning_logs/version_[0-9]")

# 清理守卫的登记豁免：blue 的 staging 块在数据未就位时整目录 rm -rf "${WORK_DIR}"（全场
# 最狠的开场清理），且其挑选器是 find + ls -t 的新序逻辑，不存在写死版本号。逐字理由见
# scripts/benchmark/blue/run.sh 的例外注释；本用例同时钉住那句注释还在，防止"豁免被悄悄
# 忘掉"。
CLEAN_GUARD_EXEMPT = {"blue": "本家族不调 stage_lib clean_stale_artifacts"}

# 2026-12-05 普查：曾写死 version_0 的 9 个挑选点所属家族 → 现在各自的共享挑选器调用数下限。
# trajmamba 是先例形制的持有者，其 latest_last_ckpt 现委托同一件。
PICKER_CALL = re.compile(r"pick_latest_(?:ckpt_folder|last_ckpt)\b")
FAMILIES_WITH_PICKER = {
    "ctle": 2,
    "deepmove": 1,
    "gmvsae": 2,
    "stlstm": 1,
    "t2vec": 1,
    "tale": 2,
    "trajmamba": 1,
}

# 外部 shell 可能泄漏的变量，测试内一律清空（同 test_stage_lib 纪律）
_LEAKED_ENV_KEYS = ("WORK_DIR", "RUN_DIR", "ALGO", "STAGES", "SEED", "OUTPUT_DIR")


def run_bash(
    body: str,
    env_extra: dict | None = None,
    args: tuple[str, ...] = (),
) -> subprocess.CompletedProcess:
    """用 run.sh 同款头部三行跑一段 bash（装载真件 stage_lib.sh），返回结果。

    ``args`` 作为位置参数传给这段 bash（``$1``/``$2``…），供"根目录取值"这类要传任意
    字面量（含空串、相对路径）的用例使用。
    """
    script = (
        "set -euo pipefail\n"
        f'REPO_ROOT="{REPO_ROOT}"\n'
        f'source "{STAGE_LIB}"\n'
        f"{body}"
    )
    base_env = {k: v for k, v in os.environ.items() if k not in _LEAKED_ENV_KEYS}
    base_env.update({k: str(v) for k, v in (env_extra or {}).items()})
    return subprocess.run(
        ["bash", "-c", script, "bash", *args],
        capture_output=True,
        text=True,
        env=base_env,
    )


def make_logger_run(
    parent: Path, version: str, *, with_last: bool = True, age_s: int = 0
) -> Path:
    """造一张假的 Lightning logger 产物树 ``<parent>/lightning_logs/<version>/checkpoints``。

    ``age_s > 0`` 把这一轮（目录 + last.ckpt）的 mtime 往过去拨，制造确定的新旧序：被测
    挑选器按 mtime 取最新（真实 logger 的 version_N 自增也是同序）。
    """
    run_dir = parent / "lightning_logs" / version
    ckpt_dir = run_dir / "checkpoints"
    ckpt_dir.mkdir(parents=True, exist_ok=True)
    last = ckpt_dir / "last.ckpt"
    last.write_bytes(b"fake")
    if not with_last:
        last.unlink()
    if age_s:
        when = time.time() - age_s
        for target in (last, ckpt_dir, run_dir):
            if target.exists():
                os.utime(target, (when, when))
    return ckpt_dir


# ── 1. 形制门禁：无一个 benchmark shell 写死 logger 版本号 ────────────────────


def scan_hardcoded_logger_versions(root: Path) -> list[tuple[Path, int, str]]:
    """root 下所有 *.sh 里写死 ``lightning_logs/version_<digits>`` 的行。"""
    offenders: list[tuple[Path, int, str]] = []
    files = [root] if root.is_file() else sorted(root.rglob("*.sh"))
    for shell in files:
        for lineno, line in enumerate(
            shell.read_text(encoding="utf-8").splitlines(), start=1
        ):
            if HARDCODED_LOGGER_VERSION.search(line):
                offenders.append((shell, lineno, line.strip()))
    return offenders


@pytest.mark.parametrize(
    "shell", sorted(BENCH.rglob("*.sh")), ids=lambda p: str(p.relative_to(BENCH))
)
def test_no_hardcoded_logger_version(shell):
    """挑选器只许跟随 version_N 自增（写死具体 N 在同 WORK_DIR 复跑时消费上一轮假树）。"""
    offenders = scan_hardcoded_logger_versions(shell)
    assert not offenders, f"{shell.relative_to(BENCH)} 写死 logger 版本号： {offenders}"


def test_form_gate_has_teeth(tmp_path):
    """负向见证：假的 run.sh 写 version_0 必须被抓到；version_* 通配 / 共享件放行。"""
    bad = tmp_path / "demo"
    bad.mkdir()
    (bad / "run.sh").write_text(
        "#!/usr/bin/env bash\n"
        'CKPT_FOLDER="${WORK_DIR}/output/porto/lightning_logs/version_0/checkpoints/"\n'
        'bash eval.sh --ckpt_folder "${CKPT_FOLDER}"\n',
        encoding="utf-8",
    )
    offenders = scan_hardcoded_logger_versions(tmp_path)
    assert [o[0].name for o in offenders] == ["run.sh"]
    assert "version_0" in offenders[0][2]

    good = tmp_path / "demo2"
    good.mkdir()
    (good / "run.sh").write_text(
        "#!/usr/bin/env bash\n"
        'CKPT_DIR="$(pick_latest_ckpt_folder "${WORK_DIR}/output/porto")"\n'
        'ls -t "$1"/lightning_logs/version_*/checkpoints/last.ckpt | head -1\n',
        encoding="utf-8",
    )
    assert scan_hardcoded_logger_versions(good) == []


# ── 2. 功能牙齿：真件挑选器在假树上的选择与告警 ──────────────────────────────


@pytest.mark.subprocess
class TestLatestVersionPicking:
    def test_folder_form_picks_newest_version(self, tmp_path):
        work = tmp_path / "work"
        train = work / "output" / "gowalla" / "train"
        make_logger_run(train, "version_0", age_s=120)
        make_logger_run(train, "version_1")
        proc = run_bash(
            "ALGO=demo\n"
            'echo "FOLDER=$(pick_latest_ckpt_folder "${WORK_DIR}/output/gowalla/train")"\n',
            env_extra={"WORK_DIR": work},
        )
        assert proc.returncode == 0, proc.stderr
        expected = f"{train / 'lightning_logs' / 'version_1' / 'checkpoints'}/"
        assert f"FOLDER={expected}" in proc.stdout
        # 目录形态必须带尾斜杠：各家 --ckpt_folder 的既有取值形态逐字如此
        assert proc.stdout.strip().endswith("checkpoints/")

    def test_same_second_versions_pick_highest_version_number(self, tmp_path):
        """撞秒见证（NAS 实测形态）：相邻两轮 fit 的目录 mtime 完全相同，编号最大的那轮赢。

        纯 mtime 排序在这种场合退化成字典序，version_10 会输给 version_2 —— 挑选器必须用
        version_N 的数值序兜底，否则"最新一轮"在同一秒内的两次重跑之间是错的。
        """
        work = tmp_path / "work"
        train = work / "output" / "porto" / "train"
        same = time.time() - 60
        for version in ("version_2", "version_10", "version_9"):
            run_dir = make_logger_run(train, version).parent
            for target in (
                run_dir / "checkpoints" / "last.ckpt",
                run_dir / "checkpoints",
                run_dir,
            ):
                os.utime(target, (same, same))
        proc = run_bash(
            "ALGO=demo\n"
            'echo "FOLDER=$(pick_latest_ckpt_folder "${WORK_DIR}/output/porto/train")"\n',
            env_extra={"WORK_DIR": work},
        )
        assert proc.returncode == 0, proc.stderr
        assert "version_10/checkpoints/" in proc.stdout
        assert "version_2/checkpoints" not in proc.stdout

    def test_multiple_versions_warn_loudly_but_do_not_fail(self, tmp_path):
        work = tmp_path / "work"
        train = work / "output" / "porto" / "train"
        make_logger_run(train, "version_0", age_s=120)
        make_logger_run(train, "version_1")
        proc = run_bash(
            "ALGO=demo\n"
            'echo "FOLDER=$(pick_latest_ckpt_folder "${WORK_DIR}/output/porto/train")"\n'
            'echo "SURVIVED"\n',
            env_extra={"WORK_DIR": work},
        )
        assert proc.returncode == 0, proc.stderr  # 告警非致命
        assert "SURVIVED" in proc.stdout
        err = proc.stderr
        assert "WARNING [demo]" in err
        assert "2 Lightning logger runs" in err
        # 在场目录与选中项都要点名
        assert "version_0" in err and "version_1" in err
        assert "picking the newest run (mtime, then version_N)" in err
        assert str(train / "lightning_logs" / "version_1") in err
        # 告警只在 stderr:stdout 仍然是干净的一条路径（挑选器要能被 $() 捕获）
        assert "WARNING" not in proc.stdout

    def test_single_version_is_silent(self, tmp_path):
        work = tmp_path / "work"
        train = work / "output" / "porto" / "train"
        make_logger_run(train, "version_0")
        proc = run_bash(
            "ALGO=demo\n"
            'echo "FOLDER=$(pick_latest_ckpt_folder "${WORK_DIR}/output/porto/train")"\n',
            env_extra={"WORK_DIR": work},
        )
        assert proc.returncode == 0, proc.stderr
        assert proc.stderr == ""
        assert "version_0/checkpoints/" in proc.stdout

    def test_no_logger_run_fails_with_truthful_error(self, tmp_path):
        """无产物即 rc 1:绝不回退成"某个具体的 version_0 目录"这种假路径。"""
        work = tmp_path / "work"
        (work / "output" / "porto").mkdir(parents=True)
        proc = run_bash(
            "ALGO=demo\n"
            'pick_latest_ckpt_folder "${WORK_DIR}/output/porto/train" || echo "rc=$?"\n',
            env_extra={"WORK_DIR": work},
        )
        assert "rc=1" in proc.stdout
        assert proc.stdout.strip() == "rc=1"  # 失败时零 stdout,不吐半个路径
        assert "no Lightning logger run" in proc.stderr
        assert "lightning_logs/version_*/" in proc.stderr
        assert "version_0" not in proc.stderr  # 报错里不得出现写死目录

    def test_last_ckpt_form_picks_newest_and_warns(self, tmp_path):
        work = tmp_path / "work"
        teacher = work / "output" / "chengdu" / "teacher"
        make_logger_run(teacher, "version_0", age_s=120)
        make_logger_run(teacher, "version_1")
        proc = run_bash(
            "ALGO=demo\n"
            'echo "LAST=$(pick_latest_last_ckpt "${WORK_DIR}/output/chengdu/teacher")"\n',
            env_extra={"WORK_DIR": work},
        )
        assert proc.returncode == 0, proc.stderr
        expected = (
            teacher / "lightning_logs" / "version_1" / "checkpoints" / "last.ckpt"
        )
        assert f"LAST={expected}" in proc.stdout
        assert "WARNING [demo]" in proc.stderr

    def test_last_ckpt_form_does_not_reach_back_to_older_run(self, tmp_path):
        """最新一轮没有 last.ckpt 时不得越过它去取旧一轮的权重。"""
        work = tmp_path / "work"
        teacher = work / "output" / "chengdu" / "teacher"
        make_logger_run(teacher, "version_0")
        make_logger_run(teacher, "version_1", with_last=False)
        proc = run_bash(
            "ALGO=demo\n"
            'pick_latest_last_ckpt "${WORK_DIR}/output/chengdu/teacher" || echo "rc=$?"\n',
            env_extra={"WORK_DIR": work},
        )
        assert "rc=1" in proc.stdout
        assert "version_0" not in proc.stdout  # 旧一轮的 last.ckpt 一个都不许吐出来
        # 失败必须自解释：点名"最新一轮没有 last.ckpt",而不是静默空串
        assert "no checkpoints/last.ckpt" in proc.stderr
        assert "stale checkpoint" in proc.stderr


# ── 3. 清理守卫牙齿 ──────────────────────────────────────────────────────────


@pytest.mark.subprocess
class TestCleanStaleArtifacts:
    def test_removes_logger_trees_and_keeps_siblings(self, tmp_path):
        work = tmp_path / "work"
        train = work / "output" / "gowalla" / "train"
        make_logger_run(train, "version_0", age_s=120)
        make_logger_run(train, "version_1")
        asset = work / "output" / "gowalla" / "word2vec.model"
        asset.write_bytes(b"asset")
        data = work / "output" / "gowalla" / "train_ds" / "core_table.parquet"
        data.parent.mkdir(parents=True, exist_ok=True)
        data.write_bytes(b"rows")

        proc = run_bash(
            "ALGO=demo\n" "clean_stale_artifacts\n", env_extra={"WORK_DIR": work}
        )
        assert proc.returncode == 0, proc.stderr
        assert not (train / "lightning_logs").exists()
        assert asset.is_file() and data.is_file()  # 资产与预处理产物存活
        assert "Clean guard" in proc.stdout
        assert (
            "1 stale logger tree" in proc.stdout
        )  # 两个 version 共用一个 lightning_logs 树
        assert "idempotent" in proc.stdout

    def test_second_clean_is_harmless(self, tmp_path):
        work = tmp_path / "work"
        make_logger_run(work / "output" / "porto" / "train", "version_0")
        body = "ALGO=demo\n" "clean_stale_artifacts\n" "clean_stale_artifacts\n"
        proc = run_bash(body, env_extra={"WORK_DIR": work})
        assert proc.returncode == 0, proc.stderr
        assert proc.stdout.count("stale logger tree(s) removed") == 1  # 第二次零删除

    def test_absent_output_dir_is_a_silent_noop(self, tmp_path):
        """全新 WORK_DIR（output 不在场）：零输出、零伤害。"""
        work = tmp_path / "work"
        work.mkdir()
        proc = run_bash(
            "ALGO=demo\n" "clean_stale_artifacts\n", env_extra={"WORK_DIR": work}
        )
        assert proc.returncode == 0, proc.stderr
        assert proc.stdout == ""
        assert proc.stderr == ""

    @pytest.mark.parametrize(
        "bad_root",
        ["", "relative/path", "/", "//", "/."],
        ids=["empty", "relative", "fs-root", "double-slash-root", "dot-root"],
    )
    def test_refuses_unsafe_root_and_deletes_nothing(self, tmp_path, bad_root):
        work = tmp_path / "work"
        train = work / "output" / "porto" / "train"
        ckpt = make_logger_run(train, "version_0")
        proc = run_bash(
            "ALGO=demo\n"
            'clean_stale_artifacts "$1" || echo "rc=$?"\n'
            'echo "TREES=$(find "$2" -name lightning_logs | wc -l)"\n',
            args=(bad_root, str(train)),
        )
        assert "rc=1" in proc.stdout, proc.stderr
        assert "refuses to run" in proc.stderr
        assert "TREES=1" in proc.stdout  # 拒绝执行 = 一个字节都没少
        assert ckpt.is_dir()

    def test_refuses_absolute_spelling_that_normalizes_to_root(self, tmp_path):
        """绝对路径的拼写里塞满 ``..``：归一化（readlink -m）后就是文件系统根 → 同拒。

        只查字符串前缀 ``/`` 的守卫会被 ``/abs/tmp/.../../../..`` 骗过去，解析后照样删到
        ``/output`` 这一层；守卫先把根归一化再判，因此这种拼写同样一个字节都不许少。
        """
        work = tmp_path / "work"
        train = work / "output" / "porto" / "train"
        ckpt = make_logger_run(train, "version_0")
        depth = len(tmp_path.relative_to("/").parts)
        escape = "/" + "/".join([".."] * depth)
        proc = run_bash(
            "ALGO=demo\n"
            'clean_stale_artifacts "$1" || echo "rc=$?"\n'
            'echo "TREES=$(find "$2" -name lightning_logs | wc -l)"\n',
            args=(escape, str(train)),
        )
        assert "rc=1" in proc.stdout, proc.stderr
        assert "refuses to run" in proc.stderr
        assert "TREES=1" in proc.stdout
        assert ckpt.is_dir()

    def test_refuses_unset_work_dir(self):
        """WORK_DIR 未设且没传显式根：拒绝，而不是拿空串拼出危险的 ``/output``。"""
        proc = run_bash('ALGO=demo\nclean_stale_artifacts || echo "rc=$?"\n')
        assert "rc=1" in proc.stdout
        assert "unset or empty" in proc.stderr


# ── 4. 普查：清理守卫在开场，九个历史写死点走共享件 ───────────────────────────


def test_every_family_runs_clean_guard_at_opening():
    for run_sh in sorted(BENCH.glob("*/run.sh")):
        family = run_sh.parent.name
        text = run_sh.read_text(encoding="utf-8")
        if family in CLEAN_GUARD_EXEMPT:
            reason = CLEAN_GUARD_EXEMPT[family]
            assert reason in text, f"{family}: 豁免理由注释丢失"
            continue
        assert "clean_stale_artifacts" in text, f"{family}: 缺开场清理守卫"
        clean_at = text.index("clean_stale_artifacts")
        for marker in ("stage_start ", "stage_skipped "):
            if marker in text:
                assert clean_at < text.index(marker), f"{family}: 清理守卫不在开场"


@pytest.mark.parametrize(
    "family,expected", sorted(FAMILIES_WITH_PICKER.items()), ids=lambda v: str(v)
)
def test_family_routes_ckpt_picking_through_shared_picker(family, expected):
    text = (BENCH / family / "run.sh").read_text(encoding="utf-8")
    assert len(PICKER_CALL.findall(text)) >= expected, (
        f"{family}/run.sh 的共享挑选器调用数少于普查下限 {expected}:"
        "挑选点疑似又回到手写 lightning_logs 路径"
    )
