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

"""blue USE_SMALL_DATASET 小档位三层修复行为测试（WS4 Task 4）。

WS3 冒烟台账（contributor-layer smoke record）记录的三个断点：

1. L1 索引不一致：``convert_to_arrow.py --max-rows`` 截断 arrow store 但不重导出
   作者 ``train/eval/test_index.npy``（作者实况 = range(1133593) 的 int64 行位置
   互斥全划分，680155/226719/226719，顺序乱序）→ pretrain ``IndexError``。修复 =
   小模式下 run.sh 侧按原索引长度（覆写前读取）行序连续重切分并原地覆写三件套；
2. L2 batch 下限：N=100 < batch_size 256 且 train loader drop_last=True → 零训练
   batch。修复 = 小模式在 pretrain/classification 两个 LightningCLI 调用上追加
   ``--data.batch_size 4``（BlueDataConfig 只有 batch_size 一个 batch 键，无独立
   eval batch 键，eval 侧共享主键）；
3. L3 ckpt 空 find：空 find 时 ``xargs ls -t`` 列 cwd 把垃圾文件当 ckpt。修复 =
   ``xargs -r`` + 空值守卫，stderr 逐字 ``no checkpoint found under <dir>`` + rc1。

测试形态：

- L1 逻辑本体是 run.sh 小模式分支里的 python heredoc（plan Task 4 Step 1 决策：
  run.sh 侧，convert_to_arrow.py 保持只做 arrow）——测试从 run.sh 源码中按
  ``<<'PYEOF'`` 标记提取真实 heredoc 体，对着伪造的作者 npy（乱序互斥划分）执行，
  断言重导出结果是 range(N) 的行序连续划分、比例 ±1 保真、dtype 随原文件、幂等。
- L2/L3 用 ``test_seed_env_translation`` / ``test_open_city_samples_max_samples`` 同款
  PATH python stub 干跑 blue run.sh：stub 逐行落盘实收参数；仅对 L1 heredoc 形态
  （``python - <dir> <N>``）exec 真实解释器。免数据、免 torch。
"""

import os
import re
import subprocess
import sys
import time
from pathlib import Path

import numpy as np
import pytest

REPO_ROOT = Path(__file__).resolve().parents[2]
RUN_SH = REPO_ROOT / "scripts" / "benchmark" / "blue" / "run.sh"

# Every test here drives run.sh / a python heredoc through a fresh child
# (CLI contract).
pytestmark = pytest.mark.subprocess

VERBATIM_OVERRIDE = "[Override] USE_SMALL_DATASET={n}"
VERBATIM_FAIL = "USE_SMALL_DATASET must be a positive integer: 'abc'"
# L0 tiny-N 下限守卫逐字行（README 小模式段同步声明）
VERBATIM_FLOOR_FAIL = (
    "USE_SMALL_DATASET must be >= 7 for blue (below the tiny-N floor the index "
    "re-derivation yields an empty eval/test segment or a sub-batch train "
    "segment): '{v}' (smoke convention: 100)"
)

# 作者 npy 实况（2026-10-24 对 BLUE_porto.zip 直接核对）：train/eval/test =
# 680155/226719/226719，int64，互不相交、并集 = range(1133593)（traj.parquet 行数），
# 顺序乱序（并非升序）。测试按比例缩小同语义 fixture，另测作者原长度。
AUTHOR_LENS = (680155, 226719, 226719)
SPLIT_NAMES = ("train", "eval", "test")


# ── L1：run.sh 内 python heredoc 的提取与语义 ────────────────────────────────


def _extract_heredoc() -> str:
    """从 run.sh 源码提取 L1 重导出 heredoc 体（真实代码本体，非测试复制品）。"""
    src = RUN_SH.read_text()
    m = re.search(
        r"python - \"\$\{PORTO_DIR\}\"\s+\"\$\{USE_SMALL_DATASET\}\"\s+"
        r"<<'PYEOF'\n(.*?)^PYEOF$",
        src,
        re.M | re.S,
    )
    assert m, "run.sh 小模式分支中未找到 L1 索引重导出 heredoc（<<'PYEOF'）"
    return m.group(1)


def _make_author_npys(porto_dir: Path, lens, dtype) -> dict[str, np.ndarray]:
    """伪造作者形态 index 三件套：lens 长度的 range 互斥乱序划分。"""
    porto_dir.mkdir(parents=True, exist_ok=True)
    total = sum(lens)
    perm = np.random.default_rng(0).permutation(total)
    out, start = {}, 0
    for name, ln in zip(SPLIT_NAMES, lens):
        # 作者顺序是乱序的——打乱行内序，确保实现不依赖"升序"假设
        arr = np.random.default_rng(1).permutation(perm[start : start + ln])
        arr = np.asarray(arr, dtype=dtype)
        np.save(porto_dir / f"{name}_index.npy", arr)
        out[name] = arr
        start += ln
    return out


def _run_heredoc(porto_dir: Path, n: int) -> subprocess.CompletedProcess:
    proc = subprocess.run(
        [sys.executable, "-", str(porto_dir), str(n)],
        input=_extract_heredoc(),
        capture_output=True,
        text=True,
        timeout=120,
    )
    assert proc.returncode == 0, proc.stderr
    return proc


def _load_trio(porto_dir: Path) -> dict[str, np.ndarray]:
    return {n: np.load(porto_dir / f"{n}_index.npy") for n in SPLIT_NAMES}


def _assert_partition_of_range(arrs: dict[str, np.ndarray], n: int) -> None:
    """三件套 = range(N) 的行序连续互斥划分（train→eval→test 顺切）。"""
    start = 0
    for name in SPLIT_NAMES:
        stop = start + len(arrs[name])
        assert arrs[name].tolist() == list(
            range(start, stop)
        ), f"{name}_index.npy 应为行序连续段 [{start}, {stop})"
        start = stop
    assert start == n, "三件套长度之和必须等于 N"


class TestIndexReDerivation:
    """L1 heredoc 本体（run.sh 小模式分支）的重导出语义。"""

    def test_author_ratio_partition_at_n100(self, tmp_path):
        """作者原长度 680155/226719/226719 ≈ 0.6/0.2/0.2 → N=100 重切 floor 形态。

        train = 100·680155//1133593 = 59（0.6 差之毫厘，floor 落在 59）、
        eval = 20、test = 余 21——与理想 60/20/20 逐段 ±1 之内。
        """
        porto = tmp_path / "porto"
        orig = _make_author_npys(porto, AUTHOR_LENS, np.int64)
        _run_heredoc(porto, 100)
        arrs = _load_trio(porto)
        _assert_partition_of_range(arrs, 100)
        assert [len(arrs[n]) for n in SPLIT_NAMES] == [59, 20, 21]
        assert [abs(x - y) for x, y in zip((59, 20, 21), (60, 20, 20))] == [1, 0, 1]
        # dtype 随原文件（blue.py::_load_index 直接 np.load 消费）
        for name in SPLIT_NAMES:
            assert arrs[name].dtype == orig[name].dtype
            assert arrs[name].dtype == np.int64

    def test_ratio_from_original_lengths_within_one(self, tmp_path):
        """比例由覆写前原长度推导（非硬编码魔数）：70/20/10 与奇数 N 均 ±1 保真。"""
        porto = tmp_path / "porto"
        _make_author_npys(porto, (70, 20, 10), np.int64)
        n = 57
        _run_heredoc(porto, n)
        arrs = _load_trio(porto)
        _assert_partition_of_range(arrs, n)
        expected = (57 * 70 // 100, 57 * 20 // 100)  # 39 / 11 / 余 7
        assert abs(len(arrs["train"]) - expected[0]) <= 1
        assert abs(len(arrs["eval"]) - expected[1]) <= 1
        assert len(arrs["train"]) >= 2, "train 段必须非空（drop_last 下限的前提）"

    def test_dtype_follows_original_file(self, tmp_path):
        """regen 变体等若用非 int64 dtype，重导出须保持原 dtype。"""
        porto = tmp_path / "porto"
        _make_author_npys(porto, (60, 20, 20), np.int32)
        _run_heredoc(porto, 100)
        for name in SPLIT_NAMES:
            assert np.load(porto / f"{name}_index.npy").dtype == np.int32

    def test_rerun_is_idempotent(self, tmp_path):
        """同 N 重跑（WORK_DIR 复用）逐字节稳定：已重导出索引自相似。"""
        porto = tmp_path / "porto"
        _make_author_npys(porto, AUTHOR_LENS, np.int64)
        _run_heredoc(porto, 100)
        first = {n: (porto / f"{n}_index.npy").read_bytes() for n in SPLIT_NAMES}
        _run_heredoc(porto, 100)
        second = {n: (porto / f"{n}_index.npy").read_bytes() for n in SPLIT_NAMES}
        assert first == second

    def test_re_shrink_smaller_n_stays_partition(self, tmp_path):
        """重导出后再以更小 N 重跑仍得 range(N') 连续划分（长度即原比例读数）。"""
        porto = tmp_path / "porto"
        _make_author_npys(porto, AUTHOR_LENS, np.int64)
        _run_heredoc(porto, 100)
        _run_heredoc(porto, 50)
        _assert_partition_of_range(_load_trio(porto), 50)

    def test_rederived_indices_stay_below_n(self, tmp_path):
        """重导出索引不越界截断后的 arrow store（最大行号 < N）。"""
        porto = tmp_path / "porto"
        _make_author_npys(porto, AUTHOR_LENS, np.int64)
        _run_heredoc(porto, 100)
        for name in SPLIT_NAMES:
            arr = np.load(porto / f"{name}_index.npy")
            assert arr.max(initial=-1) < 100


# ── L2 / L3：run.sh 干跑接线（PATH python stub）──────────────────────────────


def _dry_run_blue(tmp_path: Path, env_extra: dict, stages: str, preseed_ckpts=True):
    """免数据干跑 blue run.sh：桩 python 逐行落盘实收参数；``python - <dir> <N>``
    （L1 heredoc 形态）exec 真实解释器，其余调用只记录不执行。

    返回 (CompletedProcess, 实收参数行列表, WORK_DIR, rerun)——``rerun`` 用同一
    环境（同 STAGES/参数）再跑一次 run.sh，供 ckpt 布防类用例二次触发。
    """
    shim_dir = tmp_path / "shim"
    shim_dir.mkdir(exist_ok=True)
    log = tmp_path / "python_args.txt"
    shim = shim_dir / "python"
    shim.write_text(
        "#!/bin/bash\n"
        f'echo "$@" >> "{log}"\n'
        'if [ "$1" = "-" ]; then exec "' + sys.executable + '" "$@"; fi\n'
        "exit 0\n"
    )
    shim.chmod(0o755)

    work = tmp_path / "work"
    porto = work / "data" / "porto"
    porto.mkdir(parents=True)
    (porto / "traj.parquet").write_bytes(b"stub")  # staging 块按存在性跳过
    _make_author_npys(porto, (600, 200, 200), np.int64)  # 同比例缩小形态
    # 注意：不预置 traj_arrow——convert_to_arrow.py 调用本体要被捕获断言 argv
    (work / "output" / "porto" / "pretrain").mkdir(parents=True)
    (work / "output" / "porto" / "classification").mkdir(parents=True)
    if preseed_ckpts:
        ck = work / "output" / "porto" / "pretrain" / "checkpoints"
        ck.mkdir(parents=True)
        (ck / "last.ckpt").write_bytes(b"fake")
        bc = work / "output" / "porto" / "classification" / "checkpoints"
        bc.mkdir(parents=True)
        (bc / "best-epoch=000-val_loss=1.000000.ckpt").write_bytes(b"fake")

    env = {
        "PATH": f"{shim_dir}:/usr/bin:/bin",
        "HOME": str(tmp_path),
        "WORK_DIR": str(work),
        "DATA_DIR": str(tmp_path / "data_dir"),
        "STAGES": stages,
    }
    env.update(env_extra)

    def rerun():
        return subprocess.run(
            ["bash", str(RUN_SH)],
            cwd=REPO_ROOT,
            env=env,
            capture_output=True,
            text=True,
            timeout=120,
        )

    proc = rerun()
    calls = log.read_text().splitlines() if log.exists() else []
    return proc, calls, work, rerun


def _fit_calls(calls, config_substr: str) -> list[str]:
    return [c for c in calls if "main.py fit" in c and config_substr in c]


class TestSmallModeShellWiring:
    """USE_SMALL_DATASET 已设置/未设在 run.sh 三个消费点的行为。"""

    def test_set_translates_all_three_arms(self, tmp_path):
        proc, calls, work, _ = _dry_run_blue(
            tmp_path, {"USE_SMALL_DATASET": "100"}, stages="pretrain,downstream"
        )
        assert proc.returncode == 0, proc.stderr
        assert VERBATIM_OVERRIDE.format(n=100) in proc.stdout
        # ① 转换 argv：--max-rows 100（small_dataset_args 库形态）
        conv = [c for c in calls if "convert_to_arrow.py" in c]
        assert len(conv) == 1
        assert "--max-rows 100" in conv[0]
        # ② batch 下限：pretrain 与 classification 两个 fit 均注入
        fits = _fit_calls(calls, "porto_pretrain.yaml") + _fit_calls(
            calls, "porto_classification.yaml"
        )
        assert len(fits) == 2, calls
        for line in fits:
            assert "--data.batch_size 4" in line, line
        # ③ 索引重导出真实执行（stub exec 真 python）：range(100) 划分
        _assert_partition_of_range(_load_trio(work / "data" / "porto"), 100)

    def test_unset_zero_behavior_change(self, tmp_path):
        proc, calls, work, _ = _dry_run_blue(tmp_path, {}, stages="pretrain,downstream")
        assert proc.returncode == 0, proc.stderr
        assert "[Override] USE_SMALL_DATASET" not in proc.stdout
        assert "Re-deriving" not in proc.stdout
        conv = [c for c in calls if "convert_to_arrow.py" in c]
        assert len(conv) == 1
        assert "--max-rows" not in conv[0]
        fits = _fit_calls(calls, "porto_pretrain.yaml") + _fit_calls(
            calls, "porto_classification.yaml"
        )
        assert len(fits) == 2, calls
        for line in fits:
            assert "--data.batch_size" not in line, line
        # 未设 → 索引三件套零改动（仍是伪造原长度）
        arrs = _load_trio(work / "data" / "porto")
        assert [len(arrs[n]) for n in SPLIT_NAMES] == [600, 200, 200]

    def test_non_numeric_fails_fast_before_anything(self, tmp_path):
        proc, calls, work, _ = _dry_run_blue(
            tmp_path, {"USE_SMALL_DATASET": "abc"}, stages="pretrain,downstream"
        )
        assert proc.returncode == 1
        assert VERBATIM_FAIL in proc.stderr
        assert calls == [], "非法值必须快速失败于任何 python 启动之前"
        # 索引零改动
        arrs = _load_trio(work / "data" / "porto")
        assert [len(arrs[n]) for n in SPLIT_NAMES] == [600, 200, 200]


class TestTinyNFloorGuard:
    """L0 tiny-N 下限契约（blue tiny-N 边角 backlog 项的测试钉固）。

    未定义行为区的机理（README 小模式段逐字声明）：作者比例 680155/226719/226719
    下 N<5 使 eval/test 段重导出为空段（val/test loader drop_last=False → eval
    空转），N<7 使 train 段小于小模式 batch 下限 4（train loader drop_last=True →
    零训练 batch）。契约 = 下限以下声明为不支持并快速失败，而非放任空 eval 段静默出数。

    Band：下限 7 只挡今日产出未定义/静默坏结果的 N∈{1..6}；现役链路只用 N=100
    （ws4 台账统一姿势）或未设，多位数取值全部原样通过。
    """

    @pytest.mark.parametrize("v", ["1", "2", "3", "4", "5", "6"])
    def test_below_floor_rejected_before_any_python(self, tmp_path, v):
        proc, calls, work, _ = _dry_run_blue(
            tmp_path, {"USE_SMALL_DATASET": v}, stages="pretrain,downstream"
        )
        assert proc.returncode == 1, (v, proc.stdout, proc.stderr)
        assert VERBATIM_FLOOR_FAIL.format(v=v) in proc.stderr
        assert (
            calls == []
        ), "低于下限的 N 必须快速失败于任何 python 启动之前（含 convert）"
        # 索引三件套零改动（守卫在 L1 重导出之前）
        arrs = _load_trio(work / "data" / "porto")
        assert [len(arrs[n]) for n in SPLIT_NAMES] == [600, 200, 200]

    def test_floor_boundary_n7_passes_with_defined_split(self, tmp_path):
        """N=7 = 下限本身：合法通过，且三段切分恰为 4/1/2（train=batch 下限、
        eval/test 非空）——该下限不是拍脑袋，是三条约束同时成立的最小 N。
        """
        proc, calls, work, _ = _dry_run_blue(
            tmp_path, {"USE_SMALL_DATASET": "7"}, stages="pretrain,downstream"
        )
        assert proc.returncode == 0, proc.stderr
        assert "[Override] USE_SMALL_DATASET=7" in proc.stdout
        conv = [c for c in calls if "convert_to_arrow.py" in c]
        assert len(conv) == 1 and "--max-rows 7" in conv[0]
        arrs = _load_trio(work / "data" / "porto")
        _assert_partition_of_range(arrs, 7)
        assert [len(arrs[n]) for n in SPLIT_NAMES] == [4, 1, 2]

    def test_multi_digit_values_untouched(self, tmp_path):
        """多位数 N（含远超 int64 的超长数字串）守卫零触发——case 字符串判据不做
        算术比较，长串透传给消费方（与 shell 不预检长度契约同族）。
        """
        proc, calls, work, _ = _dry_run_blue(
            tmp_path, {"USE_SMALL_DATASET": "10"}, stages="pretrain,downstream"
        )
        assert proc.returncode == 0, proc.stderr
        conv = [c for c in calls if "convert_to_arrow.py" in c]
        assert len(conv) == 1 and "--max-rows 10" in conv[0]
        # 600/200/200 比例下 N=10 → 5/2/3（train ≥4、两段非空，定义内）
        _assert_partition_of_range(_load_trio(work / "data" / "porto"), 10)

    def test_huge_numeric_string_not_rejected_by_floor(self, tmp_path):
        """30 位数字串（10**29）不被下限守卫拦截：case 字符串判据不做算术比较，
        超长串原样透传（契约「shell 层不加长度预检」——bash `-lt` 会在
        整数宽度不足处炸 "integer expression expected"，特意避开）。透传后由
        消费方兜底：L1 heredoc 的 np.arange 对 >int64 段界立即 OverflowError，
        run.sh 非零退出——响亮失败发生在消费面，而非守卫拦截面。
        """
        huge = "1" + "0" * 29
        proc, calls, _, _ = _dry_run_blue(
            tmp_path, {"USE_SMALL_DATASET": huge}, stages="pretrain,downstream"
        )
        assert (
            "must be >= 7" not in proc.stderr
        ), "下限守卫零触发：超长串不属于下限判定面"
        assert f"[Override] USE_SMALL_DATASET={huge}" in proc.stdout
        conv = [c for c in calls if "convert_to_arrow.py" in c]
        assert len(conv) == 1 and f"--max-rows {huge}" in conv[0]
        assert proc.returncode != 0, "消费方（L1 heredoc）必须对 >int64 段界响亮失败"


class TestCkptFindGuards:
    """L3：CKPT / BEST_CLS 两处 find 的空值守卫与 find|ls -t 序逻辑保持。"""

    def test_empty_pretrain_find_guard(self, tmp_path):
        proc, calls, work, _ = _dry_run_blue(
            tmp_path, {}, stages="downstream", preseed_ckpts=False
        )
        assert proc.returncode == 1
        assert f"no checkpoint found under {work}/output/porto/pretrain" in proc.stderr
        # 守卫后不得再把 cwd 垃圾（ls -t 列出的 README.md 等）当 ckpt 传参
        assert not [c for c in calls if "porto_classification.yaml" in c]

    def test_empty_best_cls_find_guard(self, tmp_path):
        _, _, work, rerun = _dry_run_blue(
            tmp_path, {}, stages="downstream", preseed_ckpts=False
        )
        # 只补 pretrain 的 last.ckpt，classification 侧留空
        ck = work / "output" / "porto" / "pretrain" / "checkpoints"
        ck.mkdir(parents=True)
        (ck / "last.ckpt").write_bytes(b"fake")
        proc = rerun()
        assert proc.returncode == 1
        assert (
            f"no checkpoint found under {work}/output/porto/classification"
            in proc.stderr
        )

    def test_find_still_picks_newest_ckpt(self, tmp_path):
        """非空 find 的 ls -t 新序逻辑保持不变（多 version 的 last.ckpt 取最新）。"""
        _, _, work, rerun = _dry_run_blue(
            tmp_path, {}, stages="downstream", preseed_ckpts=False
        )
        v0 = (
            work
            / "output"
            / "porto"
            / "pretrain"
            / "lightning_logs"
            / "version_0"
            / "checkpoints"
        )
        v1 = (
            work
            / "output"
            / "porto"
            / "pretrain"
            / "lightning_logs"
            / "version_1"
            / "checkpoints"
        )
        v0.mkdir(parents=True)
        v1.mkdir(parents=True)
        old, new = v0 / "last.ckpt", v1 / "last.ckpt"
        old.write_bytes(b"old")
        new.write_bytes(b"new")
        base = time.time() - 100
        os.utime(old, (base, base))
        os.utime(new, (base + 50, base + 50))  # version_1 更新
        bc = work / "output" / "porto" / "classification" / "checkpoints"
        bc.mkdir(parents=True)
        (bc / "best-epoch=000-val_loss=1.000000.ckpt").write_bytes(b"fake")
        proc = rerun()
        assert proc.returncode == 0, proc.stderr
        assert f"pretrain ckpt: {new}" in proc.stdout
