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

"""unitraj 产品化：products 侧转换模块 + parity fixtures 字节锁。

覆盖三层：

1. fixture 锁——``gen_dataset_parity_fixtures.py`` 从作者小样本产出的 parity npz
   的 sha256 清单常量（重构前后字节等价判据）；本地存在作者
   ``worldtrace_sample.pkl``（约定放仓库根 ``data/worldtrace_sample.pkl``，
   数据走作者渠道、不随仓库分发）时额外真跑生成端重生成并逐字节比对，
   缺失时跳过该重生成步骤；
2. golden 锁——``convert_worldtrace_pickle`` 对确定性合成 worldtrace 形态
   pickle 的产物 sha256 == 重构前 CLI 路径产出的 golden；CLI 薄壳
   （scripts/benchmark/unitraj/scripts/convert_to_arrow.py）在同一子进程内以
   ``__main__`` 身份逐场景执行同一输入，产物与 golden 逐字节一致（薄壳纯委派；
   薄壳的 ``--max-rows`` 边界两例同样在该子进程内判定，见 _CLI_CHILD）；
3. 边界——薄壳 ``--max-rows`` 非正整数仍在 argparse 边界拒绝（rc=2）；
   内部模块（unitraj_legacy / unitraj_convert）不从 ``trajdl.datasets`` 或
   ``trajdl.datasets.modules`` 的 ``__init__`` 导出；
4. 信任门（trust gate）——作者 pickle 是第三方文件，unpickle 会执行文件内
   任意代码：``convert`` / ``convert_worldtrace_pickle`` / 薄壳 CLI / parity
   fixture 生成端默认拒绝并点名 ``allow_third_party_pickle``（CLI
   ``--allow-third-party-pickle``），显式放行时发 RuntimeWarning 且产物与
   golden 逐字节不变（本模块自产的测试 pickle 均属自产夹具，放行合规）。
"""

import hashlib
import json
import pickle
import re
import subprocess
import sys
from pathlib import Path

import numpy as np
import orjson
import pandas as pd
import pytest
from trajdl import __version__ as TRAJDL_VERSION
from trajdl.datasets import TrajectoryDataset

REPO_ROOT = Path(__file__).resolve().parents[3]

#: Coordinate statistics of the authors' sample corpus (corpus property; the
#: framework no longer carries a fallback pair).
NORM_MEAN = [5.3311563533497974e-05, -7.49477039789781e-05]
NORM_STD = [0.049923088401556015, 0.040688566863536835]
CONVERT_SHELL = (
    REPO_ROOT / "scripts" / "benchmark" / "unitraj" / "scripts" / "convert_to_arrow.py"
)
GEN_FIXTURES = (
    REPO_ROOT
    / "scripts"
    / "benchmark"
    / "unitraj"
    / "scripts"
    / "gen_dataset_parity_fixtures.py"
)
# 作者样例语料的本地约定路径（README「数据获取」渠道手工放置；TS-1 禁 py_tests
# 读外部 env，能力门控只认文件存在性——同 CUDA/依赖 skipif 先例）。
SAMPLE_PKL = REPO_ROOT / "data" / "worldtrace_sample.pkl"

# Step 1 fixture lock（npz 容器）：重构前 gen_dataset_parity_fixtures.py 对
# 作者小样本的产出清单（sha256，重构后重生成必须逐字节复现）。zero-binary
# ruling 后容器不再入库，本锁改由 test_regenerated_fixture_matches_manifest
# 在重生成产物上把守；删除时的容器 sha256 同步记录在 fixtures/FIXTURES.md。
PARITY_FIXTURE_SHA256 = {
    "unitraj_dataset_parity.npz": "5f4a8fca95dd72a8548cfdfdc98d128df573e72439f30c1bc9360e50ccc1bc83",
}

# Step 1 fixture lock（数组内容）：同一 manifest 的逐成员形态——每个 npz 成员
# 原始字节的 sha256。fixture 内容现冻结在代码形态 golden
# py_tests/algorithms/parity/gold_unitraj_dataset.py（zero-binary ruling），
# test_committed_fixture_matches_manifest 把该锁钉在 gold 记录上，内容漂移即红。
PARITY_MEMBER_SHA256 = {
    "seeds": "91da5e14891cc18ad9879f66ee57ad630ddae37291ccc046f57dff1a535a23cc",
    "indices": "0e303f8413645bd88462259afc735c24c8dd828548b1daa7d19af97f06845fb5",
    "src_seq_flat": "11e2075f4ba3a60a909b4375a47902b57d3e8d48a0df15fe7721710fe8dbb8c6",
    "src_ts_flat": "f80df5e306dee8e5cef677f198a764c3568720a5c8c45f32f67b58b88da1ce4c",
    "src_offsets": "0538c3eb370570d62627677a97fb2a5c2e2a71b199d362e2a91bcc7c7e9920df",
    "traj_2029": "3075c8d0ee4209a76ab8a184d7449918f4d78638b8b20e62e51aab2e5dbec52f",
    "interval_2029": "1f175e0536de75788fe7df3599fac69e5bd1f037456d9958828aa604e54cd851",
    "mask_2029": "2e420cf140c78c9f2d354fa8807ef0e5c7cb3e51d07b8c75ac14115b3220a62c",
    "original_2029": "678f7f0b00e63ec5dc96d156c7d6325a33ea711329194cf3a56f6c62220ba6c9",
    "indices_2029": "252b6cddd85e93823f5b4734e7acf45a976c2a7b501e0e9cb9bfb37570fdd8c5",
    "traj_2030": "a6db7ceed2ec1d9c3e24155b4675c1ea5e475e58e490df8bd5b745c80db29848",
    "interval_2030": "9127a39665be7e88e820c653e7731322e8dd3a29ac610a1c29635e1136d51d04",
    "mask_2030": "b3820283b929b93ec6264a15077daa57945dbdcd16e7293e81a675afa1561ebe",
    "original_2030": "2e8d37e4505f85661199536e403f3a5b73b9149c8ded3395d03d505119f30187",
    "indices_2030": "987c9a82e3002ecabd1007e69431b733c0b19c7d711b1c585faacf6e70d52082",
    "traj_2031": "be95d30f30c44b61fa307523ce41509d4b5e52ca52bb9c2da1fdf0cd7f74f9bb",
    "interval_2031": "d898ff7b5f8d22b5a52d1d22094cc2b86ca77157fd1bac3c08020520b935d5e8",
    "mask_2031": "2e420cf140c78c9f2d354fa8807ef0e5c7cb3e51d07b8c75ac14115b3220a62c",
    "original_2031": "9d26379cf592e6f5bf725d9455dc25c542cd6ebeb3c075164cadeb1c9016b994",
    "indices_2031": "19895292a735f6d0b6a25c8e2035629c6f7c01a0d19bd29fc27b8b7dc1c1f82c",
    "traj_2032": "5c60d74d4dc4e07e938398e0e85bff77e394dee199b6f52d5e4752c5da1fbdd2",
    "interval_2032": "3cc38b71ac990c8830edce69aef0544a3096d38a068445fa6102d3b34a1c74b6",
    "mask_2032": "2e420cf140c78c9f2d354fa8807ef0e5c7cb3e51d07b8c75ac14115b3220a62c",
    "original_2032": "36f1ac98803335a3db371b0edf727cabdd038ae7718b3f0434dc6143ec1d956c",
    "indices_2032": "f7efe41e4f2cee6764e6af2d72798cce8e1d9bf8cd98a7a4b665b03dcbf0af93",
    "traj_2033": "bd238e81826bd9bbda70e8e4548a2f1191def86d41b2dde7379d5cf7796a9f3a",
    "interval_2033": "05483c73f36553992656aaee9a190ab91f8bd5334cd8ca88945016fa861b4f83",
    "mask_2033": "2e420cf140c78c9f2d354fa8807ef0e5c7cb3e51d07b8c75ac14115b3220a62c",
    "original_2033": "9481854767b42a2d3613bc8d8188f2e4c51d45703b9846ba949fd5fee2627096",
    "indices_2033": "8283def80bb48f9f1027ebf7c9dafafcf05e14d5c9fbb7c0cfcbfa2858a1e99b",
    "traj_2035": "0c2082aff7a3b79696648742766cd014f9e6ad027fd13baa876e4b0fb9165d70",
    "interval_2035": "acfd3caf94d6bd84a9d15d24273425b0321409ce4d6020a3d1bc86cdcce5e268",
    "mask_2035": "2e420cf140c78c9f2d354fa8807ef0e5c7cb3e51d07b8c75ac14115b3220a62c",
    "original_2035": "4ffd18a104812d57b58cfe118bbfe83002fe656003e428577a282243a9bb22a5",
    "indices_2035": "324ef5342ed8ed979abc0d7b151fb151520e2ab16e7ed4a296e8cf5da8963e83",
    "traj_2069": "e7d2c27a979763ec4ff602ebbbaad80d98a67f7dd5a7bc6cf2f2a15cadea33bc",
    "interval_2069": "d86adf171e4ffe1975521f270c4fcaf536308da64737653383099c46d44867b6",
    "mask_2069": "2e420cf140c78c9f2d354fa8807ef0e5c7cb3e51d07b8c75ac14115b3220a62c",
    "original_2069": "cc734c795a612f0f819f7c697075b62992720f201b54fbecfc54316c38f32816",
    "indices_2069": "31250cb1692fe9ddd45a1818ecf916270d1b675b3c4bbf305380c0c3df8311be",
}

# Step 1 golden lock：重构前 convert_to_arrow.py（逻辑当时还在脚本内）对
# _make_worldtrace_pickle 合成的确定性样本的产出清单。
# P2-B re-baseline: pandas 3.0.2 default date_range cells are datetime64[us],
# and the legacy astype-int64 path divided //10**9 in the cell-native unit, so
# with us cells it collapsed timestamps to ts/1000 (unit bug, see builder
# docstring); the C6 polars cast fixes it and the products changed. Hashes
# below are pinned on ns wire-format cells with correct epoch-second
# timestamps (old/new proven identical on ns cells). ``meta.json`` embeds the
# package version, so its hash is derived from the running trajdl version;
# the core table remains a frozen byte-level golden.
CONVERT_GOLDEN_SHA256 = {
    "core_table.parquet": "d005913cb90a3c5239f24d7575612436161d6e6c3cc30da31e9ad3e6f018e63b",
    "meta.json": hashlib.sha256(
        orjson.dumps({"version": TRAJDL_VERSION, "coord_system": "Wgs84"})
    ).hexdigest(),
}
# 同上样本 --max-rows 2 的 core_table golden（feature/meta 与全量一致）。
CONVERT_MAX_ROWS2_CORE_SHA256 = (
    "5a1cace4f84cca20d1f3968a386cd86f9935c1a0154ebce1c055bbdfd627fd2b"
)


def _sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def _dir_manifest(path: Path) -> dict:
    return {p.name: _sha256(p) for p in sorted(path.iterdir()) if p.is_file()}


def _make_worldtrace_pickle(path: Path) -> None:
    """Deterministic pickle in the authors' sample format: DataFrame[time:
    naive second-resolution Timestamp Series, trajectory: np.ndarray
    [lat, lon] float64] (cell types match worldtrace_sample.pkl; convert
    only depends on those two columns' semantics).

    ``time`` cells are explicitly pinned to datetime64[ns]: the real authors'
    pickle was serialized in the pandas-2.x era, so its cells carry ns
    precision. pandas 3.0.2 defaults date_range cells to datetime64[us], and
    the legacy ``astype("int64") // 10**9`` divided in the *cell-native* unit,
    so with us cells it collapsed every timestamp to ts/1000 (a latent unit
    bug the C6 polars cast intentionally fixes; old/new outputs are provably
    identical on real ns cells). The golden below therefore locks the ns
    wire format with correct epoch-second timestamps.
    """
    lengths = (3, 5, 8, 4, 6)
    rows = []
    for k, n in enumerate(lengths):
        t0 = pd.Timestamp("2024-06-01 08:00:00") + pd.Timedelta(seconds=13 * k)
        times = pd.Series(
            pd.date_range(t0, periods=n, freq="10s").astype("datetime64[ns]")
        )
        traj = np.column_stack(
            [
                22.5 + 0.001 * np.arange(n, dtype=np.float64) + 0.01 * k,
                114.0 + 0.002 * np.arange(n, dtype=np.float64) + 0.01 * k,
            ]
        )  # [lat, lon]（convert 内部转 [lon, lat]）
        rows.append({"time": times, "trajectory": traj})
    df = pd.DataFrame(rows, columns=["time", "trajectory"])
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "wb") as f:
        pickle.dump(df, f)


@pytest.fixture(scope="module")
def sample_pkl(tmp_path_factory) -> Path:
    pkl = tmp_path_factory.mktemp("unitraj_convert") / "sample.pkl"
    _make_worldtrace_pickle(pkl)
    return pkl


# ── 真解释器子进程组 ──────────────────────────────────────────────────────────
# 薄壳 CLI 的全部场景（golden 委派 + 两例 --max-rows 边界）合并进同一个子进程：
# 逐场景用 runpy 以 __main__ 身份执行真实脚本，真实 argparse / 真实 SystemExit /
# 真实转换本体 / golden 逐字节比对的原样保留；「每场景一个全新进程」不是本组
# 测试的证明对象（委派无形变看产物字节，参数边界看 rc+stderr），95 s 级的
# trajdl.datasets 导入链因此只付一次。对照 TestNotPublic——那条断言的对象正是
# 干净进程语义，必须单独 spawn，为并行不串行，它在本模块 fixture 里与薄壳
# 场景子进程同时冷启动（两条子进程导入链近同价，墙钟从两次串行之和压到约
# 一次）。两路 stderr 落盘文件、stdout 各自只有一行 RESULT/退出码判词，失败
# 信息按场景点名。

_CLI_CHILD = """
import contextlib
import hashlib
import io
import json
import runpy
import sys
from pathlib import Path

script, sample, out_root = sys.argv[1], sys.argv[2], sys.argv[3]
scenarios = json.loads(sys.argv[4])


def _manifest(directory):
    d = Path(directory)
    if not d.is_dir():
        return None
    return {
        p.name: hashlib.sha256(p.read_bytes()).hexdigest()
        for p in sorted(d.iterdir())
        if p.is_file()
    }


report = {}
for name, sub, argv_tail in scenarios:
    out_dir = str(Path(out_root) / sub)
    sys.argv = [script, sample, out_dir, *argv_tail]
    err = io.StringIO()
    rc = 0
    try:
        with contextlib.redirect_stderr(err):
            runpy.run_path(script, run_name="__main__")
    except SystemExit as exc:  # argparse fail-fast 路径（parser.error → rc 2）
        rc = exc.code
    except Exception as exc:  # 库层信任门：未放行的 ValueError 直穿薄壳 CLI
        rc = 1
        err.write(f"{type(exc).__name__}: {exc}\\n")
    report[name] = {
        "rc": rc,
        "stderr": err.getvalue(),
        "manifest": _manifest(out_dir),
    }
print("RESULT " + json.dumps(report))
"""

# name → (输出子目录, 追加 argv)。bad 场景的 parametrize id 与拆分前保持一致；
# shell_golden 放行信任门，refusal_no_flag 不放行以钉默认拒绝的 CLI 面。
_CLI_SCENARIOS = [
    ("shell_golden", "shell_out", ["--allow-third-party-pickle"]),
    ("refusal_no_flag", "shell_refused", []),
    ("max_rows_0", "shell_bad_0", ["--max-rows", "0"]),
    ("max_rows_neg5", "shell_bad_5", ["--max-rows", "-5"]),
]

# 「内部模块未导出」探针（干净解释器——见 cli_child_report 中的并行说明）。
_NOT_PUBLIC_CODE = (
    "import trajdl.datasets as ds_pkg, trajdl.datasets.modules as m\n"
    "names = ('unitraj_convert', 'unitraj_legacy')\n"
    "assert all(not hasattr(ds_pkg, n) and not hasattr(m, n) and n not in m.__all__ for n in names)\n"
)

# Fresh children page the torch chain in off NAS; the budget only has to sit
# far above that cold-import cost.
_CHILD_BUDGET_S = 600


def _result_line(stdout: str) -> dict:
    """The JSON payload a child prints on its ``RESULT`` line."""
    for line in stdout.splitlines():
        if line.startswith("RESULT "):
            return json.loads(line[len("RESULT ") :])
    raise AssertionError(f"child printed no RESULT line:\n{stdout}")


def _drain_child(proc: subprocess.Popen, err_file, label: str) -> tuple[str, str]:
    """Drain a launched child within the budget, returning (stdout, stderr)."""
    try:
        stdout, _ = proc.communicate(timeout=_CHILD_BUDGET_S)
    except subprocess.TimeoutExpired:
        proc.kill()
        stdout, _ = proc.communicate()
        pytest.fail(f"{label} child stalled past {_CHILD_BUDGET_S}s")
    err_file.seek(0)
    return stdout, err_file.read()


@pytest.fixture(scope="module")
def cli_child_report(sample_pkl, tmp_path_factory) -> dict:
    """薄壳场景子进程 + 干净进程非公开探针，并发冷启动，一份报告两测共享。

    - ``scenarios`` / ``cli_failure``：薄壳子进程的逐场景报告；子进程级失败
      不在此处抛出，由每个消费测试点名转述，探针侧结果不受牵连。
    - ``not_public``：干净进程探针的退出码与 stderr（rc==0 即断言通过）。
    """
    tmp = tmp_path_factory.mktemp("unitraj_cli_child")
    script = tmp / "cli_scenarios.py"
    script.write_text(_CLI_CHILD, encoding="utf-8")
    scenarios = [[name, sub, tail] for name, sub, tail in _CLI_SCENARIOS]
    with (
        open(tmp / "cli_stderr.txt", "w+", encoding="utf-8") as cli_err,
        open(tmp / "notpublic_stderr.txt", "w+", encoding="utf-8") as np_err,
    ):
        cli_proc = subprocess.Popen(
            [
                sys.executable,
                str(script),
                str(CONVERT_SHELL),
                str(sample_pkl),
                str(tmp / "scenarios"),
                json.dumps(scenarios),
            ],
            cwd=REPO_ROOT,
            stdout=subprocess.PIPE,
            stderr=cli_err,
            text=True,
        )
        np_proc = subprocess.Popen(
            [sys.executable, "-c", _NOT_PUBLIC_CODE],
            cwd=REPO_ROOT,
            stdout=subprocess.PIPE,
            stderr=np_err,
            text=True,
        )
        cli_out, cli_stderr = _drain_child(cli_proc, cli_err, "thin-shell")
        _np_out, np_stderr = _drain_child(np_proc, np_err, "not-public")
    not_public = {"rc": np_proc.returncode, "stderr": np_stderr}
    if cli_proc.returncode != 0:
        return {
            "scenarios": None,
            "cli_failure": (
                f"thin-shell child exited {cli_proc.returncode}\n"
                f"stdout:\n{cli_out}\nstderr:\n{cli_stderr}"
            ),
            "not_public": not_public,
        }
    report = _result_line(cli_out)
    missing = sorted({name for name, _, _ in _CLI_SCENARIOS} - set(report))
    failure = None
    if missing:
        failure = f"thin-shell child skipped scenarios {missing}\nstderr:\n{cli_stderr}"
    return {"scenarios": report, "cli_failure": failure, "not_public": not_public}


def _cli_scenario(report: dict, name: str) -> dict:
    """Pick one thin-shell scenario from the shared child report, with teeth."""
    assert report["cli_failure"] is None, (
        f"thin-shell scenario child failed before scenario {name!r} could be "
        f"judged:\n{report['cli_failure']}"
    )
    assert name in report["scenarios"], f"scenario {name!r} missing from report"
    return report["scenarios"][name]


class TestParityFixtureLock:
    def test_committed_fixture_matches_manifest(self):
        """在库代码形态 golden 的逐数组记录与 Step-1 内容 manifest 同哈希（漂移即红）。

        zero-binary ruling 后 npz 容器不再入库：fixture 内容冻结在
        py_tests/algorithms/parity/gold_unitraj_dataset.py，本用例把 Step-1
        manifest 的逐成员原始字节摘要钉在该模块的记录上（digest 覆盖
        np.ascontiguousarray(...).tobytes()，与 gold 模块的 house 惯例一致）。
        """
        from py_tests.algorithms.parity import gold_unitraj_dataset

        for name, want in PARITY_MEMBER_SHA256.items():
            rec = gold_unitraj_dataset.DATASET_GOLD[name]
            assert rec["sha256"] == want, f"{name} 已偏离 Step-1 锁定字节"

    @pytest.mark.skipif(
        not SAMPLE_PKL.is_file(),
        reason="需要作者 worldtrace_sample.pkl（本地放置于仓库根 data/ 下）",
    )
    @pytest.mark.subprocess
    def test_regenerated_fixture_matches_manifest(self, tmp_path):
        """真跑（重构后的）生成端重生成到 scratch，产物逐字节复现 manifest。"""
        out = tmp_path / "parity"
        driver = (
            "import importlib.util, sys\n"
            "from pathlib import Path\n"
            f"spec = importlib.util.spec_from_file_location('gen', {str(GEN_FIXTURES)!r})\n"
            "mod = importlib.util.module_from_spec(spec)\n"
            "spec.loader.exec_module(mod)\n"
            f"mod.FIXTURES = Path({str(out)!r})\n"
            f"sys.argv = [{str(GEN_FIXTURES)!r}, {str(SAMPLE_PKL)!r}, "
            "'--allow-third-party-pickle']\n"
            "mod.main()\n"
        )
        proc = subprocess.run(
            [sys.executable, "-c", driver], capture_output=True, text=True
        )
        assert proc.returncode == 0, proc.stderr
        assert _dir_manifest(out) == PARITY_FIXTURE_SHA256


class TestConvertProductModule:
    def test_convert_worldtrace_pickle_matches_cli_golden(self, sample_pkl, tmp_path):
        """产品模块 convert_worldtrace_pickle 的产物 == 重构前 CLI 路径 golden。

        自产夹具显式放行信任门（allow_third_party_pickle=True），golden sha256
        锁不受门控影响。
        """
        from trajdl.datasets.modules.unitraj_convert import convert_worldtrace_pickle

        out = tmp_path / "arrow"
        assert (
            convert_worldtrace_pickle(sample_pkl, out, allow_third_party_pickle=True)
            is None
        )
        assert _dir_manifest(out) == CONVERT_GOLDEN_SHA256

    def test_max_rows_truncation_golden(self, sample_pkl, tmp_path):
        from trajdl.datasets.modules.unitraj_convert import convert_worldtrace_pickle

        out = tmp_path / "arrow2"
        convert_worldtrace_pickle(
            sample_pkl, out, max_rows=2, allow_third_party_pickle=True
        )
        manifest = _dir_manifest(out)
        assert manifest["core_table.parquet"] == CONVERT_MAX_ROWS2_CORE_SHA256
        assert len(TrajectoryDataset.load(out)) == 2

    def test_legacy_classes_importable(self, sample_pkl):
        """内部模块暴露 LegacyUnitrajDataset / Normalize（Task 6 白名单引用的路径）。"""
        from trajdl.datasets.modules.unitraj_legacy import (
            LegacyUnitrajDataset,
            Normalize,
        )

        with open(sample_pkl, "rb") as f:
            data = pickle.load(f)
        ds = LegacyUnitrajDataset(
            data, transform=Normalize(mean=NORM_MEAN, std=NORM_STD)
        )
        assert len(ds) == 5


class TestThirdPartyPickleTrustGate:
    """作者 pickle 属第三方文件：默认拒绝、放行名、放行后警告与产物不变。"""

    def test_default_refusal_names_flag(self, sample_pkl, tmp_path):
        """默认（不设旗标）拒绝：ValueError 点明任意代码执行风险 + 旗标名。"""
        from trajdl.datasets.modules.unitraj_convert import (
            convert,
            convert_worldtrace_pickle,
        )

        for entry, kwargs in (
            (convert, {}),
            (convert_worldtrace_pickle, {}),
            (convert, {"max_rows": 2}),
        ):
            out = tmp_path / f"refused_{entry.__name__}_{len(kwargs)}"
            with pytest.raises(ValueError, match="allow_third_party_pickle") as exc:
                entry(sample_pkl, out, **kwargs)
            msg = str(exc.value)
            assert "--allow-third-party-pickle" in msg
            assert "arbitrary code" in msg
            assert str(sample_pkl) in msg  # 消息带被拒文件路径（origin 前缀）
            assert not out.exists(), "拒绝路径不得留下输出目录"

    def test_warning_emitted_when_granted(self, sample_pkl, tmp_path):
        """显式放行 → RuntimeWarning（任意代码执行风险），产物照常产出。"""
        from trajdl.datasets.modules.unitraj_convert import convert

        out = tmp_path / "granted"
        with pytest.warns(RuntimeWarning, match=re.escape("arbitrary code")):
            convert(sample_pkl, out, max_rows=1, allow_third_party_pickle=True)
        manifest = _dir_manifest(out)
        assert set(manifest) == {"core_table.parquet", "meta.json"}
        assert len(TrajectoryDataset.load(out)) == 1

    def test_generator_refuses_without_flag(self, sample_pkl, tmp_path, monkeypatch):
        """parity fixture 生成端同样默认拒绝（同一 load_pickle_frame 门）。"""
        import importlib.util

        spec = importlib.util.spec_from_file_location(
            "gen_parity_fixtures", GEN_FIXTURES
        )
        mod = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(mod)
        monkeypatch.setattr(sys, "argv", [str(GEN_FIXTURES), str(sample_pkl)])
        with pytest.raises(ValueError, match="allow_third_party_pickle") as exc:
            mod.main()
        assert "--allow-third-party-pickle" in str(exc.value)
        assert not (tmp_path / "core_table.parquet").exists()


@pytest.mark.subprocess
class TestCliThinShell:
    """薄壳 CLI 行为测试（全部场景在一个子进程内执行，见 _CLI_CHILD）。"""

    def test_shell_output_byte_identical_to_golden(self, cli_child_report):
        """薄壳 CLI（argparse + 调用）产物与 golden 逐字节一致——委派无形变。"""
        entry = _cli_scenario(cli_child_report, "shell_golden")
        assert (
            entry["rc"] == 0
        ), f"shell_golden 场景 rc={entry['rc']}\n{entry['stderr']}"
        assert entry["manifest"] == CONVERT_GOLDEN_SHA256

    def test_shell_refusal_without_trust_flag(self, cli_child_report):
        """薄壳 CLI 不带 --allow-third-party-pickle：库层拒绝直穿（rc=1），
        stderr 点名风险与旗标，且不留下输出目录。
        """
        entry = _cli_scenario(cli_child_report, "refusal_no_flag")
        assert (
            entry["rc"] == 1
        ), f"refusal_no_flag 场景 rc={entry['rc']}\n{entry['stderr']}"
        assert "ValueError" in entry["stderr"]
        assert "arbitrary code" in entry["stderr"]
        assert "--allow-third-party-pickle" in entry["stderr"]
        assert entry["manifest"] is None, "信任门拒绝后不得留下输出目录"

    @pytest.mark.parametrize(
        "scenario,bad",
        [("max_rows_0", "0"), ("max_rows_neg5", "-5")],
        ids=["0", "-5"],
    )
    def test_shell_max_rows_validation_preserved(self, cli_child_report, bad, scenario):
        entry = _cli_scenario(cli_child_report, scenario)
        assert entry["rc"] == 2, f"--max-rows {bad} 应走 argparse 边界拒绝 (rc=2)"
        assert "--max-rows must be a positive integer" in entry["stderr"]
        assert entry["manifest"] is None, f"--max-rows {bad} 被拒后不得留下输出目录"


@pytest.mark.subprocess
class TestNotPublic:
    def test_internal_modules_not_exported(self, cli_child_report):
        # 判定在 cli_child_report 启动的全新解释器里完成（_NOT_PUBLIC_CODE：
        # in-session 先 import 过子模块会让父包挂上属性（CPython 语义），只有
        # 干净进程能证明 __init__ 没导出），这里按退出码与 stderr 点名。
        np = cli_child_report["not_public"]
        assert np["rc"] == 0, f"内部模块探针在干净解释器中失败:\n{np['stderr']}"
