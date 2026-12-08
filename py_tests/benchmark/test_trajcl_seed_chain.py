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

"""trajcl 种子链单测（WS1 Task 4，ASSET_SEED 种子链约定）。

覆盖三件事：

1. ``train_node2vec.py::resolve_seed`` 数值 fail-fast（宿主无 torch_geometric，
   注入 sys.modules stub 模块后仅测纯函数，不触训练）；
2. shell 侧参数校验与透传：``run.sh`` 的 SEED 非法值拒绝与 SEED_ARGS 翻译、
   ``pretrain.sh`` 的 ASSET_SEED 拒绝、``train.sh``（folded，原 step4）的 CLI
   参数转发（用 PATH 上的 python stub 捕获 main.py 实际收到的参数，证明
   run.sh → train.sh → main.py 链路不再丢参）；
3. aug_seed 接线机制：``--data.aug_seed`` 作为 LightningCLI dotlist 覆盖可达
   （训练层在线增广随 SEED），且 SEED 未设时 yaml 钉死值逐字不变。
   真解释器子进程必须保留（证明的是 LightningCLI 真实解析面），但全部
   ``--print_config`` 场景合并进同一个预热子进程：一次 torch/lightning 导入
   （本机 NAS 上 ~95 s）+ 每场景一次 CLI 构造（实测 <1 s），逐场景 RESULT JSON
   回报，父侧各测各断言。
"""

import importlib.util
import json
import subprocess
import sys
import types
from pathlib import Path

import pytest

REPO_ROOT = Path(__file__).resolve().parents[2]
TRAJCL_DIR = REPO_ROOT / "scripts" / "benchmark" / "trajcl"


@pytest.fixture(scope="module")
def node2vec_module():
    """加载 train_node2vec.py（宿主无 torch_geometric，注入 stub 模块并负责卸载）。"""
    injected = [
        k for k in ("torch_geometric", "torch_geometric.nn") if k not in sys.modules
    ]
    if injected:
        pkg = types.ModuleType("torch_geometric")
        nn_mod = types.ModuleType("torch_geometric.nn")

        class _Node2VecStub:  # 仅需满足 import，不实例化
            pass

        nn_mod.Node2Vec = _Node2VecStub
        pkg.nn = nn_mod
        sys.modules["torch_geometric"] = pkg
        sys.modules["torch_geometric.nn"] = nn_mod
    spec = importlib.util.spec_from_file_location(
        "trajcl_train_node2vec", TRAJCL_DIR / "scripts" / "train_node2vec.py"
    )
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    yield module
    # teardown：只弹出本 fixture 注入的 stub 模块，真装了 torch_geometric 则原样保留
    for key in injected:
        sys.modules.pop(key, None)


class TestResolveSeed:
    """train_node2vec.py 的 ASSET_SEED 数值 fail-fast。"""

    def test_valid_numeric(self, node2vec_module):
        assert node2vec_module.resolve_seed("43") == 43
        assert node2vec_module.resolve_seed(0) == 0
        assert node2vec_module.resolve_seed("42") == 42

    @pytest.mark.parametrize("bad", ["abc", "", "-3", "4.2", " ", None, "0x2a"])
    def test_invalid_exits_naming_asset_seed(self, node2vec_module, bad):
        with pytest.raises(SystemExit) as excinfo:
            node2vec_module.resolve_seed(bad)
        # 报错面必须点名 ASSET_SEED（禁止裸 ValueError / 静默回退）
        assert "ASSET_SEED" in str(excinfo.value)

    def test_upper_bound_rejects_over_uint32(self, node2vec_module):
        # np.random.seed 区间 [0, 2**32-1]：越界同样走点名 ASSET_SEED 的 fail-fast
        assert node2vec_module.resolve_seed("4294967295") == 2**32 - 1
        with pytest.raises(SystemExit) as excinfo:
            node2vec_module.resolve_seed("4294967296")
        assert "ASSET_SEED" in str(excinfo.value)


@pytest.mark.subprocess
class TestShellKnobGuards:
    """run.sh / step2 的 env 参数数值校验与 SEED 翻译。"""

    def test_run_sh_rejects_non_numeric_seed(self, tmp_path):
        proc = subprocess.run(
            ["bash", str(TRAJCL_DIR / "run.sh")],
            cwd=REPO_ROOT,
            env={"PATH": "/usr/bin:/bin", "HOME": str(tmp_path), "SEED": "abc"},
            capture_output=True,
            text=True,
            timeout=60,
        )
        assert proc.returncode != 0
        assert "SEED must be a non-negative integer" in proc.stderr

    def test_step2_rejects_non_numeric_asset_seed(self, tmp_path):
        proc = subprocess.run(
            ["bash", str(TRAJCL_DIR / "pretrain.sh")],
            cwd=REPO_ROOT,
            env={"PATH": "/usr/bin:/bin", "HOME": str(tmp_path), "ASSET_SEED": "abc"},
            capture_output=True,
            text=True,
            timeout=60,
        )
        assert proc.returncode != 0
        assert "ASSET_SEED must be a non-negative integer" in proc.stderr

    def test_run_sh_translates_seed_without_cli_args(self, tmp_path):
        """SEED 已设 + STAGES 全关：翻译生效且 run.sh 正常收尾（无参路径不炸空数组）。"""
        proc = subprocess.run(
            ["bash", str(TRAJCL_DIR / "run.sh")],
            cwd=REPO_ROOT,
            env={
                "PATH": "/usr/bin:/bin",
                "HOME": str(tmp_path),
                "SEED": "43",
                "STAGES": "none",
                "WORK_DIR": str(tmp_path / "work"),
            },
            capture_output=True,
            text=True,
            timeout=120,
        )
        assert proc.returncode == 0, proc.stderr
        assert "[Override] SEED=43" in proc.stdout


@pytest.mark.subprocess
class TestStep4Passthrough:
    """train.sh（folded，原 step4）→ main.py 的 CLI 转发（PATH stub python 捕获实收参数）。"""

    @pytest.fixture()
    def fake_python_log(self, tmp_path, monkeypatch):
        log = tmp_path / "python_args.txt"
        shim_dir = tmp_path / "shim"
        shim_dir.mkdir()
        shim = shim_dir / "python"
        shim.write_text(f'#!/bin/bash\necho "$@" > "{log}"\n')
        shim.chmod(0o755)
        run_dir = tmp_path / "run"
        out = run_dir / "output" / "porto"
        (out / "train_trajs").mkdir(parents=True)
        (out / "cell_embeddings.pt").write_bytes(b"stub")
        return run_dir, log

    def test_cli_args_reach_main_py(self, fake_python_log):
        run_dir, log = fake_python_log
        env = {
            "PATH": f"{log.parent / 'shim'}:/usr/bin:/bin",
            "HOME": str(log.parent),
            "RUN_DIR": str(run_dir),
        }
        proc = subprocess.run(
            [
                "bash",
                str(TRAJCL_DIR / "train.sh"),
                "--seed_everything",
                "43",
                "--data.aug_seed",
                "43",
            ],
            cwd=REPO_ROOT,
            env=env,
            capture_output=True,
            text=True,
            timeout=60,
        )
        assert proc.returncode == 0, proc.stderr
        forwarded = log.read_text()
        assert "fit" in forwarded  # stub 即 train.sh 尾部实际拉起的 main.py 进程
        assert "--seed_everything 43" in forwarded
        assert "--data.aug_seed 43" in forwarded

    def test_cli_args_keep_order_after_env_args(self, fake_python_log):
        run_dir, log = fake_python_log
        env = {
            "PATH": f"{log.parent / 'shim'}:/usr/bin:/bin",
            "HOME": str(log.parent),
            "RUN_DIR": str(run_dir),
            "MAX_EPOCHS": "2",
        }
        proc = subprocess.run(
            [
                "bash",
                str(TRAJCL_DIR / "train.sh"),
                "--trainer.max_epochs",
                "7",
            ],
            cwd=REPO_ROOT,
            env=env,
            capture_output=True,
            text=True,
            timeout=60,
        )
        assert proc.returncode == 0, proc.stderr
        forwarded = log.read_text()
        # env 派生参数（MAX_EPOCHS）在前、CLI "$@" 在后，且 CLI 出现序必须最后——
        # argparse last-wins 判给显式 CLI 值（main.py 实际生效的是 7）
        tokens = forwarded.split()
        positions = [i for i, t in enumerate(tokens) if t == "--trainer.max_epochs"]
        assert len(positions) >= 2
        assert tokens[positions[-1] + 1] == "7"
        assert forwarded.index("--trainer.max_epochs 2") < forwarded.index(
            "--trainer.max_epochs 7"
        )


#: ``--print_config`` 场景表：name → main.py fit 的 dotlist 前缀参数。
#: 每个场景由子进程内一次独立的 TrajDLCLI 构造执行（jsonargparse 在
#: ``--print_config`` 处打印展开后的全量配置并 SystemExit(0)），互不串扰，
#: 已在单进程内验证与逐场景全新进程逐字节同形。
_PRINT_CONFIG_SCENARIOS = {
    "dotlist_override": (
        "--config",
        str(TRAJCL_DIR / "configs" / "porto_config.yaml"),
        "--data.aug_seed",
        "43",
    ),
    "yaml_pinned_override": (
        "--config",
        str(TRAJCL_DIR / "configs" / "porto_config_aligned.yaml"),
        "--data.aug_seed",
        "44",
    ),
    "default_plain_yaml": (
        "--config",
        str(TRAJCL_DIR / "configs" / "porto_config.yaml"),
    ),
    "default_aligned_yaml": (
        "--config",
        str(TRAJCL_DIR / "configs" / "porto_config_aligned.yaml"),
    ),
}

#: 单个预热解释器内顺序执行全部 ``--print_config`` 场景的子进程脚本。
#: 子进程以真实 ``scripts/main.py`` 的 TrajDLCLI 走真实 LightningCLI 解析链
#: （torch/lightning 导入只在子进程首次发生），逐场景捕获 stdout 并以
#: ``RESULT <json>`` 单行回报。
_PRINT_CONFIG_CHILD = """
import contextlib
import importlib.util
import io
import json
import sys

spec = importlib.util.spec_from_file_location("trajdl_main_cli", sys.argv[1])
module = importlib.util.module_from_spec(spec)
sys.modules["trajdl_main_cli"] = module
spec.loader.exec_module(module)

report = {}
scenarios = json.loads(sys.argv[2])
for name, extra in scenarios:
    sys.argv = ["main.py", "fit", *extra, "--print_config"]
    buf = io.StringIO()
    try:
        with contextlib.redirect_stdout(buf):
            module.TrajDLCLI(save_config_kwargs={"overwrite": True})
    except SystemExit as exc:
        returncode = exc.code
    else:
        returncode = None
    report[name] = {"returncode": returncode, "stdout": buf.getvalue()}
print("RESULT " + json.dumps(report))
"""

MAIN_PY = REPO_ROOT / "scripts" / "main.py"


def _result_line(stdout: str) -> dict:
    """The JSON payload the child prints on its ``RESULT`` line."""
    for line in stdout.splitlines():
        if line.startswith("RESULT "):
            return json.loads(line[len("RESULT ") :])
    raise AssertionError(f"child printed no RESULT line:\n{stdout}")


@pytest.fixture(scope="module")
def print_config_report(tmp_path_factory):
    """一次子进程 spawn 执行全部 --print_config 场景，返回 name → 场景报告。

    子进程失败（任一场景之外的异常）直接 fail 并带出子进程 stderr，
    各测试只消费自己场景的 stdout/returncode。
    """
    script = tmp_path_factory.mktemp("trajcl_print_config") / "print_configs.py"
    script.write_text(_PRINT_CONFIG_CHILD, encoding="utf-8")
    proc = subprocess.run(
        [
            sys.executable,
            str(script),
            str(MAIN_PY),
            json.dumps(sorted(_PRINT_CONFIG_SCENARIOS.items())),
        ],
        cwd=REPO_ROOT,
        capture_output=True,
        text=True,
        timeout=600,
    )
    assert proc.returncode == 0, (
        f"print_config child exited {proc.returncode}\n"
        f"stdout:\n{proc.stdout}\nstderr:\n{proc.stderr}"
    )
    report = _result_line(proc.stdout)
    missing = sorted(set(_PRINT_CONFIG_SCENARIOS) - set(report))
    assert not missing, f"print_config child skipped scenarios {missing}: {proc.stderr}"
    for name, entry in report.items():
        assert entry["returncode"] == 0, (
            f"--print_config scenario {name!r} exited {entry['returncode']}\n"
            f"scenario stdout:\n{entry['stdout']}\nchild stderr:\n{proc.stderr}"
        )
    return report


@pytest.mark.subprocess
class TestAugSeedWiring:
    """aug_seed 接线机制（run.sh SEED_ARGS 的 --data.aug_seed dotlist 覆盖）。"""

    def test_dotlist_override_visible(self, print_config_report):
        cfg = print_config_report["dotlist_override"]["stdout"]
        assert "aug_seed: 43" in cfg

    def test_override_replaces_yaml_pinned_value(self, print_config_report):
        cfg = print_config_report["yaml_pinned_override"]["stdout"]
        assert "aug_seed: 44" in cfg
        assert "aug_seed: 2000" not in cfg

    def test_default_path_unchanged(self, print_config_report):
        """SEED 未设（无 dotlist 覆盖）时两个 yaml 的 aug_seed 行为逐字不变。"""
        default_cfg = print_config_report["default_plain_yaml"]["stdout"]
        # 默认配置不钉 aug_seed：print_config 全量展开可见其为 null
        # （null → __post_init__ 不重播 AUG_RNG，现状行为保持）
        assert "aug_seed: null" in default_cfg
        aligned_cfg = print_config_report["default_aligned_yaml"]["stdout"]
        assert "aug_seed: 2000" in aligned_cfg
