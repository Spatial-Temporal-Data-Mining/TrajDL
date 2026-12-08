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

"""unitraj run.sh WORLDTRACE_SOURCE=hub 接线测试（hub 摄取口径的 CLI 契约）。

hub 口径的锁定行为：

1. ``WORLDTRACE_SOURCE=hub`` → staging 段走 ``convert_from_hub.py``（hub 摘要钉
   下载 + zip 流式转换，无任何 pickle 参与），``convert_to_arrow.py`` 零调用；
   ``USE_SMALL_DATASET=<N>`` 经同一 small_dataset_args 翻译进 hub 转换 argv；
2. 未设 / ``=sample`` → 旧 sample 路径逐字节不变（pkl staging + convert_to_arrow
   调用；与 test_unitraj_small_mode 同判据，这里补 hub 分支引入后的回归面）；
3. hub 路径产物已存在（worldtrace_arrow/core_table.parquet）→ 转换零调用。

测试形态 = test_unitraj_small_mode 同款 PATH python stub 干跑（免数据、免 torch）。
"""

import subprocess
from pathlib import Path

import pytest

REPO_ROOT = Path(__file__).resolve().parents[2]
RUN_SH = REPO_ROOT / "scripts" / "benchmark" / "unitraj" / "run.sh"

# Every test here drives run.sh through a fresh bash child (CLI contract).
pytestmark = pytest.mark.subprocess


def _dry_run_unitraj(tmp_path: Path, env_extra: dict):
    """免数据干跑 unitraj run.sh：桩 python 逐行落盘实收参数。"""
    shim_dir = tmp_path / "shim"
    shim_dir.mkdir(exist_ok=True)
    log = tmp_path / "python_args.txt"
    shim = shim_dir / "python"
    shim.write_text("#!/bin/bash\n" f'echo "$@" >> "{log}"\n' "exit 0\n")
    shim.chmod(0o755)

    work = tmp_path / "work"
    uni = work / "data" / "UniTraj"
    uni.mkdir(parents=True, exist_ok=True)
    (uni / "worldtrace_sample.pkl").write_bytes(b"stub")

    data_dir = tmp_path / "data_dir"
    data_dir.mkdir(exist_ok=True)
    (data_dir / "worldtrace_sample.pkl").write_bytes(b"stub")
    log.unlink(missing_ok=True)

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


class TestUnitrajHubSourceWiring:
    def test_hub_source_routes_hub_converter(self, tmp_path):
        proc, calls = _dry_run_unitraj(tmp_path, {"WORLDTRACE_SOURCE": "hub"})
        assert proc.returncode == 0, proc.stderr
        hub = [c for c in calls if "convert_from_hub.py" in c]
        assert len(hub) == 1, calls
        assert not [c for c in calls if "convert_to_arrow.py" in c]
        # hub 面不读任何 pickle：信任旗标不属于这条 argv
        assert "--allow-third-party-pickle" not in hub[0]
        assert "worldtrace_arrow" in hub[0]
        assert "hub face" in proc.stdout

    def test_hub_source_small_dataset_translates(self, tmp_path):
        proc, calls = _dry_run_unitraj(
            tmp_path,
            {"WORLDTRACE_SOURCE": "hub", "USE_SMALL_DATASET": "100"},
        )
        assert proc.returncode == 0, proc.stderr
        hub = [c for c in calls if "convert_from_hub.py" in c]
        assert len(hub) == 1, calls
        assert "--max-rows 100" in hub[0]
        fits = [c for c in calls if "main.py fit" in c]
        assert len(fits) == 1 and "--max-rows" not in fits[0]

    def test_hub_existing_product_skips_conversion(self, tmp_path):
        arrow = tmp_path / "work" / "data" / "UniTraj" / "worldtrace_arrow"
        arrow.mkdir(parents=True)

        def _pre(_tp=arrow):
            (_tp / "core_table.parquet").write_bytes(b"stub")

        _pre()
        proc, calls = _dry_run_unitraj(tmp_path, {"WORLDTRACE_SOURCE": "hub"})
        assert proc.returncode == 0, proc.stderr
        assert not [c for c in calls if "convert_from_hub.py" in c]
        assert not [c for c in calls if "convert_to_arrow.py" in c]

    def test_default_and_sample_keep_pickle_route(self, tmp_path):
        for extra in ({}, {"WORLDTRACE_SOURCE": "sample"}):
            proc, calls = _dry_run_unitraj(tmp_path, extra)
            assert proc.returncode == 0, (extra, proc.stderr)
            conv = [c for c in calls if "convert_to_arrow.py" in c]
            assert len(conv) == 1, calls
            assert not [c for c in calls if "convert_from_hub.py" in c]
            assert "--allow-third-party-pickle" in conv[0]
