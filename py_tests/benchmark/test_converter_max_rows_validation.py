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

"""blue / unitraj convert_to_arrow.py 直连 CLI 的 --max-rows 参数校验单测（F1）。

背景（「--max-rows 直连 CLI 负数语义边角」承接）：包装件
``small_dataset_args`` 正整数守卫只挡 run.sh 链路；绕过 run.sh 直连 converter CLI
时，负数经 argparse ``type=int`` 后——

- blue：生成器比较 ``len(traj_ids) >= -N`` 恒 False → 不截断，**全量**语料静默转完；
- unitraj：``rows[:-N]`` = 截尾 ≈ **全量**语料静默转完（正是 test_unitraj_small_mode
  头注里原手工拼串放行的静默形态的 CLI 直连翻版）；
- 0：两族均产出空数据集（无消费者使用该形态——run.sh 链路 small_dataset_args 的
  ``^[1-9][0-9]*$`` 本就拒绝 0，本 knob 只定义正整数，故 CLI 边界同判据拒绝）。

契约 = argparse 边界 ``parser.error``（rc=2），消息点名负数/0 的静默语义；超长正
整数（>int64 位数的十进制串）**不做长度预检**原样放行（既有契约：shell/边界
不加长度预检，消费方兜底——python ``int()`` 任意精度解析成功，切片语义即"≥语料
规模 = 全量"；polars 消费方则 OverflowError 响亮报错。本测同时钉住透传形态）。

测试形态 = importlib 按路径装载 converter 模块（test_main_path_resolver /
test_trajcl_seed_chain 先例），monkeypatch 打桩转换本体（``convert_data_dir`` /
``convert``）免数据免 IO，只驱动 ``main()`` 的参数边界。
"""

import importlib.util
import sys
from pathlib import Path

import pytest

REPO_ROOT = Path(__file__).resolve().parents[2]

CONVERTERS = {
    "blue": REPO_ROOT / "scripts/benchmark/blue/scripts/convert_to_arrow.py",
    "unitraj": REPO_ROOT / "scripts/benchmark/unitraj/scripts/convert_to_arrow.py",
}


def _load(name: str, path: Path):
    spec = importlib.util.spec_from_file_location(name, path)
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


@pytest.fixture(params=sorted(CONVERTERS), ids=sorted(CONVERTERS))
def converter(request, monkeypatch):
    """装载 converter 并把转换本体打桩，记录 (args, kwargs) 实收形态。"""
    mod = _load(f"convert_to_arrow_{request.param}", CONVERTERS[request.param])
    calls: list = []

    def _fake(*args, **kwargs):
        calls.append((args, kwargs))
        # unitraj main 会对返回值取 len()（print 打点）——空列表兼容两族签名
        return []

    # blue main 走 convert_data_dir(data_dir, max_rows=...)，unitraj main 走
    # convert(pickle_path, out_dir, max_rows=...)——同名打桩各自的本体入口。
    monkeypatch.setattr(mod, "convert_data_dir", _fake, raising=False)
    monkeypatch.setattr(mod, "convert", _fake, raising=False)
    return request.param, mod, calls


def _run_main(monkeypatch, mod, argv_tail: list[str]):
    monkeypatch.setattr(sys, "argv", ["convert_to_arrow.py", *argv_tail])
    mod.main()


# 每个 converter 的位置参数形态（打桩后值只是透传，不需真实存在）
_POSITIONAL = {
    "blue": ["fake_data_dir"],
    "unitraj": ["fake_in.pkl", "fake_out_dir"],
}


class TestMaxRowsCliValidation:
    @pytest.mark.parametrize("bad", ["-5", "-1"])
    def test_negative_rejected_before_conversion(
        self, converter, monkeypatch, capsys, bad
    ):
        name, mod, calls = converter
        with pytest.raises(SystemExit) as excinfo:
            _run_main(monkeypatch, mod, [*_POSITIONAL[name], "--max-rows", bad])
        assert excinfo.value.code == 2
        err = capsys.readouterr().err
        assert "--max-rows must be a positive integer" in err
        assert bad in err
        assert calls == [], "非法值必须快速失败于任何转换之前"

    def test_zero_rejected(self, converter, monkeypatch, capsys):
        """0 语义 = 拒绝（不是声明）：run.sh 链路的 small_dataset_args 正整数
        守卫本就拒绝 0，无任何消费者使用 0；空数据集无下游语义，CLI 边界不收窄
        到契约之外的取值。
        """
        name, mod, calls = converter
        with pytest.raises(SystemExit) as excinfo:
            _run_main(monkeypatch, mod, [*_POSITIONAL[name], "--max-rows", "0"])
        assert excinfo.value.code == 2
        assert "must be a positive integer" in capsys.readouterr().err
        assert calls == []

    @pytest.mark.parametrize("value", ["1", "100"])
    def test_legal_values_pass_through(self, converter, monkeypatch, value):
        name, mod, calls = converter
        _run_main(monkeypatch, mod, [*_POSITIONAL[name], "--max-rows", value])
        assert len(calls) == 1
        assert calls[0][1].get("max_rows") == int(value)

    def test_unset_stays_none(self, converter, monkeypatch):
        """未设 = None = 全量转换，argv 零行为变化（band：现役正式路径即此形态）。"""
        name, mod, calls = converter
        _run_main(monkeypatch, mod, _POSITIONAL[name])
        assert len(calls) == 1
        assert calls[0][1].get("max_rows") is None

    def test_huge_positive_integer_passes_through(self, converter, monkeypatch):
        """超长数字串契约在 CLI 边界的镜像：30 位正整数不在边界预检拒绝，
        原样交消费方（python int() 任意精度解析成功；切片/head 语义 = ≥语料规模即
        全量）。消费方两分支的真实行为由 test_stage_lib.py::
        TestSmallDatasetLongNumeric 钉死。
        """
        name, mod, calls = converter
        huge = "1" + "0" * 29  # 10**29，远超 int64
        _run_main(monkeypatch, mod, [*_POSITIONAL[name], "--max-rows", huge])
        assert len(calls) == 1
        assert calls[0][1].get("max_rows") == 10**29

    def test_non_numeric_still_rejected_by_argparse_type(
        self, converter, monkeypatch, capsys
    ):
        """非数字在 argparse type=int 处快速失败（rc=2）——迁移前后不变，与包装件逐字
        stderr 各管一面：包装件挡 run.sh，argparse 挡直连。
        """
        name, mod, calls = converter
        with pytest.raises(SystemExit) as excinfo:
            _run_main(monkeypatch, mod, [*_POSITIONAL[name], "--max-rows", "abc"])
        assert excinfo.value.code == 2
        assert "invalid int value" in capsys.readouterr().err
        assert calls == []
