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

"""trajcl stage 脚本路径推导锁（task review #1，root-cause lock）。

P3 [37] fold 把 stepN 脚本从 steps/（depth+1）搬到各家顶层，但三个脚本保留了
depth+1 自推导 ``BENCHMARK_DIR="$(dirname "$SCRIPT_DIR")"``——顶层视角下解析到
``scripts/benchmark`` 而非 ``scripts/benchmark/trajcl``，每个 python 调用整体差
一层（外部调度容器实证：``python: can't open file '.../scripts/benchmark/scripts/samples.py'``）。

本测试锁的是这一**类**错误而非单个实例：静态解析四个 stage 脚本 + run.sh，

1. 逐脚本按文件内赋值语义求值路径变量（SCRIPT_DIR = 脚本自身目录；
   BENCHMARK_DIR 只接受 ``"$SCRIPT_DIR"`` 或 ``"$(dirname "$SCRIPT_DIR")"`` 两种
   推导形态，未知形态直接判红——新推导形态必须显式过一遍本锁的语义核对）；
2. 抽取每个 ``python "<path>.py"`` 调用，代入变量、按仓库根归一化，断言文件存在；
3. run.sh 的 ``bash <stage>.sh`` 调用与 stage_lib source 同样必须存在。

任何路径差层（含再次搬移脚本时忘改推导）都会让解析出的目标不存在而翻红。
反证（teeth）见 TestBrokenDerivationTeeth：把推导改回 broken 的 depth+1 形态，
同一判据必须点名坏路径翻红。
"""

import posixpath
import re
from pathlib import Path

import pytest

REPO_ROOT = Path(__file__).resolve().parents[2]
TRAJCL_REL = "scripts/benchmark/trajcl"
STAGE_SCRIPTS = ("preprocessing.sh", "pretrain.sh", "train.sh", "eval.sh")

# python 调用面：python "<....py>"（含 time/env/行首续行前缀，只锚定 python 词）。
_PY_CALL_RE = re.compile(r'(?<![A-Za-z0-9_])python\s+"([^"]+\.py)"')
# run.sh 编排面：bash 调用的 stage 脚本 + source 的 .sh。
_BASH_CALL_RE = re.compile(r'(?<![A-Za-z0-9_])bash\s+"?([A-Za-z0-9_./${}]+\.sh)"?')
_SOURCE_RE = re.compile(r'(?<![A-Za-z0-9_])source\s+"([^"]+\.sh)"')
# 路径变量的赋值行（本锁只认这三个变量；其余变量不参与 .py 路径推导）。RHS 含
# 嵌套引号，故整行捕获后按已知形态精确核对，不做引号内抽取。
_VAR_ASSIGN_RE = re.compile(r"^\s*(SCRIPT_DIR|BENCHMARK_DIR|REPO_ROOT)=(\S.*?)\s*$")


def _resolve_token(token: str, variables: dict, src_name: str) -> str:
    """Expand ${VAR}/$VAR from *variables*, then normalize to a repo-relative posix path."""

    def _expand(m):
        name = m.group(1) or m.group(2)
        if name not in variables:
            raise AssertionError(
                f"{src_name}: 路径 {token!r} 引用未建模/未解析到赋值的变量 {name!r}"
                "——新增路径变量必须同步过一遍本锁的赋值语义核对"
            )
        return variables[name]

    expanded = token
    for _ in range(5):
        nxt = re.sub(
            r"\$\{([A-Za-z_][A-Za-z0-9_]*)\}|\$([A-Za-z_][A-Za-z0-9_]*)",
            _expand,
            expanded,
        )
        if nxt == expanded:
            break
        expanded = nxt
    else:
        raise AssertionError(f"{src_name}: 变量循环展开: {token!r}")
    leftover = re.search(r"\$\{?[A-Za-z_]", expanded)
    if leftover:
        raise AssertionError(
            f"{src_name}: 路径含本锁未建模的变量 {expanded[leftover.start():]!r}"
            "——新增路径变量必须同步过一遍本锁的赋值语义核对"
        )
    return posixpath.normpath(expanded)


def _variables_of(src: str, src_name: str) -> dict:
    """Evaluate the path variables of one script per its OWN in-file assignments.

    Semantics (fixed by the stage_lib run contract):
      * ``SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"`` → the
        script's own directory (repo-relative);
      * ``REPO_ROOT="$(pwd)"`` → the project root (run.sh is documented to run
        from the repo root; the container wrapper scripts cd there first);
      * ``BENCHMARK_DIR`` — only the two known derivations are accepted, so any
        new form fails loudly instead of silently mis-resolving.
    """
    variables: dict = {}
    for line in src.splitlines():
        m = _VAR_ASSIGN_RE.match(line)
        if not m:
            continue
        name, rhs = m.group(1), m.group(2)
        if name == "SCRIPT_DIR":
            assert "BASH_SOURCE" in rhs, f"{src_name}: 异常 SCRIPT_DIR 赋值 {rhs!r}"
            variables["SCRIPT_DIR"] = posixpath.dirname(src_name)
        elif name == "REPO_ROOT":
            assert rhs == '"$(pwd)"', f"{src_name}: 异常 REPO_ROOT 赋值 {rhs!r}"
            variables["REPO_ROOT"] = "."
        elif name == "BENCHMARK_DIR":
            assert (
                "SCRIPT_DIR" in variables
            ), f"{src_name}: BENCHMARK_DIR 先于 SCRIPT_DIR 赋值"
            if rhs == '"$SCRIPT_DIR"':
                variables["BENCHMARK_DIR"] = variables["SCRIPT_DIR"]
            elif rhs == '"$(dirname "$SCRIPT_DIR")"':
                variables["BENCHMARK_DIR"] = posixpath.dirname(variables["SCRIPT_DIR"])
            else:
                raise AssertionError(
                    f"{src_name}: 未知 BENCHMARK_DIR 推导形态 {rhs!r}"
                    "——脚本搬移后必须显式核对推导深度与本锁语义一致"
                )
    return variables


def _strip_full_line_comments(src: str) -> str:
    """Drop full-line comments (SD-1/BC-22 discipline: documented-but-never-
    executed prose is not evidence — e.g. run.sh 头注释里的 bash 示例行).
    """
    return "\n".join(ln for ln in src.splitlines() if not ln.lstrip().startswith("#"))


def _missing_targets(src: str, src_name: str) -> list:
    """Repo-relative resolved targets of every python/bash/source call in *src* that do not exist."""
    code = _strip_full_line_comments(src)
    variables = _variables_of(code, src_name)
    missing = []
    tokens = [(t, "python") for t in _PY_CALL_RE.findall(code)]
    if src.endswith("run.sh"):
        # run.sh 不直接调 python；其编排面（stage 脚本 + source）同样必须可解析。
        # BENCHMARK_DIR：init_run <family> 契约置 BENCHMARK_DIR=${REPO_ROOT}/scripts/benchmark/<family>。
        variables.setdefault(
            "BENCHMARK_DIR",
            posixpath.normpath(
                posixpath.join(variables.get("REPO_ROOT", "."), TRAJCL_REL)
            ),
        )
        tokens += [(t, "bash") for t in _BASH_CALL_RE.findall(code)]
        tokens += [(t, "source") for t in _SOURCE_RE.findall(code)]
        # `bash preprocessing.sh` 等裸名：init_run cd 进 BENCHMARK_DIR，相对它解析。
        anchored = []
        for tok, kind in tokens:
            if kind == "bash" and not tok.startswith(
                ("${REPO_ROOT}", "$REPO_ROOT", "/")
            ):
                tok = posixpath.join(variables["BENCHMARK_DIR"], tok)
            anchored.append((tok, kind))
        tokens = anchored
    for token, kind in tokens:
        resolved = _resolve_token(token, variables, src_name)
        if not (REPO_ROOT / resolved).exists():
            missing.append(f"{src_name}: {kind} 目标不存在 → {resolved}")
    return missing


class TestTrajclStagePaths:
    """正判据：fold 后 trajcl 全部 stage 入口引用的文件必须真实存在。"""

    @pytest.mark.parametrize("script", STAGE_SCRIPTS)
    def test_stage_script_python_calls_exist(self, script):
        src_name = f"{TRAJCL_REL}/{script}"
        src = (REPO_ROOT / src_name).read_text(encoding="utf-8")
        missing = _missing_targets(src, src_name)
        assert not missing, "\n".join(missing)
        # 防真空：每个 stage 脚本至少解析出一个 python 调用目标
        assert _PY_CALL_RE.findall(
            src
        ), f"{src_name}: 未解析到任何 python 调用（判据真空？）"

    def test_run_sh_orchestration_calls_exist(self):
        src_name = f"{TRAJCL_REL}/run.sh"
        src = (REPO_ROOT / src_name).read_text(encoding="utf-8")
        missing = _missing_targets(src, src_name)
        assert not missing, "\n".join(missing)
        # 防真空：run.sh 必须引用 stage_lib 与 4 个 flat stage 脚本
        assert _SOURCE_RE.findall(
            src
        ), f"{src_name}: 未解析到 source 调用（判据真空？）"
        referenced = {t.rsplit("/", 1)[-1] for t in _BASH_CALL_RE.findall(src)}
        assert referenced >= set(
            STAGE_SCRIPTS
        ), f"{src_name}: stage 脚本引用缺失: {referenced}"


class TestBrokenDerivationTeeth:
    """反证（teeth）：broken 的 depth+1 推导必须被同一判据点名翻红。"""

    def test_depth_plus_one_derivation_fires(self):
        src = (REPO_ROOT / f"{TRAJCL_REL}/preprocessing.sh").read_text(encoding="utf-8")
        broken = src.replace(
            'BENCHMARK_DIR="$SCRIPT_DIR"', 'BENCHMARK_DIR="$(dirname "$SCRIPT_DIR")"'
        )
        assert (
            broken != src
        ), "teeth 前置：preprocessing.sh 的锚定赋值形态漂移，请先修本测试"
        missing = _missing_targets(broken, f"{TRAJCL_REL}/preprocessing.sh")
        assert missing and any(
            m.endswith("scripts/benchmark/scripts/samples.py") for m in missing
        ), f"broken 推导未被点名: {missing}"

    def test_unknown_derivation_fires(self):
        src = (REPO_ROOT / f"{TRAJCL_REL}/eval.sh").read_text(encoding="utf-8")
        broken = src.replace(
            'BENCHMARK_DIR="$SCRIPT_DIR"',
            'BENCHMARK_DIR="$(dirname "$(dirname "$SCRIPT_DIR")")"',
        )
        assert broken != src, "teeth 前置：eval.sh 的锚定赋值形态漂移，请先修本测试"
        with pytest.raises(AssertionError, match="未知 BENCHMARK_DIR 推导形态"):
            _missing_targets(broken, f"{TRAJCL_REL}/eval.sh")
