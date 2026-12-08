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

"""Regression gate for the tokenizer/bucketizer yaml contract.

checkpoint 里 ``hyper_parameters`` 按原样记录 model 的 init args：嵌套
class_path spec 会以（可 stringify 的）Namespace 落盘，eval 阶段
``load_from_checkpoint`` 把它当路径打开直接 FileNotFoundError。因此契约位置
（model/data 段直系）的 tokenizer / *_bucketizer 必须是纯路径字符串；更深层
（如 embedding 组件的 init_args 内）的 spec 是豁免项——Word2VecEmbedding 等
要求 tokenizer 实例，类型由 JSON 文档的 class 字段携带（load 按内容分派）。
"""

from pathlib import Path

import pytest
import yaml

CONFIG_ROOT = Path(__file__).resolve().parents[2] / "scripts" / "benchmark"
REPO_ROOT = Path(__file__).resolve().parents[2]

# 进入 model ckpt hyper_parameters 的键（data 段同名键统一约束，保持形态一致）
CONTRACT_KEYS = ("tokenizer", "ts_bucketizer", "loc_bucketizer")
SECTION_SUFFIXES = ("model", "data")


def _contract_sections(cfg: dict):
    """Yield (section_name, section_dict) for model/data incl. subcommand-prefixed keys (fit.model ...)."""
    for key, value in cfg.items():
        if key.split(".")[-1] in SECTION_SUFFIXES and isinstance(value, dict):
            yield key, value


def _contract_violations(cfg: dict, rel_path: str):
    violations = []
    for section_name, section in _contract_sections(cfg):
        containers = [
            c for c in (section, section.get("init_args")) if isinstance(c, dict)
        ]
        for container in containers:
            for key in CONTRACT_KEYS:
                if isinstance(container.get(key), dict):
                    violations.append(f"{rel_path}: {section_name}.{key} 仍是嵌套 spec")
    return violations


def test_benchmark_configs_exist():
    yamls = sorted(CONFIG_ROOT.glob("*/configs/*.yaml"))
    assert len(yamls) >= 60


def test_contract_positions_are_plain_strings():
    violations = []
    parsed = 0
    for path in sorted(CONFIG_ROOT.glob("*/configs/*.yaml")):
        cfg = yaml.safe_load(path.read_text())
        if not isinstance(cfg, dict):
            continue
        parsed += 1
        violations.extend(_contract_violations(cfg, str(path.relative_to(CONFIG_ROOT))))
    assert parsed >= 60
    assert (
        not violations
    ), "违反 standard §3.2 T1（tokenizer/bucketizer 必须纯路径字符串）:\n" + "\n".join(
        violations
    )


@pytest.mark.parametrize(
    "path",
    sorted(CONFIG_ROOT.glob("*/configs/*.yaml"), key=str),
    ids=lambda p: p.parent.parent.name + "/" + p.name,
)
def test_single_config_parses(path: Path):
    # gmvsae/base.yaml 等分层 base config 可以没有 model 段
    assert isinstance(yaml.safe_load(path.read_text()), dict)


def test_no_nested_tokenizer_overrides_in_scripts():
    """本契约对 CLI 覆盖同样生效：包装脚本禁止 tokenizer.init_args.path 嵌套覆盖.

    yaml 展平为纯 string 后，`--model.init_args.tokenizer.init_args.path` 形式的
    CLI override 不再匹配（sweepval unite-ctle 失败实证），必须用纯路径覆盖。
    """
    import re

    offenders = []
    pattern = re.compile(r"(tokenizer|bucketizer)\.init_args\.path")
    for sh in (REPO_ROOT / "scripts").rglob("*.sh"):
        for i, line in enumerate(sh.read_text().splitlines(), 1):
            if pattern.search(line):
                offenders.append(f"{sh.relative_to(REPO_ROOT)}:{i}")
    assert not offenders, "嵌套 CLI 覆盖残留:\n" + "\n".join(offenders)
