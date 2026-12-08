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

"""Hot-path guard: the UniTE preprocessing path stays pandas-free and vectorized."""

import ast
from pathlib import Path

import pytest

REPO_ROOT = Path(__file__).resolve().parents[2]
COMMON_SCRIPTS = REPO_ROOT / "scripts" / "benchmark" / "common" / "scripts"
SAMPLES = COMMON_SCRIPTS / "samples.py"
FIT_TOKENIZER = COMMON_SCRIPTS / "fit_locseq_tokenizer.py"
H5_FRAME = REPO_ROOT / "python" / "trajdl" / "datasets" / "open_source" / "h5_frame.py"
FORBIDDEN_CALLS = ("to_pylist", "as_py", "get_view", "iterrows", "itertuples")


def _imported_roots(path: Path) -> set[str]:
    roots = set()
    for node in ast.walk(ast.parse(path.read_text(encoding="utf-8"))):
        if isinstance(node, ast.Import):
            roots.update(alias.name.split(".")[0] for alias in node.names)
        elif isinstance(node, ast.ImportFrom) and node.module and node.level == 0:
            roots.add(node.module.split(".")[0])
    return roots


@pytest.mark.parametrize(
    "path", [SAMPLES, FIT_TOKENIZER, H5_FRAME], ids=lambda p: p.name
)
def test_no_pandas_import(path):
    assert "pandas" not in _imported_roots(path)


@pytest.mark.parametrize("path", [SAMPLES, FIT_TOKENIZER], ids=lambda p: p.name)
@pytest.mark.parametrize("name", FORBIDDEN_CALLS)
def test_script_has_no_per_row_conversion(path, name):
    assert name not in path.read_text(encoding="utf-8")
