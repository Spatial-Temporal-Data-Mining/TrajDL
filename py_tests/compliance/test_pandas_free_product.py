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

"""Product-face pandas zero.

``python/trajdl/**`` must never import pandas — the product runs on
polars / stdlib / Arrow compute, and pandas was only ever an UNDECLARED
dependency riding transitively into the environment (a ratified contract
fact).  The zone is exactly the product face: ``py_tests/`` keeps
verbatim pandas equivalence ANCHORS on purpose, and ``scripts/`` owns its own
data-entry tooling; ruff's TID251 ``pandas`` ban in the root pyproject pins
the same line for the trunk zones CI lints (python/ with tests/scripts
exempted to match this gate's product-zone split).

Two machine faces here:

* an AST import scan (``import pandas`` / ``from pandas import …`` / the
  dynamic ``__import__("pandas")`` / ``importlib.import_module("pandas")``
  forms) — zero hits in ``python/trajdl/**``, reverse-toothed on synthetic
  trees so planted imports of every form go red while polars siblings stay
  green;
* a pyproject dependency assertion: no dependency section (``dependencies``
  or any ``[project.optional-dependencies]`` extra) may DECLARE pandas, so
  the dependency surface cannot silently grow it back.

Scan functions are root-parameterized (house pattern of the sibling
compliance guards); repo root derives from this file's location, overridable
via ``TRAJDL_REPO_ROOT``.
"""

import ast
import os
from pathlib import Path

import tomllib

REPO = Path(os.environ.get("TRAJDL_REPO_ROOT") or Path(__file__).resolve().parents[2])

PRODUCT_FACE = Path("python") / "trajdl"

_DYNAMIC_IMPORT_FUNCS = ("__import__", "import_module")


def _root_module(name: str) -> str:
    return name.split(".", 1)[0]


def scan_pandas_import_violations(root: Path) -> list[str]:
    """Return ``file:line form`` violations for every pandas entry point.

    Covers static imports, submodule imports, ``from pandas import …`` and
    the two dynamic-import spellings with a string-literal module argument.
    """
    violations: list[str] = []
    for path in sorted(root.rglob("*.py")):
        try:
            tree = ast.parse(path.read_text(encoding="utf-8"), filename=str(path))
        except SyntaxError:
            continue
        rel = path.relative_to(root)
        for node in ast.walk(tree):
            if isinstance(node, ast.Import):
                for alias in node.names:
                    if _root_module(alias.name) == "pandas":
                        violations.append(f"{rel}:{node.lineno} import {alias.name}")
            elif isinstance(node, ast.ImportFrom):
                if node.module is not None and _root_module(node.module) == "pandas":
                    violations.append(f"{rel}:{node.lineno} from {node.module} import")
            elif isinstance(node, ast.Call):
                func = node.func
                fname = (
                    func.id
                    if isinstance(func, ast.Name)
                    else func.attr if isinstance(func, ast.Attribute) else None
                )
                if (
                    fname in _DYNAMIC_IMPORT_FUNCS
                    and node.args
                    and isinstance(node.args[0], ast.Constant)
                    and isinstance(node.args[0].value, str)
                    and _root_module(node.args[0].value) == "pandas"
                ):
                    violations.append(f"{rel}:{node.lineno} dynamic {fname}('pandas')")
    return violations


def test_product_face_has_no_pandas_imports():
    """C6 real-repo guard: zero pandas entry points inside python/trajdl."""
    face = REPO / PRODUCT_FACE
    assert face.is_dir(), f"product face missing: {face}"
    violations = scan_pandas_import_violations(face)
    assert not violations, "pandas imports in the product face:\n" + "\n".join(
        violations
    )


def test_reverse_teeth_planted_pandas_imports_go_red(tmp_path):
    """Every planted spellings go red; polars/pyarrow siblings stay green."""
    (tmp_path / "bad_static.py").write_text("import pandas as pd\n", encoding="utf-8")
    (tmp_path / "bad_submodule.py").write_text(
        "import pandas.io as pio\n", encoding="utf-8"
    )
    (tmp_path / "bad_from.py").write_text(
        "from pandas import read_hdf\n", encoding="utf-8"
    )
    (tmp_path / "bad_dunder_import.py").write_text(
        'mod = __import__("pandas")\n', encoding="utf-8"
    )
    (tmp_path / "bad_import_module.py").write_text(
        "import importlib\n\nmod = importlib.import_module('pandas.core')\n",
        encoding="utf-8",
    )
    (tmp_path / "ok_polars.py").write_text(
        "import polars as pl\nimport pyarrow as pa\n"
        "import importlib\n\nmod = importlib.import_module('polars')\n",
        encoding="utf-8",
    )
    violations = scan_pandas_import_violations(tmp_path)
    flagged = {v.split(":")[0] for v in violations}
    assert flagged == {
        "bad_static.py",
        "bad_submodule.py",
        "bad_from.py",
        "bad_dunder_import.py",
        "bad_import_module.py",
    }, f"unexpected violation set: {sorted(flagged)}"
    assert not any(v.startswith("ok_polars.py") for v in violations)


def _normalized_dep_names(pyproject: dict) -> list[str]:
    """Every declared dependency name across all product/extra sections."""
    project = pyproject.get("project", {})
    names: list[str] = []
    for spec in project.get("dependencies", []):
        names.append(spec)
    for group in project.get("optional-dependencies", {}).values():
        names.extend(group)
    return names


def _dep_name(spec: str) -> str:
    for sep in ("[", "<", ">", "=", "!", "~", ";", " ", "@"):
        spec = spec.split(sep, 1)[0]
    return spec.strip().lower().replace("_", "-")


def test_pyproject_declares_no_pandas_dependency():
    """C6 anti-regression: no product/extra dependency section names pandas.

    Transitive presence inside uv.lock (lightning[extra]/scikit-learn pull it
    in) is explicitly NOT what this guards — the assertion is that TrajDL
    itself never DECLARES pandas, so pandas cannot grow back from the
    dependency surface.  Dev-zone dependency GROUPS are likewise clean.
    """
    data = tomllib.loads((REPO / "pyproject.toml").read_text(encoding="utf-8"))
    offenders = [
        spec for spec in _normalized_dep_names(data) if _dep_name(spec) == "pandas"
    ]
    assert not offenders, f"pyproject declares pandas: {offenders}"

    for group_name, group in data.get("dependency-groups", {}).items():
        group_offenders = [
            spec
            for spec in group
            if isinstance(spec, str) and _dep_name(spec) == "pandas"
        ]
        assert (
            not group_offenders
        ), f"dependency-group [{group_name}] declares pandas: {group_offenders}"
