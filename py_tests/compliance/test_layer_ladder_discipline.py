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

"""Layer-ladder discipline at the L4 boundary.

The typed→raw handoff happens exactly once, at the DataModule/collate seam:
L4 model-layer files (``algorithms/**/model.py|lightning.py``) must not sit at
a DataFrame/Dataset input surface at all — the collate hands them
tensor/ndarray payloads (the Sample dataclass contract).  The clause froze
three AST legs, implemented here against the ratified wording:

* **leg (a) — L4 import face.**  ``model.py``/``lightning.py`` under
  ``python/trajdl/algorithms/**`` may not import the dataset layer
  (any module under ``trajdl.datasets`` — the clause's named members are
  ``datasets.arrow`` and ``open_source``, both covered by the root), nor the
  dataframe libraries' dataset symbols (roots ``pandas``/``polars``), nor bind
  a ``DataFrame``/``Series``/``LazyFrame`` name from anywhere.  Other files of
  the algorithm packages (``data_module.py`` and friends are L3 sides of the
  seam) are outside the L4 zone and stay green.
* **leg (b) — evaluation→algorithms direction.**  The evaluation package may
  depend on the algorithm layer only from the single whitelisted carrier
  ``evaluation/adapters.py`` (the adapter registry legitimately imports model
  classes; the clause registers that legality as its own named exception).
  The anti-rot guard keeps the whitelist entry live.
* **leg (c) — evaluation-layer parquet direct reads.**  A script or evaluation
  module pulling column values out of a parquet file bypasses the dataset
  accessors (the R7/R8 class).  In ``python/trajdl/evaluation/**`` the parquet
  reader functions are only legal as the direct argument of
  ``set_feature_table`` — attaching a carrier file through the accessor, never
  reading values from it.  The ``scripts/`` face is deliberately outside this
  leg: script-side ingestion is the data-redline whitelist's own machinery, not
  this clause's evaluation surface.

Repo root derives from this file's location, overridable via
``TRAJDL_REPO_ROOT``; the scan functions are root-parameterized so the teeth
(synthetic tmp trees) and the real-repo guards share one code path (house
pattern of the sibling compliance guards).
"""

import ast
import os
from pathlib import Path

REPO = Path(os.environ.get("TRAJDL_REPO_ROOT") or Path(__file__).resolve().parents[2])

#: L4 zone: files named exactly these under python/trajdl/algorithms/**.
L4_FILENAMES = ("model.py", "lightning.py")

#: Import roots banned on the L4 import face (the clause's dataset/DataFrame
#: vocabulary; ``trajdl.datasets`` subsumes the named ``arrow``/``open_source``).
L4_BANNED_ROOTS = ("trajdl.datasets", "pandas", "polars")

#: Dataset-symbol bindings banned on the L4 import face from any source.
L4_BANNED_SYMBOLS = frozenset({"DataFrame", "Series", "LazyFrame"})

#: The clause's named direction exception: the adapter registry imports model
#: classes, which is legal (evaluation→algorithms is downward).
DIRECTION_WHITELIST = frozenset({"python/trajdl/evaluation/adapters.py"})

#: Parquet reader call names judged by leg (c).
PARQUET_READ_FUNCS = frozenset(
    {"read_table", "read_parquet", "ParquetDataset", "ParquetFile"}
)

#: The single legal wrapper for a parquet read in the evaluation package.
ATTACH_METHOD = "set_feature_table"


def _parse(path: Path) -> ast.Module | None:
    try:
        return ast.parse(path.read_text(encoding="utf-8"), filename=str(path))
    except (SyntaxError, OSError):
        return None  # unparsable files report nothing (the syntax gates own that)


def _dotted_parts(path: Path, root: Path) -> list[str]:
    """Module dotted parts of a face file (``python/trajdl/x/y.py`` → trajdl.x.y)."""
    rel = path.relative_to(root)
    parts = list(rel.parts)
    if parts[0] == "python":
        parts = parts[1:]
    parts[-1] = Path(parts[-1]).stem
    return parts


def _resolve_importfrom(parts: list[str], node: ast.ImportFrom) -> str | None:
    """Dotted target module of an ImportFrom, resolving relative levels."""
    if not node.level:
        return node.module
    pkg = parts[:-1]  # packages containing this module
    up = node.level - 1
    if up > len(pkg):
        return None
    base = pkg[: len(pkg) - up] if up else list(pkg)
    tail = node.module.split(".") if node.module else []
    joined = ".".join([*base, *tail])
    return joined or None


def _imported_dotteds(parts: list[str], tree: ast.Module) -> list[tuple[int, str]]:
    """(lineno, resolved dotted module) for every import statement."""
    out: list[tuple[int, str]] = []
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            for alias in node.names:
                out.append((node.lineno, alias.name))
        elif isinstance(node, ast.ImportFrom):
            dotted = _resolve_importfrom(parts, node)
            if dotted:
                out.append((node.lineno, dotted))
    return out


def _under_root(dotted: str, root_prefix: str) -> bool:
    return dotted == root_prefix or dotted.startswith(root_prefix + ".")


def scan_l4_import_violations(root: Path) -> list[str]:
    """Leg (a): L4 model-face imports of the dataset layer / dataframe symbols."""
    violations: list[str] = []
    algo = root / "python" / "trajdl" / "algorithms"
    if not algo.is_dir():
        return violations
    for path in sorted(algo.rglob("*.py")):
        if path.name not in L4_FILENAMES or "__pycache__" in path.parts:
            continue
        tree = _parse(path)
        if tree is None:
            continue
        rel = path.relative_to(root).as_posix()
        parts = _dotted_parts(path, root)
        for lineno, dotted in _imported_dotteds(parts, tree):
            for banned in L4_BANNED_ROOTS:
                if _under_root(dotted, banned):
                    violations.append(f"{rel}:{lineno} l4-import {dotted}")
        for node in ast.walk(tree):
            if isinstance(node, ast.ImportFrom):
                for alias in node.names:
                    bound = alias.asname or alias.name
                    if bound in L4_BANNED_SYMBOLS:
                        violations.append(f"{rel}:{node.lineno} l4-symbol {alias.name}")
    return violations


def scan_eval_direction_violations(root: Path) -> list[str]:
    """Leg (b): evaluation-package imports of the algorithm layer, whitelist aside."""
    violations: list[str] = []
    pkg = root / "python" / "trajdl" / "evaluation"
    if not pkg.is_dir():
        return violations
    for path in sorted(pkg.rglob("*.py")):
        rel = path.relative_to(root).as_posix()
        if rel in DIRECTION_WHITELIST:
            continue
        tree = _parse(path)
        if tree is None:
            continue
        parts = _dotted_parts(path, root)
        for lineno, dotted in _imported_dotteds(parts, tree):
            if _under_root(dotted, "trajdl.algorithms"):
                violations.append(f"{rel}:{lineno} eval-direction {dotted}")
    return violations


def _raw_eval_parquet_hits(root: Path) -> list[tuple[str, int, str]]:
    """All parquet-reader calls in the evaluation package + their attach exemption."""
    hits: list[tuple[str, int, str]] = []
    pkg = root / "python" / "trajdl" / "evaluation"
    if not pkg.is_dir():
        return hits
    for path in sorted(pkg.rglob("*.py")):
        tree = _parse(path)
        if tree is None:
            continue
        rel = path.relative_to(root).as_posix()

        attached: set[int] = set()
        for node in ast.walk(tree):
            if (
                isinstance(node, ast.Call)
                and isinstance(node.func, ast.Attribute)
                and node.func.attr == ATTACH_METHOD
            ):
                for arg in node.args:
                    if (
                        isinstance(arg, ast.Call)
                        and getattr(arg.func, "attr", getattr(arg.func, "id", None))
                        in PARQUET_READ_FUNCS
                    ):
                        attached.add(id(arg))

        for node in ast.walk(tree):
            if isinstance(node, ast.Call):
                fname = getattr(node.func, "attr", getattr(node.func, "id", None))
                if fname in PARQUET_READ_FUNCS and id(node) not in attached:
                    hits.append((rel, node.lineno, fname))
    return hits


def scan_eval_parquet_violations(root: Path) -> list[str]:
    """Leg (c): parquet value reads in the evaluation package outside the
    ``set_feature_table`` attach wrapper.
    """
    return [
        f"{rel}:{lineno} eval-parquet-read {fname}"
        for rel, lineno, fname in _raw_eval_parquet_hits(root)
    ]


# ---------------------------------------------------------------------------
# Real-repo guards
# ---------------------------------------------------------------------------


def test_l4_model_face_imports_no_datasets_or_dataframes():
    """C10 leg (a) real-repo guard: the model/lightning import face is clean.

    Permanent gate: the L3→L4 handoff stays tensor/ndarray (Sample dataclass);
    a DataModule/dataset import appearing in a model file is a layering
    violation to fix at the collate, not to whitelist here.
    """
    violations = scan_l4_import_violations(REPO)
    assert not violations, (
        "L4 model-face files import the dataset layer or dataframe symbols "
        "(clause C10); hand data over as tensor/ndarray through the collate:\n"
        + "\n".join(violations)
    )


def test_evaluation_direction_whitelist_is_closed_and_live():
    """C10 leg (b): only evaluation/adapters.py may import the algorithm layer.

    Anti-rot: a whitelist entry whose imports vanished upstream must be
    deleted, and a new evaluation module reaching into the algorithms package
    fails the zero-hit guard.
    """
    violations = scan_eval_direction_violations(REPO)
    assert not violations, (
        "evaluation modules import the algorithm layer outside the named "
        "direction exception (clause C10):\n" + "\n".join(violations)
    )
    raw: set[str] = set()
    pkg = REPO / "python" / "trajdl" / "evaluation"
    for path in sorted(pkg.rglob("*.py")):
        tree = _parse(path)
        if tree is None:
            continue
        parts = _dotted_parts(path, REPO)
        rel = path.relative_to(REPO).as_posix()
        for _, dotted in _imported_dotteds(parts, tree):
            if _under_root(dotted, "trajdl.algorithms"):
                raw.add(rel)
    for entry in sorted(DIRECTION_WHITELIST):
        assert entry in raw, (
            f"direction whitelist entry {entry} imports nothing from the "
            "algorithm layer anymore — delete the stale entry (clause C10)"
        )


def test_evaluation_reads_parquet_only_through_the_accessor_attach():
    """C10 leg (c) real-repo guard: the evaluation package touches parquet only
    as the argument of ``set_feature_table`` (the R8 accessor route).

    An evaluation module reading a parquet column directly re-opens the R7/R8
    bypass (two sources of truth for the same rows); route reads through the
    dataset accessors instead.
    """
    violations = scan_eval_parquet_violations(REPO)
    assert not violations, (
        "evaluation package reads parquet values directly (clause C10); "
        "attach via set_feature_table and read through get_feature*():\n"
        + "\n".join(violations)
    )


# ---------------------------------------------------------------------------
# Teeth: a synthetic tree must be detected by the exact same scan functions.
# ---------------------------------------------------------------------------


def _plant_synthetic_ladder(root: Path) -> None:
    fake = root / "python" / "trajdl" / "algorithms" / "fake"
    fake.mkdir(parents=True)
    (fake / "model.py").write_text(
        "from trajdl.datasets.arrow.convert import flat_values_offsets  # RED a1\n"
        "from trajdl.datasets.open_source import names  # RED a2\n"
        "import polars as pl  # RED a3\n"
        "from trajdl.common.samples import FakeSample  # green: Sample contract\n"
        "from .parts import helper  # green: intra-algorithm\n",
        encoding="utf-8",
    )
    (fake / "lightning.py").write_text(
        "from ...datasets.modules.fake import FakeDataModule  # RED a4 (relative)\n"
        "from trajdl.datasets import LocSeqDataset  # RED a5\n"
        "import numpy as np  # green\n",
        encoding="utf-8",
    )
    (fake / "data_module.py").write_text(
        "import polars as pl  # green: L3 side of the seam, not L4 zone\n"
        "from trajdl.datasets.arrow.convert import varlen_to_padded  # green\n",
        encoding="utf-8",
    )
    evalpkg = root / "python" / "trajdl" / "evaluation"
    evalpkg.mkdir(parents=True)
    (evalpkg / "leak.py").write_text(
        "from ..algorithms.t2vec import T2VEC  # RED b1 (direction)\n"
        "import pyarrow.parquet as pq\n"
        "from pyarrow.parquet import read_table\n"
        "\n"
        "\n"
        "def labels(split_dir):\n"
        "    table = pq.read_table(split_dir)  # RED c1\n"
        "    other = read_table('p')  # RED c2\n"
        "    return table, other\n",
        encoding="utf-8",
    )
    (evalpkg / "adapters.py").write_text(
        "from ..algorithms.t2vec import T2VEC  # whitelisted direction: green\n",
        encoding="utf-8",
    )
    (evalpkg / "attach.py").write_text(
        "import pyarrow.parquet as pq\n"
        "\n"
        "\n"
        "def attach(ds, split_dir):\n"
        "    ds.set_feature_table(pq.read_table(split_dir))  # green: attach\n"
        "    ds.other(pq.read_table(split_dir))  # RED c3 (wrong wrapper)\n",
        encoding="utf-8",
    )


def test_teeth_planted_layering_violations_go_red(tmp_path):
    _plant_synthetic_ladder(tmp_path)
    l4 = set(scan_l4_import_violations(tmp_path))
    assert l4 == {
        "python/trajdl/algorithms/fake/model.py:1 l4-import trajdl.datasets.arrow.convert",
        "python/trajdl/algorithms/fake/model.py:2 l4-import trajdl.datasets.open_source",
        "python/trajdl/algorithms/fake/model.py:3 l4-import polars",
        "python/trajdl/algorithms/fake/lightning.py:1 l4-import trajdl.datasets.modules.fake",
        "python/trajdl/algorithms/fake/lightning.py:2 l4-import trajdl.datasets",
    }, f"unexpected L4 set: {sorted(l4)}"

    direction = set(scan_eval_direction_violations(tmp_path))
    assert direction == {
        "python/trajdl/evaluation/leak.py:1 eval-direction trajdl.algorithms.t2vec"
    }, f"unexpected direction set: {sorted(direction)}"

    parquet = set(scan_eval_parquet_violations(tmp_path))
    assert parquet == {
        "python/trajdl/evaluation/leak.py:7 eval-parquet-read read_table",
        "python/trajdl/evaluation/leak.py:8 eval-parquet-read read_table",
        "python/trajdl/evaluation/attach.py:6 eval-parquet-read read_table",
    }, f"unexpected parquet set: {sorted(parquet)}"


def test_teeth_legitimate_uses_stay_green(tmp_path):
    _plant_synthetic_ladder(tmp_path)
    assert not any(
        v.startswith("python/trajdl/algorithms/fake/data_module.py")
        for v in scan_l4_import_violations(tmp_path)
    )
    assert not any(
        v.startswith("python/trajdl/evaluation/adapters.py")
        for v in scan_eval_direction_violations(tmp_path)
    )
    assert "python/trajdl/evaluation/attach.py:5 eval-parquet-read read_table" not in (
        scan_eval_parquet_violations(tmp_path)
    )
