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

"""Polars-free runtime (ruling 13).

The shipped training runtime — everything a ``DataModule`` import closure
pulls in, and every ``DataLoader`` worker forked from it — must run without
``polars`` ever being imported.  ``polars`` stays legal ONLY on the offline
conversion face, behind the closed whitelist below (the open-source ingest
subpackage, the check-in split tool, and the UniTraj pickle converter):
none of them is reachable from ``trajdl.datasets.modules`` (the gate scans
the import graph to prove it stays that way).

Four machine faces here:

* an AST import scan of ``python/trajdl/**`` (``import polars`` / submodule
  / ``from polars import …`` / the two dynamic spellings — mirroring the
  pandas-free gate's form coverage), zero hits outside the whitelist, with
  reverse teeth on synthetic trees;
* a zero-pin guard: ``POLARS_MAX_THREADS`` may not appear anywhere in
  ``python/trajdl/**`` — the fork-safety mechanism it served is retired,
  and a surviving pin would prove polars was still being smuggled in;
* a static import-closure walk: the module graph reachable from the
  runtime faces (``trajdl.datasets.arrow*`` and ``trajdl.datasets.modules*``)
  never crosses into a whitelisted conversion-backend module;
* a clean-interpreter runtime probe: importing the runtime faces in a fresh
  child process leaves ``polars`` out of ``sys.modules``.
"""

import ast
import json
import os
import subprocess
import sys
from pathlib import Path

REPO = Path(os.environ.get("TRAJDL_REPO_ROOT") or Path(__file__).resolve().parents[2])

PRODUCT_FACE = Path("python") / "trajdl"

# Closed conversion-backend whitelist: files allowed to import polars, each
# proven (by the closure test below) unreachable from the DataModule/Arrow
# runtime import graph.  Adding a file here is a ruling-level decision.
POLARS_CONVERSION_WHITELIST = frozenset(
    {
        # open-source ingest/preprocessing subpackage (download -> cache ->
        # export Arrow tables; never imported by the training runtime)
        "python/trajdl/datasets/open_source/conf_base.py",
        "python/trajdl/datasets/open_source/conf_gowalla.py",
        "python/trajdl/datasets/open_source/conf_porto.py",
        "python/trajdl/datasets/open_source/conf_worldtrace.py",
        # the streamed TIST2015 cache build (memory envelope): batch frames
        # from scan_csv().collect_batches() are joined + validated in polars
        # here before the ParquetWriter hand-off (same ingest role as the
        # conf_porto batched face above)
        "python/trajdl/datasets/open_source/conf_foursquare.py",
        "python/trajdl/datasets/open_source/foursquare.py",
        "python/trajdl/datasets/open_source/tale_reproduction.py",
        "python/trajdl/datasets/open_source/worldtrace.py",
        # check-in dataframe -> day-level LocSeq split tool
        "python/trajdl/datasets/split.py",
        # UniTraj author-pickle -> Arrow converter (offline ingest CLI)
        "python/trajdl/datasets/modules/unitraj_convert.py",
    }
)

# Module dotted-names the training runtime actually imports (DataModule
# family root + the Arrow dataset layer + the per-sample adapters).
RUNTIME_FACES = (
    "trajdl",
    "trajdl.datasets.arrow",
    "trajdl.datasets.arrow.abstract",
    "trajdl.datasets.arrow.locseq",
    "trajdl.datasets.arrow.traj",
    "trajdl.datasets.arrow.ext.unitraj",
    "trajdl.datasets.modules",
    "trajdl.datasets.modules.abstract",
    "trajdl.datasets.modules.deepmove",
    "trajdl.datasets.modules.unitraj",
    "trajdl.datasets.modules.unitraj_legacy",
)

# polars-free runtime means no polars ever loaded; the child pages torch +
# lightning off NAS, so the budget sits far above that cold-import cost.
_CHILD_BUDGET_S = 600

_DYNAMIC_IMPORT_FUNCS = ("__import__", "import_module")


def _root_module(name: str) -> str:
    return name.split(".", 1)[0]


def scan_polars_import_violations(root: Path, whitelist=frozenset()) -> list[str]:
    """Return ``file:line form`` violations for every polars entry point.

    Covers static imports, submodule imports, ``from polars import …`` and
    the two dynamic-import spellings with a string-literal module argument.
    ``whitelist`` holds paths relative to ``root`` that are exempt.
    """
    violations: list[str] = []
    for path in sorted(root.rglob("*.py")):
        rel = path.relative_to(root).as_posix()
        if rel in whitelist:
            continue
        try:
            tree = ast.parse(path.read_text(encoding="utf-8"), filename=str(path))
        except SyntaxError:
            continue
        for node in ast.walk(tree):
            if isinstance(node, ast.Import):
                for alias in node.names:
                    if _root_module(alias.name) == "polars":
                        violations.append(f"{rel}:{node.lineno} import {alias.name}")
            elif isinstance(node, ast.ImportFrom):
                if node.module is not None and _root_module(node.module) == "polars":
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
                    and _root_module(node.args[0].value) == "polars"
                ):
                    violations.append(f"{rel}:{node.lineno} dynamic {fname}('polars')")
    return violations


def test_product_face_is_polars_free_outside_the_whitelist():
    """C13 real-repo guard: zero polars entry points outside the whitelist."""
    face = REPO / PRODUCT_FACE
    assert face.is_dir(), f"product face missing: {face}"
    violations = scan_polars_import_violations(
        face,
        {str(Path(p).relative_to(PRODUCT_FACE)) for p in POLARS_CONVERSION_WHITELIST},
    )
    assert not violations, "polars imports outside the conversion whitelist:\n" + (
        "\n".join(violations)
    )


def _file_polars_hits(path: Path) -> list[str]:
    """Polars entry points inside a single file (``line form`` strings)."""
    tree = ast.parse(path.read_text(encoding="utf-8"), filename=str(path))
    hits: list[str] = []
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            hits += [
                f"{node.lineno} import {alias.name}"
                for alias in node.names
                if _root_module(alias.name) == "polars"
            ]
        elif isinstance(node, ast.ImportFrom):
            if node.module and _root_module(node.module) == "polars":
                hits.append(f"{node.lineno} from {node.module} import")
    return hits


def test_whitelist_is_not_stale():
    """Every whitelisted file exists and really imports polars.

    A whitelist row whose file is gone (or polars-free) is a ratchet leak:
    it hides the space where a new polars importer could grow in.
    """
    for rel in sorted(POLARS_CONVERSION_WHITELIST):
        path = REPO / rel
        assert path.is_file(), f"whitelisted file no longer exists: {rel}"
        assert _file_polars_hits(
            path
        ), f"whitelisted file no longer imports polars: {rel}"


def test_reverse_teeth_planted_polars_imports_go_red(tmp_path):
    """Every planted spelling goes red; the whitelisted copy stays green."""
    (tmp_path / "bad_static.py").write_text("import polars as pl\n", encoding="utf-8")
    (tmp_path / "bad_submodule.py").write_text(
        "import polars.io as pio\n", encoding="utf-8"
    )
    (tmp_path / "bad_from.py").write_text(
        "from polars import DataFrame\n", encoding="utf-8"
    )
    (tmp_path / "bad_from_submodule.py").write_text(
        "from polars.datatypes import Float64\n", encoding="utf-8"
    )
    (tmp_path / "bad_dunder_import.py").write_text(
        'mod = __import__("polars")\n', encoding="utf-8"
    )
    (tmp_path / "bad_import_module.py").write_text(
        "import importlib\n\nmod = importlib.import_module('polars.dataframe')\n",
        encoding="utf-8",
    )
    (tmp_path / "ok_polars.py").write_text("import polars as pl\n", encoding="utf-8")
    (tmp_path / "ok_arrow.py").write_text(
        "import pyarrow as pa\nimport numpy as np\n", encoding="utf-8"
    )
    violations = scan_polars_import_violations(tmp_path, {"ok_polars.py"})
    flagged = {v.split(":")[0] for v in violations}
    assert flagged == {
        "bad_static.py",
        "bad_submodule.py",
        "bad_from.py",
        "bad_from_submodule.py",
        "bad_dunder_import.py",
        "bad_import_module.py",
    }, f"unexpected violation set: {sorted(flagged)}"
    assert not any(
        v.startswith(("ok_polars.py", "ok_arrow.py")) for v in violations
    ), violations


def test_no_polars_thread_pin_anywhere_in_the_package():
    """C13 zero-pin guard: POLARS_MAX_THREADS is gone from python/trajdl/**.

    The pin existed only to make polars' thread pool fork-safe; with the
    runtime polars-free there is no pool to pin, and any surviving
    occurrence means polars crept back in through some door.
    """
    face = REPO / PRODUCT_FACE
    hits = [
        f"{path.relative_to(REPO)}:{lineno}"
        for path in sorted(face.rglob("*.py"))
        for lineno, line in enumerate(
            path.read_text(encoding="utf-8").splitlines(), start=1
        )
        if "POLARS_MAX_THREADS" in line
    ]
    assert not hits, "POLARS_MAX_THREADS pins survived:\n" + "\n".join(hits)


def _static_import_closure(entry: str) -> dict[str, set[str]]:
    """Walk the intra-package static import graph from ``entry``.

    Returns ``{module dotted name: set of names it imports}`` following only
    absolute ``trajdl.*`` imports and relative imports inside ``trajdl``;
    function-level imports are included (a DataModule method importing
    polars lazily is still a runtime hit).
    """
    base = REPO / "python"
    graph: dict[str, set[str]] = {}
    queue = [entry]
    seen = set()
    while queue:
        mod = queue.pop()
        if mod in seen:
            continue
        seen.add(mod)
        parts = mod.split(".")
        path = base.joinpath(*parts)
        file = path / "__init__.py" if path.is_dir() else base / f"{'/'.join(parts)}.py"
        deps: set[str] = set()
        graph[mod] = deps
        if not file.is_file():
            continue
        tree = ast.parse(file.read_text(encoding="utf-8"), filename=str(file))
        package = ".".join(parts[:-1]) if not (path.is_dir()) else mod
        for node in ast.walk(tree):
            if isinstance(node, ast.Import):
                for alias in node.names:
                    if _root_module(alias.name) == "trajdl":
                        deps.add(alias.name)
            elif isinstance(node, ast.ImportFrom):
                if node.level:
                    anchor = (
                        package
                        if node.level == 1
                        else ".".join(package.split(".")[: -(node.level - 1)])
                    )
                    if node.module:
                        deps.add(f"{anchor}.{node.module}")
                    for alias in node.names:
                        deps.add(
                            f"{anchor}.{node.module}.{alias.name}"
                            if node.module
                            else f"{anchor}.{alias.name}"
                        )
                elif node.module and _root_module(node.module) == "trajdl":
                    deps.add(node.module)
        for dep in deps:
            # a name imported from a module may itself be a submodule
            queue.append(dep)
            queue.append(".".join(dep.split(".")[:-1]))
    return graph


def test_runtime_import_closure_never_reaches_the_whitelist():
    """Static teeth: no whitelisted conversion module sits in a runtime closure."""
    wl_packages = {
        "trajdl.datasets.open_source",
        "trajdl.datasets.split",
        "trajdl.datasets.modules.unitraj_convert",
    }
    for face in ("trajdl.datasets.arrow", "trajdl.datasets.modules"):
        graph = _static_import_closure(face)
        reached = sorted(
            mod
            for mod in graph
            if any(mod == w or mod.startswith(w + ".") for w in wl_packages)
        )
        assert not reached, (
            f"runtime face {face} statically reaches conversion-backend "
            f"modules: {reached}"
        )


def test_clean_interpreter_runtime_faces_load_without_polars():
    """Runtime teeth: fresh child imports the faces; polars stays unloaded."""
    code = (
        "import importlib, json, sys\n"
        f"faces = {RUNTIME_FACES!r}\n"
        "for name in faces:\n"
        "    importlib.import_module(name)\n"
        "print('RESULT ' + json.dumps({'polars_loaded': 'polars' in sys.modules}))\n"
    )
    proc = subprocess.run(
        [sys.executable, "-c", code],
        cwd=REPO,
        capture_output=True,
        text=True,
        timeout=_CHILD_BUDGET_S,
        env={**os.environ, "PYTHONPATH": str(REPO / "python")},
    )
    assert proc.returncode == 0, f"child failed:\n{proc.stdout}\n{proc.stderr}"
    payload = next(
        line[len("RESULT ") :]
        for line in proc.stdout.splitlines()
        if line.startswith("RESULT ")
    )
    assert json.loads(payload)["polars_loaded"] is False, (
        "importing the runtime faces loaded polars into a clean interpreter — "
        "the runtime is not polars-free"
    )
