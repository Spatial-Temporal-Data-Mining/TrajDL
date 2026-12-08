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

"""Single-underscore privacy discipline on the shipped faces.

A leading single underscore means *module-private*: crossing the defining
module with such a name — ``from pkg.mod import _name``, ``import
pkg._mod``, ``from pkg import _mod``, or an attribute reach-in ``obj._name``
— is a violation on every shipped face (``python/``, ``scripts/``,
``py_tests/``), same-package sibling modules included.  This guard runs the
dual AST scan the clause froze:

* **scan (a) — private imports.**  ``Import``/``ImportFrom`` statements whose
  target resolves to a module inside the scanned faces and whose imported
  *source* name is a single-underscore name privately owned by that target
  (a module-level binding there, or a private submodule of a package).
  Relative imports resolve against the importer's own location.  Import
  *aliasing* is invisible to the rule's judgement (``import x._y as z`` still
  crosses) while aliasing a *public* name to a private local — ``from
  trajdl.evaluation import tasks as _tasks`` — is the sanctioned in-file
  spelling and stays green.
* **scan (b) — attribute reach-ins.**  ``expr._name`` where ``_name`` is an
  unambiguous module-level private of *another* face file.  Receivers named
  ``self``/``cls`` and dunder attributes are exempt; a name that is also
  defined inside any class body (method, or ``self._x`` attribute) is skipped
  entirely — telling ``module._x`` from ``instance._method`` needs type
  knowledge an AST scan does not have, and that broader reach-in class is the
  documented ③ tier of the convention text,
  not machine-checked here.

Targets that resolve outside the scanned faces are third-party and out of
this clause's scope: the mamba-lineage ``mamba_ssm`` privates in
NOTICE-tracked files, the PyTables frame-store internals in ``h5_frame.py``,
timm's ``_get_lr`` and friends are upstream surfaces we do not own (a
documented upstream-surface carve-out; also noted in the convention text).

Disposition classes: **promote** (drop the underscore where the cross-module
consumer legitimately exists), **keep-private + consumer redirect** (the
tests reach the private through a plain-named conftest fixture), and
**whitelist-with-reason** (closed set, frozen with the batch).  Repo root is
derived from this file's location, overridable via ``TRAJDL_REPO_ROOT`` (house
pattern of the sibling compliance guards); the scan functions are
root-parameterized so the teeth tests (synthetic tmp_path trees) and the
real-repo guards share one code path.
"""

import ast
import os
from pathlib import Path

REPO = Path(os.environ.get("TRAJDL_REPO_ROOT") or Path(__file__).resolve().parents[2])

FACES = ("python", "scripts", "py_tests")

#: Frozen closed set: {relpath: [allowed `_` names]}.
#: ``py_tests/conftest.py`` is the keep-private redirect seam — its plain-named
#: fixtures re-expose three deliberately private product objects (the DeepMove
#: ``_RowStore`` pre-encoded cache, the UniTE ``_UniteHDataset`` intermediate
#: base, the pek ``_load_author_h5`` author-format reader) so consumer tests
#: never import the private names themselves.
#: ``py_tests/compliance/test_license_headers.py`` is the contract test of the
#: checker shipped in ``py_tests/compliance/_audit/``: pinning the header
#: template and the renormalizer round-trip is precisely its job, and the two
#: helpers are module-internal by design (no product-face consumer exists), so
#: the reach-in is the test's seam, not a leak.  Ported together with the
#: checker when the compliance gates moved into the shipped tree (2026-12).
WHITELIST: dict[str, list[str]] = {
    "py_tests/conftest.py": ["_RowStore", "_UniteHDataset"],
    "py_tests/compliance/test_license_headers.py": [
        "_license_block",
        "_renormalized_text",
    ],
}


def _is_private(name: str) -> bool:
    """Single-underscore (module-private) name: neither dunder nor public."""
    return name.startswith("_") and not name.startswith("__")


def _parse(path: Path) -> ast.Module | None:
    try:
        return ast.parse(path.read_text(encoding="utf-8"), filename=str(path))
    except (SyntaxError, OSError):
        return None  # unparsable files report nothing (the syntax gates own that)


def _face_files(root: Path) -> list[Path]:
    files: list[Path] = []
    for face in FACES:
        files.extend(sorted((root / face).rglob("*.py")))
    return [f for f in files if "__pycache__" not in f.parts]


def _module_level_defs(tree: ast.Module) -> set[str]:
    """Single-underscore names this file *defines* at module level.

    Defs/classes and (annotated) assignments only: import bindings are not
    ownership, which keeps a consumer's reach-in red even when it also
    imports the private name (scan (b) uses this map).
    """
    names: set[str] = set()
    for node in tree.body:
        if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef)):
            if _is_private(node.name):
                names.add(node.name)
        elif isinstance(node, ast.Assign):
            for target in node.targets:
                if isinstance(target, ast.Name) and _is_private(target.id):
                    names.add(target.id)
        elif isinstance(node, ast.AnnAssign):
            if isinstance(node.target, ast.Name) and _is_private(node.target.id):
                names.add(node.target.id)
    return names


def _module_level_bindings(tree: ast.Module) -> set[str]:
    """Single-underscore names this file binds at module level by *any* means.

    defs / assignments plus module-level import bindings — a module that
    re-exports a private at module level makes that name its own crossing, so
    scan (a) judges re-imports against this fuller set.
    """
    names = _module_level_defs(tree)
    for node in tree.body:
        if isinstance(node, (ast.Import, ast.ImportFrom)):
            for alias in node.names:
                bound = alias.asname or alias.name.split(".")[0]
                if _is_private(bound):
                    names.add(bound)
    return names


def _class_body_names(tree: ast.Module) -> set[str]:
    """Single-underscore names defined inside a class body anywhere in this
    file, plus every ``self._x`` / ``cls._x`` attribute assignment.

    Such names are *member-level somewhere*, so a bare attribute access
    cannot be attributed to a module-level definer without type inference:
    scan (b) skips them (③ tier, documented in the convention text).
    """
    names: set[str] = set()
    for node in ast.walk(tree):
        if isinstance(node, ast.ClassDef):
            for member in ast.walk(node):
                if isinstance(
                    member, (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef)
                ) and _is_private(member.name):
                    names.add(member.name)
        elif isinstance(node, ast.Assign):
            for target in node.targets:
                if isinstance(target, ast.Attribute) and _is_private(target.attr):
                    names.add(target.attr)
        elif isinstance(node, ast.AnnAssign):
            if isinstance(node.target, ast.Attribute) and _is_private(node.target.attr):
                names.add(node.target.attr)
    return names


def _abs_module_to_file(root: Path, dotted: str) -> Path | None:
    """Face-local file for a dotted absolute module, or None outside faces.

    ``trajdl.*`` lives under ``python/``; ``py_tests.*`` / ``scripts.*`` carry
    their face in the dotted name.  Anything else is third-party or stdlib.
    """
    head = dotted.split(".", 1)[0]
    base = {
        "trajdl": "python/trajdl",
        "py_tests": "py_tests",
        "scripts": "scripts",
    }.get(head)
    if base is None:
        return None
    stem = dotted[len(head) :]
    rel = base + stem.replace(".", "/")
    as_module = root / f"{rel}.py"
    if as_module.is_file():
        return as_module
    as_package = root / rel / "__init__.py"
    return as_package if as_package.is_file() else None


def _importfrom_target(root: Path, importer: Path, node: ast.ImportFrom) -> Path | None:
    """Resolve an ImportFrom to the face file it imports *from* (or None)."""
    if not node.level:
        return _abs_module_to_file(root, node.module) if node.module else None
    pkg_parts = list(importer.relative_to(root).parts[:-1])
    up = node.level - 1
    if up > len(pkg_parts):
        return None
    base = pkg_parts[: len(pkg_parts) - up] if up else list(pkg_parts)
    tail = node.module.split(".") if node.module else []
    parts = [*base, *tail]
    if not parts:
        return None
    as_module = root / Path(*parts).with_suffix(".py")
    if tail and as_module.is_file():
        return as_module
    as_package = root.joinpath(*parts) / "__init__.py"
    return as_package if as_package.is_file() else None


def _package_has_private_submodule(pkg_file: Path, name: str) -> bool:
    """True when ``name`` is a single-underscore submodule of the package
    whose ``__init__.py`` is ``pkg_file``.
    """
    if not pkg_file.name == "__init__.py" or not _is_private(name):
        return False
    pkg_dir = pkg_file.parent
    return (pkg_dir / f"{name}.py").is_file() or (
        pkg_dir / name / "__init__.py"
    ).is_file()


class _FaceIndex:
    """Parsed module-level private maps for one root, shared by both scans.

    ``defs`` (files that define a private name) drive scan (b) ownership;
    ``bound`` (defs plus module-level import bindings) additionally let scan
    (a) catch re-imports of a re-exported private from the re-exporting module.
    """

    def __init__(self, root: Path):
        self.root = root
        self.trees: dict[Path, ast.Module] = {}
        self.defs: dict[Path, set[str]] = {}
        self.bound: dict[Path, set[str]] = {}
        self.memberish: set[str] = set()
        for path in _face_files(root):
            tree = _parse(path)
            if tree is None:
                continue
            self.trees[path] = tree
            self.defs[path] = _module_level_defs(tree)
            self.bound[path] = _module_level_bindings(tree)
            self.memberish |= _class_body_names(tree)

    def bound_of(self, path: Path) -> set[str]:
        if path not in self.bound:
            tree = _parse(path)
            self.bound[path] = _module_level_bindings(tree) if tree else set()
        return self.bound[path]


def _scan_private_imports(index: _FaceIndex) -> dict[str, list[str]]:
    found: dict[str, set[str]] = {}
    root = index.root
    for path, tree in index.trees.items():
        rel_file = path.relative_to(root).as_posix()
        for node in ast.walk(tree):
            if isinstance(node, ast.ImportFrom):
                target = _importfrom_target(root, path, node)
                if target is None:
                    continue
                target_privates = index.bound_of(target)
                for alias in node.names:
                    if not _is_private(alias.name):
                        continue
                    if alias.name in target_privates or _package_has_private_submodule(
                        target, alias.name
                    ):
                        found.setdefault(rel_file, set()).add(alias.name)
            elif isinstance(node, ast.Import):
                for alias in node.names:
                    segments = alias.name.split(".")
                    for depth in range(1, len(segments) + 1):
                        dotted = ".".join(segments[:depth])
                        seg = segments[depth - 1]
                        if _is_private(seg) and _abs_module_to_file(root, dotted):
                            found.setdefault(rel_file, set()).add(seg)
                            break
    return {rel: sorted(names) for rel, names in sorted(found.items())}


def _scan_reach_ins(index: _FaceIndex) -> dict[str, list[str]]:
    module_privates: dict[str, set[Path]] = {}
    for path, names in index.defs.items():
        for name in names:
            if name in index.memberish:
                continue  # ambiguous with a method / instance attribute
            module_privates.setdefault(name, set()).add(path)

    found: dict[str, set[str]] = {}
    root = index.root
    for path, tree in index.trees.items():
        rel_file = path.relative_to(root).as_posix()
        for node in ast.walk(tree):
            if not isinstance(node, ast.Attribute) or not _is_private(node.attr):
                continue
            if isinstance(node.value, ast.Name) and node.value.id in ("self", "cls"):
                continue
            receivers = module_privates.get(node.attr)
            if not receivers or path in receivers:
                continue
            found.setdefault(rel_file, set()).add(node.attr)
    return {rel: sorted(names) for rel, names in sorted(found.items())}


def _apply_whitelist(hits: dict[str, list[str]]) -> dict[str, list[str]]:
    out: dict[str, list[str]] = {}
    for rel_file, names in hits.items():
        residual = sorted(set(names) - set(WHITELIST.get(rel_file, ())))
        if residual:
            out[rel_file] = residual
    return out


def scan_private_import_violations(root: Path) -> dict[str, list[str]]:
    """{relpath: [names…]} — cross-module private imports outside the whitelist."""
    return _apply_whitelist(_scan_private_imports(_FaceIndex(root)))


def scan_reach_in_violations(root: Path) -> dict[str, list[str]]:
    """{relpath: [names…]} — cross-module reach-ins outside the whitelist."""
    return _apply_whitelist(_scan_reach_ins(_FaceIndex(root)))


def _raw_hits(root: Path) -> dict[str, set[str]]:
    """Whitelist-UNFILTERED hits of both scans (for the anti-stale guard)."""
    index = _FaceIndex(root)
    hits: dict[str, set[str]] = {}
    for scan in (_scan_private_imports, _scan_reach_ins):
        for rel_file, names in scan(index).items():
            hits.setdefault(rel_file, set()).update(names)
    return hits


# ---------------------------------------------------------------------------
# Real-repo guards
# ---------------------------------------------------------------------------


def test_no_cross_module_private_imports_in_shipped_faces():
    """Zero cross-module imports of module-level ``_`` names (whitelist aside).

    Permanent gate (closed-set whitelist): a name with a legitimate
    cross-module consumer gets promoted (underscore dropped), or the consumer
    is redirected through a plain-named seam; anything else fails here and
    needs a reviewed whitelist amendment with a written reason in this file.
    """
    violations = scan_private_import_violations(REPO)
    detail = "\n".join(f"  {rel}: {names}" for rel, names in sorted(violations.items()))
    assert not violations, (
        "shipped faces import module-private `_` names across modules; "
        "promote the name or redirect the consumer (clause C9):\n" + detail
    )


def test_no_cross_module_attribute_reach_ins_in_shipped_faces():
    """Zero attribute reach-ins into another face file's module-level privates.

    Permanent gate (closed-set whitelist); the method / instance-attribute
    reach-in class is deliberately not machine-checked here — see the module
    docstring and the convention text for the ③ tier ruling.
    """
    violations = scan_reach_in_violations(REPO)
    detail = "\n".join(f"  {rel}: {names}" for rel, names in sorted(violations.items()))
    assert not violations, (
        "shipped faces reach into another module's private attributes "
        "(clause C9); promote the name or patch through the public seam:\n" + detail
    )


def test_whitelist_entries_are_live_and_justified():
    """Every whitelist entry must still carry a real hit (anti-rot guard).

    A whitelist entry whose violation was fixed upstream is stale and must be
    deleted in the same change; an entry with no names or a missing file is a
    defect on the same count.  The reasons live next to the constant.
    """
    hits = _raw_hits(REPO)
    for rel_file, names in sorted(WHITELIST.items()):
        assert names, f"whitelist entry {rel_file} carries no names"
        assert (REPO / rel_file).is_file(), f"whitelist entry {rel_file} is missing"
        stale = sorted(set(names) - hits.get(rel_file, set()))
        assert not stale, (
            f"whitelist entry {rel_file} is stale for {stale}: the raw scans "
            "no longer hit those names there — delete the entry"
        )


# ---------------------------------------------------------------------------
# Teeth: a synthetic tree must be detected by the exact same scan functions.
# ---------------------------------------------------------------------------


def _plant_synthetic_face(root: Path) -> None:
    face = root / "python" / "trajdl"
    face.mkdir(parents=True)
    (face / "__init__.py").write_text("", encoding="utf-8")
    (face / "priv_mod.py").write_text(
        "_HIDDEN_CONST = 1\n"
        "\n"
        "\n"
        "def _hidden():\n"
        "    return _HIDDEN_CONST  # same-module use: green\n"
        "\n"
        "\n"
        "class _HiddenCls:\n"
        "    def method(self):\n"
        "        self._state = 0\n"
        "        self._other()  # self receiver: green\n"
        "\n"
        "    def _other(self):\n"
        "        return _hidden()  # defining-module use: green\n",
        encoding="utf-8",
    )
    (face / "_private_sub.py").write_text("MARKER = 1\n", encoding="utf-8")
    (face / "consumer_bad.py").write_text(
        "from trajdl.priv_mod import _hidden  # line 1: private name import\n"
        "from trajdl import _private_sub  # line 2: private submodule import\n"
        "\n"
        "\n"
        "def go(obj):\n"
        "    return obj._hidden()  # line 6: cross-module attribute reach-in\n",
        encoding="utf-8",
    )
    (face / "legit.py").write_text(
        "import mamba_ssm.ops.triton.k_activations as _kact  # third-party: green\n"
        "from os import sep as _sep  # stdlib public alias: green\n"
        "from trajdl.priv_mod import _HiddenCls  # private name import: RED\n"
        "\n"
        "\n"
        "def use(instance):\n"
        "    instance._state += 1  # `_state` is a class-body attr: ③ tier, green\n"
        "    return list(instance.__iter__())[0]  # dunder: green\n",
        encoding="utf-8",
    )


def test_teeth_planted_private_import_goes_red(tmp_path):
    _plant_synthetic_face(tmp_path)
    assert scan_private_import_violations(tmp_path) == {
        "python/trajdl/consumer_bad.py": ["_hidden", "_private_sub"],
        "python/trajdl/legit.py": ["_HiddenCls"],
    }


def test_teeth_planted_reach_in_goes_red(tmp_path):
    _plant_synthetic_face(tmp_path)
    # only `obj._hidden()` qualifies: `_hidden` is an unambiguous
    # module-level private defined solely in priv_mod.py.
    assert scan_reach_in_violations(tmp_path) == {
        "python/trajdl/consumer_bad.py": ["_hidden"]
    }


def test_teeth_legitimate_uses_stay_green(tmp_path):
    _plant_synthetic_face(tmp_path)
    # Same-module private use, self receivers, dunder access, third-party
    # targets (mamba_ssm) and class-body-ambiguous names (`_state`) all stay
    # green: scan (b) reports exactly the one planted reach-in.
    assert scan_reach_in_violations(tmp_path) == {
        "python/trajdl/consumer_bad.py": ["_hidden"]
    }
    # a fully clean tree reports nothing in either scan:
    clean = tmp_path / "clean"
    face = clean / "python" / "trajdl"
    face.mkdir(parents=True)
    (face / "__init__.py").write_text("", encoding="utf-8")
    (face / "pub.py").write_text(
        "class Widget:\n"
        "    def __init__(self):\n"
        "        self._count = 0\n"
        "\n"
        "    def bump(self):\n"
        "        self._count += 1\n"
        "        self._guard()\n"
        "\n"
        "    def _guard(self):\n"
        "        return Widget._stamp(self)  # same-file Cls reach: green\n"
        "\n"
        "    @staticmethod\n"
        "    def _stamp(instance):\n"
        "        return instance._count\n"
        "\n"
        "\n"
        "def _helper():\n"
        "    return _inner_helper()  # same-module bare-name use: green\n"
        "\n"
        "\n"
        "def _inner_helper():\n"
        "    return 2\n",
        encoding="utf-8",
    )
    (face / "consumer_ok.py").write_text(
        "from trajdl.pub import Widget as _Widget  # public name, private alias: green\n"
        "\n"
        "\n"
        "def build():\n"
        "    return _Widget()\n",
        encoding="utf-8",
    )
    assert scan_private_import_violations(clean) == {}
    assert scan_reach_in_violations(clean) == {}
