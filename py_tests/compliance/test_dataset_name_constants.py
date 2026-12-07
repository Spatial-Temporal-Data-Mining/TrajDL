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

"""Wire-face dataset-name literal discipline.

The dataset identity strings (``dataset_name`` values plus the shared
TIST2015 cache-directory name) are wire format: they name directories and
files inside the user's dataset cache, so every value is byte-frozen and has
exactly one written-down home — ``python/trajdl/datasets/open_source/names.py``.
This guard makes the single-source rule machine-enforced:

* every ``dataset_name`` string-literal assignment/default/kwarg in the wire
  face (``python/trajdl/datasets/open_source/**.py``) outside ``names.py`` is
  a violation — the bare-``""`` defaults of the two unnamed raw-base classes
  are the one sanctioned exception (an unnamed base carries no wire value);
* every non-docstring ``"cache_"``-prefixed string literal outside
  ``names.py`` is a violation.  ``f"…"`` counts as a plain literal when it
  has no placeholders; only static segments of an *interpolated* f-string
  (a ``JoinedStr`` carrying at least one ``FormattedValue``) are exempt, so
  generated cache paths (``f"cache_{dataset_name}"``) stay green while a
  placeholder-free ``f"cache_…"`` still spells a violation.

Scan functions are root-parameterized (``scan_*_violations(root)``) so the
teeth tests below (synthetic tmp_path trees) and the real-repo tests share one
code path.  Repo root is derived from this file's location, overridable via
``TRAJDL_REPO_ROOT`` (house pattern of the sibling compliance guards).
"""

import ast
import os
from pathlib import Path

REPO = Path(os.environ.get("TRAJDL_REPO_ROOT") or Path(__file__).resolve().parents[2])

WIRE_FACE = Path("python") / "trajdl" / "datasets" / "open_source"
NAMES_FILE = "names.py"

_DOCSTRING_NODES = (
    ast.Module,
    ast.ClassDef,
    ast.FunctionDef,
    ast.AsyncFunctionDef,
)


def _docstring_const_ids(tree: ast.AST) -> set[int]:
    """id()s of the docstring literal nodes (excluded from constant scans)."""
    ids: set[int] = set()
    for node in (tree, *list(ast.walk(tree))):
        if not isinstance(node, _DOCSTRING_NODES) or not node.body:
            continue
        if ast.get_docstring(node) is None:
            continue
        first = node.body[0]
        if isinstance(first, ast.Expr) and isinstance(first.value, ast.Constant):
            ids.add(id(first.value))
    return ids


def _fstring_fragment_ids(tree: ast.AST) -> set[int]:
    """id()s of static segments of interpolated f-strings.

    Only Constants that are DIRECT segments of a JoinedStr holding at least
    one FormattedValue are exempt: those are the static halves of a generated
    spelling (``"cache_"`` in ``f"cache_{dataset_name}"``).  A JoinedStr with
    NO FormattedValue is a placeholder-free f-string — a plain string literal
    wearing an ``f`` prefix — and is scanned like any literal; Constants
    nested inside ``{…}`` expressions are scanned too.
    """
    ids: set[int] = set()
    for node in ast.walk(tree):
        if isinstance(node, ast.JoinedStr) and any(
            isinstance(part, ast.FormattedValue) for part in node.values
        ):
            ids.update(
                id(part) for part in node.values if isinstance(part, ast.Constant)
            )
    return ids


def _literal_string_value(node: ast.expr) -> str | None:
    """Literal string value of an expression node, or None if not literal.

    Covers plain string Constants and placeholder-free JoinedStr nodes
    (``f"cache_x"`` compiles to a JoinedStr with only Constant parts — no
    interpolation happened, so semantically it IS a string literal).
    """
    if isinstance(node, ast.Constant) and isinstance(node.value, str):
        return node.value
    if isinstance(node, ast.JoinedStr) and not any(
        isinstance(part, ast.FormattedValue) for part in node.values
    ):
        return "".join(
            part.value
            for part in node.values
            if isinstance(part, ast.Constant) and isinstance(part.value, str)
        )
    return None


def _is_dataset_name_target(target: ast.expr) -> bool:
    """True for ``dataset_name`` / ``self.dataset_name`` assignment targets."""
    if isinstance(target, ast.Name):
        return target.id == "dataset_name"
    if isinstance(target, ast.Attribute):
        return target.attr == "dataset_name"
    return False


def wire_literal_violation_lines(path: Path) -> list[int]:
    """Lines where one wire-face file spells a wire string literal directly.

    Two AST rules (see module docstring): a non-empty string literal
    assigned to ``dataset_name`` (plain assignment, annotated default, or
    constructor kwarg) and a non-docstring string literal starting with the
    generated-cache-directory prefix.  Placeholder-free f-strings count as
    literals in both rules.  Unparsable files report nothing (the repo's
    syntax gates own that failure).
    """
    try:
        tree = ast.parse(path.read_text(encoding="utf-8"), filename=str(path))
    except SyntaxError:
        return []
    doc_ids = _docstring_const_ids(tree)
    fstring_ids = _fstring_fragment_ids(tree)
    found: set[int] = set()
    for node in ast.walk(tree):
        if isinstance(node, (ast.Assign, ast.AnnAssign)) and node.value is not None:
            literal = _literal_string_value(node.value)
            targets = node.targets if isinstance(node, ast.Assign) else [node.target]
            if literal and any(_is_dataset_name_target(t) for t in targets):
                found.add(node.lineno)
        if isinstance(node, ast.keyword) and node.arg == "dataset_name":
            literal = _literal_string_value(node.value)
            if literal:
                found.add(node.lineno)
        literal = (
            _literal_string_value(node)
            if isinstance(node, (ast.Constant, ast.JoinedStr))
            else None
        )
        if (
            literal
            and literal.startswith("cache_")
            and id(node) not in doc_ids
            and id(node) not in fstring_ids
        ):
            found.add(node.lineno)
    return sorted(found)


def scan_wire_name_literal_violations(root: Path) -> dict[str, list[int]]:
    """Return {relpath: [lineno, …]} for wire literals outside names.py."""
    out: dict[str, list[int]] = {}
    face = root / WIRE_FACE
    for path in sorted(face.rglob("*.py")):
        if path.name == NAMES_FILE:
            continue
        lines = wire_literal_violation_lines(path)
        if lines:
            out[path.relative_to(root).as_posix()] = lines
    return out


def _module_level_assignments(tree: ast.Module) -> list[ast.AnnAssign]:
    return [
        node
        for node in tree.body
        if isinstance(node, ast.AnnAssign) and isinstance(node.target, ast.Name)
    ]


# ---------------------------------------------------------------------------
# Real-repo guards
# ---------------------------------------------------------------------------


def test_wire_face_dataset_name_literals_only_in_names_py():
    """Zero string-literal wire names outside names.py in the open-source face.

    Permanent gate (zero tolerance, empty allowlist): ``conf.py``/``pek.py``
    dataclass defaults must reference the constants module, so a rename can
    only ever happen in one place and stays visible there as a wire change.
    """
    violations = scan_wire_name_literal_violations(REPO)
    detail = "\n".join(
        f"  {path}: lines {lines}" for path, lines in sorted(violations.items())
    )
    assert not violations, (
        "wire-face files spell dataset_name/cache-dir string literals "
        "directly; reference the constants in names.py instead:\n" + detail
    )


def test_names_module_shape():
    """names.py holds exactly the constants: Final[str]-annotated str literals."""
    path = REPO / WIRE_FACE / NAMES_FILE
    tree = ast.parse(path.read_text(encoding="utf-8"), filename=str(path))
    assignments = _module_level_assignments(tree)
    assert assignments, "names.py declares no module-level constants"
    for node in assignments:
        assert isinstance(
            node.annotation, ast.Subscript
        ), f"{node.target.id} is not Final[...] annotated"
        assert isinstance(node.value, ast.Constant) and isinstance(
            node.value.value, str
        ), f"{node.target.id} is not a string literal"
        assert node.value.value, f"{node.target.id} has an empty wire value"
        assert (
            node.target.id == node.target.id.upper()
        ), f"{node.target.id} is not an UPPER_CASE constant name"


# ---------------------------------------------------------------------------
# Teeth: a synthetic tree must be detected by the exact same scan function.
# ---------------------------------------------------------------------------


def test_teeth_planted_wire_literals_go_red(tmp_path):
    face = tmp_path / WIRE_FACE
    face.mkdir(parents=True)
    # sanctioned forms: the constants home, the unnamed-base "" defaults, and
    # generated cache paths spelled as f-strings (JoinedStr, never literals).
    (face / NAMES_FILE).write_text(
        'GOWALLA: Final[str] = "gowalla"\n'
        'TIST_CACHE: Final[str] = "cache_foursquare_tist2015"\n',
        encoding="utf-8",
    )
    (face / "conf.py").write_text(
        "class Base:\n"
        '    dataset_name: str = ""\n'
        "    def paths(self):\n"
        '        return os.path.join(ROOT, f"cache_{self.dataset_name}")\n',
        encoding="utf-8",
    )
    # planted violations: a named default, a re-assignment, a bare cache dir,
    # and the constructor-kwarg form on line 12 (Minor-1 hole).
    (face / "bad.py").write_text(
        "class Planted:\n"
        '    dataset_name: str = "planted_ds"\n'
        "\n"
        "\n"
        "def fixup(d):\n"
        '    d.dataset_name = "rewired_ds"\n'
        '    shared = "cache_planted_shared"\n'
        "    return os.path.join(ROOT, shared)\n"
        "\n"
        "\n"
        "def sneak():\n"
        '    return SomeDataset(dataset_name="sneaky_ds")\n',
        encoding="utf-8",
    )
    # placeholder-free f-strings (Minor-2 hole): a plain literal wearing an
    # f prefix must be caught by both rules, while the interpolated generated
    # spelling in the last function stays green.
    (face / "bad2.py").write_text(
        "def paths(root, name):\n"
        '    shared = f"cache_foursquare_tist2015"\n'
        "    return os.path.join(root, shared)\n"
        "\n"
        "\n"
        "def build(cls):\n"
        '    return cls(dataset_name=f"gowalla")\n'
        "\n"
        "\n"
        "def generated(root, name):\n"
        '    return os.path.join(root, f"cache_{name}")\n',
        encoding="utf-8",
    )
    violations = scan_wire_name_literal_violations(tmp_path)
    # bad.py line 2: named dataset_name default; line 6: attribute
    # re-assignment; line 7: bare shared cache-dir literal; line 11:
    # constructor kwarg literal.  bad2.py line 2: placeholder-free cache-dir
    # f-string; line 7: placeholder-free dataset_name kwarg f-string (line 11
    # interpolates a real value — generated spelling, sanctioned).  The
    # conf.py f-string and the base "" default stay green.
    assert violations == {
        "python/trajdl/datasets/open_source/bad.py": [2, 6, 7, 12],
        "python/trajdl/datasets/open_source/bad2.py": [2, 7],
    }


def test_teeth_clean_tree_is_green(tmp_path):
    face = tmp_path / WIRE_FACE
    face.mkdir(parents=True)
    (face / "conf.py").write_text(
        "from .names import GOWALLA\n"
        "\n"
        "\n"
        "class Gowalla:\n"
        "    dataset_name: str = GOWALLA\n",
        encoding="utf-8",
    )
    assert scan_wire_name_literal_violations(tmp_path) == {}
