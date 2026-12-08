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
"""CJK-zero guards for the public English surface (0.2.0 migration, task 3).

Five scans enforce "the public surface must be English" with ratchet
allowlists that may only shrink:

* docs: every ``docs/**/*.md`` (excluding ``docs/_build/**``) plus the root
  ``README.md`` — whole-file scan;
* python docstrings: ``python/trajdl/**/*.py`` and ``scripts/**/*.py`` — AST
  scan over Module/ClassDef/FunctionDef/AsyncFunctionDef docstrings only
  (comments and code are never scanned);
* python string constants: ``python/trajdl/**/*.py`` and ``scripts/**/*.py`` —
  AST scan over every ``ast.Constant`` str node that is NOT a docstring
  (runtime messages: raise/warning/logging/print/argparse help; inline ``#``
  comments stay Chinese per repo policy and are never scanned).  This scan
  has no allowlist at all — batch C retired the last 100 CJK runtime strings,
  so any new CJK string constant fails outright;
* rust doc comments: ``src/**/*.rs`` lines whose stripped form starts with
  ``///`` (inner ``//!`` comments are out of scope per plan);
* the type stub ``python/trajdl/trajdl_rust.pyi`` — whole-file scan,
  allowlisted in ``RUST_ALLOWLIST`` (single allowlist for the rust surface).

Ratchet self-enforcement: each scan asserts in BOTH directions — (1) no
CJK outside the allowlist (nothing new may appear), and (2) every
allowlisted path must STILL contain CJK (stale entries must be removed as
translation lands; 只减不增, machine-enforced both ways).

Scan functions are root-parameterized (``scan_*_violations(root)``) so the
teeth tests below (synthetic tmp_path trees) and the real-repo tests share one
code path.  Repo root is derived from this file's location (the shipped tree,
``py_tests/compliance/``), overridable via ``TRAJDL_REPO_ROOT``.
"""

import ast
import os
import re
import subprocess
from collections import Counter
from pathlib import Path

import pytest

# Shipped guard: this module lives in the release tree at
# ``py_tests/compliance/``, and carries no pytest marker -- the default gate
# (`pytest py_tests/`) collects it together with the rest of the suite.

REPO = Path(os.environ.get("TRAJDL_REPO_ROOT") or Path(__file__).resolve().parents[2])

# ---------------------------------------------------------------------------
# Ratchet allowlists: repo-root-relative POSIX paths of files that currently
# still contain CJK on the scanned surface.  Only removable, never addable —
# the stale-entry assertion below fails if an entry no longer has CJK.
# ---------------------------------------------------------------------------

DOCS_ALLOWLIST: set[str] = set()
# GENERATED: initial content from scan_docs_violations(REPO) at BASE 84b0f5a.
# 0.2.0 English public-surface migration (task 9, batches 6-9) removed every entry;
# batch 9 retired the final 11 files (advanced/data/examples/references).  This
# ratchet stays empty permanently -- the stale/overflow assertions below are the CI teeth.

PY_ALLOWLIST: set[str] = set()
# GENERATED: initial content from scan_py_docstring_violations(REPO) at BASE 84b0f5a.
# 0.2.0 English public-surface migration (task 5, batches A-D) removed every entry;
# batch D retired the final 30 files (grid/loss/utils + scripts/**).  This ratchet
# stays empty permanently -- the stale/overflow assertions below are the CI teeth.

RUST_ALLOWLIST: set[str] = set()
# GENERATED: initial content from scan_rs_doc_violations(REPO) plus the
# trajdl_rust.pyi whole-file scan at BASE 84b0f5a.
# 0.2.0 English public-surface migration (task 10) removed every entry: all src/**/*.rs
# `///` doc comments and the regenerated trajdl_rust.pyi stub are English. This ratchet
# stays empty permanently -- the stale/overflow assertions below are the CI teeth.

PY_STR_ALLOWLIST: set[str] = set()
# CJK string constants have NO allowlist at all (stricter than the other ratchets):
# the batch-C behavior-surface retirement removed all 100 CJK runtime strings across
# 30 files (census at BASE 7283cbb), so scan_py_string_const_violations(REPO) must be
# empty from day one and stay empty forever -- any new CJK raise/warning/log/help
# string fails test_python_string_constants_no_cjk without ceremony.

# CJK code-point ranges scanned (documented, one source of truth):
#   U+4E00..U+9FFF    CJK Unified Ideographs
#   U+3400..U+4DBF    CJK Unified Ideographs Extension A
#   U+F900..U+FAFF    CJK Compatibility Ideographs
#   U+3000..U+303F    CJK Symbols and Punctuation (includes U+3000 ideographic
#                     space and U+3001..U+303F punctuation; the middle dot
#                     U+00B7 and plain ASCII are deliberately NOT covered)
#   U+FF00..U+FFEF    Halfwidth and Fullwidth Forms (fullwidth digits,
#                     letters, punctuation, ideographic replacement char, etc.)
CJK_RANGES = (
    (0x4E00, 0x9FFF),
    (0x3400, 0x4DBF),
    (0xF900, 0xFAFF),
    (0x3000, 0x303F),
    (0xFF00, 0xFFEF),
)


def cjk_lines(text: str) -> list[int]:
    """1-based line numbers of ``text`` containing at least one CJK character.

    A line counts if any of its characters falls into one of ``CJK_RANGES``
    (see above).  Plain ASCII (including the ASCII middle dot ``·`` U+00B7)
    is not CJK.
    """
    out = []
    for lineno, line in enumerate(text.splitlines(), start=1):
        for ch in line:
            cp = ord(ch)
            if any(lo <= cp <= hi for lo, hi in CJK_RANGES):
                out.append(lineno)
                break
    return out


def _rel(root: Path, path: Path) -> str:
    return path.relative_to(root).as_posix()


def _iter_md(root: Path) -> list[Path]:
    """docs/**/*.md excluding docs/_build/**, plus root README.md."""
    docs_dir = root / "docs"
    files = [
        p
        for p in sorted(docs_dir.rglob("*.md"))
        if "_build" not in p.relative_to(root).parts
    ]
    for name in ("README.md",):
        p = root / name
        if p.is_file():
            files.append(p)
    return files


def scan_docs_violations(root: Path) -> dict[str, list[int]]:
    """CJK line numbers per public-markdown file (repo-root-relative keys)."""
    out: dict[str, list[int]] = {}
    for path in _iter_md(root):
        lines = cjk_lines(path.read_text(encoding="utf-8", errors="replace"))
        if lines:
            out[_rel(root, path)] = lines
    return out


_DOCSTRING_NODES = (
    ast.Module,
    ast.ClassDef,
    ast.FunctionDef,
    ast.AsyncFunctionDef,
)


def scan_py_docstring_violations(root: Path) -> dict[str, list[int]]:
    """CJK line numbers inside docstrings of python/trajdl + scripts .py files.

    Only ast.get_docstring over Module/ClassDef/FunctionDef/AsyncFunctionDef
    is scanned; comments and non-docstring code are never considered.
    """
    out: dict[str, list[int]] = {}
    dirs = [root / "python" / "trajdl", root / "scripts"]
    for d in dirs:
        for path in sorted(d.rglob("*.py")):
            lines = cjk_lines_in_docstrings(path)
            if lines:
                out[_rel(root, path)] = lines
    return out


def cjk_lines_in_docstrings(path: Path) -> list[int]:
    """CJK line numbers within the docstrings of a Python source file.

    A docstring is the first body statement of a Module/ClassDef/FunctionDef/
    AsyncFunctionDef that is a string literal (same definition as
    ``ast.get_docstring``); the scan covers the physical source lines of the
    string literal itself (its ``lineno``..``end_lineno``), so mapping onto
    file lines is exact for any quoting style.
    """
    try:
        source = path.read_text(encoding="utf-8", errors="replace")
        tree = ast.parse(source, filename=str(path))
    except SyntaxError:
        return []
    lines = source.splitlines()
    found: set[int] = set()
    for node in (tree, *list(ast.walk(tree))):
        if not isinstance(node, _DOCSTRING_NODES) or not node.body:
            continue
        if ast.get_docstring(node) is None:
            continue
        first = node.body[0]
        start = first.lineno
        end = first.end_lineno
        if not start or not end:
            continue
        doc_text = "\n".join(lines[start - 1 : end])
        found.update(start + off - 1 for off in cjk_lines(doc_text))
    return sorted(found)


def cjk_lines_in_string_constants(path: Path) -> list[int]:
    """CJK line numbers inside non-docstring string constants of one .py file.

    Every ``ast.Constant`` str node is scanned except the docstring literal
    itself (same docstring definition as ``ast.get_docstring``), so runtime
    messages — raise / warnings / logging / print / argparse help, including
    the literal segments of f-strings — are all in scope.  Comments never
    reach the AST and are out of scope by construction.  A node reports its
    ``lineno`` (start line of the literal).
    """
    try:
        source = path.read_text(encoding="utf-8", errors="replace")
        tree = ast.parse(source, filename=str(path))
    except SyntaxError:
        return []
    doc_const_ids = set()
    for node in (tree, *list(ast.walk(tree))):
        if not isinstance(node, _DOCSTRING_NODES) or not node.body:
            continue
        if ast.get_docstring(node) is None:
            continue
        first = node.body[0]
        if isinstance(first, ast.Expr) and isinstance(first.value, ast.Constant):
            doc_const_ids.add(id(first.value))
    found: set[int] = set()
    for node in ast.walk(tree):
        if (
            isinstance(node, ast.Constant)
            and isinstance(node.value, str)
            and id(node) not in doc_const_ids
            and cjk_lines(node.value)
        ):
            found.add(node.lineno)
    return sorted(found)


def scan_py_string_const_violations(root: Path) -> dict[str, list[int]]:
    """CJK line numbers per file for non-docstring string constants.

    Scans the same directories as the docstring scan
    (``python/trajdl`` + ``scripts``); docstrings are excluded here because
    ``scan_py_docstring_violations`` already covers them (no double-flagging).
    """
    out: dict[str, list[int]] = {}
    dirs = [root / "python" / "trajdl", root / "scripts"]
    for d in dirs:
        for path in sorted(d.rglob("*.py")):
            lines = cjk_lines_in_string_constants(path)
            if lines:
                out[_rel(root, path)] = lines
    return out


def scan_rs_doc_violations(root: Path) -> dict[str, list[int]]:
    """CJK line numbers on ``///`` doc-comment lines in src/**/*.rs.

    Only lines whose stripped form starts with ``///`` are considered
    (inner ``//!`` comments are out of scope per the plan wording).
    """
    out: dict[str, list[int]] = {}
    src_dir = root / "src"
    if not src_dir.is_dir():
        return out
    for path in sorted(src_dir.rglob("*.rs")):
        lines = []
        for lineno, line in enumerate(
            path.read_text(encoding="utf-8", errors="replace").splitlines(),
            start=1,
        ):
            if line.lstrip().startswith("///") and any(
                any(lo <= ord(ch) <= hi for lo, hi in CJK_RANGES) for ch in line
            ):
                lines.append(lineno)
        if lines:
            out[_rel(root, path)] = lines
    return out


def _scan_pyi(root: Path) -> dict[str, list[int]]:
    """Whole-file CJK scan of python/trajdl/trajdl_rust.pyi (single entry)."""
    path = root / "python" / "trajdl" / "trajdl_rust.pyi"
    if not path.is_file():
        return {}
    lines = cjk_lines(path.read_text(encoding="utf-8", errors="replace"))
    return {_rel(root, path): lines} if lines else {}


# ---------------------------------------------------------------------------
# Teeth: synthetic trees must be detected by the exact same scan functions.
# ---------------------------------------------------------------------------


def test_teeth_docs_detects_cjk_markdown(tmp_path):
    (tmp_path / "docs").mkdir()
    md = tmp_path / "docs" / "a.md"
    md.write_text("# Clean English doc\n\n这是中文内容\n", encoding="utf-8")
    (tmp_path / "README.md").write_text("clean\n", encoding="utf-8")
    violations = scan_docs_violations(tmp_path)
    assert violations == {"docs/a.md": [3]}


def test_teeth_docs_ignores_build_dir(tmp_path):
    (tmp_path / "docs" / "_build" / "html").mkdir(parents=True)
    (tmp_path / "docs" / "_build" / "html" / "a.html.md").write_text(
        "中文\n", encoding="utf-8"
    )
    (tmp_path / "docs" / "ok.md").write_text("clean\n", encoding="utf-8")
    assert scan_docs_violations(tmp_path) == {}


def test_teeth_docs_ascii_only_clean(tmp_path):
    (tmp_path / "README.md").write_text(
        "ASCII with middle dot \u00b7 and en dash \u2013 only\n", encoding="utf-8"
    )
    assert scan_docs_violations(tmp_path) == {}


def test_teeth_py_detects_cjk_in_docstring_only(tmp_path):
    (tmp_path / "python" / "trajdl").mkdir(parents=True)
    (tmp_path / "scripts").mkdir()
    (tmp_path / "python" / "trajdl" / "mod.py").write_text(
        '"""Module doc with 中文 inside.\n\nMore lines.\n"""\n'
        "x = 1  # inline comment 中文 must NOT trigger\n",
        encoding="utf-8",
    )
    (tmp_path / "python" / "trajdl" / "comment_only.py").write_text(
        "# 仅注释中文：行内注释与纯注释文件均不扫描\n" "VALUE = 42\n",
        encoding="utf-8",
    )
    violations = scan_py_docstring_violations(tmp_path)
    assert set(violations) == {"python/trajdl/mod.py"}
    # Only the docstring line (line 1), not the inline-comment line (line 5).
    assert violations["python/trajdl/mod.py"] == [1]


def test_teeth_py_fullwidth_punctuation_triggers(tmp_path):
    (tmp_path / "python" / "trajdl").mkdir(parents=True)
    (tmp_path / "python" / "trajdl" / "mod.py").write_text(
        '"""Docstring with fullwidth punctuation\uff0c and ideographic space\u3000.\n"""\n',
        encoding="utf-8",
    )
    violations = scan_py_docstring_violations(tmp_path)
    assert violations == {"python/trajdl/mod.py": [1]}


def test_teeth_py_strings_detects_cjk_raise_message(tmp_path):
    """CJK in a raise message is caught; comment and docstring are not."""
    (tmp_path / "python" / "trajdl").mkdir(parents=True)
    (tmp_path / "scripts").mkdir()
    (tmp_path / "python" / "trajdl" / "mod.py").write_text(
        '"""Module docstring with 中文 (owned by the docstring scan).\n"""\n'
        "\n"
        "def f(x):\n"
        "    # 注释中文 must NOT trigger\n"
        '    raise ValueError(f"输入非法: {x}")\n',
        encoding="utf-8",
    )
    violations = scan_py_string_const_violations(tmp_path)
    # Only the f-string literal segment inside the raise (line 6).  The
    # docstring (line 1) is never double-flagged here — it stays owned by
    # scan_py_docstring_violations, which flags exactly that line:
    assert violations == {"python/trajdl/mod.py": [6]}
    assert scan_py_docstring_violations(tmp_path) == {"python/trajdl/mod.py": [1]}


def test_teeth_py_strings_english_and_comments_clean(tmp_path):
    (tmp_path / "python" / "trajdl").mkdir(parents=True)
    (tmp_path / "scripts").mkdir()
    (tmp_path / "scripts" / "ok.py").write_text(
        "import argparse\n"
        "# 行内注释中文不扫描（repo policy）\n"
        'p = argparse.ArgumentParser(description="English help")\n'
        'p.add_argument("--x", help="English only")\n'
        'print(f"plain english {p} literal")\n',
        encoding="utf-8",
    )
    assert scan_py_string_const_violations(tmp_path) == {}


def test_teeth_rs_detects_slash_doc_cjk(tmp_path):
    (tmp_path / "src").mkdir()
    (tmp_path / "src" / "lib.rs").write_text(
        "//! inner doc comment 中文 — out of scope\n"
        "/// public doc comment 中文 — in scope\n"
        "pub fn f() {}\n",
        encoding="utf-8",
    )
    violations = scan_rs_doc_violations(tmp_path)
    assert violations == {"src/lib.rs": [2]}


def test_teeth_rs_inner_comment_only_does_not_trigger(tmp_path):
    (tmp_path / "src").mkdir()
    (tmp_path / "src" / "lib.rs").write_text(
        "//! 仅内部文档注释中文\n" "pub fn f() {}\n",
        encoding="utf-8",
    )
    # `//!`-only CJK file: not a violation under the `///`-only scope.
    assert scan_rs_doc_violations(tmp_path) == {}


def test_teeth_pyi_whole_file(tmp_path):
    (tmp_path / "python" / "trajdl").mkdir(parents=True)
    pyi = tmp_path / "python" / "trajdl" / "trajdl_rust.pyi"
    pyi.write_text('"""Stub docstring with 中文.\n"""\n', encoding="utf-8")
    assert _scan_pyi(tmp_path) == {"python/trajdl/trajdl_rust.pyi": [1]}


def test_cjk_lines_ranges():
    assert cjk_lines("clean\n中文\n") == [2]
    assert cjk_lines("extA\u3400 compat\uf900 punct\u3001 full\uff01\n") == [1]
    assert cjk_lines("ascii only \u00b7 dot\n") == []
    assert cjk_lines("") == []
    assert cjk_lines("a\nb\n") == []


# ---------------------------------------------------------------------------
# Real-repo guards: zero violations modulo the ratchet allowlists, and no
# stale allowlist entries (every entry must still contain CJK today).
# ---------------------------------------------------------------------------


def _check_ratchet(label, scan, allowlist, extra_scans=()):
    violations = scan
    for extra in extra_scans:
        violations = {**violations, **extra}
    unlisted = {
        path: lines for path, lines in violations.items() if path not in allowlist
    }
    assert not unlisted, (
        f"{label}: NEW CJK outside the allowlist — translate these files; "
        f"the ratchet never grows:\n"
        + "\n".join(
            f"  {path}: lines {lines[:8]}{'…' if len(lines) > 8 else ''}"
            for path, lines in sorted(unlisted.items())
        )
    )
    stale = {path for path in allowlist if path not in violations}
    assert not stale, (
        f"{label}: stale allowlist entries (no CJK remains — the file was "
        "translated; shrink the allowlist, 只减不增):\n"
        + "\n".join(f"  {path}" for path in sorted(stale))
    )


def test_docs_surface_cjk_guard():
    """docs/**/*.md (+ root README.md): ratchet-English."""
    _check_ratchet("docs", scan_docs_violations(REPO), DOCS_ALLOWLIST)


def test_python_docstring_cjk_guard():
    """python/trajdl + scripts docstrings: ratchet-English (comments exempt)."""
    _check_ratchet(
        "python docstrings", scan_py_docstring_violations(REPO), PY_ALLOWLIST
    )


def test_python_string_constants_no_cjk():
    """python/trajdl + scripts runtime strings: zero CJK, allowlist-free.

    Fifth scan (behavior surface): every non-docstring string constant that
    can reach a user (raise / warning / logging / print / argparse help) must
    be English.  Inline ``#`` comments stay Chinese permanently and never
    enter the AST, so they cannot trip this guard.
    """
    _check_ratchet(
        "python string constants",
        scan_py_string_const_violations(REPO),
        PY_STR_ALLOWLIST,
    )


def test_rust_surface_cjk_guard():
    """src/**/*.rs `///` doc lines + trajdl_rust.pyi: ratchet-English."""
    _check_ratchet(
        "rust surface",
        scan_rs_doc_violations(REPO),
        RUST_ALLOWLIST,
        extra_scans=(_scan_pyi(REPO),),
    )


# ---------------------------------------------------------------------------
# Permanent public-surface guard (0.2.0 open-source hygiene, batch F):
# banned platform / network-restriction / private-repo tokens must never
# appear on the public surface.  The public surface is EVERY git-tracked text
# file outside ``dev/`` (the owner working zone).  This file participates in
# its own scan: its prose is kept token-free by construction (see the
# split-pattern immunity teeth), so no self-exclusion is needed.
#
# Token note: every forbidden literal below is assembled by string
# concatenation so that this guard file never contains a matchable token and
# can never trip itself or any sibling scan (see the split-pattern immunity
# teeth).  The AGENTS-doc pattern carries a negative lookbehind for "dev/":
# pointing at the owner doc via its dev-zone path is policy-allowed,
# presenting it as a root-level public document is not.
# ---------------------------------------------------------------------------


# name -> compiled pattern; names are neutral so they carry no token either.
_PUBLIC_BANNED: dict[str, re.Pattern] = {
    # cloud batch-job platform product name (bare word, prefixed words like
    # <jobid>-style task ids and platform-prefixed script names, any case)
    "batch-platform": re.compile(r"\b" + "dl" + "c" + r"\w*", re.IGNORECASE),
    "batch-platform-b": re.compile(r"\b" + "P" + "AI" + r"\b", re.IGNORECASE),
    # private source-code anchor repository name
    "anchor-repo": re.compile("trajdl" + r"[-_]baselines", re.IGNORECASE),
    # network-restriction wording (EN + ZH) and internal hosts
    "net-en": re.compile("in" + "tranet", re.IGNORECASE),
    "net-en2": re.compile("internal" + r"[- ]" + "network", re.IGNORECASE),
    "net-zh": re.compile("\u5185" + "\u7f51"),
    "host-a": re.compile("alibaba" + r"-inc", re.IGNORECASE),
    "host-b": re.compile("tbs" + "ite", re.IGNORECASE),
    "host-c": re.compile("data" + "bay", re.IGNORECASE),
    # personal dev-machine paths and identity
    "mount": re.compile(r"/mn" + "t/"),
    "cluster": re.compile("cn" + "lm", re.IGNORECASE),
    "personal": re.compile("men" + "gxian", re.IGNORECASE),
    # root-level contributor doc (moved into the dev zone; dev/-qualified
    # references stay allowed)
    "agents-root": re.compile(r"(?<!dev/)" + "AGENTS" + r"\.md"),
}


def _filter_public(lines: list[str]) -> list[str]:
    """Inventory filter (pure): git ls-files output minus the dev-zone owner area."""
    return [line for line in lines if line and not line.startswith("dev/")]


def _public_surface_files(root: Path) -> list[str]:
    """Git-tracked repo-relative paths under ``root`` outside ``dev/``."""
    proc = subprocess.run(
        ["git", "-C", str(root), "ls-files"],
        capture_output=True,
        text=True,
        check=False,
    )
    if proc.returncode != 0:
        pytest.fail(
            f"git ls-files failed in {root}: a zero-tolerance guard must not "
            f"silently self-disable — {proc.stderr.strip()}"
        )
    return _filter_public(proc.stdout.splitlines())


def scan_public_surface_violations(
    root: Path, files: list[Path] | None = None
) -> dict[str, list[tuple[int, str]]]:
    """Return {relpath: [(lineno, token-name)]} for banned tokens.

    Binary files (undecodable as UTF-8) are skipped: a byte blob that merely
    contains the token bytes is not a text mention.
    """
    if files is None:
        files = [root / line for line in _public_surface_files(root)]
    out: dict[str, list[tuple[int, str]]] = {}
    for path in files:
        path = Path(path)
        rel = _rel(root, path)
        if not path.is_file():
            continue  # deleted-from-index strays: nothing to scan
        try:
            text = path.read_text(encoding="utf-8")
        except (UnicodeDecodeError, OSError):
            continue  # binary or unreadable: not a text surface
        hits: list[tuple[int, str]] = []
        for lineno, line in enumerate(text.splitlines(), start=1):
            for name, pattern in _PUBLIC_BANNED.items():
                if pattern.search(line):
                    hits.append((lineno, name))
        if hits:
            out[rel] = hits
    return out


def test_public_surface_no_internal_references():
    """No platform / network-restriction / private-repo token outside dev/.

    Permanent gate (not a ratchet — a zero-tolerance floor): the open-source
    release must not mention the internal batch-job platform, the private
    source-anchor repo, restricted-network hosts/wording, or personal machine
    paths anywhere on the public surface.  Evidence displaced from public
    docs lives in the dev zone (the benchmark-evidence ledger there).
    """
    violations = scan_public_surface_violations(REPO)
    detail = "\n".join(
        f"  {path}:{lineno} [{name}]"
        for path, hits in sorted(violations.items())
        for lineno, name in hits
    )
    assert not violations, (
        "public surface contains internal references (move them under dev/ "
        "or reword neutrally):\n" + detail
    )


# Teeth for the public-surface guard ---------------------------------------


def test_teeth_public_surface_detects_synthetic(tmp_path):
    (tmp_path / "docs").mkdir()
    (tmp_path / "docs" / "a.md").write_text(
        "submitted via the " + "DL" + "C platform\n", encoding="utf-8"
    )
    pkg = tmp_path / "python"
    pkg.mkdir()
    (pkg / "b.py").write_text('X = "TrajDL-' + 'Baselines/x"\n', encoding="utf-8")
    (tmp_path / "c.md").write_text("hosts: tbs" + "ite mirror\n", encoding="utf-8")
    files = [tmp_path / "docs/a.md", tmp_path / "python/b.py", tmp_path / "c.md"]
    violations = scan_public_surface_violations(tmp_path, files=files)
    assert set(violations) == {"docs/a.md", "python/b.py", "c.md"}
    assert violations["docs/a.md"] == [(1, "batch-platform")]
    assert violations["python/b.py"] == [(1, "anchor-repo")]
    assert violations["c.md"] == [(1, "host-b")]


def test_teeth_public_surface_split_patterns_are_self_immune():
    """This guard file itself must contain zero matchable tokens."""
    violations = scan_public_surface_violations(REPO, files=[Path(__file__)])
    assert violations == {}, f"guard file self-matched: {violations}"


def test_teeth_public_surface_ignores_dev_zone(tmp_path):
    (tmp_path / "dev").mkdir()
    (tmp_path / "dev" / "x.md").write_text(
        "DL"
        + "C / trajdl-"
        + "baselines / \u5185\u7f51 evidence stays in the dev zone\n",
        encoding="utf-8",
    )
    assert _filter_public(["dev" + "/x.md", "docs/a.md"]) == ["docs/a.md"]
    # the repo-root guard test only ever feeds the scan the git inventory,
    # which _filter_public keeps dev-free, so dev-zone evidence never trips it.
    assert scan_public_surface_violations(tmp_path, files=[]) == {}


def test_teeth_public_surface_skips_binary(tmp_path):
    blob = tmp_path / "img.bin"
    blob.write_bytes(b"\x00\xff" + b"DL" + b"C-not-text-\xc3\x28")
    assert scan_public_surface_violations(tmp_path, files=[blob]) == {}


# ---------------------------------------------------------------------------
# Permanent dev-zone-pointer guard (0.2.0 open-source hygiene, batch G3):
# the shipped documentation surface (git-tracked docs/, scripts/, README.md,
# CHANGELOG.md — everything a release reader sees) must never point at the
# contributor-zone owner area or at content the release does not carry.  A
# reader of
# the release cannot open those paths, so every such pointer is a dangling
# pointer; the honest forms are inline facts or neutral rewordings.
#
# Scope decision (revised at batch-G fix time): the sdist ships ``python/``
# and ``src/`` and both packaging manifests, so pyproject.toml, Cargo.toml
# and every python/ + src/ text file join the scanned surface (separate
# zero-tolerance test below; the G3-era exclusion was retired together with
# the last shipped-surface pointers).  py_tests/ stays excluded — contributor
# gate tests legitimately name the gates they invoke.
#
# Split-pattern immunity follows the batch-F precedent above: every banned
# literal below is assembled by string concatenation / escape splitting so a
# scanner reading this file sees no matchable literal.
# ---------------------------------------------------------------------------

DEV_POINTER = re.compile(r"dev/" + r"\s?(?P<word>[a-zA-Z][\w\-]*)")
# Character classes that legitimately follow a POSIX device prefix "/dev/"
# (shell redirections like 2>/" + "/dev/null, shared-memory paths).  A relative
# path that merely ends in a contributor-zone segment is NOT a device.
DEVICE_WORDS = frozenset(
    "null shm zero urandom random stdin stdout stderr fd core tty pts full".split()
)
DANGLING_POINTER_PATTERNS: dict[str, re.Pattern] = {
    # English "the release does not carry it" pointer family
    "not-shipped": re.compile("not" + r"\s+shipped"),
    "not-distributed": re.compile("not" + r"\s+distributed"),
    "internal-ledger": re.compile("internal" + r"\s+(?:run\s+)?ledger", re.IGNORECASE),
    # Chinese twin of the same family, allowed because scripts/** READMEs stay
    # Chinese (repo policy); assembled from code points to stay self-immune.
    "zh-not-distributed": re.compile(
        "\u4e0d" + "\u968f" + "\u5f00" + "\u6e90" + "\u5206" + "\u53d1"
    ),
}

# Repo zones whose git-tracked text files a release reader sees.
_PUBLIC_DOC_ZONES = ("docs/", "scripts/", "README.md", "CHANGELOG.md")
# Shipped code surface (batch-G fix): the sdist ships python/ + src/ and the
# two packaging manifests, so their comments must carry no dangling pointers.
_SHIPPED_CODE_ZONES = ("python/", "src/")
_SHIPPED_CODE_FILES = ("pyproject.toml", "Cargo.toml")


def _filter_reader_surface(lines: list[str]) -> list[str]:
    """Inventory filter (pure): keep the reader-facing shipped-doc zones."""
    return [line for line in lines if line and line.startswith(_PUBLIC_DOC_ZONES)]


def _filter_shipped_code_surface(lines: list[str]) -> list[str]:
    """Inventory filter (pure): keep the sdist-shipped code/packaging surface."""
    return [
        line
        for line in lines
        if line
        and (line.startswith(_SHIPPED_CODE_ZONES) or line in _SHIPPED_CODE_FILES)
    ]


def _git_tracked_files(root: Path) -> list[str]:
    """Git-tracked repo-relative paths under ``root`` (fail-closed on git errors)."""
    proc = subprocess.run(
        ["git", "-C", str(root), "ls-files"],
        capture_output=True,
        text=True,
        check=False,
    )
    if proc.returncode != 0:
        pytest.fail(
            f"git ls-files failed in {root}: a zero-tolerance guard must not "
            f"silently self-disable — {proc.stderr.strip()}"
        )
    return proc.stdout.splitlines()


def _reader_surface_files(root: Path) -> list[str]:
    """Git-tracked reader-surface paths under ``root``."""
    return _filter_reader_surface(_git_tracked_files(root))


def scan_reader_surface_pointers(
    root: Path, files: list[str] | None = None
) -> dict[str, list[tuple[int, str]]]:
    """Return {relpath: [(lineno, token-name)]} for dev-zone / dangling pointers.

    Binary files (undecodable as UTF-8) are skipped, same convention as
    ``scan_public_surface_violations``.
    """
    if files is None:
        files = _reader_surface_files(root)
    out: dict[str, list[tuple[int, str]]] = {}
    for rel in files:
        path = root / rel
        if not path.is_file():
            continue  # deleted-from-index strays: nothing to scan
        try:
            text = path.read_text(encoding="utf-8")
        except (UnicodeDecodeError, OSError):
            continue  # binary or unreadable: not a text surface
        hits: list[tuple[int, str]] = []
        for lineno, line in enumerate(text.splitlines(), start=1):
            for m in DEV_POINTER.finditer(line):
                start = m.start()
                preceded_by_slash = start > 0 and line[start - 1] == "/"
                if preceded_by_slash and m.group("word") in DEVICE_WORDS:
                    continue  # POSIX device path, not a dev-zone pointer
                hits.append((lineno, "dev-zone-path"))
            for name, pattern in DANGLING_POINTER_PATTERNS.items():
                if pattern.search(line):
                    hits.append((lineno, name))
        if hits:
            out[rel] = hits
    return out


def test_public_docs_no_dev_zone_pointers():
    """Shipped docs/scripts/README/CHANGELOG carry zero dev-zone pointers.

    Permanent gate (zero tolerance, empty allowlist): no contributor-zone path
    reference and no not-shipped / not-distributed / internal-ledger
    dangling-pointer wording on the surface that ships with
    the release; evidence that cannot ship is reworded to an inline fact or
    a neutral contributor-layer mention.
    """
    violations = scan_reader_surface_pointers(REPO)
    detail = "\n".join(
        f"  {path}:{lineno} [{name}]"
        for path, hits in sorted(violations.items())
        for lineno, name in hits
    )
    assert not violations, (
        "reader-facing surface points at content the release does not ship "
        "(inline the fact or reword neutrally; move evidence under dev/):\n" + detail
    )


def test_shipped_code_no_dev_zone_pointers():
    """python/ + src/ + pyproject.toml + Cargo.toml carry zero dev-zone pointers.

    Permanent gate (zero tolerance, empty allowlist; batch-G fix): the sdist
    ships the python/ and src/ trees plus both packaging manifests, so their
    comments share the reader-surface rule — no contributor-zone path
    reference and no not-shipped / not-distributed / internal-ledger wording.
    Provenance notes are reworded to neutral self-contained facts (author-side
    parity gate, integration record, contract decision).
    """
    violations = scan_reader_surface_pointers(
        REPO, files=_filter_shipped_code_surface(_git_tracked_files(REPO))
    )
    detail = "\n".join(
        f"  {path}:{lineno} [{name}]"
        for path, hits in sorted(violations.items())
        for lineno, name in hits
    )
    assert not violations, (
        "shipped code surface points at content the release does not ship "
        "(reword to a neutral self-contained provenance fact):\n" + detail
    )


# Teeth for the dev-zone-pointer guard ---------------------------------------


def test_teeth_dev_pointer_detects_planted_pointers(tmp_path):
    (tmp_path / "docs").mkdir()
    (tmp_path / "docs" / "x.md").write_text(
        "evidence in " + "dev" + "/docs/x.md\n"
        "the ledger: internal run " + "ledger\n"
        "the upstream assets are not " + "distributed via this project's hub\n",
        encoding="utf-8",
    )
    (tmp_path / "scripts").mkdir()
    (tmp_path / "scripts" / "a.sh").write_text(
        "# 证据在" + "\u4e0d\u968f\u5f00\u6e90\u5206\u53d1" + "的锚点仓\n",
        encoding="utf-8",
    )
    (tmp_path / "CHANGELOG.md").write_text(
        "kept under not " + "shipped with the distribution\n", encoding="utf-8"
    )
    files = ["docs/x.md", "scripts/a.sh", "CHANGELOG.md"]
    violations = scan_reader_surface_pointers(tmp_path, files=files)
    assert violations == {
        "docs/x.md": [
            (1, "dev-zone-path"),
            (2, "internal-ledger"),
            (3, "not-distributed"),
        ],
        "scripts/a.sh": [(1, "zh-not-distributed")],
        "CHANGELOG.md": [(1, "not-shipped")],
    }


def test_teeth_dev_pointer_shipped_code_surface(tmp_path):
    """The sdist code surface (python/ + src/ + manifests) shares the pointer rule."""
    assert _filter_shipped_code_surface(
        [
            "dev" + "/docs/x.md",
            "docs/a.md",
            "py_tests/d.py",
            "python/trajdl/m.py",
            "src/lib.rs",
            "pyproject.toml",
            "Cargo.toml",
            "README.md",
        ]
    ) == ["python/trajdl/m.py", "src/lib.rs", "pyproject.toml", "Cargo.toml"]
    (tmp_path / "python").mkdir()
    (tmp_path / "python" / "m.py").write_text(
        "# see " + "dev" + "/docs/standard/contract.md for the analysis\n",
        encoding="utf-8",
    )
    (tmp_path / "src").mkdir()
    (tmp_path / "src" / "lib.rs").write_text(
        "//! the reference copy is not " + "distributed with the release\n"
        "pub fn f() {}\n",
        encoding="utf-8",
    )
    (tmp_path / "pyproject.toml").write_text(
        "# rebuilt by a script (under " + "dev" + "/, not " + "shipped)\n",
        encoding="utf-8",
    )
    violations = scan_reader_surface_pointers(
        tmp_path,
        files=_filter_shipped_code_surface(
            ["python/m.py", "src/lib.rs", "pyproject.toml", "docs/a.md"]
        ),
    )
    assert violations == {
        "python/m.py": [(1, "dev-zone-path")],
        "src/lib.rs": [(1, "not-distributed")],
        "pyproject.toml": [(1, "not-shipped")],
    }


def test_teeth_dev_pointer_ignores_dev_zone_and_devices(tmp_path):
    # dev-zone files are excluded by the inventory filter …
    assert _filter_reader_surface(
        [
            "dev" + "/docs/x.md",
            "dev" + "/scripts/y.sh",
            "docs/a.md",
            "scripts/b.sh",
            "README.md",
            "CHANGELOG.md",
            "python/c.py",
            "py_tests/d.py",
        ]
    ) == ["docs/a.md", "scripts/b.sh", "README.md", "CHANGELOG.md"]
    # … and POSIX device paths never match, while relative dev-zone paths do.
    (tmp_path / "docs").mkdir()
    (tmp_path / "docs" / "ok.md").write_text(
        "run with 2>" + "/dev/null; shm path " + "/dev/shm is fine\n",
        encoding="utf-8",
    )
    (tmp_path / "docs" / "bad.md").write_text(
        "see ../../.." + "/dev" + "/docs/standard/contract.md\n", encoding="utf-8"
    )
    violations = scan_reader_surface_pointers(
        tmp_path, files=["docs/ok.md", "docs/bad.md"]
    )
    assert violations == {"docs/bad.md": [(1, "dev-zone-path")]}


def test_teeth_dev_pointer_split_patterns_are_self_immune():
    """This guard file itself must contain no matchable pointer literal."""
    violations = scan_reader_surface_pointers(REPO, files=[_rel(REPO, Path(__file__))])
    assert violations == {}, f"guard file self-matched: {violations}"


# ---------------------------------------------------------------------------
# Permanent package-source guard (openstrip L2 remediation): ``python/`` and
# ``src/`` ship inside the wheel and sdist, so their sources must never point
# at contributor-zone objects — the internal SDD/design workspace, the dev
# docs/scripts zones, the internal hosting domain, or personal mount paths.
# A released package cannot retract its docstrings after publish, so this is a
# zero-tolerance floor over EVERY git-tracked text file under those two trees
# (docstrings, comments, code — anything a byte of the wheel ships).
#
# Split-pattern immunity follows the batch-F/G precedent: every banned literal
# below is assembled by string concatenation so this guard file contains no
# matchable token (see the self-immunity teeth).
# ---------------------------------------------------------------------------

PACKAGE_BANNED_PATTERNS: dict[str, re.Pattern] = {
    # internal SDD/design workspace directory name
    "sdd-workspace": re.compile("super" + "powers", re.IGNORECASE),
    # contributor-zone documentation directory
    "dev-docs": re.compile("dev" + r"/docs"),
    # contributor-zone tooling directory
    "dev-scripts": re.compile("dev" + r"/scripts"),
    # internal hosting domain
    "corp-host": re.compile("alibaba" + r"-inc", re.IGNORECASE),
    # personal dev-machine mount prefix
    "mount-path": re.compile(r"/mn" + "t/"),
    # contributor-zone scan-backlog ledger id (an internal findings register
    # the release never carries; a bare citation of it is a dangling pointer)
    "scan-backlog": re.compile("ws1" + "-scan" + "-findings", re.IGNORECASE),
}


def _filter_package_surface(lines: list[str]) -> list[str]:
    """Inventory filter (pure): keep the git-tracked python/ + src/ surface."""
    return [line for line in lines if line and line.startswith(("python/", "src/"))]


def scan_package_source_violations(
    root: Path, files: list[str] | None = None
) -> dict[str, list[tuple[int, str]]]:
    """Return {relpath: [(lineno, token-name)]} for banned package tokens.

    files=None scans every git-tracked text file under python/ and src/
    (fail-closed via ``_git_tracked_files``).  Binary files (undecodable as
    UTF-8) are skipped, same convention as ``scan_public_surface_violations``.
    """
    if files is None:
        files = _filter_package_surface(_git_tracked_files(root))
    out: dict[str, list[tuple[int, str]]] = {}
    for rel in files:
        path = root / rel
        if not path.is_file():
            continue  # deleted-from-index strays: nothing to scan
        try:
            text = path.read_text(encoding="utf-8")
        except (UnicodeDecodeError, OSError):
            continue  # binary or unreadable: not a text surface
        hits: list[tuple[int, str]] = []
        for lineno, line in enumerate(text.splitlines(), start=1):
            for name, pattern in PACKAGE_BANNED_PATTERNS.items():
                if pattern.search(line):
                    hits.append((lineno, name))
        if hits:
            out[rel] = hits
    return out


def test_package_sources_no_dangling_internal_pointers():
    """python/ + src/ carry zero contributor-zone tokens (permanent gate).

    Zero tolerance, empty allowlist: shipped package sources must never
    reference the internal SDD/design workspace, the dev docs/scripts zones,
    the internal hosting domain, or personal mount paths — every such pointer
    dangles for a wheel user, so the honest forms are inline facts or neutral
    rewordings (Principle A: state the convention's substance, or drop the
    pointer sentence).
    """
    violations = scan_package_source_violations(REPO)
    detail = "\n".join(
        f"  {path}:{lineno} [{name}]"
        for path, hits in sorted(violations.items())
        for lineno, name in hits
    )
    assert not violations, (
        "package sources point at contributor-zone objects the release does "
        "not ship (state the convention inline or drop the pointer):\n" + detail
    )


def test_teeth_package_surface_detects_planted_and_stays_self_immune(tmp_path):
    """Teeth for the package-source guard: planted tokens in a temp copy must
    fire, non-package zones must be filtered out, and this guard file itself
    must contain no matchable token.
    """
    assert _filter_package_surface(
        [
            "dev" + "/docs/x.md",
            "docs/a.md",
            "py_tests/t.py",
            "README.md",
            "python/trajdl/m.py",
            "src/lib.rs",
            "pyproject.toml",
        ]
    ) == ["python/trajdl/m.py", "src/lib.rs"]
    (tmp_path / "python" / "trajdl").mkdir(parents=True)
    (tmp_path / "python" / "trajdl" / "m.py").write_text(
        '"""Design recorded in ``.super' + "powers" + "/sdd/design-x.md``.\n"
        '"""\n'
        "x = 1  # rules from dev" + "/docs/standard/some_standard.md\n"
        "# parked as item 104 of ws1" + "-scan" + "-findings §7\n",
        encoding="utf-8",
    )
    (tmp_path / "src").mkdir()
    (tmp_path / "src" / "lib.rs").write_text(
        "//! mirror on alibaba" + "-inc host, data under /mn" + "t/work\n"
        "//! rebuilt by dev" + "/scripts/gen.rs\n"
        "pub fn f() {}\n",
        encoding="utf-8",
    )
    (tmp_path / "python" / "trajdl" / "ok.py").write_text(
        '"""Self-contained docstring, no pointers.' "\n" '"""\n' "y = 2\n",
        encoding="utf-8",
    )
    violations = scan_package_source_violations(
        tmp_path,
        files=[
            "python/trajdl/m.py",
            "python/trajdl/ok.py",
            "src/lib.rs",
        ],
    )
    assert violations == {
        "python/trajdl/m.py": [
            (1, "sdd-workspace"),
            (3, "dev-docs"),
            (4, "scan-backlog"),
        ],
        "src/lib.rs": [
            (1, "corp-host"),
            (1, "mount-path"),
            (2, "dev-scripts"),
        ],
    }
    # self-immunity: every pattern over the whole guard-file text
    text = Path(__file__).read_text(encoding="utf-8")
    for name, pattern in PACKAGE_BANNED_PATTERNS.items():
        m = pattern.search(text)
        assert m is None, f"guard file self-matched [{name}]: {m.group(0)!r}"


# ---------------------------------------------------------------------------
# Permanent run-provenance guard (0.2.0 open-source hygiene, batch H):
# per-run provenance — "which commit produced this table", run-collection
# dates, per-round dated delta lists — is release-process noise: a reader of
# the release cannot check out a commit id the release does not name, so the
# tokens only burn attention.  The public benchmarking surface instead carries
# one release-code basis statement (benchmarking.md, "How to read this
# chapter"); the full provenance lives in the dev-zone evidence ledger.
#
# Two patterns, two scopes (audit of the reader surface at batch H):
#
# * commit-hex (pattern a) — a backticked short hex token adjacent to the
#   words commit / rev, a backticked hex followed by "on `dev`", or a dev@
#   hex (backticked or bare).  It applies to the WHOLE reader surface
#   (git-tracked docs/**, scripts/**, README.md, CHANGELOG.md, all file
#   types): commit-adjacent hex has no legitimate reader use anywhere there.
#   Hex-looking backticked strings OUTSIDE a commit context (config ids,
#   content hashes, paper identifiers such as "AAAI 2021") are untouched —
#   context adjacency, not hex shape alone, is the violation.
# * run-date (pattern b) — a 202[4-9]-MM(-DD) round-date form.  Scope is
#   NARROWER by design: docs/supplementary/benchmarking.md plus the
#   scripts/** README faces.  Scoping decision (audited at batch H): other
#   docs pages carry legitimate ISO / year-month dates the guard must not
#   touch — the public changelog page's per-entry dates, references.md's
#   arXiv first-upload months (Nov 2024 / Nov 2025), and a reference-mirror
#   access-month note in tale.md — and CHANGELOG.md's whole format is dated
#   entries; code-comment decision notes under scripts/ are not reader
#   faces.  benchmarking.md uses the year-month form too (bare YYYY-dash-MM
#   batch labels), so the pattern accepts both full ISO and year-month
#   dates; the 202[4-9] era floor is deliberate: the authors' repo dates on
#   the same page (2019-10-30 / 2021-02-16; the project era starts 2024)
#   are legitimate protocol facts, not run dates.
#
# Zero tolerance, empty allowlist, fail-closed on git ls-files failure
# (_git_tracked_files).  Split-pattern immunity follows the batch-F/G
# precedent: every literal below is assembled by concatenation.
# ---------------------------------------------------------------------------

_HEX7 = r"[0-9a-f]{7,12}"
RUN_PROVENANCE_PATTERNS: dict[str, re.Pattern] = {
    # commit / rev within a few plain chars of a backticked short hash
    "commit-hex": re.compile(
        r"(?i)\bcommits?\b[^`\n]{0,10}`" + _HEX7 + r"`"
        r"|\brev[^\w`\n]{0,4}`" + _HEX7 + r"`"
    ),
    # backticked short hex followed by the on-branch wording, and the dev@
    # form (backticked or bare)
    "commit-hex-branch": re.compile(
        "`" + _HEX7 + "`\\s+on\\s+`dev`"
        r"|dev@`?" + _HEX7 + r"`?(?!" + "[0-9a-f]" + ")"
    ),
    # project-era run/round date (full ISO or year-month form)
    "run-date": re.compile("202" + "[4-9]" + r"-\d{2}(?:-\d{2})?"),
}

# Pattern (a) zones = the reader surface (_PUBLIC_DOC_ZONES).
# Pattern (b) faces — see the scoping decision above.
_RUN_DATE_FACE = "docs/supplementary/benchmarking.md"


def _filter_run_date_faces(lines: list[str]) -> list[str]:
    """Inventory filter (pure): benchmarking.md + scripts README faces."""
    return [
        line
        for line in lines
        if line
        and (
            line == _RUN_DATE_FACE
            or (line.startswith("scripts/") and line.endswith("README.md"))
        )
    ]


def scan_run_provenance_violations(
    root: Path,
    files: list[str] | None = None,
) -> dict[str, list[tuple[int, str]]]:
    """Return {relpath: [(lineno, token-name)]} for run-provenance tokens.

    files=None scans the full guard surface: pattern commit-hex* over the
    reader zones, pattern run-date over the run-date faces.  Binary files are
    skipped, same convention as scan_public_surface_violations.
    """
    if files is None:
        tracked = _git_tracked_files(root)
        files = [line for line in tracked if _run_provenance_patterns_for(line)]
    out: dict[str, list[tuple[int, str]]] = {}
    for rel in files:
        path = root / rel
        if not path.is_file():
            continue  # deleted-from-index strays: nothing to scan
        try:
            text = path.read_text(encoding="utf-8")
        except (UnicodeDecodeError, OSError):
            continue  # binary or unreadable: not a text surface
        date_face = rel == _RUN_DATE_FACE or (
            rel.startswith("scripts/") and rel.endswith("README.md")
        )
        hits: list[tuple[int, str]] = []
        for lineno, line in enumerate(text.splitlines(), start=1):
            for name, pattern in RUN_PROVENANCE_PATTERNS.items():
                if name == "run-date" and not date_face:
                    continue
                if pattern.search(line):
                    hits.append((lineno, name))
        if hits:
            out[rel] = hits
    return out


def _run_provenance_patterns_for(rel: str) -> bool:
    """True when rel belongs to any pattern's guarded surface."""
    return bool(_filter_reader_surface([rel])) or bool(_filter_run_date_faces([rel]))


def test_run_provenance_guard():
    """No commit-adjacent hashes on the reader surface, no run dates on faces.

    Permanent gate (zero tolerance, empty allowlist): the release must not
    tell readers which commit or which calendar round produced a recorded
    number; provenance is kept in the dev-zone evidence ledger, and the
    public page states its release-code basis instead.
    """
    violations = scan_run_provenance_violations(REPO)
    detail = "\n".join(
        f"  {path}:{lineno} [{name}]"
        for path, hits in sorted(violations.items())
        for lineno, name in hits
    )
    assert not violations, (
        "reader surface carries per-run provenance (drop the commit/date "
        "clause, keep the fact; record the provenance in the dev-zone "
        "evidence ledger):\n" + detail
    )


# Teeth for the run-provenance guard -----------------------------------------
# Plant literals below are split at the match boundary (batch-F/G precedent)
# so this file itself contains no matchable provenance token.


def test_teeth_run_provenance_detects_planted(tmp_path):
    (tmp_path / "docs" / "supplementary").mkdir(parents=True)
    # (a) on a plain docs page: commit/rev-adjacent backticked hex, the
    # on-`dev` form, and the bare dev@ form must all fail.
    (tmp_path / "docs" / "x.md").write_text(
        "collected with commit `" + "deadbeef" + "` on the branch\n"
        "refreshed dev@" + "9703abc" + ", table below\n",
        encoding="utf-8",
    )
    # (a)+(b) on the main face: both patterns fire.
    (tmp_path / _RUN_DATE_FACE).parent.mkdir(parents=True, exist_ok=True)
    (tmp_path / _RUN_DATE_FACE).write_text(
        "Run environment 1 × V100-16G, commit `" + "cec8b5b" + "` on `dev`\n"
        "Fresh round (" + "2026" + "-10-19, both sides aligned)\n"
        "the old table of the " + "2026" + "-09 batch\n",
        encoding="utf-8",
    )
    # (b) on a scripts README face.
    (tmp_path / "scripts" / "benchmark" / "a").mkdir(parents=True)
    (tmp_path / "scripts" / "benchmark" / "a" / "README.md").write_text(
        "已于 " + "2026" + "-08-26 全部对齐关闭，commit `" + "0555d9d" + "`\n",
        encoding="utf-8",
    )
    # Passers: AAA-style paper years, plain prose "commits" without a
    # backticked hex nearby, hex-shaped ids outside a commit context.
    (tmp_path / "docs" / "ok.md").write_text(
        "Paper (AAAI 2021) and (KDD 2025)\n"
        "the git commits history is clean; hex id `" + "cafebabe999" + "` is config\n"
        "asset cache v`" + "dead00ff" + "` is a content hash, not a commit\n",
        encoding="utf-8",
    )
    files = [
        "docs/x.md",
        _RUN_DATE_FACE,
        "scripts/benchmark/a/README.md",
        "docs/ok.md",
    ]
    violations = scan_run_provenance_violations(tmp_path, files=files)
    assert violations == {
        "docs/x.md": [(1, "commit-hex"), (2, "commit-hex-branch")],
        _RUN_DATE_FACE: [
            (1, "commit-hex"),
            (1, "commit-hex-branch"),
            (2, "run-date"),
            (3, "run-date"),
        ],
        "scripts/benchmark/a/README.md": [
            (1, "commit-hex"),
            (1, "run-date"),
        ],
    }


def test_teeth_run_provenance_date_scope_and_era_floor(tmp_path):
    """Authors' pre-2024 repo dates and non-face files never match run-date."""
    (tmp_path / _RUN_DATE_FACE).parent.mkdir(parents=True, exist_ok=True)
    (tmp_path / _RUN_DATE_FACE).write_text(
        "the authors' `old_version/` of 2019-10-30; new version of "
        "2021-02-16; paper Beijing 2015-12-02~08; KDD 2025\n",
        encoding="utf-8",
    )
    # changelog-style page and code comments are outside the (b) surface.
    (tmp_path / "docs" / "supplementary" / "changelog.md").write_text(
        "- " + "2026" + "-09-03 — Algorithm updated\n", encoding="utf-8"
    )
    (tmp_path / "scripts" / "benchmark" / "b").mkdir(parents=True)
    (tmp_path / "scripts" / "benchmark" / "b" / "samples.py").write_text(
        "# owner decision " + "2026" + "-09-13\n", encoding="utf-8"
    )
    violations = scan_run_provenance_violations(
        tmp_path,
        files=[
            _RUN_DATE_FACE,
            "docs/supplementary/changelog.md",
            "scripts/benchmark/b/samples.py",
        ],
    )
    assert violations == {}
    # but the same date ON a face does fire
    (tmp_path / "scripts" / "benchmark" / "b" / "README.md").write_text(
        "changed on " + "2026" + "-10-22 by owner ruling\n", encoding="utf-8"
    )
    violations = scan_run_provenance_violations(
        tmp_path, files=["scripts/benchmark/b/README.md"]
    )
    assert violations == {"scripts/benchmark/b/README.md": [(1, "run-date")]}


def test_teeth_run_provenance_surface_filters():
    """Inventory filters: (a) reader zones, (b) run-date faces only."""
    assert _filter_run_date_faces(
        [
            _RUN_DATE_FACE,
            "scripts/benchmark/x/README.md",
            "scripts/benchmark/x/eval.sh",
            "docs/supplementary/changelog.md",
            "CHANGELOG.md",
            "python/trajdl/m.py",
        ]
    ) == [_RUN_DATE_FACE, "scripts/benchmark/x/README.md"]
    assert _run_provenance_patterns_for("docs/supplementary/tale-extra.md")
    assert _run_provenance_patterns_for("scripts/benchmark/x/eval.sh")
    assert _run_provenance_patterns_for(_RUN_DATE_FACE)
    assert not _run_provenance_patterns_for("python/trajdl/m.py")
    assert not _run_provenance_patterns_for("dev" + "/py_tests/compliance/t.py")
    assert not _run_provenance_patterns_for("dev" + "/docs/x.md")


def test_teeth_run_provenance_split_patterns_are_self_immune():
    """This guard file itself must contain no matchable provenance token —
    all patterns over the whole file text (stronger than the zone scan,
    which never includes py_tests/).
    """
    text = Path(__file__).read_text(encoding="utf-8")
    for name, pattern in RUN_PROVENANCE_PATTERNS.items():
        m = pattern.search(text)
        assert m is None, f"guard file self-matched [{name}]: {m.group(0)!r}"


# ---------------------------------------------------------------------------
# benchmarking.md reader-layout guards (Task 6 of the reader-layout refactor):
# missing-data markers may only live inside table rows, and a missing-data
# cell must never degrade into narrative prose outside the tables (owner
# ruling: "用叙述句代替缺失数据的表格格子" is a listed anti-goal).
# Zero tolerance, empty allowlist: these guard the final page shape, and the
# page is committed together with these two tests.
# ---------------------------------------------------------------------------

_NARRATIVE_MISSING_DATA = re.compile(
    "not (yet )?measured"
    "|no longer be recovered"
    "|cannot be recovered"
    "|\u672a\u91c7",
    re.IGNORECASE,
)


def _bench_page_lines(root: Path) -> list[str]:
    return (root / _RUN_DATE_FACE).read_text(encoding="utf-8").splitlines()


def test_benchmarking_na_only_in_table_rows():
    """Every ``N/A`` marker on the benchmarking page is a table-row cell.

    Anti-narrative rule: missing data is an explicit table cell, never a
    sentence.  A line containing ``N/A`` that does not start a Markdown table
    row is a violation.
    """
    offenders = [
        (no, line)
        for no, line in enumerate(_bench_page_lines(REPO), start=1)
        if "N/A" in line and not line.startswith("|")
    ]
    assert not offenders, (
        "benchmarking.md carries N/A outside table rows (move the marker "
        "into the cell, keep prose free of missing-data markers):\n"
        + "\n".join(f"  line {no}: {line[:100]}" for no, line in offenders)
    )


def test_benchmarking_no_narrative_missing_data():
    """Non-table lines never narrate that data was not collected/recovered."""
    offenders = [
        (no, line)
        for no, line in enumerate(_bench_page_lines(REPO), start=1)
        if not line.startswith("|") and _NARRATIVE_MISSING_DATA.search(line)
    ]
    assert not offenders, (
        "benchmarking.md narrates missing data outside tables (use an "
        "explicit N/A table cell instead):\n"
        + "\n".join(f"  line {no}: {line[:100]}" for no, line in offenders)
    )


def test_teeth_benchmarking_missing_data_guards_detect_planted(tmp_path):
    """Teeth for the two guards above: planted violations must be caught,
    table-row markers and clean prose must pass.
    """
    page = tmp_path / _RUN_DATE_FACE
    page.parent.mkdir(parents=True, exist_ok=True)
    page.write_text(
        "| Training | N/A | 42s |\n"  # ok: table row
        "the peak was N/A this round\n"  # offender 1
        "this stage was not yet measured\n"  # offender 2
        "| Evaluation | cannot be... | 3s |\n"  # ok: in a table row
        "the wall pair is not published; see section\n",  # ok: clean prose
        encoding="utf-8",
    )
    lines = _bench_page_lines(tmp_path)
    na_off = [
        no
        for no, line in enumerate(lines, start=1)
        if "N/A" in line and not line.startswith("|")
    ]
    narr_off = [
        no
        for no, line in enumerate(lines, start=1)
        if not line.startswith("|") and _NARRATIVE_MISSING_DATA.search(line)
    ]
    assert na_off == [2]
    assert narr_off == [3]


# ---------------------------------------------------------------------------
# P4 vocabulary gate: the
# shipped face (git-tracked ``python/``, ``scripts/``, ``py_tests/``,
# ``docs/`` plus root ``README.md``) carries zero-tolerance banned families:
#
# * metaphor-calque jargon for plain engineering words (stub / parameter /
#   lower bound / fail fast / wrapper / set / pinned);
# * the undefined internal architecture word "asset layer" —
#   name the concrete artifact instead;
# * "on the cloud" wording for what is the container runtime;
# * development-history narration words — state the current
#   contract, history belongs to CHANGELOG/commits;
# * internal case references: the adjudication word and the case-list word
#   carry private decision-log ids no open-source reader can resolve
#   (keep the decision content, drop the id; the word itself
#   is the reliable marker of that family, so the family bans it outright).
#
# The ``dev/`` owner zone keeps its full evidence ledgers and is NOT scanned;
# ``CHANGELOG.md`` is the historical narrative surface and is also excluded.
# Like every guard here, each pattern is built by string concatenation so
# this file never contains a matchable token (see the split-pattern immunity
# teeth).  Dict names are neutral so they carry no token either.
# ---------------------------------------------------------------------------


_P4_BANNED: dict[str, re.Pattern] = {
    # metaphor calques:
    "stub-calque": re.compile("\u6869" + "\u4ef6"),
    "knob-calque": re.compile("\u65cb" + "\u94ae"),
    "floor-calque": re.compile("\u5730" + "\u677f"),
    "fastfail-calque": re.compile("\u5feb" + "\u8d25"),
    "shell-calque": re.compile("\u58f3" + "\u5c42"),
    "setflag-calque": re.compile("\u7f6e" + "\u4f4d"),
    "pin-calque": re.compile("\u843d" + "\u9489"),
    # undefined internal architecture word:
    "asset-layer": re.compile("\u8d44" + "\u4ea7" + "\u5c42"),
    # "on the cloud" where the container runtime is meant:
    "cloud-word": re.compile("\u4e91" + "\u4e0a"),
    # development-history narration:
    "before-word": re.compile("\u6b64" + "\u524d"),
    "once-word": re.compile("\u66fe" + "\u5728"),
    "history-word": re.compile("\u5386" + "\u53f2" + "\u4e0a"),
    # private case references: adjudication word, case-list
    # word (case-insensitive; the numbered idiom forms are subsets).
    "ruling-word": re.compile("\u88c1" + "\u51b3"),
    "case-list-word": re.compile("agen" + "da", re.IGNORECASE),
}

#: Zone prefixes of the P4 scan face (plus the exact root README.md below);
#: everything else git-tracked — dev/, CHANGELOG.md, configs, CI — is out.
_P4_FACE_PREFIXES = ("python/", "scripts/", "py_tests/", "docs/")
_P4_FACE_FILES = ("README.md",)


def _filter_p4_surface(lines: list[str]) -> list[str]:
    """Inventory filter (pure): keep the shipped zones + root README.

    Input is expected to be the dev-zone-filtered git inventory (see
    ``_filter_public``); CHANGELOG.md and every other root-level file are
    dropped here — the chronicle family targets source comments, the
    changelog is where that narrative is supposed to live.
    """
    return [
        line
        for line in lines
        if line and (line.startswith(_P4_FACE_PREFIXES) or line in _P4_FACE_FILES)
    ]


def _p4_surface_files(root: Path) -> list[str]:
    """Git-tracked repo-relative paths of the P4 scan face under ``root``."""
    return _filter_p4_surface(_public_surface_files(root))


def scan_p4_vocabulary_violations(
    root: Path, files: list[Path] | None = None
) -> dict[str, list[tuple[int, str]]]:
    """Return {relpath: [(lineno, family-name)]} for P4 banned vocabulary.

    Binary files (undecodable as UTF-8) are skipped, same contract as
    ``scan_public_surface_violations``.
    """
    if files is None:
        files = [root / line for line in _p4_surface_files(root)]
    out: dict[str, list[tuple[int, str]]] = {}
    for path in files:
        path = Path(path)
        rel = _rel(root, path)
        if not path.is_file():
            continue  # deleted-from-index strays: nothing to scan
        try:
            text = path.read_text(encoding="utf-8")
        except (UnicodeDecodeError, OSError):
            continue  # binary or unreadable: not a text surface
        hits: list[tuple[int, str]] = []
        for lineno, line in enumerate(text.splitlines(), start=1):
            for name, pattern in _P4_BANNED.items():
                if pattern.search(line):
                    hits.append((lineno, name))
        if hits:
            out[rel] = hits
    return out


def test_p4_jargon_case_chronicle_zero_tolerance():
    """Shipped face carries zero banned P4 vocabulary (permanent floor).

    Metaphor calques, the internal architecture word, the cloud-for-container
    wording, chronicle narration and private case references must not appear
    on the shipped face; the honest forms are plain technical words, the
    concrete artifact name, the container/runtime wording, the current
    invariant, and the decision content without its case id.
    """
    violations = scan_p4_vocabulary_violations(REPO)
    census = Counter(name for hits in violations.values() for _, name in hits)
    detail = "\n".join(
        f"  {path}:{lineno} [{name}]"
        for path, hits in sorted(violations.items())
        for lineno, name in hits
    )
    assert not violations, (
        "shipped face contains banned P4 vocabulary (replace each hit with "
        "the plain technical wording the family stands for):\n"
        "census: "
        + ", ".join(f"{k}={v}" for k, v in sorted(census.items()))
        + "\n"
        + detail
    )


# Teeth for the P4 vocabulary guard -----------------------------------------


def test_teeth_p4_detects_planted_violations(tmp_path):
    """One planted violation per family must be caught at its exact line."""
    pkg = tmp_path / "python"
    pkg.mkdir()
    (pkg / "a.py").write_text(
        "# calque zoo: " + "\u6869" + "\u4ef6 \u65cb" + "\u94ae " + "\u5730" + "\u677f "
        "\u5feb"
        + "\u8d25 \u58f3"
        + "\u5c42 "
        + "\u7f6e"
        + "\u4f4d "
        + "\u843d"
        + "\u9489\n",
        encoding="utf-8",
    )
    docs = tmp_path / "docs"
    docs.mkdir()
    (docs / "b.md").write_text(
        "the asset word " + "\u8d44" + "\u4ea7" + "\u5c42" + " and the "
        "\u4e91" + "\u4e0a" + " wording\n"
        "chronicle "
        + "\u6b64"
        + "\u524d "
        + "\u66fe"
        + "\u5728 "
        + "\u5386"
        + "\u53f2"
        + "\u4e0a"
        + "\n"
        "case ids: " + "\u88c1" + "\u51b3 7 / Agen" + "da-0.3.0 #5\n",
        encoding="utf-8",
    )
    violations = scan_p4_vocabulary_violations(
        tmp_path, files=[pkg / "a.py", docs / "b.md"]
    )
    assert violations == {
        "python/a.py": [
            (1, "stub-calque"),
            (1, "knob-calque"),
            (1, "floor-calque"),
            (1, "fastfail-calque"),
            (1, "shell-calque"),
            (1, "setflag-calque"),
            (1, "pin-calque"),
        ],
        "docs/b.md": [
            (1, "asset-layer"),
            (1, "cloud-word"),
            (2, "before-word"),
            (2, "once-word"),
            (2, "history-word"),
            (3, "ruling-word"),
            (3, "case-list-word"),
        ],
    }


def test_teeth_p4_split_patterns_are_self_immune():
    """This guard file itself must contain zero matchable P4 tokens."""
    violations = scan_p4_vocabulary_violations(REPO, files=[Path(__file__)])
    assert violations == {}, f"guard file self-matched: {violations}"


def test_teeth_p4_face_filter_drops_dev_zone_and_changelog(tmp_path):
    """Face filter: shipped zones + README.md only; dev zone and CHANGELOG out."""
    inventory = [
        "dev" + "/notes.md",
        "CHANGELOG.md",
        "README.md",
        "pyproject.toml",
        "docs/a.md",
        "python/a.py",
        "scripts/run.sh",
        "py_tests/test_a.py",
    ]
    assert _filter_p4_surface(inventory) == [
        "README.md",
        "docs/a.md",
        "python/a.py",
        "scripts/run.sh",
        "py_tests/test_a.py",
    ]
    # an empty inventory scans clean (the dev-zone evidence never reaches the
    # scan: the repo-root test only ever feeds it the filtered inventory).
    assert scan_p4_vocabulary_violations(tmp_path, files=[]) == {}
    # the live inventory chain (git ls-files -> dev filter -> face filter)
    # keeps every dev-zone document out of the face.
    face = _p4_surface_files(REPO)
    assert face and not any(
        p.startswith("dev" + "/") or p == "CHANGELOG.md" for p in face
    )


def test_teeth_p4_skips_binary(tmp_path):
    blob = tmp_path / "img.bin"
    blob.write_bytes(b"\x00\xff" + "\u6869\u4ef6".encode()[:2] + b"-\xc3\x28")
    assert scan_p4_vocabulary_violations(tmp_path, files=[blob]) == {}
