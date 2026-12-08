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

"""No shipped file may cite evidence a release reader cannot open.

The reader-surface guards in the public-language gate already forbid contributor
-zone paths and the "this is not shipped" wording on the docs face (zero
tolerance) and on the sdist code face ``python/`` + ``src/`` + the two packaging
manifests (zero tolerance).  Both have been green the whole time while the same
problem grew elsewhere, for two structural reasons found on 2026-12-06:

* **Zone gap.**  ``py_tests/`` is in neither guard's face.  A contributor-zone
  path could be written into a shipped test docstring and no gate would see it;
  that is where most of this gate's seed census lives.
* **Pattern gap.**  Neither guard matches the *other* ways a pointer dangles.  A
  numbered-section reference is the worst case: the shipped tree carries no
  numbered headings anywhere (checked over all tracked ``docs/**`` +
  ``README.md``), so every such reference in a shipped file is provably
  unresolvable by a reader.  The same holds for contributor-ledger row numbers,
  ruling-clause numbers, need-fix item ids and plan register numbers.

This gate closes both gaps across the whole shipped tree, at zero tolerance.  It
began as a shrinking ratchet (seed census 92 files at ``2a35cd6e``, 2026-12-06) and
the last entry retired the same day, so the ledger is gone: a new citation cannot be
parked in an exclusion list.  The two legitimate outlets are line-level facts with
their own teeth -- a file that needs a contributor-zone path declares the zone
(:data:`ZONE_PHRASE`), a citation whose target ships or lives outside this repo names
that target (:data:`RESOLVABLE_TARGET_MARKERS`) -- which is the same discipline the
CJK-zero guards next door apply.

Fixing an entry does NOT require deleting the reasoning: the norm is a
self-contained provenance fact ("the upstream parity gate pins this", "the
contract requires tail order BOS/EOS/UNK/MASK/PAD"), which is what the
zero-tolerance guards' batch-G rewordings already did.  Where the cited material
is genuinely normative and worth publishing, the fix is to ship that document in
English and re-point at the shipped path; the citation then stops firing because
the target became openable.

Zone and face decisions:

* ``dev/`` is out of scope on purpose: it is the contributor zone, exactly where
  this kind of citation belongs.  The release-packaging script's exclude-dev
  switch is the boundary this gate enforces.
* For ``*.py`` only reader-facing prose is scanned — ``#`` comments (``tokenize``)
  and docstrings (``ast``).  Shell/TOML/YAML-style faces scan their comment lines
  only: the one-click verifier runs the contributor-zone root as a command
  argument, and a command is a fact about the script, not a citation a reader
  follows.  Prose-only faces (markdown) have no such split and are scanned whole.
* The problem class is a citation a reader cannot
  follow, and a *code* literal is not a citation: a dual-root gate must name its
  second root (see the sibling gate's ``_TARGETS``) and skips when the sdist does
  not carry it.  Scanning code as well would flag such zone configuration, whose
  only fix would be to break the gate that owns it.
* A contributor-zone path is exempt file-wide once one prose line of that file
  declares the zone together with a ``dev/`` path: the parity-golden regeneration
  instruction is information, and the declaration is what stops it from dangling.
* A numbered section reference is exempt when the same line names a target the
  reader can actually open: the license and attribution files ship in the sdist,
  so ``Apache-2.0 §4(d)`` resolves into LICENSE, and a cited research paper is
  outside the repository by nature.  Every other numbered reference stays in the
  ledger because no shipped document has a numbered heading to resolve it against.
* Binary fixtures are skipped when undecodable as UTF-8 (house convention of the
  sibling scanners).
* This file is self-immune: each pattern is assembled from pieces so no pattern
  source line matches its own pattern, and the prose face is checked by a tooth
  of its own.

Repo root derives from this file's location, overridable via
``TRAJDL_REPO_ROOT``; the scan function is root-parameterized so the teeth
(synthetic tmp trees) and the real-repo guard share one code path.
"""

import ast
import io
import os
import re
import subprocess
import tokenize
from pathlib import Path

import pytest

REPO = Path(os.environ.get("TRAJDL_REPO_ROOT") or Path(__file__).resolve().parents[2])

#: Text faces whose reader-facing prose is the comment lines; their other lines
#: are code, and a command line that names a second root is configuration, not a
#: citation (``verify.sh`` literally has to say which roots it runs).  Tuple: it
#: feeds ``str.endswith`` directly.
_COMMENT_LANGUAGES = (".sh", ".toml", ".yaml", ".yml", ".cfg", ".ini")

#: A numbered-section reference is dangling only when the target is unreachable.
#: A line that names one of these targets resolves: the license and attribution
#: files ship (``Apache-2.0 §4(d)`` points at LICENSE, which is in the sdist), and
#: a cited research paper is outside the repo by nature ("the paper §4").
RESOLVABLE_TARGET_MARKERS: tuple[str, ...] = (
    "Apache",
    "LICENSE",
    "NOTICE",
    "THIRD-PARTY-LICENSES",
    "the paper",
    "the Paper",
)

#: A file may keep contributor-zone paths if its prose declares what they are.
#: The defect is a pointer that dangles SILENTLY, not the path itself: a parity
#: golden's regeneration instruction (``dev/scripts/parity/generate_x.py``) is the
#: only actionable text a contributor has, so it must survive.  One declaring
#: sentence -- a prose line naming a ``dev/`` path and this vocabulary together --
#: makes every contributor-zone path in that file resolvable: the release reader
#: learns the tool is deliberately not shipped, the contributor keeps the path.
#: Removing the sentence brings every hit back, so the declaration cannot rot.
ZONE_PHRASE = re.compile(
    r"contributor[- ](?:zone|layer)|owner[- ]layer|贡献者层",
    re.IGNORECASE,
)

#: Shipped text faces — everything a release reader receives outside ``dev/``.
FACES = (
    "py_tests/",
    "python/",
    "src/",
    "scripts/",
    "docs/",
    "docker/",
    "README.md",
    "CHANGELOG.md",
    "NOTICE",
    "pyproject.toml",
    "Cargo.toml",
    "verify.sh",
)

#: Pointer family invisible to the reader-surface guards.  Each pattern is
#: assembled from pieces so that this module never matches itself.
#:
#: The four word-keyed patterns fold case: this tree writes the row-number family
#: in lower, title and upper case (an upper-case work-order prefix, a capitalised
#: word, a bare lower-case word, each followed by "#" and a number), and a guard
#: whose coverage turned on the author's capitalisation would give one defect class
#: two fates.  ``numbered-section-ref`` has no letters to fold, and
#: ``contributor-zone-path`` stays case-sensitive: a path not spelled as it exists
#: on disk is a typo, not a citation.
UNRESOLVABLE_REFERENCE_PATTERNS: dict[str, re.Pattern] = {
    # A numbered-section reference: unresolvable because no shipped document has
    # a numbered heading to point at.
    "numbered-section-ref": re.compile("\u00a7" + r"\s*\d"),
    # A contributor-ledger row number (the ledger itself stays in dev/).
    "ledger-row-ref": re.compile("ledger" + r"\s+#\d+", re.IGNORECASE),
    # A ruling-clause number from the internal standards corpus.
    "clause-number-ref": re.compile("clause" + r"\s+C\d+", re.IGNORECASE),
    # A need-fix item id.
    "needfix-item-ref": re.compile("NF" + r"-[A-Za-z]+\.\d+", re.IGNORECASE),
    # A plan register item number.
    "register-item-ref": re.compile("register" + r"\s+\[\d+\]", re.IGNORECASE),
    # A contributor-zone path spelled out in prose.
    "contributor-zone-path": re.compile("dev" + r"/(?:docs|py_tests|scripts)/"),
}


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
            f"git ls-files failed in {root}: a release-surface guard must not "
            f"silently self-disable — {proc.stderr.strip()}"
        )
    return proc.stdout.splitlines()


def _prose_lines(rel: str, text: str) -> list[tuple[int, str]]:
    """Reader-facing ``(lineno, text)`` pairs for one file.

    ``*.py`` yields comments plus docstring lines (docstring lines are mapped
    from the string node's first line, so a multi-line docstring contributes each
    of its lines).  Shell/TOML/YAML-style faces yield their comment lines only:
    the one-click verifier runs the contributor-zone root as a command argument,
    and a command is a fact about the script, not a citation a reader follows.
    Markdown and other prose-only faces are returned whole: they have no
    code/prose split.
    """
    if rel.endswith(".py"):
        out: list[tuple[int, str]] = []
        try:
            tokens = list(tokenize.generate_tokens(io.StringIO(text).readline))
        except (tokenize.TokenError, IndentationError, SyntaxError):
            tokens = []
        out.extend(
            (tok.start[0], tok.string) for tok in tokens if tok.type == tokenize.COMMENT
        )
        try:
            tree = ast.parse(text)
        except SyntaxError:
            return out
        for node in ast.walk(tree):
            if not isinstance(
                node, (ast.Module, ast.ClassDef, ast.FunctionDef, ast.AsyncFunctionDef)
            ):
                continue
            doc = ast.get_docstring(node, clean=False)
            if not doc:
                continue
            first = node.body[0].lineno  # line the docstring literal starts on
            out.extend(
                (first + offset, line) for offset, line in enumerate(doc.splitlines())
            )
        return out
    if rel.endswith(_COMMENT_LANGUAGES):
        return [
            (num, line)
            for num, line in enumerate(text.splitlines(), start=1)
            if line.lstrip().startswith("#")
        ]
    return list(enumerate(text.splitlines(), start=1))


def scan_unresolvable_references(
    root: Path, files: list[str] | None = None
) -> dict[str, list[tuple[int, str]]]:
    """Return {relpath: [(lineno, token-name)]} for reader-unopenable citations.

    ``files`` defaults to the git-tracked shipped faces; ``dev/`` is excluded by
    construction (contributor zone).  Binary files (undecodable as UTF-8) are
    skipped, same convention as the sibling scanners.
    """
    if files is None:
        files = [
            rel
            for rel in _git_tracked_files(root)
            if not rel.startswith("dev/") and rel.startswith(FACES)
        ]
    out: dict[str, list[tuple[int, str]]] = {}
    for rel in files:
        if rel.startswith("dev/"):
            continue  # contributor zone: out of scope even if passed explicitly
        path = root / rel
        if not path.is_file():
            continue  # deleted-from-index strays: nothing to scan
        try:
            text = path.read_text(encoding="utf-8")
        except (UnicodeDecodeError, OSError):
            continue  # binary or unreadable: not a text surface
        prose = _prose_lines(rel, text)
        zone_declared = any(
            "dev/" in line and ZONE_PHRASE.search(line) for _lineno, line in prose
        )
        hits: list[tuple[int, str]] = []
        for lineno, line in prose:
            resolvable = any(marker in line for marker in RESOLVABLE_TARGET_MARKERS)
            for name, pattern in UNRESOLVABLE_REFERENCE_PATTERNS.items():
                if not pattern.search(line):
                    continue
                if resolvable and name == "numbered-section-ref":
                    continue  # the target ships (license files) or is external (paper)
                if zone_declared and name == "contributor-zone-path":
                    continue  # the file states where the path lives and why it is absent
                hits.append((lineno, name))
        if hits:
            out[rel] = hits
    return out


def test_shipped_tree_no_unresolvable_references() -> None:
    """Zero tolerance: shipped prose cites only evidence a release reader can open.

    Every citation class the scanner knows about must be absent from the whole
    shipped tree.  A failure is fixed by saying the fact in the sentence that cited
    it, or by making the target openable -- not by registering the file somewhere.
    """
    violations = scan_unresolvable_references(REPO)

    detail = "\n".join(
        f"  {rel}:{lineno} [{name}]"
        for rel, hits in sorted(violations.items())
        for lineno, name in hits[:5]
    )
    assert not violations, (
        "shipped prose cites content a release reader cannot open (state the "
        "fact inline, declare the contributor zone, or ship the cited document "
        "and re-point):\n" + detail
    )


def test_teeth_detects_planted_references(tmp_path: Path) -> None:
    """Every pattern fires in docstring prose, in comments, and in markdown."""
    planted = {
        "numbered-section-ref": "\u00a7" + "3.3 of the contract applies",
        "ledger-row-ref": "per ledger" + " #12 this is pinned",
        "clause-number-ref": "clause" + " C13 requires this",
        "needfix-item-ref": "NF" + "-CrossInfra.8 closed",
        "register-item-ref": "register" + " [36] records it",
        "contributor-zone-path": "see dev" + "/docs/standard/x.md",
    }
    (tmp_path / "py_tests").mkdir()
    expected: list[str] = []
    for index, (name, text) in enumerate(planted.items()):
        # 1. module docstring
        (tmp_path / "py_tests" / f"doc{index}.py").write_text(
            f'"""Header.\n\n{text}\n"""\n', encoding="utf-8"
        )
        # 2. inline comment
        (tmp_path / "py_tests" / f"com{index}.py").write_text(
            f"VALUE = 1  # {text}\n", encoding="utf-8"
        )
        # 3. markdown
        (tmp_path / "py_tests" / f"note{index}.md").write_text(
            f"# Note\n\n{text}\n", encoding="utf-8"
        )
        expected.extend(
            [
                f"py_tests/doc{index}.py",
                f"py_tests/com{index}.py",
                f"py_tests/note{index}.md",
            ]
        )

    violations = scan_unresolvable_references(tmp_path, files=expected)
    for index, (name, _text) in enumerate(planted.items()):
        for rel in (
            f"py_tests/doc{index}.py",
            f"py_tests/com{index}.py",
            f"py_tests/note{index}.md",
        ):
            detected = {token for _lineno, token in violations.get(rel, [])}
            assert name in detected, f"{name} did not fire in {rel}"


def test_teeth_id_patterns_fold_case(tmp_path: Path) -> None:
    """Case is not an escape hatch: lower, title and upper spellings all fire.

    The cleanup that emptied this gate's ledger matched the row-number and clause
    families case-sensitively, so 25 lines survived it in their upper-case
    work-order spelling.  Planting every spelling and requiring every one to fire
    is what keeps that blind spot from coming back.  The path pattern is the
    deliberate exception (a wrong-case path is a typo rather than a citation), so
    its upper-case spelling must stay silent.
    """
    (tmp_path / "py_tests").mkdir()
    planted: dict[str, list[str]] = {
        "ledger-row-ref": [
            "per ledger" + " #12 this is pinned",
            "Ledger" + " #12 debt item two",
            "PENDING-LEDGER" + " #13 closed it",
        ],
        "clause-number-ref": [
            "clause" + " C13 requires this",
            "Clause" + " C12 bans it",
            "CLAUSE" + " C9 bans it too",
        ],
        "needfix-item-ref": [
            "NF" + "-CrossInfra.8 closed",
            "nf" + "-crossinfra.9 closed",
        ],
        "register-item-ref": [
            "register" + " [36] records it",
            "Register" + " [7] records it",
            "REGISTER" + " [8] records it",
        ],
    }
    expected: list[tuple[str, str]] = []
    for index, (name, texts) in enumerate(planted.items()):
        for sub, text in enumerate(texts):
            rel = f"py_tests/case{index}_{sub}.py"
            (tmp_path / rel).write_text(
                f'"""Header.\n\n{text}\n"""\n', encoding="utf-8"
            )
            expected.append((rel, name))

    typo_rel = "py_tests/case_typo_path.py"
    (tmp_path / typo_rel).write_text(
        '"""Header.\n\nsee ' + "DEV" + '/Docs/standard/x.md\n"""\n', encoding="utf-8"
    )
    violations = scan_unresolvable_references(
        tmp_path, files=[rel for rel, _name in expected] + [typo_rel]
    )
    for rel, name in expected:
        detected = {token for _lineno, token in violations.get(rel, [])}
        assert name in detected, f"{name} did not fire in {rel}"
    assert typo_rel not in violations, (
        f"path case-sensitivity is a decision, not an accident: {violations.get(typo_rel)}"
    )


def test_teeth_scope_excludes_code_literals_and_contributor_zone(
    tmp_path: Path,
) -> None:
    """Face discipline: a code string literal is not a citation; ``dev/`` is free."""
    (tmp_path / "py_tests").mkdir()
    token = "dev" + "/py_tests/compliance/"
    (tmp_path / "py_tests" / "zone.py").write_text(
        f'_TARGETS = ("{token}", "py_tests/compliance/")\n', encoding="utf-8"
    )
    (tmp_path / "dev").mkdir()
    (tmp_path / "dev" / "internal.md").write_text(
        "\u00a7" + "3.3 and ledger" + " #12 live here\n", encoding="utf-8"
    )
    violations = scan_unresolvable_references(
        tmp_path, files=["py_tests/zone.py", "dev/internal.md"]
    )
    assert violations == {}, f"out-of-scope hits: {sorted(violations)}"


def test_teeth_shell_commands_are_not_prose(tmp_path: Path) -> None:
    """The verifier's own command lines name the contributor root; that is code."""
    (tmp_path / "scripts").mkdir()
    path = tmp_path / "scripts" / "verify.sh"
    path.write_text(
        "#!/usr/bin/env bash\n"
        'echo "+ python -m pytest dev" + "/py_tests/compliance py_tests/compliance -q"\n'
        "python dev" + "/scripts/audit/check_compliance.py\n",
        encoding="utf-8",
    )
    assert scan_unresolvable_references(tmp_path, files=["scripts/verify.sh"]) == {}
    # ... while a comment in the same script is prose and stays guarded.
    path.write_text(
        "# Runs dev" + "/py_tests/compliance too.\n"
        'echo "+ python -m pytest dev/py_tests/compliance -q"\n',
        encoding="utf-8",
    )
    violations = scan_unresolvable_references(tmp_path, files=["scripts/verify.sh"])
    assert list(violations) == ["scripts/verify.sh"], violations


def test_teeth_contributor_zone_declaration_resolves_paths(tmp_path: Path) -> None:
    """A declaring file keeps its generator paths; a silent one does not."""
    (tmp_path / "py_tests").mkdir()
    path = tmp_path / "py_tests" / "gold.py"
    token = "dev" + "/scripts/parity/generate_x_fixtures.py"

    def write(*paragraphs: str) -> None:
        body = "\n\n".join(paragraphs)
        path.write_text(f'"""{body}\n"""\n', encoding="utf-8")

    write(f"Recapture with ``{token}`` to refresh the golden.")
    assert list(scan_unresolvable_references(tmp_path, files=["py_tests/gold.py"])) == [
        "py_tests/gold.py"
    ], "an undeclared contributor-zone path must fire"
    write(
        f"Recapture with ``{token}`` to refresh the golden.",
        f"All ``{token}`` paths here are contributor-zone tooling of the source\n"
        "repository, not shipped.",
    )
    assert scan_unresolvable_references(tmp_path, files=["py_tests/gold.py"]) == {}, (
        "a file that declares the zone must resolve its paths"
    )
    # ... and the declaration buys nothing for the other citation classes.
    write(
        f"All ``{token}`` paths here are contributor-zone tooling.",
        "The rule is in the standard \u00a74.2.",
    )
    violations = scan_unresolvable_references(tmp_path, files=["py_tests/gold.py"])
    assert [name for _lineno, name in violations["py_tests/gold.py"]] == [
        "numbered-section-ref"
    ], violations


def test_teeth_resolvable_section_targets_are_exempt(tmp_path: Path) -> None:
    """A numbered reference into a shipped or external document resolves."""
    (tmp_path / "docs").mkdir()
    (tmp_path / "docs" / "a.md").write_text(
        "Attributed per Apache-2.0 \u00a74(d); see [LICENSE](LICENSE).\n",
        encoding="utf-8",
    )
    (tmp_path / "docs" / "b.md").write_text(
        "All figures are quoted from the paper \u00a74.\n", encoding="utf-8"
    )
    (tmp_path / "docs" / "c.md").write_text(
        "The command matrix is in the test-strategy standard \u00a714.\n",
        encoding="utf-8",
    )
    files = ["docs/a.md", "docs/b.md", "docs/c.md"]
    violations = scan_unresolvable_references(tmp_path, files=files)
    assert list(violations) == ["docs/c.md"], (
        "license/paper references must resolve, a contributor-doc reference must "
        f"not: {sorted(violations)}"
    )


def test_teeth_prose_face_is_real(tmp_path: Path) -> None:
    """Guard against the face quietly widening to whole-file again."""
    (tmp_path / "py_tests").mkdir()
    path = tmp_path / "py_tests" / "mixed.py"
    body = (
        '"""Doc says ledger'
        + ' #1.\n\nNothing else.\n"""\nVALUE = 1  # see ledger'
        + " #2\n"
    )
    path.write_text(body, encoding="utf-8")
    lines = {lineno for lineno, _text in _prose_lines("py_tests/mixed.py", body)}
    assert lines == {1, 2, 3, 5}, (
        lines
    )  # docstring lines + the comment line, no code lines
