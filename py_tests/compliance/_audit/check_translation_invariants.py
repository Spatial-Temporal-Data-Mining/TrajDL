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
"""Translation invariant checker: machine-conserved structure of a document.

0.2.0 public-surface migration (task 2): a translation/rewrite pass may change
prose freely, but it must conserve the document's machine-readable skeleton:

* the multiset of number tokens (whole text, code blocks included), compared
  by numeric value: Chinese myriad units (万 = 10^4, 亿 = 10^8), English scale
  words (thousand / million / billion) and comma grouping are canonicalized
  before comparison, so "161 万" and "1.61 million" conserve the same value;
* the multiset of machine-conserved fenced bodies (plain code, ``{code-cell}``,
  ``{math}``, ...).  Prose directives (``{note}``, ``{tip}``, ``{figure}``,
  ...) are translatable; code fences nested inside them are still checked;
* the multiset of markdown link targets (``[text](target)``, MyST
  ``[](target)``, reference-style ``[text][ref]`` with its ``[ref]: target``
  definition);
* the per-line sequence of pipe-table cell counts.

``invariant_diff(before_text, after_text)`` returns a list of human-readable
drift descriptions (empty = conserved).  ``docstring_stripped_dump(path)``
returns an ``ast.dump`` of a source file with every docstring Expr removed,
so a Task-5 assertion can pin "docstrings-only" Python edits.

CLI: ``python py_tests/compliance/_audit/check_translation_invariants.py --file
<path> --before <git-ref>`` fetches the pre-change text with ``git show
<ref>:<path>`` (repo root derived from this script's location, cwd = repo root)
and compares it against the working-tree file; prints one line per drift and
exits 0 (conserved) or 1 (drift).
"""

import argparse
import ast
import re
import subprocess
import sys
from collections import Counter
from pathlib import Path

# This script lives at py_tests/compliance/_audit/, three levels below the repo root.
REPO_ROOT = Path(__file__).resolve().parents[3]

NUMBER_RE = re.compile(r"\d+(?:[._]\d+)*")
COMMA_GROUP_RE = re.compile(r"\d{1,3}(?:,\d{3})+(?:\.\d+)?")
UNIT_SCALE_RE = re.compile(
    r"(?P<num>\d[\d,]*(?:\.\d+)?)[ \t]*(?P<unit>万|亿|[Tt]housand|[Mm]illion|[Bb]illion)(?![A-Za-z0-9_])"
)
UNIT_SCALE = {
    "万": 10**4,
    "亿": 10**8,
    "thousand": 10**3,
    "million": 10**6,
    "billion": 10**9,
}
FENCE_RE = re.compile(r"^(?P<indent>\s*)(?P<marker>```+|~~~+)\s*(?P<info>[^\n]*)$")
DIRECTIVE_RE = re.compile(r"^\{([A-Za-z][A-Za-z0-9_-]*)\}")
# MyST directives whose fenced body is prose/markup and therefore translatable;
# every other fence (plain code, {code-cell}, {math}, {toctree}, ...) is
# machine-checked.  Nested fences inside a prose directive are still checked.
PROSE_DIRECTIVES = frozenset(
    {
        "admonition",
        "attention",
        "caution",
        "danger",
        "epigraph",
        "error",
        "figure",
        "hint",
        "important",
        "note",
        "seealso",
        "sidebar",
        "tip",
        "topic",
        "warning",
    }
)
INLINE_LINK_RE = re.compile(r"\[([^\]\n]*)\]\(\s*<?([^()<>]+?)>?\s*\)")
REF_DEF_RE = re.compile(r"^\s{0,3}\[([^\[\]\n]+)\]:\s*(\S+)\s*$")
FENCED_SPAN_RE = re.compile(r"```.*?```|~~~.*?~~~", re.S)


def _canonicalize_numbers(text: str) -> str:
    """Rewrite unit-scaled and comma-grouped numbers to their plain value.

    ``161万`` / ``161 万`` / ``1.61 million`` all become ``1610000`` and
    ``20,000`` becomes ``20000``; the decimal library keeps the scale exact
    (``1.61 * 1e6`` is not representable in binary floating point).
    """
    from decimal import Decimal

    def _scale(match: re.Match) -> str:
        raw = match.group("num").replace(",", "")
        unit = match.group("unit")
        factor = UNIT_SCALE[unit.lower() if unit.isascii() else unit]
        value = Decimal(raw) * factor
        if value == value.to_integral_value():
            return str(int(value))
        return format(value.normalize(), "f")

    text = UNIT_SCALE_RE.sub(_scale, text)
    return COMMA_GROUP_RE.sub(lambda m: m.group(0).replace(",", ""), text)


def number_tokens(text: str) -> list[str]:
    """Number tokens in document order, canonicalized by numeric value."""
    return NUMBER_RE.findall(_canonicalize_numbers(text))


def _normalize_ws(block: str) -> str:
    """Whitespace normalization for code-block identity: strip trailing spaces
    per line, drop trailing blank lines.  Indentation is preserved (a
    re-indented block is a content change).
    """
    lines = [ln.rstrip() for ln in block.splitlines()]
    while lines and not lines[-1]:
        lines.pop()
    return "\n".join(lines)


def _is_prose_fence(info: str) -> bool:
    match = DIRECTIVE_RE.match(info.strip())
    return bool(match) and match.group(1).lower() in PROSE_DIRECTIVES


def _extract_conserved_blocks(text: str) -> list[str]:
    """Fenced bodies that must survive translation.

    Plain code fences and code-like MyST directives (``{code-cell}``,
    ``{code-block}``, ``{math}``, ``{toctree}``, ...) are conserved.  Prose
    directives (``{note}``, ``{tip}``, ``{figure}``, ...) are translatable,
    but any code fence nested inside them is still collected.
    """
    blocks = []
    lines = text.splitlines()
    i = 0
    while i < len(lines):
        m = FENCE_RE.match(lines[i])
        if not m:
            i += 1
            continue
        marker = m.group("marker")
        char = marker[0]
        length = len(marker)
        info = m.group("info")
        i += 1
        body = []
        while i < len(lines):
            cm = re.match(r"^\s*(`{3,}|~{3,})\s*$", lines[i])
            if cm and cm.group(1)[0] == char and len(cm.group(1)) >= length:
                i += 1
                break
            body.append(lines[i])
            i += 1
        body_text = "\n".join(body)
        if _is_prose_fence(info):
            blocks.extend(_extract_conserved_blocks(body_text))
        else:
            blocks.append(_normalize_ws(body_text))
    return blocks


def extract_code_blocks(text: str) -> list[str]:
    """Machine-conserved fenced bodies, in document order.

    Closing fence: same marker character, at least as long as the opening
    run, no info string (CommonMark).  Unclosed fences run to end of text.
    """
    return _extract_conserved_blocks(text)


def extract_link_targets(text: str) -> list[str]:
    """All link targets: inline/MyST ``[text](target)`` plus reference-style
    ``[ref]: target`` definitions (consumed by ``[text][ref]`` refs; bare
    autolinks are not counted per spec).
    """
    # Inline and MyST explicit-empty-text links.  The pattern tolerates an
    # empty link text (``[](target)``) via the optional leading group.
    targets = []
    # Skip fenced code spans so example links in code are not counted.
    stripped = FENCED_SPAN_RE.sub("", text)
    for m in INLINE_LINK_RE.finditer(stripped):
        targets.append(m.group(2).strip())
    # Reference-style definitions.
    for line in stripped.splitlines():
        dm = REF_DEF_RE.match(line)
        if dm:
            targets.append(dm.group(2).strip())
    return targets


def extract_table_shape(text: str) -> list[int]:
    """Per-line cell counts of every pipe-table row, in document order.

    A row is a line whose first non-space character is ``|``; cells are the
    ``|``-split pieces with the outer empties stripped (leading/trailing
    pipes).
    """
    shape = []
    for line in text.splitlines():
        if not line.lstrip().startswith("|"):
            continue
        inner = line.strip()
        if inner.startswith("|"):
            inner = inner[1:]
        if inner.endswith("|"):
            inner = inner[:-1]
        shape.append(len(inner.split("|")))
    return shape


def _report_multiset(label: str, before: Counter, after: Counter) -> list[str]:
    drifts = []
    gone = before - after
    if gone:
        detail = ", ".join(f"{tok!r} x{n}" for tok, n in sorted(gone.items()))
        drifts.append(f"{label}: in before, missing in after: {detail}")
    added = after - before
    if added:
        detail = ", ".join(f"{tok!r} x{n}" for tok, n in sorted(added.items()))
        drifts.append(f"{label}: in after, not in before: {detail}")
    return drifts


def invariant_diff(before_text: str, after_text: str) -> list[str]:
    """Drift descriptions between two document versions (empty = conserved)."""
    drifts: list[str] = []
    drifts += _report_multiset(
        "number tokens",
        Counter(number_tokens(before_text)),
        Counter(number_tokens(after_text)),
    )
    drifts += _report_multiset(
        "code blocks",
        Counter(extract_code_blocks(before_text)),
        Counter(extract_code_blocks(after_text)),
    )
    drifts += _report_multiset(
        "link targets",
        Counter(extract_link_targets(before_text)),
        Counter(extract_link_targets(after_text)),
    )
    b_shape, a_shape = extract_table_shape(before_text), extract_table_shape(after_text)
    n = min(len(b_shape), len(a_shape))
    first_divergent = next((i for i in range(n) if b_shape[i] != a_shape[i]), None)
    if first_divergent is not None:
        drifts.append(
            f"table shape: divergent at row {first_divergent + 1} "
            f"(before: {b_shape[first_divergent]}, after: {a_shape[first_divergent]})"
        )
    elif len(b_shape) != len(a_shape):
        drifts.append(
            f"table shape: row count differs (before: {len(b_shape)}, after: {len(a_shape)})"
        )
    return drifts


def docstring_stripped_dump(path: str) -> str:
    """ast.dump of the source with every docstring Expr deleted.

    Walks Module/ClassDef/FunctionDef/AsyncFunctionDef and removes a leading
    body[0] Expr node whose value is a Constant str; locations are re-fixed
    before dumping so position-dependent dumps stay comparable.
    """
    with open(path, encoding="utf-8") as fh:
        source = fh.read()
    tree = ast.parse(source, filename=str(path))

    def _is_docstring(node: ast.expr) -> bool:
        return isinstance(node, ast.Constant) and isinstance(node.value, str)

    for node in ast.walk(tree):
        if isinstance(
            node,
            (ast.Module, ast.ClassDef, ast.FunctionDef, ast.AsyncFunctionDef),
        ):
            body = node.body
            if body and isinstance(body[0], ast.Expr) and _is_docstring(body[0].value):
                body[0] = None  # type: ignore[assignment]
                node.body = [s for s in body if s is not None]
    return ast.dump(ast.fix_missing_locations(tree))


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument(
        "--file", required=True, help="path to the file, relative to repo root"
    )
    parser.add_argument(
        "--before", required=True, help="git ref holding the pre-change version"
    )
    args = parser.parse_args(argv)
    try:
        proc = subprocess.run(
            ["git", "show", f"{args.before}:{args.file}"],
            cwd=REPO_ROOT,
            capture_output=True,
            text=True,
            timeout=120,
        )
    except FileNotFoundError:
        print("error: git not available", file=sys.stderr)
        return 2
    if proc.returncode != 0:
        print(
            f"error: git show {args.before}:{args.file} failed: {proc.stderr.strip()}",
            file=sys.stderr,
        )
        return 2
    before_text = proc.stdout
    file_path = REPO_ROOT / args.file
    if not file_path.is_file():
        print(f"error: {file_path} not found in working tree", file=sys.stderr)
        return 2
    after_text = file_path.read_text(encoding="utf-8")
    drifts = invariant_diff(before_text, after_text)
    for line in drifts:
        print(line)
    return 1 if drifts else 0


if __name__ == "__main__":
    sys.exit(main())
