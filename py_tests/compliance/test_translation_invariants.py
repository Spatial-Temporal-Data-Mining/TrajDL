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
"""Teeth tests for the translation invariant checker (0.2.0 public surface).

The checker (``py_tests/compliance/_audit/check_translation_invariants.py``) asserts
that a translation/rewrite pass conserves the machine-readable invariants of a
document: the multiset of number tokens, the multiset of fenced code blocks,
the multiset of markdown link targets, and the per-line table cell-count
sequence.  Prose-only rewrites must be invisible to it.

Import idiom mirrors ``test_gate_compliance.py`` / ``test_tier_gate_teeth.py``:
py_tests may not touch ``sys.path`` (TS-1), so the audit module is loaded
through ``importlib.util.spec_from_file_location`` from an anchor relative to
this file.
"""

import importlib.util
import sys
from pathlib import Path

# Shipped guard: this module lives in the release tree at
# ``py_tests/compliance/`` and carries no pytest marker, so the default gate
# collects it together with the rest of ``py_tests/``.

# The checker ships next to its teeth tests in the sibling _audit/ dir.
_CHECKER_PATH = (
    Path(__file__).resolve().parent / "_audit" / "check_translation_invariants.py"
)

_spec = importlib.util.spec_from_file_location(
    "check_translation_invariants",
    _CHECKER_PATH,
)
inv = importlib.util.module_from_spec(_spec)
sys.modules["check_translation_invariants"] = inv
_spec.loader.exec_module(inv)


def test_detects_number_drift():
    """A changed decimal literal must be reported (both sides named)."""
    before = "The embedding model reached 0.85 validation accuracy.\n"
    after = "The embedding model reached 0.95 validation accuracy.\n"
    drifts = inv.invariant_diff(before, after)
    assert drifts, "number drift must be reported"
    joined = "\n".join(drifts)
    assert "0.85" in joined and "0.95" in joined


def test_allows_prose_change():
    """A pure prose rewrite (no numbers/code/links/tables) is conserved."""
    before = "The tokenizer converts raw trajectories into index sequences.\n"
    after = "Raw trajectories are converted into index sequences by the tokenizer.\n"
    assert inv.invariant_diff(before, after) == []


def test_detects_code_block_change():
    """A changed fenced code block body must be reported, even without number drift."""
    before = "Setup:\n\n```python\nprint('hello')\n```\n"
    after = "Setup:\n\n```python\nprint('world')\n```\n"
    drifts = inv.invariant_diff(before, after)
    assert drifts, "code block drift must be reported"
    assert any("code block" in d for d in drifts)


def test_myriad_unit_conserves_value():
    """Chinese myriad units and English scale words conserve the same value."""
    before = "The dataset contains 161万 check-ins.\n"
    after = "The dataset contains 1.61 million check-ins.\n"
    assert inv.invariant_diff(before, after) == []


def test_unit_followed_by_cjk_text():
    """The unit scan must not stop at a CJK character right after 万/亿."""
    before = "It contains 245 万条 trajectories and 88亿个 raw points.\n"
    after = "It contains 2.45 million trajectories and 8.8 billion raw points.\n"
    assert inv.invariant_diff(before, after) == []


def test_comma_group_conserves_value():
    """Comma grouping is presentation only; the numeric value is invariant."""
    before = "The corpus holds 20,000 trajectories.\n"
    after = "The corpus holds 2万 trajectories.\n"
    assert inv.invariant_diff(before, after) == []


def test_detects_unit_scale_drift():
    """A changed digit under a scale word is still drift."""
    before = "The dataset contains 1.61 million check-ins.\n"
    after = "The dataset contains 1.71 million check-ins.\n"
    drifts = inv.invariant_diff(before, after)
    assert drifts, "unit-scale drift must be reported"
    joined = "\n".join(drifts)
    assert "1610000" in joined and "1710000" in joined


def test_allows_directive_prose_change():
    """MyST prose directives ({note}, {tip}, {figure}) are translatable."""
    before = "```{note}\nThe tokenizer is a tool.\n```\n"
    after = "```{note}\nA tokenizer is a utility.\n```\n"
    assert inv.invariant_diff(before, after) == []


def test_checks_code_nested_in_prose_directive():
    """Code fences inside a prose directive stay machine-checked."""
    before = "````{tip}\nRun this:\n```python\nprint('hello')\n```\n````\n"
    after = "````{tip}\nRun this:\n```python\nprint('world')\n```\n````\n"
    drifts = inv.invariant_diff(before, after)
    assert drifts, "nested code drift must be reported"
    assert any("code block" in d for d in drifts)


def test_detects_link_move():
    """A link retargeted to a different anchor must be reported."""
    before = "See [the API](#api-reference) for details.\n"
    after = "See [the API](#guide) for details.\n"
    drifts = inv.invariant_diff(before, after)
    assert drifts, "link target drift must be reported"
    joined = "\n".join(drifts)
    assert "#api-reference" in joined and "#guide" in joined


def test_table_shape_drift():
    """The per-line pipe-table cell-count sequence must be conserved."""
    before = (
        "| name | description | extra |\n"
        "| ---- | ----------- | ----- |\n"
        "| foo  | bar         | baz   |\n"
    )
    after = (
        "| name | description |\n" "| ---- | ----------- |\n" "| foo  | bar         |\n"
    )
    drifts = inv.invariant_diff(before, after)
    assert drifts, "table shape drift must be reported"
    assert any("table" in d for d in drifts)


def test_docstring_stripped_dump_equal(tmp_path):
    """docstring edits alone must not change the stripped dump; a real
    literal change must.
    """
    a = tmp_path / "a.py"
    a.write_text(
        '"""Module doc, first wording."""\n'
        "\n"
        "def f():\n"
        '    """Function doc, first wording."""\n'
        "    return 42\n"
    )
    b = tmp_path / "b.py"
    b.write_text(
        '"""Module doc, rewritten entirely."""\n'
        "\n"
        "def f():\n"
        '    """Function doc, rewritten entirely."""\n'
        "    return 42\n"
    )
    c = tmp_path / "c.py"
    c.write_text(
        '"""Module doc, first wording."""\n'
        "\n"
        "def f():\n"
        '    """Function doc, first wording."""\n'
        "    return 43\n"
    )
    da = inv.docstring_stripped_dump(str(a))
    db = inv.docstring_stripped_dump(str(b))
    dc = inv.docstring_stripped_dump(str(c))
    assert da == db, "docstring-only edits must not change the stripped dump"
    assert da != dc, "a non-docstring literal change must change the stripped dump"
