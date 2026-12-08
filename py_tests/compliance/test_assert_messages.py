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
"""Require a message on every ``assert`` in the shipped package.

``assert cond`` alone is nearly undebuggable: the traceback says only that the
condition was false, not which invariant was violated or which two values
disagreed.  ``assert cond, "msg"`` makes an internal invariant failure state
its own diagnosis.

The rule: an
``assert`` is for internal invariants only -- public parameters are validated
with ``ValueError`` and dependency guards raise ``RuntimeError`` with install
guidance, because ``python -O`` strips ``assert`` statements entirely.

The scan covers the shipped package (``python/trajdl``); vendored upstream
copies (``_vendor/``) are exempt, matching the other dev-side compliance
scans.  A vacuity assertion keeps a broken scan root from turning the guard
into a silent pass.
"""

import ast
import os
from pathlib import Path

REPO = Path(os.environ.get("TRAJDL_REPO_ROOT") or Path(__file__).resolve().parents[2])

# A file with several asserts, used to prove the scan reaches real assert
# statements (see the non-vacuity test below).
KNOWN_MULTI_ASSERT_FILE = "python/trajdl/algorithms/trajmamba/mamba_block.py"


def _scanned_files():
    return sorted(
        p for p in REPO.glob("python/trajdl/**/*.py") if "_vendor" not in p.parts
    )


def _asserts(text, filename):
    return [
        node
        for node in ast.walk(ast.parse(text, filename=filename))
        if isinstance(node, ast.Assert)
    ]


def test_every_product_assert_has_a_message():
    offenders: list[tuple[str, int]] = []
    for p in _scanned_files():
        for node in _asserts(p.read_text(encoding="utf-8"), str(p)):
            if node.msg is None:
                offenders.append((str(p.relative_to(REPO)), node.lineno))
    # Sorted by (file, line): ``ast.walk`` is breadth-first, so without this a
    # RED run would list the same offenders in an unstable order.
    offenders.sort()
    assert not offenders, "assert statements without a message:\n" + "\n".join(
        f"{path}:{lineno}" for path, lineno in offenders
    )


def test_scan_reaches_real_assert_statements():
    files = _scanned_files()
    # The shipped package carries well over a hundred modules; a handful means
    # the scan root is broken and the guard above would pass vacuously.
    assert len(files) > 100, f"scan root yielded only {len(files)} files"

    multi_assert = REPO / KNOWN_MULTI_ASSERT_FILE
    assert multi_assert in files, f"{KNOWN_MULTI_ASSERT_FILE} is not in the scan"

    # Task 11 replaces 8 of this file's 12 asserts with typed raises, leaving 4
    # (lines 281/283/332/573); the floor must stay below the post-fix count.
    per_file = len(
        _asserts(multi_assert.read_text(encoding="utf-8"), KNOWN_MULTI_ASSERT_FILE)
    )
    assert per_file >= 3, f"{KNOWN_MULTI_ASSERT_FILE} yielded {per_file} asserts"

    assert_count = 0
    for p in files:
        assert_count += len(_asserts(p.read_text(encoding="utf-8"), str(p)))
    # Tasks 11/12 *replace* statements with typed raises rather than adding
    # message text, so the tree-wide count drops to roughly 20 once the guard
    # turns green.  The floor sits below that; it only proves the scan parses
    # real statements, it is not a count ratchet.
    assert assert_count >= 15, f"scan parsed only {assert_count} asserts"
