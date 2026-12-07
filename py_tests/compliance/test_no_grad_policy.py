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
"""Forbid ``@torch.no_grad()`` on loss-computing Lightning steps.

A step that returns a loss must build an autograd graph; decorating it with
``no_grad`` silently detaches the loss, so training either errors out at
``backward()`` or, worse, optimizes nothing.  The inverse rule -- inference and
embedding extraction should carry the decorator -- is a convention, not a
mechanical one, so only the forbidden half is machine-guarded here.

Three
documented exceptions keep a ``with torch.no_grad():`` block inside a mixed
method (moco's key branch, deepmove's eval step, gmvsae's checkpoint copy);
they are reasons-first registrations, not a generic block allowance.

The scan covers the shipped package (``python/trajdl``); vendored upstream
copies (``_vendor/``) are exempt, matching the other dev-side compliance scans.
A vacuity assertion keeps a broken scan root from turning the guard into a
silent pass.
"""

import ast
import os
from pathlib import Path

REPO = Path(os.environ.get("TRAJDL_REPO_ROOT") or Path(__file__).resolve().parents[2])

STEP_NAMES = {
    "training_step",
    "validation_step",
    "test_step",
    "predict_step",
    "compute_loss",
    "_compute_loss",
}

# Files known to define a loss-computing step, used to prove the scan reaches
# real step definitions (see the non-vacuity test below).
KNOWN_STEP_FILES = (
    "python/trajdl/algorithms/abstract.py",  # BaseLightningModel.test_step
    "python/trajdl/algorithms/deepmove.py",  # compute_loss + training_step
    "python/trajdl/algorithms/w2v.py",  # _compute_loss (the underscore variant)
)


def _scanned_files():
    return sorted(
        p for p in REPO.glob("python/trajdl/**/*.py") if "_vendor" not in p.parts
    )


def _no_grad_decorated(func: ast.AST) -> bool:
    for dec in getattr(func, "decorator_list", []):
        node = dec.func if isinstance(dec, ast.Call) else dec
        if isinstance(node, ast.Attribute) and node.attr == "no_grad":
            return True
        if isinstance(node, ast.Name) and node.id == "no_grad":
            return True
    return False


def _step_functions(tree):
    return [
        node
        for node in ast.walk(tree)
        if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef))
        and node.name in STEP_NAMES
    ]


def _steps_in(path):
    return _step_functions(
        ast.parse(path.read_text(encoding="utf-8"), filename=str(path))
    )


def test_no_no_grad_on_loss_computing_steps():
    hits = [
        f"{p.relative_to(REPO)}:{n.lineno}"
        for p in _scanned_files()
        for n in _steps_in(p)
        if _no_grad_decorated(n)
    ]
    # Sorted: ``ast.walk`` is breadth-first, so a RED run would otherwise list
    # the same offenders in an unstable order.
    hits.sort()
    assert not hits, "no_grad on loss-computing steps:\n" + "\n".join(hits)


def test_scan_reaches_real_step_definitions():
    files = _scanned_files()
    # The shipped package carries well over a hundred modules; a handful means
    # the scan root is broken and the guard above would pass vacuously.
    assert len(files) > 100, f"scan root yielded only {len(files)} files"

    for name in KNOWN_STEP_FILES:
        assert REPO / name in files, f"{name} is not in the scan"

    visited = []
    for p in files:
        visited.extend(_steps_in(p))
    # Every Lightning module has at least one step; a floor of 15 leaves room
    # for future refactors while still proving the scan parses step defs.
    assert len(visited) >= 15, f"scan visited only {len(visited)} step definitions"

    # Both spellings must be exercised: a scan that only ever sees
    # ``training_step`` would miss a decorated ``_compute_loss``.
    names = {node.name for node in visited}
    missing = {"training_step", "compute_loss", "_compute_loss"} - names
    assert not missing, f"scan never visited {sorted(missing)}"
