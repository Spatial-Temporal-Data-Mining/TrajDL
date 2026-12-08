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
"""Guard the script entry-point exit convention.

Every ``scripts/**/*.py`` file that layers a ``main`` behind the
``if __name__ == "__main__":`` guard must spell the call in exactly one of
two shapes:

* ``main()`` — ``main`` takes no arguments;
* ``sys.exit(main())`` — ``main`` takes no arguments and returns ``int``.

Never ``main(sys.argv)`` / ``main(sys.argv[1])`` (the arguments belong to
``sys.argv``, read inside ``main``) and never ``sys.exit(main(...))`` with a
non-empty argument list.

The scan is anchored on the repo root and carries non-vacuity controls: a
floor on the scanned script count, a named anchor file that must be visible,
and a floor on the number of ``__main__`` blocks seen, so a broken scan root
cannot turn the guard into a silent pass.
"""

import ast
import os
from pathlib import Path

REPO = Path(os.environ.get("TRAJDL_REPO_ROOT") or Path(__file__).resolve().parents[2])

# A file the scan must see, and whose ``__main__`` block must be visible to
# the walker (positive control for the AST traversal below).
ANCHOR = "scripts/benchmark/trjsr/scripts/pick_best_ckpt.py"

# The shipped tree carries 51 script modules (46 with a ``__main__`` block);
# these floors catch a collapsed or relocated scan root.
SCRIPT_FLOOR = 20
MAIN_BLOCK_FLOOR = 40


def _scripts():
    return sorted(REPO.glob("scripts/**/*.py"))


def _main_guards():
    """Yield ``(path, node)`` for every top-level ``__name__ == "__main__"``."""
    for p in _scripts():
        tree = ast.parse(p.read_text(encoding="utf-8"), filename=str(p))
        for node in tree.body:
            if not isinstance(node, ast.If):
                continue
            test = node.test
            if (
                isinstance(test, ast.Compare)
                and isinstance(test.left, ast.Name)
                and test.left.id == "__name__"
            ):
                yield p, node


def _main_block_statements():
    """Yield ``(path, stmt)`` for every statement inside a ``__main__`` guard."""
    for p, node in _main_guards():
        for stmt in node.body:
            yield p, stmt


def _is_bare_main_call(call):
    return (
        isinstance(call.func, ast.Name)
        and call.func.id == "main"
        and not call.args
        and not call.keywords
    )


def _is_sys_exit_call(call):
    return (
        isinstance(call.func, ast.Attribute)
        and call.func.attr == "exit"
        and isinstance(call.func.value, ast.Name)
        and call.func.value.id == "sys"
    )


def test_entrypoint_exit_convention():
    bad = []
    for p, stmt in _main_block_statements():
        if not isinstance(stmt, ast.Expr) or not isinstance(stmt.value, ast.Call):
            continue
        call = stmt.value
        where = f"{p.relative_to(REPO)}:{stmt.lineno}"
        if isinstance(call.func, ast.Name) and call.func.id == "main":
            if call.args or call.keywords:
                bad.append(f"{where}: main() must take no args")
        elif _is_sys_exit_call(call):
            inner = call.args[0] if call.args else None
            if not (
                isinstance(inner, ast.Call)
                and _is_bare_main_call(inner)
                and not call.keywords
            ):
                bad.append(f"{where}: only sys.exit(main()) is allowed")
    assert bad == [], "\n".join(bad)


def test_int_entrypoint_returns_int():
    for p in _scripts():
        src = p.read_text(encoding="utf-8")
        if "sys.exit(main())" not in src:
            continue
        tree = ast.parse(src, filename=str(p))
        for node in tree.body:
            if isinstance(node, ast.FunctionDef) and node.name == "main":
                where = f"{p.relative_to(REPO)}:{node.lineno}"
                annotation = node.returns
                assert (
                    isinstance(annotation, ast.Name) and annotation.id == "int"
                ), f"{where}: main() called via sys.exit must be annotated -> int"


def test_scan_is_not_vacuous():
    files = _scripts()
    assert len(files) > SCRIPT_FLOOR, f"only {len(files)} scripts scanned under {REPO}"

    anchor = REPO / ANCHOR
    assert anchor in files, f"anchor file missing from scan: {ANCHOR}"

    guards = list(_main_guards())
    assert (
        len(guards) >= MAIN_BLOCK_FLOOR
    ), f"only {len(guards)} __main__ blocks seen; the AST walk is not reaching them"

    # Positive control: the anchor's guard body must be visible to the walker.
    anchor_stmts = [stmt for p, stmt in _main_block_statements() if p == anchor]
    assert anchor_stmts, f"no __main__ statement harvested from {ANCHOR}"
