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
"""Forbid a class whose base name equals its own name.

``class FourierEncode(FourierEncode):`` is legal Python (the base is resolved
before the class name is bound, so it picks up an earlier import), but it reads
as self-inheritance and hides that the base is an external type.  The modules
that shim the shared ``embeddings.position`` classes must alias the import
(``from ..embeddings.position import FourierEncode as _SharedFourierEncode``)
and name the alias as the base.

The scan covers the shipped code roots only (``python/`` and ``scripts/``);
vendored upstream copies are exempt, matching the other dev-side compliance
scans.  A vacuity assertion keeps a broken scan root from turning the guard
into a silent pass.
"""

import ast
import os
from pathlib import Path

REPO = Path(os.environ.get("TRAJDL_REPO_ROOT") or Path(__file__).resolve().parents[2])

# A file with several classes, used to prove the scan reaches real class
# definitions (see the non-vacuity test below).
KNOWN_MULTI_CLASS_FILE = "python/trajdl/algorithms/embeddings/position.py"


def _files():
    return [
        p
        for p in (*REPO.glob("python/**/*.py"), *REPO.glob("scripts/**/*.py"))
        if "_vendor" not in p.parts
    ]


def _self_inheriting_classes(text):
    hits = []
    for node in ast.walk(ast.parse(text)):
        if isinstance(node, ast.ClassDef):
            for base in node.bases:
                if isinstance(base, ast.Name) and base.id == node.name:
                    hits.append(node.lineno)
    return hits


def test_class_does_not_inherit_from_itself():
    hits = []
    for p in _files():
        for lineno in _self_inheriting_classes(p.read_text(encoding="utf-8")):
            hits.append(f"{p.relative_to(REPO)}:{lineno}")
    assert hits == []


def test_scan_reaches_real_class_definitions():
    files = _files()
    # The shipped tree carries well over a hundred modules; a handful means the
    # scan root is broken and the guard above would pass vacuously.
    assert len(files) >= 100

    multi_class = REPO / KNOWN_MULTI_CLASS_FILE
    assert multi_class in files
    assert len(_self_inheriting_classes(multi_class.read_text(encoding="utf-8"))) == 0

    class_count = 0
    for p in files:
        for node in ast.walk(ast.parse(p.read_text(encoding="utf-8"))):
            if isinstance(node, ast.ClassDef):
                class_count += 1
    assert class_count >= 100
