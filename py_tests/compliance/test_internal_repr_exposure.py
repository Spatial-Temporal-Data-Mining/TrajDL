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

"""Dataset internal representation never leaks.

``core_table`` / ``feature_table`` are the Arrow datasets' *internal* vocabulary:
the attributes carry the invariants the accessors enforce (row alignment,
coord-system anchoring, slice consistency), so cross-module code reads them
exclusively through the accessor route — ``.seq`` / ``.entity_id`` / ``.ts_seq``
/ ``.get_feature()`` / ``.get_feature_column()`` / ``.feature_names`` /
``.set_feature_table()``.  The ratified tooth is an AST scan: **zero attribute
reads** of ``.core_table`` / ``.feature_table`` outside the ``datasets/arrow/``
package.

Zone decisions (clause text + house precedent):

* ``python/trajdl/datasets/arrow/`` is the legal-cohabitation zone: the
  attributes are defined there and its own internals (``share`` /
  ``load_from_shm`` / ``save`` / the slicing paths) legitimately carry them.
  The ``test_arrow_cohabitation_zone_is_live`` guard keeps that exclusion from
  masking nothing if the internals ever move.
* ``scripts/`` is inside the zero-hit face (it joins the product face: a script
  reaching into dataset internals is exactly the R7/R8 class the clause names).
* ``py_tests/`` keeps white-box anchors on purpose: the tests under
  ``py_tests/datasets/arrow/`` verify the internal carriers directly — the same
  sanctioned-anchor precedent as the product-pandas-zero guard.
* Only ``Load`` context is judged (the clause reads 属性读, "attribute read");
  a write like ``ds.feature_table = t`` in addition bypasses the row-alignment
  invariant of ``set_feature_table`` but lands outside this clause's letter.

Repo root derives from this file's location, overridable via
``TRAJDL_REPO_ROOT``; scan functions are root-parameterized so the teeth
(synthetic tmp trees) and the real-repo guards share one code path (house
pattern of the sibling compliance guards).
"""

import ast
import os
from pathlib import Path

REPO = Path(os.environ.get("TRAJDL_REPO_ROOT") or Path(__file__).resolve().parents[2])

#: The internal-carrier attribute names (the clause's named vocabulary).
INTERNAL_ATTRS = ("core_table", "feature_table")

#: Zero-hit faces (product face + scripts face).
FACES = ("python/trajdl", "scripts")

#: Legal-cohabitation package: internal reads there are the clause's exemption
#: class (``share`` / ``load_from_shm`` / persistence internals live there).
ARROW_PACKAGE_PREFIX = "python/trajdl/datasets/arrow/"


def _parse(path: Path) -> ast.Module | None:
    try:
        return ast.parse(path.read_text(encoding="utf-8"), filename=str(path))
    except (SyntaxError, OSError):
        return None  # unparsable files report nothing (the syntax gates own that)


def _zone_files(root: Path, include_arrow: bool = False) -> list[Path]:
    files: list[Path] = []
    for face in FACES:
        files.extend(sorted((root / face).rglob("*.py")))
    files = [f for f in files if "__pycache__" not in f.parts]
    if include_arrow:
        return files
    return [
        f
        for f in files
        if f.relative_to(root).as_posix().startswith(ARROW_PACKAGE_PREFIX) is False
    ]


def scan_internal_repr_reads(root: Path, include_arrow: bool = False) -> list[str]:
    """Return ``file:line attr`` for every ``.core_table``/``.feature_table`` read.

    Judgment face: ``FACES`` minus the legal-cohabitation arrow package (unless
    ``include_arrow``, which widens to the raw scan used by the zone-liveness
    guard).
    """
    violations: list[str] = []
    for path in _zone_files(root, include_arrow=include_arrow):
        tree = _parse(path)
        if tree is None:
            continue
        rel = path.relative_to(root).as_posix()
        for node in ast.walk(tree):
            if (
                isinstance(node, ast.Attribute)
                and node.attr in INTERNAL_ATTRS
                and isinstance(node.ctx, ast.Load)
            ):
                violations.append(f"{rel}:{node.lineno} {node.attr}")
    return violations


# ---------------------------------------------------------------------------
# Real-repo guards
# ---------------------------------------------------------------------------


def test_no_internal_repr_reads_outside_arrow_package():
    """C11 real-repo guard: zero ``.core_table``/``.feature_table`` reads outside
    ``datasets/arrow/`` on the product and scripts faces.

    Permanent gate: a new consumer of dataset columns goes through the
    accessor route (``.seq`` / ``.feature_names`` / ``.get_feature_column()`` /
    ``.get_feature()`` / ``.set_feature_table()``), not the internal attributes.
    """
    violations = scan_internal_repr_reads(REPO)
    assert not violations, (
        "dataset internal representation read outside datasets/arrow/ "
        "(clause C11); route through the dataset accessors:\n" + "\n".join(violations)
    )


def test_arrow_cohabitation_zone_is_live():
    """Anti-rot guard for the exclusion itself: the arrow package must still be
    where the internal reads live (``share`` / ``load_from_shm`` / persistence).

    If the raw scan ever stops hitting the excluded package, the exemption
    masks nothing and this guard fails so the zone decision gets re-argued
    instead of silently outliving its justification.
    """
    all_hits = scan_internal_repr_reads(REPO, include_arrow=True)
    judged = set(scan_internal_repr_reads(REPO))
    inside = [v for v in all_hits if v not in judged]
    assert inside, (
        "the datasets/arrow/ exclusion carries no internal reads anymore — "
        "re-argue the legal-cohabitation zone (clause C11)"
    )


# ---------------------------------------------------------------------------
# Teeth: a synthetic tree must be detected by the exact same scan function.
# ---------------------------------------------------------------------------


def _plant_synthetic_face(root: Path) -> None:
    consumer = root / "python" / "trajdl" / "datasets" / "modules"
    consumer.mkdir(parents=True)
    (consumer / "bad_core.py").write_text(
        "def build(ds):\n"
        "    return ds.core_table.column('seq')  # RED: internal carrier read\n",
        encoding="utf-8",
    )
    (consumer / "bad_feature.py").write_text(
        "def labels(ds):\n"
        "    ft = ds.feature_table  # RED: internal carrier read\n"
        "    return ft['call_type']\n",
        encoding="utf-8",
    )
    (consumer / "ok_accessor.py").write_text(
        "def build(ds):\n"
        "    names = ds.feature_names  # accessor face: green\n"
        "    col = ds.get_feature_column('call_type')  # accessor: green\n"
        "    one = ds.get_feature(0, 'call_type')  # accessor: green\n"
        "    ds.set_feature_table(None)  # Store-name call, not an attr read: green\n"
        "    return ds.seq, ds.ts_seq, names, col, one\n",
        encoding="utf-8",
    )
    arrow = root / ARROW_PACKAGE_PREFIX
    arrow.mkdir(parents=True)
    (arrow / "abstract.py").write_text(
        "class BaseArrowDataset:\n"
        "    def share(self):\n"
        "        return self.core_table, self.feature_table  # cohabitation: green\n",
        encoding="utf-8",
    )
    scripts = root / "scripts"
    scripts.mkdir(parents=True)
    (scripts / "bad_script.py").write_text(
        "def dump(ds):\n"
        "    return ds.core_table  # RED: scripts face is judged too\n",
        encoding="utf-8",
    )


def test_teeth_planted_internal_repr_reads_go_red(tmp_path):
    _plant_synthetic_face(tmp_path)
    violations = set(scan_internal_repr_reads(tmp_path))
    assert violations == {
        "python/trajdl/datasets/modules/bad_core.py:2 core_table",
        "python/trajdl/datasets/modules/bad_feature.py:2 feature_table",
        "scripts/bad_script.py:2 core_table",
    }, f"unexpected violation set: {sorted(violations)}"


def test_teeth_accessor_route_and_cohabitation_stay_green(tmp_path):
    _plant_synthetic_face(tmp_path)
    violations = scan_internal_repr_reads(tmp_path)
    assert not any(
        v.startswith("python/trajdl/datasets/modules/ok_") for v in violations
    )
    assert not any(v.startswith("python/trajdl/datasets/arrow/") for v in violations)
    # the raw scan additionally reports the cohabitation hits (zone-liveness
    # guard's basis) — the judged face stays zero for them:
    raw = set(scan_internal_repr_reads(tmp_path, include_arrow=True))
    assert "python/trajdl/datasets/arrow/abstract.py:3 core_table" in raw
    assert "python/trajdl/datasets/arrow/abstract.py:3 feature_table" in raw
