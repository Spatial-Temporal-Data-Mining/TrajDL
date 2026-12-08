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

"""C12 hot-path container discipline: the ``.tolist()`` ratchet ledger.

The hot-path container rule bans full ``.tolist()`` materialization inside
per-batch/forward functions, converges boundary hand-offs onto direct
buffer/column passing, and pins the surviving materializations as a *closed,
named* exception list — construction-time scalars (RectangleBoundary
constructor inputs) and diagnostic sites (error-message / metric-label /
permutation sites). The machine check is the ratchet: the surviving
materializations live in a compliance fixture fingerprinted by
``file + scope + context digest``, only-shrink (never grow), and a reverse
tooth proves planted violations go red.

Ledger semantics (this file):

* **Face**: ``python/`` + ``scripts/`` — the contract-regulated zones.
  ``py_tests/`` is excluded: tests may
  materialize freely (matching the census).
* **Fingerprint**: ``(file, scope, digest) -> count`` — the enclosing-scope dotted
  path plus a context digest: SHA-256 of the AST dump of the innermost statement
  containing each ``.tolist()`` call, with string/number constants masked. Line
  numbers are deliberately NOT part of the key: refactors that move code,
  reformat it (black), or rename code elsewhere in the file keep the
  fingerprint; renaming a variable *inside* the fingerprinted statement,
  changing what is materialized, or adding a call all change the digest or the
  count and go red.
* **Only-shrink**: the live scan must equal the ledger exactly. A new
  ``.tolist()`` outside the ledger (new file, new shape, or the same shape added
  on top of a ledger row → count drift) is red; a ledger row whose statement
  vanished or changed shape is red too (stale row — shrink or re-anchor in the
  same commit). ``RATCHET_BASELINE_TOTAL`` caps the ledger at the ratified
  keep-set call total, so a diff that GROWS the ledger cannot pass review
  silently — growth beyond the cap requires a contract revision.

Keep set (final: 21 rows / 29 calls, scripts/ face at zero): RectangleBoundary
construction-time exceptions 1 row + diagnostic exceptions 9 rows + TALE
parity-reference face 8 rows + author-pickle ingestion 2 rows +
EmbeddingBatch row dispatch 1 row = 21 named rows, zero silent survivors;
every other former materialization site was rewritten to direct
array/buffer/Arrow construction.
"""

import ast
import hashlib
from collections import Counter
from pathlib import Path
from typing import Iterable

REPO = Path(__file__).resolve().parents[2]

#: Census zones fixed by the contract (grep python scripts *.py).
FACES = ("python", "scripts")

#: The ledger is the closed keep-set named in the module docstring.
#: Only-shrink: the ledger call total must never exceed this baseline.
#
#: Counted in CALLS (a census LINE can carry several .tolist() calls).
#: The cap sits on the CLOSED KEEP-SET total: the ledger is the ratified
#: keep-set, so growth beyond it requires a contract revision.
RATCHET_BASELINE_TOTAL = 29  # keep-set calls; grow only via contract revision


def _is_tolist_call(node: ast.AST) -> bool:
    return (
        isinstance(node, ast.Call)
        and isinstance(node.func, ast.Attribute)
        and node.func.attr == "tolist"
    )


def _mask_constants(node: ast.AST) -> ast.AST:
    """Replace string/number constants with placeholders (context-stable digests).

    Renaming variables, moving the statement, or editing a literal inside an
    already-materializing statement does not change the digest — the
    materialization itself, not the literal, is what the clause tracks.
    Identifier NAMES are kept: *what* is materialized is contract-relevant.
    """
    for sub in ast.walk(node):
        if isinstance(sub, ast.Constant):
            if isinstance(sub.value, str):
                sub.value = "s"
            elif isinstance(sub.value, (int, float, complex)) and not isinstance(
                sub.value, bool
            ):
                sub.value = 0
    return node


def _statement_scopes(tree: ast.AST) -> dict:
    """Map every node to its enclosing dotted scope (``<module>`` at top level)."""
    scopes: dict = {tree: "<module>"}

    def visit(node, prefix):
        for child in ast.iter_child_nodes(node):
            name = (
                child.name
                if isinstance(
                    child, (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef)
                )
                else None
            )
            child_prefix = f"{prefix}.{name}" if name else prefix
            scopes[child] = child_prefix
            visit(child, child_prefix)

    visit(tree, "<module>")
    return scopes


def scan_tolist_face(root: Path) -> Counter:
    """Return ``Counter[(file, scope, digest)] -> .tolist() call count`` over the face."""
    found: Counter = Counter()
    for face in FACES:
        base = root / face
        if not base.is_dir():
            continue
        for path in sorted(base.rglob("*.py")):
            if "__pycache__" in path.parts:
                continue
            rel = path.relative_to(root).as_posix()
            try:
                tree = ast.parse(path.read_text(encoding="utf-8"))
            except (SyntaxError, OSError):
                continue
            scopes = _statement_scopes(tree)
            parents: dict = {}
            for node in ast.walk(tree):
                for child in ast.iter_child_nodes(node):
                    parents[child] = node
            per_stmt: Counter = Counter()
            for node in ast.walk(tree):
                if not _is_tolist_call(node):
                    continue
                stmt = parents.get(node)
                while stmt is not None and not isinstance(stmt, ast.stmt):
                    stmt = parents.get(stmt)
                if stmt is not None:
                    per_stmt[stmt] += 1
            for stmt, count in per_stmt.items():
                digest = hashlib.sha256(
                    ast.dump(_mask_constants(stmt)).encode()
                ).hexdigest()[:16]
                found[(rel, scopes.get(stmt, "<module>"), digest)] += count
    return found


def ledger_counter(entries: Iterable[tuple]) -> Counter:
    return Counter({(f, s, d): n for f, s, d, n, _note in entries})


def diff_ledger(live: Counter, ledger: Counter):
    """Return (grown, stale): live-not-in-ledger and ledger-not-in-live."""
    grown = {k: live[k] - ledger.get(k, 0) for k in live if live[k] > ledger.get(k, 0)}
    stale = {
        k: ledger[k] - live.get(k, 0) for k in ledger if ledger[k] > live.get(k, 0)
    }
    return grown, stale


# ---------------------------------------------------------------------------
# The ratchet ledger (only-shrink; module docstring for semantics and census
# reconciliation). Columns: (file, scope, digest, count, note). The note is the
# clause tag plus a one-line human anchor; it is not part of the match key.
# ---------------------------------------------------------------------------
LEDGER: tuple = (
    (
        "python/trajdl/algorithms/blue/model.py",
        "<module>.BlueEncoder.forward",
        "7f73ae0c6eec6c3b",
        2,
        "C12-diagnostic: invalid-traj-len error message",
    ),
    (
        "python/trajdl/algorithms/deepmove.py",
        "<module>.DeepMoveTrainingFramework._accumulate_epoch_metrics",
        "9c38f401b982229c",
        3,
        "C12-diagnostic: epoch-metrics progress message",
    ),
    (
        "python/trajdl/algorithms/embeddings/tale.py",
        "<module>.SliceHuffmanForest.slice2tree",
        "bff284e94cdd004f",
        1,
        "C12-keep:TALE structural view (parity contract face)",
    ),
    (
        "python/trajdl/algorithms/embeddings/tale.py",
        "<module>.SliceHuffmanForest.slice2tree",
        "f6afc676ce370d5e",
        1,
        "C12-keep:TALE structural view (parity contract face)",
    ),
    (
        "python/trajdl/algorithms/embeddings/tale.py",
        "<module>.SliceHuffmanForest.visit2prop",
        "56a01669f0ec5ff4",
        1,
        "C12-keep:TALE structural view (parity contract face)",
    ),
    (
        "python/trajdl/algorithms/embeddings/tale.py",
        "<module>.SliceHuffmanForest.visit2prop",
        "bcfe2e31e6341462",
        1,
        "C12-keep:TALE structural view (parity contract face)",
    ),
    (
        "python/trajdl/algorithms/embeddings/tale.py",
        "<module>.SliceHuffmanForest.visit2slice",
        "3356a336566994ab",
        1,
        "C12-keep:TALE structural view (parity contract face)",
    ),
    (
        "python/trajdl/algorithms/embeddings/tale.py",
        "<module>.SliceHuffmanForest.visit2slice",
        "bdcf00e34435a77c",
        1,
        "C12-keep:TALE structural view (parity contract face)",
    ),
    (
        "python/trajdl/algorithms/embeddings/tale.py",
        "<module>.SliceHuffmanForestReference.lookup",
        "0189ddeb12130275",
        1,
        "C12-keep:TALE parity reference oracle (author port, bit-identical)",
    ),
    (
        "python/trajdl/algorithms/embeddings/tale.py",
        "<module>.SliceHuffmanForestReference.lookup",
        "f5f1d99c025c2d70",
        1,
        "C12-keep:TALE parity reference oracle (author port, bit-identical)",
    ),
    (
        "python/trajdl/datasets/modules/trajmamba.py",
        "<module>.TripColumnarStore.__post_init__",
        "6015632de46b080c",
        1,
        "C12-diagnostic: invariant assert messages",
    ),
    (
        "python/trajdl/datasets/modules/trajmamba.py",
        "<module>.TripColumnarStore.__post_init__",
        "819370ff549f9635",
        1,
        "C12-diagnostic: invariant assert messages",
    ),
    (
        "python/trajdl/datasets/modules/trajmamba.py",
        "<module>.compute_borders",
        "9c7d11fcde00a752",
        6,
        "C12-exception:RectangleBoundary construction-time scalars (the constructor-input arm of the RectangleBoundary geometry)",
    ),
    (
        "python/trajdl/datasets/modules/unitraj_convert.py",
        "<module>.frame_to_polars",
        "7e0ac18436a540d1",
        1,
        "C2-R9:author-pickle cell ingestion to schema-pinned polars columns (pending write-down resolved into the fast-path registry)",
    ),
    (
        "python/trajdl/datasets/modules/unitraj_convert.py",
        "<module>.frame_to_polars",
        "b88abcd3fa5d4abc",
        1,
        "C2-R9:author-pickle cell ingestion to schema-pinned polars columns (pending write-down resolved into the fast-path registry)",
    ),
    (
        "python/trajdl/evaluation/downstream.py",
        "<module>.EmbeddingBatch.__getitem__._take",
        "ab4fd778cb42aef4",
        1,
        "C2-R3:EmbeddingBatch int-key row dispatch (written down in the fast-path registry)",
    ),
    (
        "python/trajdl/evaluation/downstream.py",
        "<module>.FinetuneHead.fit",
        "5e77caaeecf5464c",
        1,
        "C12-diagnostic: eval random-permutation reorder",
    ),
    (
        "python/trajdl/evaluation/tasks.py",
        "<module>.build_search_indices",
        "d6136e65938e5d42",
        1,
        "C12-diagnostic: anchor-distance error message",
    ),
    (
        "python/trajdl/metrics/classification.py",
        "<module>.multi_cls_evaluation",
        "823714a30921efcf",
        1,
        "C12-diagnostic: sklearn labels argument",
    ),
    (
        "python/trajdl/metrics/classification.py",
        "<module>.multi_cls_evaluation",
        "9f963451cebbf12f",
        1,
        "C12-diagnostic: sklearn labels argument",
    ),
    (
        "python/trajdl/metrics/rank.py",
        "<module>.mean_rank_t2vec",
        "646d4d5c4c95d7d9",
        1,
        "C12-diagnostic: missing-query error message",
    ),
)


def test_tolist_ratchet_live_tree_matches_ledger():
    """C12 ratchet real-repo guard: live .tolist() census == ledger, exactly."""
    live = scan_tolist_face(REPO)
    grown, stale = diff_ledger(live, ledger_counter(LEDGER))
    problems = []
    if grown:
        problems.append(
            "new .tolist() materialization outside the C12 ratchet ledger "
            "(rewrite to array/buffer direct-pass, or amend the ratified "
            "clause — the list is closed):\n"
            + "\n".join(sorted(f"{k} x{v}" for k, v in grown.items()))
        )
    if stale:
        problems.append(
            "stale C12 ratchet rows — the fingerprinted statement is gone or "
            "changed shape; shrink or re-anchor the row in the same commit:\n"
            + "\n".join(sorted(f"{k} x{v}" for k, v in stale.items()))
        )
    assert not problems, "\n".join(problems)


def test_tolist_ratchet_only_shrink_and_not_vacuous():
    """Baseline cap (only-shrink) + non-vacuity of both sides of the scan."""
    total = sum(n for _f, _s, _d, n, _note in LEDGER)
    assert total <= RATCHET_BASELINE_TOTAL, (
        f"the ratchet ledger grew past its ratified baseline "
        f"({total} > {RATCHET_BASELINE_TOTAL}) — C12 is only-shrink"
    )
    live = scan_tolist_face(REPO)
    assert sum(live.values()) > 0, "the scan found no .tolist() at all — face broken"
    # The benchmark face is columnar end to end: it is at zero from here on
    # and must stay at zero (stronger than the original liveness claim).
    assert not any(k[0].startswith("scripts/") for k in live), (
        "new .tolist() under scripts/** — the benchmark face is closed; "
        "keep it columnar"
    )


# ---------------------------------------------------------------------------
# Teeth (reverse tooth per house pattern): planted violations are detected by
# the same scan + diff functions used by the real-repo guard.
# ---------------------------------------------------------------------------


def _plant_synthetic_face(root: Path) -> None:
    prod = root / "python" / "trajdl" / "modules"
    prod.mkdir(parents=True)
    (prod / "hot_ok.py").write_text(
        "import numpy as np\n"
        "def collate(batch):\n"
        "    lens = np.arange(3)\n"
        "    return lens.tolist()  # ledgered point\n",
        encoding="utf-8",
    )
    (prod / "hot_new.py").write_text(
        "import numpy as np\n"
        "def forward(x):\n"
        "    return x.sum(axis=0).tolist()  # RED: outside the ledger\n",
        encoding="utf-8",
    )
    (prod / "dup_shape.py").write_text(
        "import numpy as np\n"
        "def collate(batch):\n"
        "    a = np.arange(3)\n"
        "    # one statement, two identical-shape calls: ledger count must be 2\n"
        "    return a.tolist(), a.tolist()\n",
        encoding="utf-8",
    )
    scripts = root / "scripts"
    scripts.mkdir(parents=True)
    (scripts / "moved_ok.py").write_text(
        "# header comment\n"
        "import numpy as np\n"
        "\n"
        "\n"
        "def convert(rows):\n"
        "    vals = np.arange(2)\n"
        "    # the statement moved lines after the ledger row was cut; the\n"
        "    # digest keys on statement context, not line numbers: green\n"
        "    return vals.tolist()\n",
        encoding="utf-8",
    )


def _ledger_from_live_minus_reds(root: Path) -> tuple:
    """Cut a ledger from the planted tree: cover the OK points, under-count the
    dup_shape point (1 vs. live 2), and append one stale row.
    """
    live = scan_tolist_face(root)
    rows = []
    for (f, s, d), n in sorted(live.items()):
        if "hot_new.py" in f:
            continue  # leave the planted new point un-ledged
        rows.append((f, s, d, 1 if "dup_shape.py" in f else n, "anchor"))
    rows.append(
        ("python/trajdl/modules/gone.py", "old_scope", "0" * 16, 1, "stale planted")
    )
    return tuple(rows)


def test_teeth_planted_new_tolist_goes_red(tmp_path):
    _plant_synthetic_face(tmp_path)
    live = scan_tolist_face(tmp_path)
    grown, stale = diff_ledger(
        live, ledger_counter(_ledger_from_live_minus_reds(tmp_path))
    )
    assert any(
        "hot_new.py" in k[0] for k in grown
    ), f"planted un-ledged .tolist() not caught: {grown}"
    assert any(
        "dup_shape.py" in k[0] and v == 1 for k, v in grown.items()
    ), f"count drift on a ledgered shape not caught: {grown}"
    assert stale, "planted stale ledger row not reported"


def test_teeth_moved_statement_stays_matched(tmp_path):
    """Benign refactors (line moves, comments, reformatting) must NOT false-red."""
    _plant_synthetic_face(tmp_path)
    live = scan_tolist_face(tmp_path)
    ledger = ledger_counter(_ledger_from_live_minus_reds(tmp_path))
    grown, _ = diff_ledger(live, ledger)
    assert not any(
        "moved_ok.py" in k[0] for k in grown
    ), f"relocated statement false-reds the ratchet: {grown}"
    ok = [k for k in live if k[0].endswith("hot_ok.py")]
    assert ok and all(live[k] == ledger.get(k, 0) for k in ok)


def test_teeth_renamed_receiver_inside_statement_goes_red(tmp_path):
    """The fingerprint is context-sensitive: swapping the materialized object is
    a new materialization, not a move.
    """
    _plant_synthetic_face(tmp_path)
    ledger = ledger_counter(_ledger_from_live_minus_reds(tmp_path))
    (tmp_path / "python/trajdl/modules/hot_ok.py").write_text(
        "import numpy as np\n"
        "def collate(batch):\n"
        "    other = np.arange(3)\n"
        "    return other.tolist()  # renamed receiver: digest changes\n",
        encoding="utf-8",
    )
    after = scan_tolist_face(tmp_path)
    grown, stale = diff_ledger(after, ledger)
    assert any("hot_ok.py" in k[0] for k in grown) and any(
        "hot_ok.py" in k[0] for k in stale
    ), "renaming the materialized object slipped through the ratchet"
