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

"""DR1-P8 shipped-code unpickle ratchet: the raw-pickle-read ledger.

The DR-1 data-redline family delta-guards raw TABULAR
reads; the pickle read-face is its declared blind spot (DR-1's token set
lists pickle as NOT-a-token).  This gate closes that face on the shipped
code, added by the P8 external-file-read hygiene wave in the same closed
ledger / only-shrink style the family uses (DR-1 whitelist, C12 ratchet):
the package body (``python/trajdl/**``) may only unpickle through the
*sanctioned doors* the P-program ratified — every surviving raw-read form
is pinned here as a closed, annotated ledger and the ratchet only shrinks.

Scan (AST, so comments/strings can neither hide a site nor fake one):

* ``pickle.load`` / ``pickle.loads`` — module-attribute or from-import call
  forms (``pickle.load(f)``, ``from pickle import loads; loads(b)``);
* ``pandas.read_pickle`` — module-attribute (alias-aware) and from-import;
* gensim model loading (``Word2Vec.load`` / ``KeyedVectors.load`` /
  ``Word2VecModel.load``) — these read through pickle internally, so the
  call itself is an unpickle site.  Constructors and ``.save()`` are not.

``torch.load`` is deliberately NOT a ledger form: its safe arm
(``weights_only=True``) is the house rule and the unsafe arm is governed by
the per-module trust doors (P2/P5) plus DR1 on the benchmark face.

Ledger semantics (mirrors the C12 ratchet shape):

* **Key**: ``(file, form) -> count``.  A new site in a ledgered file/form
  raises the count and goes red; a new file/form pair goes red; a removed
  site leaves a stale row and goes red (shrink or re-anchor in the same
  commit).
* **Only-shrink**: ``RATCHET_BASELINE_TOTAL`` caps the ledger at the ratified
  survivor total (6 calls, shrunk from 7 when the trajsimi simi door was
  retired per ruling 7); growth beyond it requires a contract revision.
* **Sanctioned faces only**: every ledger row carries the door that permits
  it (P1 unitraj author-pickle door, P3 tokenizer legacy door, P5
  legacy-opt-in doors for the TALE forest / tuler user-map pkls, P6 gensim
  pickle door).  The owner ruling's Lightning-checkpoint
  permit lives entirely in the ``torch.load`` arm, which is why no
  ``pickle.*`` row in this ledger points at a checkpoint face.
* ``py_tests/`` and the contributor zone are outside the face: tests may
  unpickle fixtures, and the contributor zone got its own refuse-by-default
  gate (the trajcl experiments trust helper) in the same P8 wave.
"""

import ast
from collections import Counter
from pathlib import Path
from typing import Iterable

REPO = Path(__file__).resolve().parents[2]

#: The regulated face: the package body (see module docstring).
FACES = ("python/trajdl",)

#: Ledger call total baseline — the ratified survivors.  Only-shrink.
#: 7 → 6 on 2026-12-03: the trajsimi simi door was retired (ruling 7).
RATCHET_BASELINE_TOTAL = 6

#: gensim model classes whose ``.load()`` is pickle-based.
GENSIM_LOAD_CLASSES = frozenset({"Word2Vec", "KeyedVectors", "Word2VecModel"})

#: Trust-door forms recognized by the scan.
FORMS = ("pickle.load", "pickle.loads", "pandas.read_pickle", "gensim.load")


def _scan_file(tree: ast.AST) -> Counter:
    """``Counter[form]`` of raw unpickle calls in one parsed module."""
    found: Counter = Counter()
    module_alias: dict = {}  # local name -> top-level module (pickle/pandas)
    bound: dict = {}  # local name -> form (from-import of a pickle/pandas fn)
    gensim_alias: set = set()  # local names bound to a gensim model class
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            for a in node.names:
                top = a.name.split(".")[0]
                if top in ("pickle", "pandas"):
                    module_alias[a.asname or top] = top
        elif isinstance(node, ast.ImportFrom):
            if node.level:
                continue
            top = (node.module or "").split(".")[0]
            if top == "pickle":
                for a in node.names:
                    if a.name in ("load", "loads"):
                        bound[a.asname or a.name] = "pickle." + a.name
            elif top == "pandas":
                for a in node.names:
                    if a.name == "read_pickle":
                        bound[a.asname or a.name] = "pandas.read_pickle"
            elif top == "gensim":
                for a in node.names:
                    if a.name in GENSIM_LOAD_CLASSES:
                        gensim_alias.add(a.asname or a.name)
    for node in ast.walk(tree):
        if not isinstance(node, ast.Call):
            continue
        func = node.func
        if isinstance(func, ast.Name):
            if func.id in bound:
                found[bound[func.id]] += 1
        elif isinstance(func, ast.Attribute) and isinstance(func.value, ast.Name):
            base, attr = func.value.id, func.attr
            if base in module_alias:
                mod = module_alias[base]
                if mod == "pickle" and attr in ("load", "loads"):
                    found["pickle." + attr] += 1
                elif mod == "pandas" and attr == "read_pickle":
                    found["pandas.read_pickle"] += 1
            elif (
                base in GENSIM_LOAD_CLASSES or base in gensim_alias
            ) and attr == "load":
                found["gensim.load"] += 1
    return found


def scan_pickle_face(root: Path) -> Counter:
    """``Counter[(file, form)] -> call count`` over the regulated faces."""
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
            for form, n in _scan_file(tree).items():
                found[(rel, form)] += n
    return found


def ledger_counter(entries: Iterable[tuple]) -> Counter:
    return Counter({(f, form): n for f, form, n, _note in entries})


def diff_ledger(live: Counter, ledger: Counter):
    """Return (grown, stale): live-not-in-ledger and ledger-not-in-live."""
    grown = {k: live[k] - ledger.get(k, 0) for k in live if live[k] > ledger.get(k, 0)}
    stale = {
        k: ledger[k] - live.get(k, 0) for k in ledger if ledger[k] > live.get(k, 0)
    }
    return grown, stale


# ---------------------------------------------------------------------------
# The ratchet ledger (only-shrink; anchored honestly to the live tree at
# P8-anchor time: 7 calls / 6 files / 6 rows, every one a sanctioned door).
# Columns: (file, form, count, note).  The note names the permitting door;
# it is not part of the match key.
# ---------------------------------------------------------------------------
LEDGER: tuple = (
    (
        "python/trajdl/algorithms/embeddings/base.py",
        "gensim.load",
        2,
        "P6 door: Word2Vec.load/KeyedVectors.load behind allow_gensim_pickle"
        " (refuse-by-default + granted-warns)",
    ),
    (
        "python/trajdl/algorithms/embeddings/tale.py",
        "pickle.load",
        1,
        "P5 door: legacy SliceHuffmanForest pickle behind"
        " allow_legacy_pickle_forest (open npz format is the primary face)",
    ),
    (
        "python/trajdl/datasets/modules/tuler.py",
        "pickle.loads",
        1,
        "P5 door: tuler legacy user-map pickle behind"
        " allow_legacy_pickle_user_map (open JSON user-map face is primary)",
    ),
    (
        "python/trajdl/datasets/modules/unitraj_convert.py",
        "pickle.load",
        1,
        "P1 door: third-party author frame pickle behind"
        " allow_third_party_pickle (opt-in + granted-warns)",
    ),
    (
        "python/trajdl/tokenizers/serialization.py",
        "pickle.loads",
        1,
        "P3 door: tokenizer legacy pickle (authorized-class gate + deprecation"
        " warning; JSON save_pretrained face is the primary format)",
    ),
)

#: Every ledger row must name its permitting door.
_DOOR_TAGS = ("P1", "P3", "P5", "P6")


def test_pickle_ratchet_live_tree_matches_ledger():
    """Ratchet guard: live unpickle census == ledger, exactly (only-shrink)."""
    live = scan_pickle_face(REPO)
    grown, stale = diff_ledger(live, ledger_counter(LEDGER))
    problems = []
    if grown:
        problems.append(
            "new raw pickle read outside the DR1-P8 ratchet ledger — ship an"
            " open format instead, or (exceptionally) amend the ratified door"
            " list — the ledger is closed:\n"
            + "\n".join(sorted(f"{k} x{v}" for k, v in grown.items()))
        )
    if stale:
        problems.append(
            "stale DR1-P8 ratchet rows — the fingerprinted read is gone or"
            " changed form; shrink or re-anchor the row in the same commit:\n"
            + "\n".join(sorted(f"{k} x{v}" for k, v in stale.items()))
        )
    assert not problems, "\n".join(problems)


def test_pickle_ratchet_only_shrink_and_not_vacuous():
    """Baseline cap (only-shrink) + non-vacuity + every row names a door."""
    total = sum(n for _f, _form, n, _note in LEDGER)
    assert total <= RATCHET_BASELINE_TOTAL, (
        f"the ratchet ledger grew past its ratified baseline "
        f"({total} > {RATCHET_BASELINE_TOTAL}) — DR1-P8 is only-shrink"
    )
    assert all(any(tag in note for tag in _DOOR_TAGS) for *_rest, note in LEDGER), (
        "a DR1-P8 ledger row lost its permitting-door note — every surviving"
        " raw pickle read must name the sanctioned face that allows it"
    )
    live = scan_pickle_face(REPO)
    assert sum(live.values()) > 0, "the scan found no pickle reads at all — face broken"
    assert all(
        form in FORMS for _f, form in live
    ), f"scan produced an off-contract form: {sorted({f for _f, f in live} - set(FORMS))}"


# ---------------------------------------------------------------------------
# Teeth (reverse teeth per the house ratchet pattern): planted violations are
# caught by the same scan + diff the real-repo guard uses.
# ---------------------------------------------------------------------------


def _plant_synthetic_face(root: Path) -> None:
    prod = root / "python" / "trajdl" / "mods"
    prod.mkdir(parents=True)
    (prod / "legacy_door_ok.py").write_text(
        "import pickle\n"
        "def load_sidecar(path):\n"
        "    with open(path, 'rb') as f:\n"
        "        return pickle.load(f)  # ledgered sanctioned door\n",
        encoding="utf-8",
    )
    (prod / "brand_new.py").write_text(
        "import pickle\n"
        "def sneaky(blob):\n"
        "    return pickle.loads(blob)  # RED: outside the ledger\n",
        encoding="utf-8",
    )
    (prod / "dup_form.py").write_text(
        "import pickle\n"
        "import pandas as pd\n"
        "def both(path):\n"
        "    a = pickle.load(open(path, 'rb'))\n"
        "    return a, pickle.load(open(path, 'rb'))\n",
        encoding="utf-8",
    )
    (prod / "gensim_door.py").write_text(
        "from gensim.models import Word2Vec\n"
        "def load_model(path):\n"
        "    m = Word2Vec.load(path)  # gensim form, ledgered below\n"
        "    model = Word2Vec(vector_size=8)  # constructor: NOT a read\n"
        "    return m, model\n",
        encoding="utf-8",
    )
    (prod / "pandas_face.py").write_text(
        "import pandas\n"
        "def read_frame(path):\n"
        "    return pandas.read_pickle(path)  # ledgered below\n",
        encoding="utf-8",
    )


def _ledger_from_live_minus_reds(root: Path) -> tuple:
    """Cut a ledger from the planted tree: cover the OK points, under-count
    the dup_form point (1 vs. live 2), and append one stale row.
    """
    live = scan_pickle_face(root)
    rows = []
    for (f, form), n in sorted(live.items()):
        if "brand_new.py" in f:
            continue  # leave the planted new site un-ledged
        rows.append(
            (f, form, 1 if "dup_form.py" in f else n, "P5 door: planted anchor")
        )
    rows.append(
        ("python/trajdl/mods/gone.py", "pickle.load", 1, "P5 door: planted stale")
    )
    return tuple(rows)


def test_teeth_planted_new_pickle_site_goes_red(tmp_path):
    _plant_synthetic_face(tmp_path)
    live = scan_pickle_face(tmp_path)
    ledger = ledger_counter(_ledger_from_live_minus_reds(tmp_path))
    grown, stale = diff_ledger(live, ledger)
    assert any(
        "brand_new.py" in k[0] and k[1] == "pickle.loads" for k in grown
    ), f"planted un-ledged pickle.loads not caught: {grown}"
    assert any(
        "dup_form.py" in k[0] and v == 1 for k, v in grown.items()
    ), f"count drift on a ledgered form not caught: {grown}"
    assert stale, "planted stale ledger row not reported"


def test_teeth_from_import_and_gensim_forms_are_seen(tmp_path):
    """Alias / from-import / gensim forms cannot slip past the scan."""
    prod = tmp_path / "python" / "trajdl" / "mods"
    prod.mkdir(parents=True)
    (prod / "forms.py").write_text(
        "from pickle import loads\n"
        "from pandas import read_pickle\n"
        "from gensim.models import KeyedVectors\n"
        "import gensim.models\n"
        "def all_forms(blob, path):\n"
        "    a = loads(blob)\n"
        "    b = read_pickle(path)\n"
        "    c = KeyedVectors.load(path)\n"
        "    return a, b, c\n",
        encoding="utf-8",
    )
    live = scan_pickle_face(tmp_path)
    rel = "python/trajdl/mods/forms.py"
    assert live[(rel, "pickle.loads")] == 1, "from-import pickle.loads not seen"
    assert live[(rel, "pandas.read_pickle")] == 1, "from-import read_pickle not seen"
    assert live[(rel, "gensim.load")] == 1, "KeyedVectors.load not seen"
    # an empty ledger makes every planted read 'grown' — the ratchet bites
    grown, _ = diff_ledger(live, Counter())
    assert sum(grown.values()) == 3


def test_teeth_shrinking_the_ledger_is_allowed(tmp_path):
    """Retiring a sanctioned read (ledger row deleted with the code) is green."""
    _plant_synthetic_face(tmp_path)
    live = scan_pickle_face(tmp_path)
    full = ledger_counter(
        [(f, form, n, "P5 door: planted") for (f, form), n in sorted(live.items())]
    )
    grown, stale = diff_ledger(live, full)
    assert not grown and not stale, "exact anchored ledger must be green"
    # retire one sanctioned read entirely:
    (tmp_path / "python/trajdl/mods/pandas_face.py").unlink()
    live2 = scan_pickle_face(tmp_path)
    shrunk = full - Counter(
        {("python/trajdl/mods/pandas_face.py", "pandas.read_pickle"): 1}
    )
    grown, stale = diff_ledger(live2, shrunk)
    assert (
        not grown and not stale
    ), f"retiring a sanctioned read must shrink cleanly: grown={grown} stale={stale}"
