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
"""torch-load checkpoint wall: the closed ``weights_only=False`` registry.

Lineage (owner ruling 2026-12-03, pending ledger item 5 — "accept the tax,
build the wall"):  a Lightning ``.ckpt`` is a zip container whose ``data.pkl``
member carries the hparams, so *any* faithful load of a Lightning checkpoint
passes through pickle deserialization — the hparams-in-pickle design tax is
framework-intrinsic (the shipped manifest mixes non-tensor objects, so
``weights_only=True`` cannot read it).  The community practice for
externally-authored weights is safetensors, and every outward-facing entry of
this repo already ships digest-pinned open formats read on the safe arm; for
own-produced checkpoints consumed by their own producer there is no better
practice and ``load_from_checkpoint`` is the official path.  The ruling
accepted the tax and machine-ized its charter permit — this file is that wall.

This is the first tooth to govern the ``torch.load`` unsafe arm explicitly;
the sibling ``test_dr1_pickle_ratchet.py`` deliberately keeps ``torch.load``
out of its raw-pickle ledger and points the unsafe arm at exactly this permit.

Scan (AST, so comments/strings can neither hide a site nor fake one) over the
shipped faces ``python/``, ``scripts/`` and ``src/`` (Python files):

* ``torch.load`` calls — module-attribute form with import-alias resolution
  (``import torch``, ``import torch as _torch``) and from-import form
  (``from torch import load``);
* arm classification by the ``weights_only`` keyword: literal ``False`` is
  the UNSAFE arm and registers; literal ``True`` is the safe arm and never
  registers; **omitted counts as safe** — the repo pins ``torch==2.6.0`` per
  extra (cpu/cu118/cu124), and torch>=2.6 defaults ``weights_only=True``
  (census determination: the live tree has zero omitted-arm sites anyway);
* a non-literal or star-kwargs ``weights_only`` cannot be proven safe and is
  counted as unsafe (refuse-by-default, the DR1 unparseable-site doctrine);
* files on the face that fail to parse are reported ``[unparseable]`` and go
  red — an uncensusable file may not hide a site.

Registry semantics (mirrors the DR1-P8 / C12 ratchet shape):

* **Key**: ``(file) -> count``.  A new unsafe site in a registered file raises
  the count and goes red; a new file goes red; a removed site leaves a stale
  row and goes red (shrink the row in the same commit).
* **Only-shrink**: ``WALL_BASELINE_TOTAL`` caps the wall at the ratified
  survivor total (11 calls / 10 files); growth requires a contract revision.
* **Own-produced faces only**: every row's note names the consuming face and
  asserts it reads own-produced artifacts (Lightning checkpoint faces, the
  trajmamba teacher/pretrained checkpoint faces, ...).
* **CARDINAL RULE**: a site that consumes EXTERNALLY-authored files may NEVER
  be added to this registry.  The trust door for foreign pickle lives only in
  the sanctioned conversion boundaries registered in the DR1 world (author-
  pickle opt-in doors, one-shot convert-to-open-format helpers); reviewers
  must reject registry growth for foreign files — the correct fix is always a
  digest-pinned conversion to an open format, never a wall row.

``py_tests/`` and ``dev/`` are outside the face: tests may load fixtures and
the dev zone carries its own refuse-by-default trust gate.
"""

import ast
from collections import Counter
from pathlib import Path
from typing import Iterable

REPO = Path(__file__).resolve().parents[2]

#: The regulated faces (see module docstring).
FACES = ("python", "scripts", "src")

#: Wall call total baseline — the ratified survivors.  Only-shrink.
WALL_BASELINE_TOTAL = 11

#: Note tag every registry row must carry (own-produced-consumption assertion).
_OWN_FACE_TAG = "own-produced"


def _scan_file(tree: ast.AST) -> tuple:
    """(unsafe_count, safe_count) of torch.load calls in one parsed module."""
    unsafe = 0
    safe = 0
    module_alias: dict = {}  # local name -> "torch"
    bound: set = set()  # local names bound to torch.load via from-import
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            for a in node.names:
                # ``import torch`` and ``import torch.<sub>`` both bind the
                # plain ``torch`` name (unless asnamed), so both arm calls.
                if a.name == "torch" or a.name.startswith("torch."):
                    module_alias[a.asname or "torch"] = "torch"
        elif isinstance(node, ast.ImportFrom):
            if node.level or (node.module or "").split(".")[0] != "torch":
                continue
            for a in node.names:
                if a.name == "load":
                    bound.add(a.asname or a.name)
    for node in ast.walk(tree):
        if not isinstance(node, ast.Call):
            continue
        func = node.func
        hit = False
        if isinstance(func, ast.Attribute) and isinstance(func.value, ast.Name):
            hit = func.value.id in module_alias and func.attr == "load"
        elif isinstance(func, ast.Name):
            hit = func.id in bound
        if not hit:
            continue
        weights_only = None
        star_kwargs = False
        for kw in node.keywords:
            if kw.arg is None:
                star_kwargs = True
            elif kw.arg == "weights_only":
                weights_only = kw.value
        safe_arm = (
            not star_kwargs
            and isinstance(weights_only, ast.Constant)
            and weights_only.value is True
        )
        if weights_only is None and not star_kwargs:
            # omitted arm: torch>=2.6 (repo-pinned 2.6.0) defaults
            # weights_only=True — the safe arm, not registered.
            safe_arm = True
        if safe_arm:
            safe += 1
        else:
            unsafe += 1
    return unsafe, safe


def scan_wall_face(root: Path):
    """``(Counter[file] -> unsafe count, [unparseable relpaths])`` on the faces."""
    found: Counter = Counter()
    unparseable: list = []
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
                unparseable.append(rel)
                continue
            unsafe, _safe = _scan_file(tree)
            if unsafe:
                found[rel] += unsafe
    return found, unparseable


def registry_counter(entries: Iterable[tuple]) -> Counter:
    return Counter({f: n for f, n, _note in entries})


def diff_wall(live: Counter, registry: Counter):
    """Return (grown, stale): live-not-in-registry and registry-not-in-live."""
    grown = {
        k: live[k] - registry.get(k, 0) for k in live if live[k] > registry.get(k, 0)
    }
    stale = {
        k: registry[k] - live.get(k, 0)
        for k in registry
        if registry[k] > live.get(k, 0)
    }
    return grown, stale


# ---------------------------------------------------------------------------
# The wall registry (only-shrink; anchored honestly to the live tree at
# ruling-5 time: 11 unsafe calls / 10 files, every row an own-produced
# Lightning-checkpoint or own-training-artifact consumption face).
# Columns: (file, count, note).  The note is the permitting rationale; it is
# not part of the match key but MUST assert own-produced consumption.
# ---------------------------------------------------------------------------
WALL: tuple = (
    (
        "python/trajdl/algorithms/ctle.py",
        1,
        "own-produced Lightning ckpt face: ctle_emb finetune warm-start reads"
        " the ckpt written by the same suite's earlier training stage"
        " (load_from_checkpoint-style reload; hparams-in-pickle tax)",
    ),
    (
        "python/trajdl/algorithms/gmvsae.py",
        1,
        "own-produced Lightning ckpt face: gmvsae pretrained-ckpt reload reads"
        " the pretrain-stage ckpt of the same run",
    ),
    (
        "python/trajdl/algorithms/tale.py",
        1,
        "own-produced Lightning ckpt face: tale_emb.token_emb finetune"
        " warm-start reads the ckpt of the same suite's pretrain stage",
    ),
    (
        "python/trajdl/algorithms/trajmamba/framework.py",
        2,
        "own-produced Lightning ckpt faces: the trajmamba teacher-ckpt face"
        " (distillation stage) and the pretrained-ckpt face both read ckpts"
        " produced by this suite's own training stages",
    ),
    (
        "python/trajdl/evaluation/adapters.py",
        1,
        "own-produced Lightning ckpt face: TransferTraj embedding adapter"
        " legacy-checkpoint arm behind the allow_legacy_checkpoint=True opt-in"
        " (warns; the safe arm is tried first)",
    ),
    (
        "scripts/benchmark/ctle/scripts/eval.py",
        1,
        "own-produced Lightning ckpt face: ctle eval stage reads the ckpt"
        " trained by the same run",
    ),
    (
        "scripts/benchmark/gmvsae/scripts/evaluate.py",
        1,
        "own-produced Lightning ckpt face: gmvsae evaluate resolves relative"
        " paths from the hparams of the same run's ckpt",
    ),
    (
        "scripts/benchmark/t2vec/scripts/split_traj.py",
        1,
        "own-produced Lightning ckpt face: t2vec snapshot split reads the"
        " hparams of the suite's own trained-model ckpt",
    ),
    (
        "scripts/benchmark/tale/scripts/eval.py",
        1,
        "own-produced Lightning ckpt face: tale eval stage reads the ckpt"
        " trained by the same run",
    ),
    (
        "scripts/benchmark/trajmamba/scripts/eval.py",
        1,
        "own-produced Lightning ckpt face: trajmamba eval stage reads the"
        " ckpt trained by the same run",
    ),
)


# ---------------------------------------------------------------------------
# Live guards.
# ---------------------------------------------------------------------------


def test_torch_load_wall_live_tree_matches_registry():
    """Wall guard: live unsafe-arm census == registry, exactly (only-shrink)."""
    live, unparseable = scan_wall_face(REPO)
    problems = []
    if unparseable:
        problems.append(
            "unparseable .py files on the torch-load wall face — an"
            " uncensusable file may not hide a site:\n" + "\n".join(unparseable)
        )
    grown, stale = diff_wall(live, registry_counter(WALL))
    if grown:
        problems.append(
            "new torch.load(weights_only=False) site outside the checkpoint-"
            "wall registry — read own artifacts on weights_only=True, convert"
            " foreign files at a sanctioned boundary, or (exceptionally) amend"
            " the ratified registry in the same review — the wall is closed:\n"
            + "\n".join(sorted(f"{k} x{v}" for k, v in grown.items()))
        )
    if stale:
        problems.append(
            "stale checkpoint-wall rows — a registered unsafe site is gone or"
            " moved; shrink or re-anchor the row in the same commit:\n"
            + "\n".join(sorted(f"{k} x{v}" for k, v in stale.items()))
        )
    assert not problems, "\n".join(problems)


def test_torch_load_wall_only_shrink_and_not_vacuous():
    """Baseline cap (only-shrink) + non-vacuity + every row asserts own-face."""
    total = sum(n for _f, n, _note in WALL)
    assert total <= WALL_BASELINE_TOTAL, (
        f"the checkpoint wall grew past its ratified baseline "
        f"({total} > {WALL_BASELINE_TOTAL}) — ruling 5 is only-shrink"
    )
    assert all(_OWN_FACE_TAG in note for *_rest, note in WALL), (
        "a checkpoint-wall row lost its own-produced-consumption assertion —"
        " the Lightning-ckpt permit covers own artifacts only; a foreign-file"
        " reader must convert at a sanctioned boundary, never gain a wall row"
    )
    live, _ = scan_wall_face(REPO)
    assert (
        sum(live.values()) > 0
    ), "the scan found no unsafe torch.load arms at all — face broken"


# ---------------------------------------------------------------------------
# Teeth (reverse teeth per the house ratchet pattern): planted violations are
# caught by the same scan + diff the real-repo guard uses.  The planted marker
# never exists in product files.
# ---------------------------------------------------------------------------


def _scan_stub(source: str) -> tuple:
    """AST-parse a stub module source and census it (spike non-vacuity)."""
    return _scan_file(ast.parse(source))


def test_teeth_planted_unsafe_site_is_caught():
    """A planted unregistered weights_only=False site moves the census."""
    unsafe, safe = _scan_stub(
        "import torch\n"
        "def sneaky(path):\n"
        "    return torch.load(path, map_location='cpu', weights_only=False)\n"
    )
    assert (unsafe, safe) == (1, 0), "planted unsafe torch.load not censused as unsafe"
    # an empty registry makes the planted site 'grown' — the wall bites
    live = Counter({"python/trajdl/mods/planted.py": unsafe})
    grown, _ = diff_wall(live, Counter())
    assert grown == {"python/trajdl/mods/planted.py": 1}


def test_teeth_safe_and_omitted_arms_never_register():
    """weights_only=True and the omitted arm (torch>=2.6 default) are safe."""
    unsafe, safe = _scan_stub(
        "import torch\n"
        "def ok(path):\n"
        "    a = torch.load(path, weights_only=True)\n"
        "    b = torch.load(path, map_location='cpu')  # torch>=2.6 default: safe\n"
        "    return a, b\n"
    )
    assert (unsafe, safe) == (0, 2), "safe-arm sites must never count as unsafe"


def test_teeth_alias_and_dynamic_forms_are_seen():
    """Alias / from-import / non-literal / star-kwargs forms cannot slip past."""
    unsafe, safe = _scan_stub(
        "import torch as _torch\n"
        "from torch import load as tload\n"
        "def all_forms(path, flag, opts):\n"
        "    a = _torch.load(path, weights_only=False)  # aliased module\n"
        "    b = tload(path, map_location='cpu', weights_only=False)  # from-import\n"
        "    c = _torch.load(path, weights_only=flag)  # non-literal: unsafe\n"
        "    d = _torch.load(path, **opts)  # star-kwargs: unsafe\n"
        "    e = _torch.load(path, weights_only=True)\n"
        "    return a, b, c, d, e\n"
    )
    assert (unsafe, safe) == (4, 1), f"alias/dynamic arms miscounted: {(unsafe, safe)}"
    # a local variable named like the module attribute does not fake a site:
    unsafe2, safe2 = _scan_stub(
        "def decoy(torch):\n    return torch.load('x', weights_only=False)\n"
    )
    assert (unsafe2, safe2) == (0, 0), "non-imported torch-like call must not count"


def test_teeth_planted_file_goes_red_against_registry(tmp_path):
    """File-level reverse teeth: new file, count growth, and stale row."""
    prod = tmp_path / "python" / "trajdl" / "mods"
    prod.mkdir(parents=True)
    (prod / "ledgered_ok.py").write_text(
        "import torch\n"
        "def load_side(path):\n"
        "    return torch.load(path, map_location='cpu', weights_only=False)\n"
        "def load_gate(path):\n"
        "    return torch.load(path, map_location='cpu', weights_only=False)\n",
        encoding="utf-8",
    )
    (prod / "brand_new.py").write_text(
        "import torch as _torch\n"
        "def sneaky(path):\n"
        "    return _torch.load(path, weights_only=False)  # RED: unregistered\n",
        encoding="utf-8",
    )
    live, unparseable = scan_wall_face(tmp_path)
    assert not unparseable
    reg = registry_counter(
        [
            ("python/trajdl/mods/ledgered_ok.py", 1, "own-produced planted anchor"),
            ("python/trajdl/mods/gone.py", 1, "own-produced planted stale row"),
        ]
    )
    grown, stale = diff_wall(live, reg)
    assert (
        grown.get("python/trajdl/mods/brand_new.py") == 1
    ), f"planted unregistered unsafe file not caught: {grown}"
    assert (
        grown.get("python/trajdl/mods/ledgered_ok.py") == 1
    ), f"count drift on a registered file not caught: {grown}"
    assert stale == {
        "python/trajdl/mods/gone.py": 1
    }, f"planted stale row not reported: {stale}"
    # shrinking the registry together with the code stays green:
    (prod / "brand_new.py").unlink()
    (tmp_path / "python/trajdl/mods/gone.py").write_text(
        "import torch\n"
        "def load_side(path):\n"
        "    return torch.load(path, weights_only=False)\n",
        encoding="utf-8",
    )
    live2, _ = scan_wall_face(tmp_path)
    grown2, stale2 = diff_wall(
        live2,
        registry_counter(
            [
                ("python/trajdl/mods/ledgered_ok.py", 2, "own-produced planted"),
                ("python/trajdl/mods/gone.py", 1, "own-produced planted"),
            ]
        ),
    )
    assert (
        not grown2 and not stale2
    ), f"re-anchored shrink must stay green: grown={grown2} stale={stale2}"


def test_teeth_unparseable_face_file_goes_red(tmp_path):
    """An uncensusable .py on the face is reported, never silently skipped."""
    (tmp_path / "scripts").mkdir(parents=True)
    (tmp_path / "scripts" / "broken.py").write_text(
        "import torch\ndef broken(:\n", encoding="utf-8"
    )
    _live, unparseable = scan_wall_face(tmp_path)
    assert unparseable == ["scripts/broken.py"]
