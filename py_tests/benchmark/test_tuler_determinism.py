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

"""Machine guard for the TULER asset-layer determinism ruling (2026-12-03).

The historical TULER gowalla s42 single-point anchor proved unreproducible
across runs because the ASSET layer feeding ``fit`` carried two run-level
random sources, neither covered by ``seed_everything``:

1. ``scripts/benchmark/tuler/pretrain.sh`` trained the gensim word2vec base
   with ``--workers -1`` (resolved to all CPUs).  gensim's list-corpus
   training updates the shared weight matrices lock-free from multiple
   worker threads (Hogwild); the thread interleaving decides the final
   vectors, so even with a fixed seed the trained model is bit-varying per
   run.  gensim's own docs require ``workers=1`` for full reproducibility.
2. ``scripts/benchmark/tuler/scripts/samples.py::read_data`` built the user
   label map from ``list(set(user_id))``: the iteration order of a ``str``
   set follows the per-process hash seed (``PYTHONHASHSEED`` is unset repo-
   wide), so every run drew its own user->label permutation and rotated the
   whole CrossEntropy fit trajectory.

Fix (ruling: reproducibility over speed, cost explicitly accepted): the
TULER pretrain face trains with ``workers=1``, the library default of
``scripts/word2vec.py`` is ``1`` (parallel training stays available as an
explicit ``>1`` / ``-1`` opt-in), and the user list is ``sorted``, making the
user map deterministic-by-construction.

Ruling 2026-12-03 (second occurrence): the STLSTM pretrain face carried the
same ``--workers -1`` w2v entry and was fixed to ``workers=1`` the same way;
the pretrain-face pin below is parametrized over both faces.

Teeth here are construction-level (script/config face pins + a sorted-map
property test); the empirical double-run digests live in the ruling's
evidence record, not in the test suite.
"""

import ast
import importlib.util
import re
from pathlib import Path

import pytest

REPO_ROOT = Path(__file__).resolve().parents[2]
TULER_PRETRAIN_SH = REPO_ROOT / "scripts" / "benchmark" / "tuler" / "pretrain.sh"
STLSTM_PRETRAIN_SH = REPO_ROOT / "scripts" / "benchmark" / "stlstm" / "pretrain.sh"
WORD2VEC_PY = REPO_ROOT / "scripts" / "word2vec.py"
TULER_SAMPLES_PY = (
    REPO_ROOT / "scripts" / "benchmark" / "tuler" / "scripts" / "samples.py"
)


def _pretrain_face_text(path: Path) -> str:
    """The executable face of pretrain.sh: comment lines stripped, the
    backslash-continued ``python`` invocation joined into one logical line
    (so matches come from the real command, never from prose).
    """
    lines = [
        line
        for line in path.read_text(encoding="utf-8").splitlines()
        if not line.lstrip().startswith("#")
    ]
    return "\n".join(lines).replace("\\\n", " ")


def _argparse_default(source: str, flag: str) -> object:
    """Literal ``default=`` of ``add_argument(flag, ...)`` via AST (importing
    word2vec.py would drag gensim/trajdl in; static read keeps the pin free).
    """
    for node in ast.walk(ast.parse(source)):
        if (
            isinstance(node, ast.Call)
            and isinstance(node.func, ast.Attribute)
            and node.func.attr == "add_argument"
            and node.args
            and isinstance(node.args[0], ast.Constant)
            and node.args[0].value == flag
        ):
            for kw in node.keywords:
                if kw.arg == "default":
                    return ast.literal_eval(kw.value)
            return None
    raise AssertionError(f"argparse flag {flag} not found")


_PRETRAIN_FACES = {
    "tuler": TULER_PRETRAIN_SH,
    "stlstm": STLSTM_PRETRAIN_SH,
}


class TestTulerW2vWorkersPin:
    """The TULER/STLSTM w2v asset faces must train with exactly one worker
    thread (STLSTM face: ruling 2026-12-03, second occurrence).
    """

    @pytest.mark.parametrize(
        "pretrain_sh",
        list(_PRETRAIN_FACES.values()),
        ids=list(_PRETRAIN_FACES),
    )
    def test_pretrain_script_passes_workers_one(self, pretrain_sh):
        values = re.findall(r"--workers\s+(\S+)", _pretrain_face_text(pretrain_sh))
        assert values == ["1"], (
            f"{pretrain_sh.name} must carry exactly one '--workers 1' (gensim "
            f"workers>1 is bit-irreproducible per run); found {values}"
        )

    def test_word2vec_default_is_one_worker(self):
        default = _argparse_default(
            WORD2VEC_PY.read_text(encoding="utf-8"), "--workers"
        )
        assert default == 1, (
            "scripts/word2vec.py --workers default must be 1 (deterministic "
            "by default; parallelism is an explicit opt-in)"
        )


def _load_samples_module():
    spec = importlib.util.spec_from_file_location(
        "tuler_samples_under_test", TULER_SAMPLES_PY
    )
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


class TestTulerUserMapDeterminism:
    """user_map must be deterministic-by-construction: labels are assigned in
    sorted user order, so the map no longer depends on set iteration order
    (and hence on the process hash seed).
    """

    # File order deliberately differs from sorted order and mixes lengths, so
    # a hash-order-dependent map would (with high probability) disagree.
    _FIXTURE_USERS = ("carol", "alice", "bob")

    def _fixture(self, tmp_path: Path) -> Path:
        dat = tmp_path / "tiny.dat"
        lines = []
        counts = {"carol": 4, "alice": 3, "bob": 2}
        for user in self._FIXTURE_USERS:
            for k in range(counts[user]):
                lines.append(f"{user} loc_{user}_{k} loc_mid loc_{user}_{k}")
        dat.write_text("\n".join(lines) + "\n", encoding="utf-8")
        return dat

    def test_user_map_is_sorted_rank_mapping(self, tmp_path):
        samples = _load_samples_module()
        dat = self._fixture(tmp_path)
        _, _, user_map = samples.read_data(str(dat))
        expected = {user: rank for rank, user in enumerate(sorted(self._FIXTURE_USERS))}
        assert (
            user_map == expected
        ), f"user_map must map users to labels in sorted order; got {user_map}"
        assert list(user_map) == sorted(user_map), (
            "user_map key order must equal sorted order (set-iteration order "
            "would make it PYTHONHASHSEED-dependent)"
        )

    def test_double_call_is_identical(self, tmp_path):
        samples = _load_samples_module()
        dat = self._fixture(tmp_path)
        _, _, first = samples.read_data(str(dat))
        _, _, second = samples.read_data(str(dat))
        assert first == second, "read_data must return an identical user_map per call"
