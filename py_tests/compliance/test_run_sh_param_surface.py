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
"""Lock the run.sh parameter surface the contributor wrapper layer calls against.

The thin-shell entries that wrap every
``scripts/benchmark/<family>/run.sh`` through a fixed contract: the
``STAGES="${STAGES:-…}"`` env-default idiom spelled at column 0, header-doc
tokens for the exported variables (OUTPUT_DIR / WORK_DIR / SEED, plus RUN_DIR
where the family carries a RUN_DIR stage), and a ``"$@"`` CLI-forward token in
the families that declare passthrough to their stage scripts.  Prose rewrites
(e.g. the platform-neutral header pass) must never drop these tokens — this
guard is the tripwire for exactly that class of regression.

The expected sets below are literals frozen from the current trunk state:
they encode what the wrappers rely on TODAY, so widening a family's
surface without updating this test is itself a visible change.  The scan is
root-parameterized (``scan_param_surface_violations(root)``) so the teeth
tests on synthetic trees and the real-repo guard share one code path.
"""

import os
from pathlib import Path

REPO = Path(os.environ.get("TRAJDL_REPO_ROOT") or Path(__file__).resolve().parents[2])

# The 13 benchmark families (mirror of the GLOBAL run.sh glob).
FAMILIES = (
    "blue",
    "ctle",
    "deepmove",
    "gmvsae",
    "stlstm",
    "t2vec",
    "tale",
    "trajcl",
    "trajmamba",
    "transfertraj",
    "trjsr",
    "tuler",
    "unitraj",
)

# Env-default idiom every run.sh must spell at column 0 (the header idiom).
STAGES_IDIOM = 'STAGES="${STAGES:-'

# Header-doc tokens every family must carry (token presence, not sentence
# text — the prose around them may be reworded, the variable names may not).
BASE_DOC_TOKENS = ("OUTPUT_DIR", "WORK_DIR", "SEED")

# Families whose pipeline threads RUN_DIR (the others are WORK_DIR-only).
RUN_DIR_DOC_FAMILIES = frozenset(FAMILIES) - {"ctle", "deepmove", "tale", "trajmamba"}

# Families that forward CLI args to their stage scripts (frozen from
# ``grep -l '"$@"' scripts/benchmark/*/run.sh`` at the trunk state; blue /
# stlstm / unitraj drive their stages with fixed argv and carry no forward).
PASSTHROUGH_FAMILIES = frozenset(
    {
        "ctle",
        "deepmove",
        "gmvsae",
        "t2vec",
        "tale",
        "trajcl",
        "trajmamba",
        "transfertraj",
        "trjsr",
        "tuler",
    }
)

FORWARD_TOKEN = '"$@"'


def scan_param_surface_violations(root: Path) -> dict[str, list[str]]:
    """Return {family: [missing-surface descriptions]} for ``root``'s run.sh set."""
    out: dict[str, list[str]] = {}
    for family in FAMILIES:
        path = root / "scripts" / "benchmark" / family / "run.sh"
        if not path.is_file():
            out[family] = ["run.sh missing"]
            continue
        text = path.read_text(encoding="utf-8")
        missing: list[str] = []
        if not any(line.startswith(STAGES_IDIOM) for line in text.splitlines()):
            missing.append(f"STAGES default idiom at column 0: {STAGES_IDIOM}")
        for token in BASE_DOC_TOKENS:
            if token not in text:
                missing.append(f"header-doc token {token}")
        if family in RUN_DIR_DOC_FAMILIES and "RUN_DIR" not in text:
            missing.append("header-doc token RUN_DIR")
        if family in PASSTHROUGH_FAMILIES and FORWARD_TOKEN not in text:
            missing.append(f"CLI forward token {FORWARD_TOKEN}")
        if missing:
            out[family] = missing
    return out


def test_run_sh_param_surface():
    """Every family's run.sh keeps the wrapper-relied parameter surface."""
    violations = scan_param_surface_violations(REPO)
    detail = "\n".join(
        f"  {family}: {'; '.join(items)}"
        for family, items in sorted(violations.items())
    )
    assert not violations, (
        "run.sh parameter surface regressed — the contributor wrapper layer "
        "calls against these tokens:\n" + detail
    )


# Teeth for the param-surface guard ------------------------------------------


def _plant_tree(tmp_path: Path) -> Path:
    """Minimal fake root with one compliant and one broken family run.sh."""
    fake = tmp_path / "root"
    for family in FAMILIES:
        d = fake / "scripts" / "benchmark" / family
        d.mkdir(parents=True)
        body = f'#!/usr/bin/env bash\n{STAGES_IDIOM}all"}}\n' + "\n".join(
            BASE_DOC_TOKENS
        )
        if family in RUN_DIR_DOC_FAMILIES:
            body += "\nRUN_DIR"
        if family in PASSTHROUGH_FAMILIES:
            body += '\nfoo.sh "$@"'
        (d / "run.sh").write_text(body + "\n", encoding="utf-8")
    return fake


def test_teeth_param_surface_detects_planted(tmp_path):
    fake = _plant_tree(tmp_path)
    assert scan_param_surface_violations(fake) == {}
    # (a) col-0 idiom indented by one space -> must fire
    blue = fake / "scripts" / "benchmark" / "blue" / "run.sh"
    blue.write_text(
        blue.read_text(encoding="utf-8").replace(STAGES_IDIOM, " " + STAGES_IDIOM, 1),
        encoding="utf-8",
    )
    # (b) OUTPUT_DIR doc token deleted -> must fire
    t2vec = fake / "scripts" / "benchmark" / "t2vec" / "run.sh"
    t2vec.write_text(
        t2vec.read_text(encoding="utf-8").replace("OUTPUT_DIR", "OUT_DIR"),
        encoding="utf-8",
    )
    # (c) forward token dropped in a passthrough family -> must fire
    tale = fake / "scripts" / "benchmark" / "tale" / "run.sh"
    tale.write_text(
        tale.read_text(encoding="utf-8").replace(FORWARD_TOKEN, "$REST"),
        encoding="utf-8",
    )
    violations = scan_param_surface_violations(fake)
    assert set(violations) == {"blue", "t2vec", "tale"}
    assert any("STAGES default idiom" in item for item in violations["blue"])
    assert "header-doc token OUTPUT_DIR" in violations["t2vec"]
    assert any("CLI forward token" in item for item in violations["tale"])


def test_teeth_param_surface_missing_file(tmp_path):
    fake = _plant_tree(tmp_path)
    (fake / "scripts" / "benchmark" / "trjsr" / "run.sh").unlink()
    assert scan_param_surface_violations(fake) == {"trjsr": ["run.sh missing"]}
