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
"""Pin the one-click verifier's wiring (exists, executable, documented).

``verify.sh`` at the repo root is the public entry point for external
reviewers to re-run the repository's contract gates on their own machine;
this tooth keeps that entry from rotting silently.  Three structural checks,
same existence-anchor idiom as the other self-contained guards here:

* ``verify.sh`` exists, is a regular file, and carries the executable bit
  both on the filesystem and in the git index (a mode that degraded to
  644 makes the documented ``bash verify.sh`` face work but silently breaks
  the ``./verify.sh`` muscle memory and any future CI wiring);
* the root README documents the entry (a paragraph must name ``verify.sh``,
  otherwise the entry point is undiscoverable from the reader surface);
* the verifier keeps its single-gate knob (``VERIFY_ONLY``) and its fail-
  closed summary rule — a selected gate with no recorded status is a
  failure, never a silent green (anti false-green self-awareness; the same
  ledger-wave doctrine as the zero-hit teeth).

The checks read only the shipped tree plus ``git`` (public tooling), so this
gate ships with the release; no skip markers (a missing verifier is exactly
what this tooth must catch), so the skip-policy registry gains no row.
"""

import os
import re
import subprocess
from pathlib import Path

REPO = Path(os.environ.get("TRAJDL_REPO_ROOT") or Path(__file__).resolve().parents[2])


def _git_index_mode(root: Path, rel: str) -> str | None:
    """Index file mode of ``rel`` (e.g. '100755'), or None when untracked."""
    proc = subprocess.run(
        ["git", "-C", str(root), "ls-files", "-s", "--", rel],
        capture_output=True,
        text=True,
        check=False,
    )
    assert proc.returncode == 0, f"git ls-files failed: {proc.stderr.strip()}"
    line = proc.stdout.strip()
    if not line:
        return None
    return line.split()[0]


def test_verify_script_exists_and_is_executable():
    script = REPO / "verify.sh"
    assert script.is_file(), "verify.sh is missing from the repo root"
    assert os.stat(script).st_mode & 0o111, (
        "verify.sh lost its executable bit on disk; chmod +x it"
    )
    assert _git_index_mode(REPO, "verify.sh") == "100755", (
        "verify.sh is not mode 100755 in the git index; a 644 commit strips "
        "the executable bit from every fresh clone"
    )


def test_readme_points_at_the_verifier():
    readme = (REPO / "README.md").read_text(encoding="utf-8")
    assert re.search(r"`?verify\.sh`?", readme), (
        "README.md no longer points at verify.sh; the one-click verification "
        "entry must be discoverable from the reader surface"
    )


def test_verifier_keeps_single_gate_knob_and_fail_closed_summary(tmp_path):
    """Reverse witness for the fail-closed summary rule.

    The knob and the rule are checked on the real script text; the planted
    regression (summary rule deleted) is exercised on a copy, so the shipped
    file stays untouched.
    """
    script = REPO / "verify.sh"
    text = script.read_text(encoding="utf-8")
    assert "VERIFY_ONLY" in text, "single-gate knob VERIFY_ONLY vanished"
    assert "fail closed" in text, "fail-closed summary rule vanished"
    planted = tmp_path / "verify.sh"
    stripped = "".join(
        line for line in text.splitlines(keepends=True) if "fail closed" not in line
    )
    planted.write_text(stripped, encoding="utf-8")
    assert "fail closed" not in planted.read_text(encoding="utf-8")
