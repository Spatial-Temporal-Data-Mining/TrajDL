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
"""Forbid the builtin ``float`` alias as a numpy dtype argument.

``np.full(..., dtype=float)`` / ``np.asarray(..., dtype=float)`` alias the
platform default float, i.e. ``float64`` today, but only implicitly: a numpy
2.x configuration change (or a future numpy default) would silently retype the
arrays.  Spelling ``np.float64`` makes the intent explicit and numerically
identical.  The guard scans the shipped code roots only (``python/`` and
``scripts/``); vendored upstream copies are exempt, matching the other
dev-side compliance scans.
"""

import os
import re
from pathlib import Path

REPO = Path(os.environ.get("TRAJDL_REPO_ROOT") or Path(__file__).resolve().parents[2])

FORBIDDEN = re.compile(r"dtype\s*=\s*float\b")


def _scanned_files():
    return [
        p
        for p in (*REPO.glob("python/**/*.py"), *REPO.glob("scripts/**/*.py"))
        if "_vendor" not in p.parts
    ]


def test_scan_is_not_vacuous():
    """Positive control: the scan roots must be visible from the repo anchor."""
    files = _scanned_files()
    assert len(files) > 0
    assert (REPO / "python" / "trajdl" / "__init__.py") in files


def test_no_builtin_float_dtype():
    hits = [
        f"{p}:{i}"
        for p in _scanned_files()
        for i, line in enumerate(p.read_text(encoding="utf-8").splitlines(), 1)
        if FORBIDDEN.search(line)
    ]
    assert hits == []
