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

"""Static teeth for dataset-existence guards and stage gating.

Two invariants that were already fixed once (77479b3: ``-f <dataset dir>`` is
always false because a saved dataset is a DIRECTORY containing
``core_table.parquet``, and ungated preprocessing resurrected the skip) and
must now stay fixed:

1. a saved-dataset existence check tests the INNER table file with ``-f``,
   never the directory — a half-written dataset directory must not pass as
   complete (crash-mid-save would otherwise be skipped and poison later runs);
2. where a chain declares a ``preprocess`` stage, the preprocessing call sits
   behind the ``has_stage preprocess`` gate.

Scope is a static sweep over the shipped benchmark shells (paths, not values),
mirroring how the original defects were mechanical.
"""

import re
from pathlib import Path

import pytest

REPO_ROOT = Path(__file__).resolve().parents[2]
BENCH = REPO_ROOT / "scripts" / "benchmark"

RUN_SHS = sorted(BENCH.glob("*/run.sh"))


@pytest.mark.parametrize("run_sh", RUN_SHS, ids=lambda p: str(p.parent.name))
def test_no_directory_test_on_dataset_named_paths(run_sh):
    """`-d` must never guard a saved-dataset path (``*.parquet`` dir or ``*_arrow``).

    Such paths are directory-layout datasets; their completeness predicate is
    the inner ``core_table.parquet`` (``-f``), same false-always/true-unsafe
    class as the 77479b3 ``-f <dir>`` twin.
    """
    text = run_sh.read_text(encoding="utf-8")
    offenders = re.findall(r'\[\s*!?\s*-d\s+"[^"]*(?:\.parquet|_arrow)"\s*\]', text)
    assert not offenders, f"{run_sh.parent.name}: dataset dir test {offenders}"


@pytest.mark.parametrize("algo", ["transfertraj"])  # unite 侧随 UniTE 统一矩阵退役
def test_split_marker_guard_checks_inner_core_table(algo):
    text = (BENCH / algo / "run.sh").read_text(encoding="utf-8")
    inner = re.findall(
        r'-f "\$\{WORK_DIR\}/output/\$\{CITY\}/\w+/\$\{SPLIT_MARKER\}/core_table\.parquet"',
        text,
    )
    assert (
        len(inner) >= 2
    ), f"{algo}: split-marker guard must test inner core_table.parquet per split"
    assert not re.search(r'-d "[^"]*\$\{SPLIT_MARKER\}"', text)


@pytest.mark.parametrize(
    "algo,arrow_dir",
    [
        ("blue", '"${PORTO_DIR}/traj_arrow/core_table.parquet"'),
        ("unitraj", '"${WORK_DIR}/data/UniTraj/worldtrace_arrow/core_table.parquet"'),
    ],
)
def test_converter_guard_checks_inner_core_table(algo, arrow_dir):
    text = (BENCH / algo / "run.sh").read_text(encoding="utf-8")
    assert (
        f"! -f {arrow_dir}" in text
    ), f"{algo}: converter idempotence guard must test the inner core_table.parquet"


def test_trajmamba_preprocess_skip_checks_inner_files():
    text = (BENCH / "trajmamba" / "run.sh").read_text(encoding="utf-8")
    assert '-f "${DATA_DIR}/train_keep0.arrow"' in text
    assert '-d "${DATA_DIR}' not in text


def test_chains_with_preprocess_stage_gate_their_preprocessing():
    """Where run.sh gates a preprocess stage, the preprocessing call is inside it."""
    for run_sh in RUN_SHS:
        text = run_sh.read_text(encoding="utf-8")
        if not re.search(r'has_stage "?preprocess"?', text):
            continue
        gate = re.search(r'has_stage "?preprocess"?', text)
        call = None
        for pat in (
            r'bash "\$\{BENCHMARK_DIR\}/preprocessing\.sh"',
            r'preprocessing\.sh"',
            r"preprocess(ing)?\.py",
        ):
            m = re.search(pat, text)
            if m:
                call = m
                break
        if call is not None:
            assert (
                gate.start() < call.start()
            ), f"{run_sh.parent.name}: preprocessing call precedes the has_stage preprocess gate"
