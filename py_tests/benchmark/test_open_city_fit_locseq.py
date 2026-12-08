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

"""UniTE ``fit_locseq_tokenizer.py``: transductive vocab over train+valid+test.

The script fits the vocabulary on the location sets of all three splits
(labels are never read) without counting BOS/EOS, so every special token sits
at the tail of the vocab in the order BOS, EOS, UNK, MASK, PAD.
"""

import json
import subprocess
import sys
from pathlib import Path

import pyarrow as pa
import pytest
from trajdl.common.enum import TokenEnum
from trajdl.datasets import LocSeqDataset
from trajdl.tokenizers import LocSeqTokenizer

REPO_ROOT = Path(__file__).resolve().parents[2]
SCRIPT = (
    REPO_ROOT
    / "scripts"
    / "benchmark"
    / "common"
    / "scripts"
    / "fit_locseq_tokenizer.py"
)
SPLITS = ("train", "valid", "test")

# The fit_reports fixture runs the fit script in a fresh interpreter child.
pytestmark = pytest.mark.subprocess
SPECIALS_TAIL_ORDER = [
    TokenEnum.BOS_TOKEN.value,
    TokenEnum.EOS_TOKEN.value,
    TokenEnum.UNK_TOKEN.value,
    TokenEnum.MASK_TOKEN.value,
    TokenEnum.PAD_TOKEN.value,
]
BRANCH_NAMES = {"grid": "locseq_grid.parquet", "road": "locseq.parquet"}

# Per branch, per split: one inner list per sequence. The token unique to the
# test split ("G_9_9" / "9999") must still land in the vocab.
SPLIT_SEQS = {
    "grid": {
        "train": [["G_0_0", "G_0_1", "G_1_1"], ["G_1_1", "G_2_1", "G_0_0"]],
        "valid": [["G_2_1", "G_3_3", "G_0_0"]],
        "test": [["G_9_9", "G_1_1", "G_3_3"]],
    },
    "road": {
        "train": [["10", "11", "12"], ["12", "13", "10"]],
        "valid": [["13", "14", "10"]],
        "test": [["9999", "12", "14"]],
    },
}


def _dataset(seqs: list[list[str]]) -> LocSeqDataset:
    keys = [i for i, seq in enumerate(seqs) for _ in seq]
    locs = [tok for seq in seqs for tok in seq]
    ts = [1_700_000_000 + 60 * j for j in range(len(locs))]
    points = pa.table(
        {
            "trip": pa.array(keys, pa.int64()),
            "loc": pa.array(locs, pa.string()),
            "ts": pa.array(ts, pa.int64()),
        }
    )
    return LocSeqDataset.init_from_points(points, seq_key="trip", loc="loc", ts="ts")


#: 单个预热子进程顺序执行两个 branch 的真实脚本（runpy 以 __main__ 身份），
#: torch 链只导入一次；逐 branch 捕获 stdout/stderr/rc，以 RESULT JSON 回报，
#: parametrize 的两个测试各自消费自己 branch 的报告。
_CHILD = """
import contextlib
import io
import json
import runpy
import sys

script = sys.argv[1]
scenarios = json.loads(sys.argv[2])
report = {}
for branch, converted, output in scenarios:
    sys.argv = [
        script,
        "--converted-dir",
        converted,
        "--branch",
        branch,
        "--output",
        output,
    ]
    out, err = io.StringIO(), io.StringIO()
    try:
        with contextlib.redirect_stdout(out), contextlib.redirect_stderr(err):
            runpy.run_path(script, run_name="__main__")
        rc = 0
    except SystemExit as exc:
        rc = exc.code
    report[branch] = {
        "rc": rc,
        "stdout": out.getvalue(),
        "stderr": err.getvalue(),
    }
print("RESULT " + json.dumps(report))
"""


def _result_line(stdout: str) -> dict:
    """The JSON payload the child prints on its ``RESULT`` line."""
    for line in stdout.splitlines():
        if line.startswith("RESULT "):
            return json.loads(line[len("RESULT ") :])
    raise AssertionError(f"child printed no RESULT line:\n{stdout}")


@pytest.fixture(scope="module")
def fit_reports(tmp_path_factory) -> tuple[Path, dict]:
    """两个 branch 的 converted 数据集落盘后，一次 spawn 跑完两条真实脚本。"""
    tmp = tmp_path_factory.mktemp("open_city_fit_locseq")
    scenarios = []
    for branch, name in BRANCH_NAMES.items():
        converted = tmp / f"converted_{branch}"
        for split in SPLITS:
            (converted / split).mkdir(parents=True)
            _dataset(SPLIT_SEQS[branch][split]).save(str(converted / split / name))
        scenarios.append(
            [branch, str(converted), str(tmp / f"tokenizer_{branch}.json")]
        )
    script = tmp / "fit_both_branches.py"
    script.write_text(_CHILD, encoding="utf-8")
    proc = subprocess.run(
        [sys.executable, str(script), str(SCRIPT), json.dumps(scenarios)],
        cwd=REPO_ROOT,
        capture_output=True,
        text=True,
        check=False,
        timeout=600,
    )
    assert proc.returncode == 0, (
        f"fit child exited {proc.returncode}\n"
        f"stdout:\n{proc.stdout}\nstderr:\n{proc.stderr}"
    )
    report = _result_line(proc.stdout)
    missing = sorted(set(BRANCH_NAMES) - set(report))
    assert not missing, f"fit child skipped branches {missing}\nstderr:\n{proc.stderr}"
    return tmp, report


@pytest.mark.parametrize("branch", sorted(BRANCH_NAMES))
def test_vocab_covers_all_splits_and_specials_at_tail(branch, fit_reports):
    tmp, fit = fit_reports
    name = BRANCH_NAMES[branch]
    converted = tmp / f"converted_{branch}"
    output = tmp / f"tokenizer_{branch}.json"

    entry = fit[branch]
    assert entry["rc"] == 0, entry["stderr"]

    tok = LocSeqTokenizer.load_pretrained(output)
    assert f"vocab_size={len(tok)}" in entry["stdout"]

    all_tokens = {
        t for split in SPLITS for seq in SPLIT_SEQS[branch][split] for t in seq
    }
    assert all_tokens <= set(tok.vocab)
    assert len(tok) == len(all_tokens) + len(SPECIALS_TAIL_ORDER)

    n = len(tok)
    tail = [tok.id_to_token(i) for i in range(n - len(SPECIALS_TAIL_ORDER), n)]
    assert tail == SPECIALS_TAIL_ORDER

    dss = [LocSeqDataset.load(str(converted / split / name)) for split in SPLITS]
    expected = LocSeqTokenizer.fit_datasets(dss, count_start_end_token=False)
    assert tok.vocab == expected.vocab
