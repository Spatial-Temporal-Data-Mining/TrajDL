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

"""Teeth for the TrajMamba declared-stage / weight-provenance guard.

The bug this pins: ``STAGES=test`` (or ``test,search``) without ``pretrain`` /
``--student-ckpt`` ran the scoring with freshly RANDOM-INIT weights and printed
normal-looking metrics — a false-effect class strictly worse than a crash
(golden probe finding). The guard must reject, before any heavy work, every
stage set whose weights cannot possibly have been produced.

The guard originally lived in the benchmark train.py driver; after the
Lightning rework it is PURE SHELL in run.sh (has_stage), fired before
preprocessing or any python call — the fail-fast teeth below run with a
minimal PATH (no venv, no CUDA) to prove exactly that.
"""

import subprocess
from pathlib import Path

import pytest

REPO_ROOT = Path(__file__).resolve().parents[2]
RUN_SH = REPO_ROOT / "scripts" / "benchmark" / "trajmamba" / "run.sh"

# Every test here drives run.sh through a fresh bash child (CLI contract).
pytestmark = pytest.mark.subprocess


def _run(stages, args=()):
    env = {
        "CITY": "chengdu",
        "DATA_DIR": "/nonexistent",
        "STAGES": stages,
        "PATH": "/usr/bin:/bin",
    }
    return subprocess.run(
        ["bash", str(RUN_SH), *args],
        env=env,
        cwd=REPO_ROOT,
        capture_output=True,
        text=True,
    )


def _dry_run(tmp_path, stages, args=()):
    """Data-free dry run: a PATH python shim logs every call and exits 0.

    The idempotent-preprocessing markers are stubbed so no real corpus is
    needed; valid stage sets must traverse the whole glue with rc=0.
    """
    shim_dir = tmp_path / "shim"
    shim_dir.mkdir(exist_ok=True)
    log = tmp_path / "python_args.txt"
    shim = shim_dir / "python"
    shim.write_text(
        "#!/bin/bash\n"
        f'echo "$@" >> "{log}"\n'
        # simulate the Lightning fit artifact (last.ckpt) the teacher-ckpt
        # fail-fast in run.sh expects after a teacher fit
        'prev=""\n'
        'for a in "$@"; do\n'
        '    if [ "$prev" = "--trainer.default_root_dir" ]; then\n'
        '        mkdir -p "$a/lightning_logs/version_0/checkpoints"\n'
        '        touch "$a/lightning_logs/version_0/checkpoints/last.ckpt"\n'
        "    fi\n"
        '    prev="$a"\n'
        "done\n"
        "exit 0\n"
    )
    shim.chmod(0o755)
    data_dir = tmp_path / "data"
    data_dir.mkdir(exist_ok=True)
    (data_dir / "train_keep0.arrow").write_bytes(b"stub")
    (data_dir / "road_neighbors.npz").write_bytes(b"stub")
    env = {
        "PATH": f"{shim_dir}:/usr/bin:/bin",
        "HOME": str(tmp_path),
        "WORK_DIR": str(tmp_path / "work"),
        "DATA_DIR": str(data_dir),
        "STAGES": stages,
        "CITY": "chengdu",
    }
    proc = subprocess.run(
        ["bash", str(RUN_SH), *args],
        env=env,
        cwd=REPO_ROOT,
        capture_output=True,
        text=True,
        timeout=120,
    )
    lines = log.read_text().splitlines() if log.exists() else []
    return proc, lines


def test_test_stage_without_finetune_is_rejected():
    r = _run("test")
    assert r.returncode != 0
    assert "finetune" in (r.stderr + r.stdout).lower()
    # even with student weights, pred_head only exists after in-process finetune
    r = _run("test", args=("--student-ckpt", "/nonexistent/student.ckpt"))
    assert r.returncode != 0
    out = (r.stderr + r.stdout).lower()
    assert "finetune" in out and "pred_head" in out
    r = _run("test,search", args=("--student-ckpt", "/nonexistent/student.ckpt"))
    assert r.returncode != 0
    assert "pred_head" in (r.stderr + r.stdout).lower()


def test_search_or_finetune_without_any_weights_are_rejected():
    for stages in ("search", "finetune", "finetune,test"):
        r = _run(stages)
        assert r.returncode != 0, stages
        assert "student" in (r.stderr + r.stdout).lower(), stages


def test_unknown_stage_names_are_rejected():
    r = _run("pretrain,traingin")
    assert r.returncode != 0
    assert "unknown stage" in (r.stderr + r.stdout).lower()


def test_guard_fires_before_preprocessing_or_python():
    # minimal PATH has no python: a guard that fires only inside python would
    # surface as "python: command not found" from preprocessing instead
    r = _run("test")
    assert r.returncode != 0
    assert "python" not in r.stderr.lower()
    assert "preprocessing" not in r.stdout.lower()


def test_weight_provenance_satisfied_sets_pass(tmp_path):
    for stages, args in (
        ("pretrain", ()),
        ("pretrain,finetune,test", ()),
        ("pretrain,finetune,test,search", ()),
        ("pretrain,search", ()),
        # skip-pretrain rerun via explicit student weights
        ("finetune,test,search", ("--student-ckpt", "/nonexistent/student.ckpt")),
    ):
        proc, lines = _dry_run(tmp_path, stages, args)
        assert proc.returncode == 0, (stages, proc.stderr)
        assert lines, stages


def test_weight_reuse_flags_are_consumed_not_forwarded(tmp_path):
    proc, lines = _dry_run(
        tmp_path,
        "finetune,test",
        args=("--student-ckpt", "/nonexistent/student.ckpt"),
    )
    assert proc.returncode == 0, proc.stderr
    # run.sh consumes the flag; LightningCLI must never see it
    assert all("--student-ckpt" not in line for line in lines), lines
    fits = [line for line in lines if "fit" in line.split()]
    assert len(fits) == 1  # pretrain skipped, only the finetune fit runs
    assert "--model.init_args.pretrained_ckpt_path /nonexistent/student.ckpt" in fits[0]
