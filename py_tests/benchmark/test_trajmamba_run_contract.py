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

"""Shell-level fail-fast guards for the stage-contract trajmamba run.sh.

The stage-weight guard lives in PURE SHELL (has_stage), before preprocessing
or any python call: the minimal env below has no venv/CUDA on PATH, so a guard
that only fires inside python would let ``STAGES=test`` reach scoring with
random-init weights (a false effect is worse than a crash).
"""

import subprocess
from pathlib import Path

import pytest

REPO_ROOT = Path(__file__).resolve().parents[2]
RUN_SH = REPO_ROOT / "scripts" / "benchmark" / "trajmamba" / "run.sh"

# Every test here drives run.sh through a fresh bash child (CLI contract).
pytestmark = pytest.mark.subprocess


def _run(stages, extra_env=None, args=()):
    env = {
        "CITY": "chengdu",
        "DATA_DIR": "/nonexistent",
        "STAGES": stages,
        "PATH": "/usr/bin:/bin",
        **(extra_env or {}),
    }
    return subprocess.run(
        ["bash", str(RUN_SH), *args],
        env=env,
        cwd=REPO_ROOT,
        capture_output=True,
        text=True,
    )


def test_test_alone_fails_fast():
    # STAGES=test without finetune must error before scoring (pred_head weights
    # are only produced by the in-process finetune stage).
    r = _run("test")
    assert r.returncode != 0
    assert "finetune" in (r.stderr + r.stdout).lower()


def test_finetune_without_weights_fails_fast():
    r = _run("finetune")
    assert r.returncode != 0


def _dry_run(tmp_path, extra_env=None, args=()):
    """Data-free dry run with a python shim that logs every call.

    The shim answers the meta sidecar call (the one mentioning trajmamba_meta)
    with num_trips=33 so the ceil(num_trips/16) injection is checkable:
    (33 + 15) // 16 == 3.
    """
    shim_dir = tmp_path / "shim"
    shim_dir.mkdir(exist_ok=True)
    log = tmp_path / "python_args.txt"
    shim = shim_dir / "python"
    shim.write_text(
        "#!/bin/bash\n"
        f'echo "$@" >> "{log}"\n'
        'if [[ "$*" == *trajmamba_meta* ]]; then echo 33; fi\n'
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
        "CITY": "chengdu",
        **(extra_env or {}),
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


def test_max_epochs_injects_trainer_and_mec_horizon(tmp_path):
    # MAX_EPOCHS smoke: trainer.max_epochs on EVERY fit stage; the student MEC
    # lambda-schedule horizon (model.init_args.num_epoch) must equal the knob too,
    # and the real ceil(num_trips/batch_size) num_iter is injected alongside.
    # Finetune has no MEC schedule -> trainer.max_epochs ONLY, no num_epoch
    # co-override.
    proc, lines = _dry_run(tmp_path, extra_env={"MAX_EPOCHS": "2"})
    assert proc.returncode == 0, proc.stderr
    fits = [line for line in lines if "fit" in line.split()]
    assert len(fits) == 3  # teacher + student + finetune (default STAGES)
    teacher = next(line for line in fits if "_teacher.yaml" in line)
    student = next(line for line in fits if "_student.yaml" in line)
    finetune = next(line for line in fits if "_finetune.yaml" in line)
    assert "--trainer.max_epochs 2" in teacher
    assert "--trainer.max_epochs 2" in student
    assert "--trainer.max_epochs 2" in finetune
    assert "--model.init_args.num_epoch 2" in student
    assert "--model.init_args.num_epoch" not in teacher
    assert "--model.init_args.num_epoch" not in finetune
    assert "--model.init_args.num_iter 3" in student


def test_unset_max_epochs_injects_nothing(tmp_path):
    proc, lines = _dry_run(tmp_path)
    assert proc.returncode == 0, proc.stderr
    fits = [line for line in lines if "fit" in line.split()]
    assert len(fits) == 3
    for line in fits:
        assert "--trainer.max_epochs" not in line
        assert "--model.init_args.num_epoch" not in line
    student = next(line for line in fits if "_student.yaml" in line)
    assert "--model.init_args.num_iter 3" in student


def test_max_epochs_reaches_finetune_with_staged_student_ckpt(tmp_path):
    # STAGES=finetune --student-ckpt skips the pretrain fits, but MAX_EPOCHS
    # is a per-fit-stage knob: the finetune fit must still carry it.
    proc, lines = _dry_run(
        tmp_path,
        extra_env={"MAX_EPOCHS": "2", "STAGES": "finetune"},
        args=("--student-ckpt", str(tmp_path / "student_last.ckpt")),
    )
    assert proc.returncode == 0, proc.stderr
    fits = [line for line in lines if "fit" in line.split()]
    assert len(fits) == 1
    assert "_finetune.yaml" in fits[0]
    assert "--trainer.max_epochs 2" in fits[0]
    assert "--model.init_args.num_epoch" not in fits[0]


def test_student_fit_without_last_ckpt_fails_fast(tmp_path):
    # Mirror of the teacher guard: a student fit that leaves no last.ckpt must
    # exit 1 with a stage-attributed error, not hand finetune/search an empty
    # --...ckpt_path "" that fails later with an opaque torch.load error.
    shim_dir = tmp_path / "shim"
    shim_dir.mkdir()
    shim = shim_dir / "python"
    shim.write_text(
        "#!/bin/bash\n"
        'if [[ "$*" == *trajmamba_meta* ]]; then echo 33; fi\n'
        'prev=""\n'
        'for a in "$@"; do\n'
        '    if [ "$prev" = "--trainer.default_root_dir" ] && [[ "$a" == */teacher ]]; then\n'
        '        mkdir -p "$a/lightning_logs/version_0/checkpoints"\n'
        '        touch "$a/lightning_logs/version_0/checkpoints/last.ckpt"\n'
        "    fi\n"
        '    prev="$a"\n'
        "done\n"
        "exit 0\n"
    )
    shim.chmod(0o755)
    data_dir = tmp_path / "data"
    data_dir.mkdir()
    (data_dir / "train_keep0.arrow").write_bytes(b"stub")
    (data_dir / "road_neighbors.npz").write_bytes(b"stub")
    proc = subprocess.run(
        ["bash", str(RUN_SH)],
        env={
            "PATH": f"{shim_dir}:/usr/bin:/bin",
            "HOME": str(tmp_path),
            "WORK_DIR": str(tmp_path / "work"),
            "DATA_DIR": str(data_dir),
            "STAGES": "pretrain",
            "CITY": "chengdu",
        },
        cwd=REPO_ROOT,
        capture_output=True,
        text=True,
        timeout=120,
    )
    assert proc.returncode != 0
    assert "student fit produced no last.ckpt" in proc.stderr
