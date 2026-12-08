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

"""Pin the search-stage student reconstruction in scripts/.../eval.py (R11).

The staged-checkpoint weight-reuse flow (``STAGES=finetune,test,search --student-ckpt ...``)
reruns search on a machine where the ORIGINAL pretrain run's teacher
``last.ckpt`` / ``meta.json`` do not exist. Rebuilding via
``TrajMambaDistillFramework.load_from_checkpoint`` re-runs ``__init__`` and
``torch.load``s those absolute hparam paths -> FileNotFoundError. The glue must
instead extract the ``student.*`` state-dict subset onto a fresh
``Trajectory_Mamba`` built from the ckpt model hparams + the CURRENT corpus
meta (``trajmamba_meta(data_dir)``).

CPU-only reconstruction pin: no search forward (that needs GPU + search_meta).
Skips gracefully where ``mamba_ssm`` is absent.
"""

import importlib.util
from pathlib import Path

import lightning
import numpy as np
import pytest
import torch

pytest.importorskip("mamba_ssm")

from trajdl.algorithms.trajmamba import Trajectory_Mamba  # noqa: E402
from trajdl.datasets.modules.trajmamba import TripColumnarStore  # noqa: E402

from py_tests.algorithms.test_trajmamba import (  # noqa: E402
    HIGH_ORDER_BORDER,
    MODEL_KW,
    NUM_ROAD,
    SPATIAL_BORDER,
    TEMPORAL_BORDER,
)

REPO_ROOT = Path(__file__).resolve().parents[2]
EVAL_PY = REPO_ROOT / "scripts" / "benchmark" / "trajmamba" / "scripts" / "eval.py"

# the model hparams the distill framework's save_hyperparameters captures
# (use_higher_features is not a framework arg; Trajectory_Mamba defaults True)
MODEL_HPARAM_KEYS = (
    "embed_size",
    "d_model",
    "n_layer",
    "d_state",
    "headdim",
    "d_inner",
    "add_bcdt_item",
)


def _load_eval_glue():
    spec = importlib.util.spec_from_file_location("trajmamba_eval_glue", EVAL_PY)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def _make_data_dir(tmp_path):
    """Tiny corpus whose trajmamba_meta matches the student fixture borders."""
    lengths = (6, 7, 5, 8)
    rng = np.random.RandomState(0)
    offsets = np.concatenate([[0], np.cumsum(lengths)]).astype(np.int64)
    points = rng.rand(int(offsets[-1]), 8).astype(np.float32)
    points[:, 4] = np.arange(int(offsets[-1])) % NUM_ROAD
    borders = {
        "spatial_border": SPATIAL_BORDER,
        "temporal_border": TEMPORAL_BORDER,
        "high_order_feature_border": HIGH_ORDER_BORDER,
    }
    TripColumnarStore(points=points, offsets=offsets, borders=borders).save(
        tmp_path / "train_keep0.arrow"
    )
    np.save(
        tmp_path / "road_embed.npy",
        rng.randn(NUM_ROAD, MODEL_KW["embed_size"]).astype(np.float32),
    )
    return tmp_path


def test_load_student_for_search_ignores_saved_paths(tmp_path):
    torch.manual_seed(42)
    student = Trajectory_Mamba(
        num_road=NUM_ROAD,
        spatial_border=SPATIAL_BORDER,
        high_order_feature_border=HIGH_ORDER_BORDER,
        temporal_border=TEMPORAL_BORDER,
        device=torch.device("cpu"),
        **MODEL_KW,
    )
    # synthetic Lightning-style distill ckpt: the saved meta/teacher paths point
    # at files that DO NOT exist (the rerun-machine situation); a non-student
    # key proves the subset filter, not a whole-state_dict load. The version key
    # + num_iter (a required distill hparam) let a reverted
    # TrajMambaDistillFramework.load_from_checkpoint reach __init__ and fail on
    # the nonexistent meta_path specifically, so the pin exercises path-independence.
    ckpt = {
        "pytorch-lightning_version": lightning.__version__,
        "hyper_parameters": {
            **{k: MODEL_KW[k] for k in MODEL_HPARAM_KEYS},
            "num_iter": 1,
            "meta_path": "/nonexistent/meta.json",
            "teacher_ckpt_path": "/nonexistent/teacher.ckpt",
        },
        "state_dict": {
            **{f"student.{k}": v for k, v in student.state_dict().items()},
            "mec.head.weight": torch.zeros(1),
        },
    }
    ckpt_path = tmp_path / "student_last.ckpt"
    torch.save(ckpt, ckpt_path)
    data_dir = tmp_path / "data"
    data_dir.mkdir()
    _make_data_dir(data_dir)

    glue = _load_eval_glue()
    model = glue.load_student_for_search(
        str(ckpt_path), str(data_dir), torch.device("cpu")
    )

    assert isinstance(model, Trajectory_Mamba)
    rebuilt = model.state_dict()
    original = student.state_dict()
    assert set(rebuilt) == set(original)
    for key in original:
        assert torch.equal(rebuilt[key], original[key]), key


@pytest.mark.subprocess
def test_teacher_fit_without_last_ckpt_fails_fast(tmp_path):
    """run.sh must reject an empty teacher_last before materialize.py.

    A logging-only python shim (no fit artifact) makes latest_last_ckpt return
    empty; the guard must exit 1 with a clear message instead of letting
    materialize.py torch.load("") fail opaquely.
    """
    import subprocess

    run_sh = REPO_ROOT / "scripts" / "benchmark" / "trajmamba" / "run.sh"
    shim_dir = tmp_path / "shim"
    shim_dir.mkdir()
    shim = shim_dir / "python"
    shim.write_text("#!/bin/bash\nexit 0\n")
    shim.chmod(0o755)
    data_dir = tmp_path / "data"
    data_dir.mkdir()
    (data_dir / "train_keep0.arrow").write_bytes(b"stub")
    (data_dir / "road_neighbors.npz").write_bytes(b"stub")
    proc = subprocess.run(
        ["bash", str(run_sh)],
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
    assert "last.ckpt" in proc.stderr
