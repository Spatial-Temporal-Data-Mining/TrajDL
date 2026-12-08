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

"""Pin the teacher-ckpt reconstruction in scripts/.../materialize.py (I2).

The staged-checkpoint weight-reuse flow (``--teacher-ckpt <stage-1 ckpt>``)
may run on a machine where the ORIGINAL fit's absolute hparam paths
(``meta.json`` under the original run_dir, assets under the original
DATA_DIR) do not exist. A plain ``TrajClipPretrainFramework.
load_from_checkpoint`` replays ``__init__`` with those saved paths ->
FileNotFoundError. The glue must instead override every path-valued init
arg from the CURRENT corpus (fresh ``trajmamba_meta`` sidecar + the four
asset files under ``--data-dir``), mirroring the search-side R11 pin in
``test_trajmamba_search_student_rebuild.py``.

CPU-only reconstruction pin: no embedding forward (that needs GPU).
Skips gracefully where ``mamba_ssm`` is absent.
"""

import importlib.util
import json
import sys
from pathlib import Path

import lightning
import numpy as np
import pytest
import torch

pytest.importorskip("mamba_ssm")

from trajdl.datasets.modules.trajmamba import TripColumnarStore  # noqa: E402

from py_tests.algorithms.test_trajmamba import (  # noqa: E402
    HIGH_ORDER_BORDER,
    NUM_ROAD,
    SPATIAL_BORDER,
    TEMPORAL_BORDER,
)
from py_tests.algorithms.trajmamba_assets import (  # noqa: E402
    write_assets,
)

REPO_ROOT = Path(__file__).resolve().parents[2]
MATERIALIZE_PY = (
    REPO_ROOT / "scripts" / "benchmark" / "trajmamba" / "scripts" / "materialize.py"
)

# every path-valued init arg of TrajClipPretrainFramework (its path_params)
PATH_KEYS = (
    "meta_path",
    "road_embed_path",
    "poi_embed_path",
    "poi_coors_path",
    "road_neighbors_path",
)


def _load_materialize_glue():
    spec = importlib.util.spec_from_file_location(
        "trajmamba_materialize_glue", MATERIALIZE_PY
    )
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def _make_data_dir(tmp_path):
    """Current-run corpus: the four assets + a tiny train store for the meta."""
    tmp_path.mkdir(parents=True, exist_ok=True)
    write_assets(tmp_path)
    lengths = (6, 7, 5, 8)
    rng = np.random.RandomState(0)
    offsets = np.concatenate([[0], np.cumsum(lengths)]).astype(np.int64)
    points = rng.rand(int(offsets[-1]), 8).astype(np.float32)
    points[:, 0] = 104.0 + 0.5 * points[:, 0]
    points[:, 1] = 30.0 + 0.5 * points[:, 1]
    points[:, 4] = np.arange(int(offsets[-1])) % NUM_ROAD
    borders = {
        "spatial_border": SPATIAL_BORDER,
        "temporal_border": TEMPORAL_BORDER,
        "high_order_feature_border": HIGH_ORDER_BORDER,
    }
    TripColumnarStore(points=points, offsets=offsets, borders=borders).save(
        tmp_path / "train_keep0.arrow"
    )
    return tmp_path


def test_load_teacher_framework_ignores_saved_paths(tmp_path):
    # import INSIDE the test (same pattern as test_trajmamba_framework.py):
    # the registration test pops the framework module from sys.modules, so a
    # collection-time class binding can go stale vs the glue's fresh import
    # (isinstance identity) under full-gate ordering.
    from trajdl.algorithms.trajmamba.framework import TrajClipPretrainFramework

    torch.manual_seed(42)
    data_dir = _make_data_dir(tmp_path / "data")
    meta_path = tmp_path / "meta.json"
    meta_path.write_text(
        json.dumps(
            {
                "spatial_border": SPATIAL_BORDER,
                "temporal_border": TEMPORAL_BORDER,
                "high_order_feature_border": HIGH_ORDER_BORDER,
                "num_road": NUM_ROAD,
                "num_trips": 4,
            }
        )
    )
    fw = TrajClipPretrainFramework(
        meta_path=str(meta_path),
        road_embed_path=str(data_dir / "road_embed.npy"),
        poi_embed_path=str(data_dir / "poi_embed.npy"),
        poi_coors_path=str(data_dir / "poi_coors.npy"),
        road_neighbors_path=str(data_dir / "road_neighbors.npz"),
        embed_size=64,
        d_model=256,
        n_layer=1,
        d_state=32,
        headdim=64,
        d_inner=256,
        add_bcdt_item=True,
        poi_max_neighbors=2,
    )
    # synthetic Lightning ckpt whose saved path hparams point at files that
    # DO NOT exist (the rerun-machine situation): a reverted plain
    # load_from_checkpoint would replay __init__ on them and fail on the
    # nonexistent meta_path specifically, so the pin exercises
    # path-independence, not just weight loading.
    poisoned_hparams = dict(fw.hparams)
    for key in PATH_KEYS:
        poisoned_hparams[key] = f"/nonexistent/{Path(poisoned_hparams[key]).name}"
    # P2-era checkpoints carry the now-removed trust_external_assets key in
    # their saved hparams; Lightning drops hparams __init__ no longer accepts,
    # so replaying such a ckpt against the flag-free class must succeed.
    poisoned_hparams["trust_external_assets"] = True
    ckpt = {
        "pytorch-lightning_version": lightning.__version__,
        "hyper_parameters": poisoned_hparams,
        "state_dict": fw.state_dict(),
    }
    ckpt_path = tmp_path / "teacher_last.ckpt"
    torch.save(ckpt, ckpt_path)

    glue = _load_materialize_glue()
    rebuilt = glue.load_teacher_framework(str(ckpt_path), data_dir)

    assert isinstance(rebuilt, TrajClipPretrainFramework)
    original = fw.teacher.state_dict()
    restored = rebuilt.teacher.state_dict()
    assert set(restored) == set(original)
    for key in original:
        assert torch.equal(restored[key], original[key]), key
    # the reconstruction consumed the CURRENT corpus, never the saved paths
    for key in PATH_KEYS:
        assert not str(rebuilt.hparams[key]).startswith("/nonexistent/")
    # the stale trust key did not survive the replay
    assert "trust_external_assets" not in rebuilt.hparams


def test_materialize_fails_fast_without_cuda(tmp_path, monkeypatch):
    # mamba kernels are CUDA-only: a CPU-only host must get a clear error,
    # not an opaque triton crash deep inside the embedding forward.
    glue = _load_materialize_glue()
    monkeypatch.setattr(torch.cuda, "is_available", lambda: False)
    monkeypatch.setattr(
        sys,
        "argv",
        [
            "materialize.py",
            "--teacher-ckpt",
            str(tmp_path / "teacher.ckpt"),
            "--data-dir",
            str(tmp_path),
            "--out",
            str(tmp_path / "embeds.pt"),
        ],
    )
    with pytest.raises(SystemExit, match="TrajMamba eval requires a CUDA device"):
        glue.main()


def test_eval_fails_fast_without_cuda(tmp_path, monkeypatch):
    eval_py = MATERIALIZE_PY.parent / "eval.py"
    spec = importlib.util.spec_from_file_location("trajmamba_eval_glue", eval_py)
    glue = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(glue)
    monkeypatch.setattr(torch.cuda, "is_available", lambda: False)
    monkeypatch.setattr(
        sys,
        "argv",
        [
            "eval.py",
            "--task",
            "destination",
            "--ckpt",
            str(tmp_path / "finetune"),
            "--data-dir",
            str(tmp_path),
            "--run-dir",
            str(tmp_path),
        ],
    )
    with pytest.raises(SystemExit, match="TrajMamba eval requires a CUDA device"):
        glue.main()
