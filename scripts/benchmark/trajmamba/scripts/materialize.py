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

"""Materialize the TrajClip teacher embeddings for the student distill stage.

Thin orchestration glue: reconstruct the stage-1 teacher from its Lightning
checkpoint with CURRENT-corpus path overrides (the saved hparam paths belong
to the original run and may not exist on a rerun machine), embed the pretrain
corpus in trip-index order (invariant I1 of
``trajdl.algorithms.trajmamba.embed``) and save the float32 CPU tensor consumed
by ``TrajMambaDataModule(mode="distill")``. All compute lives in the library.
"""

import argparse
import json
import tempfile
from pathlib import Path

import torch
from trajdl.algorithms.trajmamba.embed import materialize_teacher_embeddings
from trajdl.algorithms.trajmamba.framework import TrajClipPretrainFramework
from trajdl.datasets.modules.trajmamba import TripColumnarStore, trajmamba_meta


def load_teacher_framework(
    teacher_ckpt: str, data_dir: Path
) -> TrajClipPretrainFramework:
    """Reconstruct the stage-1 teacher with CURRENT-corpus path overrides.

    The checkpoint's saved hparams carry ABSOLUTE paths of the ORIGINAL run
    (``meta.json`` under the original run_dir, assets under the original
    DATA_DIR); on a rerun machine with different WORK_DIR/DATA_DIR they may
    not exist (the staged-checkpoint weight-reuse scenario, R11-class).
    Every path-valued init arg is therefore overridden from the CURRENT
    ``data_dir`` — a fresh ``trajmamba_meta`` sidecar plus the four asset
    files — so ``__init__`` never reads the saved paths. With the same corpus
    files the reconstruction is numerically identical to the original fit.

    The replayed road-neighbour asset read needs no trust flag: the reader is
    welded to ``allow_pickle=False`` (see
    :func:`~trajdl.algorithms.trajmamba.framework.load_road_neighbors`), so a
    regenerated plain-array asset loads flag-free even when the ckpt's saved
    hparams still carry the removed ``trust_external_assets`` key — Lightning
    drops hparams that ``__init__`` no longer accepts (pinned by
    ``py_tests/benchmark/test_trajmamba_teacher_ckpt_reuse.py``).
    """
    data_dir = Path(data_dir).resolve()
    meta = trajmamba_meta(data_dir)
    overrides = {
        "meta_path": None,  # filled below, inside the temp-dir scope
        "road_embed_path": str(data_dir / "road_embed.npy"),
        "poi_embed_path": str(data_dir / "poi_embed.npy"),
        "poi_coors_path": str(data_dir / "poi_coors.npy"),
        "road_neighbors_path": str(data_dir / "road_neighbors.npz"),
    }
    with tempfile.TemporaryDirectory(prefix="trajmamba_meta_") as tmp_dir:
        meta_path = Path(tmp_dir) / "meta.json"
        meta_path.write_text(json.dumps(meta))
        overrides["meta_path"] = str(meta_path)
        return TrajClipPretrainFramework.load_from_checkpoint(
            teacher_ckpt, map_location="cpu", **overrides
        )


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--teacher-ckpt",
        required=True,
        help="stage-1 Lightning checkpoint (teacher.* keys)",
    )
    parser.add_argument("--data-dir", required=True, help="columnar store directory")
    parser.add_argument("--batch-size", type=int, default=16)
    parser.add_argument(
        "--out", required=True, help="output .pt path (float32 CPU tensor)"
    )
    args = parser.parse_args()

    # mamba kernels are CUDA-only: a CPU fallback would die deep in triton
    # with an unrelated-looking error; fail fast with a clear message instead.
    if not torch.cuda.is_available():
        raise SystemExit(
            "Error: TrajMamba eval requires a CUDA device (mamba kernels are CUDA-only)"
        )
    device = torch.device("cuda")
    framework = load_teacher_framework(
        args.teacher_ckpt,
        Path(args.data_dir),
    )
    teacher = framework.teacher.to(device)
    teacher.eval()

    store = TripColumnarStore.load(Path(args.data_dir) / "train_keep0.arrow")
    embeds = materialize_teacher_embeddings(teacher, store, args.batch_size, device)
    torch.save(embeds, args.out)
    print(
        f"=== [trajmamba] teacher embeddings {tuple(embeds.shape)} saved to {args.out}"
    )


if __name__ == "__main__":
    main()
