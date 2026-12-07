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

"""TrajMamba evaluation glue: destination prediction / similarity search.

Thin orchestration over the library frameworks and metric helpers:

- ``--task destination``: pick the best finetune checkpoint (``val_acc1`` max),
  reconstruct ``TrajMambaFinetuneFramework``, run ``Trainer.predict`` over the
  finetune DataModule's test split and score with ``classification_metrics``.
- ``--task search``: reconstruct the student from the PRETRAIN distill
  checkpoint (never the finetune one — the author protocol scores search with
  the pretrain weights) by extracting the ``student.*`` state-dict subset onto
  a fresh ``Trajectory_Mamba`` built from the ckpt model hparams + the current
  corpus meta (no teacher-ckpt / saved-meta dependency, so staged-ckpt reruns
  work), then call ``run_search_eval`` against the full
  ``test_keep0.arrow`` negative pool. The search-meta assets are regenerated
  by ``preprocessing.py`` (plain ndarrays, read with ``allow_pickle=False``),
  so no asset-trust flag exists on this CLI anymore.

Each task merges its result into ``${run_dir}/metrics.json["metrics"]`` and
prints the task metrics as stdout JSON; run.sh does the final aggregation.
"""

import argparse
import json
from pathlib import Path

import numpy as np
import torch
from lightning.pytorch import Trainer
from trajdl.algorithms.trajmamba import Trajectory_Mamba
from trajdl.algorithms.trajmamba.framework import TrajMambaFinetuneFramework
from trajdl.algorithms.trajmamba.search import run_search_eval
from trajdl.datasets.modules.trajmamba import (
    TrajMambaDataModule,
    TripColumnarStore,
    trajmamba_meta,
)
from trajdl.metrics.classification import classification_metrics
from trajdl.utils import find_best_checkpoint


def _merge_and_print(run_dir: str, task_key: str, metrics: dict) -> None:
    """Merge the task metrics into metrics.json["metrics"] and print them."""
    path = Path(run_dir) / "metrics.json"
    doc = json.loads(path.read_text()) if path.exists() else {}
    doc.setdefault("metrics", {})[task_key] = metrics
    path.write_text(json.dumps(doc, indent=2) + "\n")
    print(json.dumps(metrics, indent=2))


def _eval_destination(args) -> dict:
    ckpt = Path(args.ckpt)
    if ckpt.is_dir():
        best = find_best_checkpoint(
            str(ckpt), is_maximizing=True, metric_key="val_acc1", recursive=True
        )
    else:
        best = str(ckpt)
    print(f"=== [trajmamba] destination: best finetune checkpoint {best}")
    framework = TrajMambaFinetuneFramework.load_from_checkpoint(
        best, map_location="cpu"
    )

    data = TrajMambaDataModule(
        data_dir=args.data_dir,
        mode="finetune",
        batch_size=args.batch_size,
        val_batch_size=args.batch_size,
    )
    data.setup("predict")
    trainer = Trainer(
        accelerator="auto",
        devices=1,
        logger=False,
        enable_checkpointing=False,
        enable_progress_bar=False,
    )
    batches = trainer.predict(framework, dataloaders=data.test_dataloader())
    preds = np.concatenate([b[0] for b in batches], 0)
    targets = np.concatenate([b[1] for b in batches], 0)
    labels = targets.squeeze(-1).astype(int)
    return classification_metrics(labels, preds)


def load_student_for_search(
    ckpt_path: str, data_dir: str, device: torch.device
) -> Trajectory_Mamba:
    """Rebuild the pretrain student WITHOUT instantiating the distill framework.

    Mirrors ``TrajMambaFinetuneFramework.init_from_pretrained_ckpt``: the
    ``student.*`` state-dict subset loads strictly onto a fresh
    ``Trajectory_Mamba`` whose model params come from the ckpt hparams and
    whose borders/num_road come from the CURRENT corpus (``trajmamba_meta``).
    The saved ``meta_path`` / ``teacher_ckpt_path`` hparams are ignored — they
    are absolute paths of the original run and may not exist on a rerun
    machine (staged-ckpt weight reuse).
    """
    ckpt = torch.load(ckpt_path, map_location="cpu", weights_only=False)
    hp = ckpt["hyper_parameters"]
    meta = trajmamba_meta(data_dir)
    model = Trajectory_Mamba(
        num_road=meta["num_road"],
        spatial_border=meta["spatial_border"],
        high_order_feature_border=meta["high_order_feature_border"],
        temporal_border=meta["temporal_border"],
        device=torch.device("cpu"),
        embed_size=hp["embed_size"],
        d_model=hp["d_model"],
        n_layer=hp["n_layer"],
        d_state=hp["d_state"],
        headdim=hp["headdim"],
        d_inner=hp["d_inner"],
        add_bcdt_item=hp["add_bcdt_item"],
    )
    prefix = "student."
    subset = {
        k[len(prefix) :]: v
        for k, v in ckpt["state_dict"].items()
        if k.startswith(prefix)
    }
    model.load_state_dict(subset)
    return model.to(device)


def _eval_search(args) -> dict:
    # Pretrain weights only: the student.* subset of the distill checkpoint
    # carries the distilled weights; no teacher-ckpt dependency (R11).
    # main() fails fast on CPU-only hosts (mamba kernels are CUDA-only).
    device = torch.device("cuda")
    model = load_student_for_search(args.ckpt, args.data_dir, device)

    data_dir = Path(args.data_dir)
    neg_store = TripColumnarStore.load(data_dir / "test_keep0.arrow")
    return run_search_eval(
        model,
        str(data_dir / "search_meta"),
        neg_store,
        args.num_target,
        args.num_negative,
        args.same_OD_thres,
        device,
        embed_batch_size=args.batch_size,
    )


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--task", required=True, choices=["destination", "search"])
    parser.add_argument(
        "--ckpt",
        required=True,
        help="destination: finetune root dir (best val_acc1 picked) or explicit "
        ".ckpt; search: the PRETRAIN student Lightning checkpoint",
    )
    parser.add_argument("--data-dir", required=True, help="columnar store directory")
    parser.add_argument("--run-dir", required=True, help="metrics.json merge target")
    parser.add_argument("--num-target", type=int, default=1000)
    parser.add_argument("--num-negative", type=int, default=5000)
    parser.add_argument("--same-OD-thres", type=int, default=50)
    parser.add_argument("--batch-size", type=int, default=16)
    args = parser.parse_args()

    # mamba kernels are CUDA-only: a CPU fallback would die deep in triton
    # with an unrelated-looking error; fail fast with a clear message instead.
    if not torch.cuda.is_available():
        raise SystemExit(
            "Error: TrajMamba eval requires a CUDA device (mamba kernels are CUDA-only)"
        )

    if args.task == "destination":
        metrics = _eval_destination(args)
        task_key = "destination_prediction"
    else:
        metrics = _eval_search(args)
        task_key = "search"
    _merge_and_print(args.run_dir, task_key, metrics)


if __name__ == "__main__":
    main()
