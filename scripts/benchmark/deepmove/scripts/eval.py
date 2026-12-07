# Copyright 2024 All authors of TrajDL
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

"""DeepMove benchmark evaluation: best val_acc1 checkpoint on the test set.

In the authors' protocol the val set is the test set (Style B), so the test
metrics here are on the same basis as the val_acc1 monitored by
ModelCheckpoint during training (user-macro acc@1).
"""

import argparse
from pathlib import Path

from lightning.pytorch import Trainer
from trajdl.algorithms.deepmove import DeepMoveTrainingFramework
from trajdl.datasets.modules.deepmove import DeepMoveDataModule
from trajdl.utils import find_best_checkpoint

if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--ckpt_folder",
        type=Path,
        required=True,
        help="checkpoint directory of the train stage (ModelCheckpoint named by val_acc1=max)",
    )
    parser.add_argument(
        "--data_folder",
        type=Path,
        default=Path("output") / "foursquare_nyc",
        help="output directory of samples.py (contains train_ds / test_ds / tokenizer.json)",
    )
    parser.add_argument(
        "--model_mode",
        default="attn_avg_long_user",
        choices=["attn_avg_long_user", "attn_local_long", "simple", "simple_long"],
    )
    parser.add_argument("--batch_size", type=int, default=64)
    parser.add_argument(
        "--device",
        choices=["auto", "cpu", "cuda"],
        default="auto",
        help="evaluation device: auto detects automatically",
    )
    args = parser.parse_args()

    accelerator = {"auto": "auto", "cpu": "cpu", "cuda": "gpu"}[args.device]
    data_folder = str(args.data_folder)
    datamodule = DeepMoveDataModule(
        tokenizer=f"{data_folder}/tokenizer.json",
        train_ds_path=f"{data_folder}/train_ds",
        test_ds_path=f"{data_folder}/test_ds",
        val_batch_size=args.batch_size,
        num_cpus=0,
        model_mode=args.model_mode,
    )
    model = DeepMoveTrainingFramework(
        tokenizer=f"{data_folder}/tokenizer.json", model_mode=args.model_mode
    )

    best = find_best_checkpoint(str(args.ckpt_folder), is_maximizing=True)
    trainer = Trainer(
        default_root_dir=str(args.ckpt_folder.parent.parent),
        logger=False,
        enable_progress_bar=False,
        accelerator=accelerator,
        devices=1,
    )
    trainer.test(model, datamodule=datamodule, ckpt_path=str(args.ckpt_folder / best))

    metrics = trainer.callback_metrics
    acc1 = float(metrics["test_acc1"])
    print(f"acc1: {acc1:.6f}")  # grep-friendly
    if "test_acc1_micro" in metrics:
        print(f"acc1_micro: {float(metrics['test_acc1_micro']):.6f}")  # grep-friendly
