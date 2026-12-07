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

"""TrjSR pretraining script using TrajDL + PyTorch Lightning.

Trains the SRGAN (Generator + Discriminator) end-to-end on Porto trajectory
images. The Discriminator doubles as an embedding network for downstream
trajectory similarity computation, hence the "pretrain" naming convention
(consistent with ``benchmark/gmvsae/scripts/pretrain.py``).

Usage (from the trjsr benchmark directory):
    python scripts/pretrain.py --data_dir output/porto [--max_epochs 10]

Expects the output of ``preprocessing.sh`` in ``data_dir``:
    data_dir/
    ├── train_trajs/          # HR TrajectoryDataset (train)
    ├── val_trajs/            # HR TrajectoryDataset (val)
    ├── lr_train_trajs/       # LR TrajectoryDataset with feature table (train)
    └── lr_val_trajs/         # LR TrajectoryDataset with feature table (val)
"""

import argparse
import random
from pathlib import Path

import lightning as L
import torch
import torch.backends.cudnn as cudnn
from lightning.pytorch.callbacks import EarlyStopping, ModelCheckpoint
from trajdl import RectangleBoundary, wgs84
from trajdl.algorithms.trjsr import TrjSRLightning
from trajdl.datasets.modules.trjsr import TrjSRDataModule
from trajdl.utils import EpochLogPrinter


def main():
    parser = argparse.ArgumentParser(description="TrjSR training with TrajDL")
    parser.add_argument(
        "--data_dir",
        type=str,
        required=True,
        help="Directory containing preprocessed data (output of preprocessing.sh)",
    )
    parser.add_argument(
        "--max_epochs", type=int, default=10, help="Maximum training epochs"
    )
    parser.add_argument(
        "--batch_size",
        type=int,
        default=32,
        help="Training batch size (official: 32)",
    )
    parser.add_argument(
        "--learning_rate",
        type=float,
        default=1e-4,
        help="Learning rate (official: 1e-4)",
    )
    parser.add_argument(
        "--num_workers",
        type=int,
        default=8,
        help="DataLoader num_workers (official: 8)",
    )
    parser.add_argument(
        "--scale_factor", type=int, default=2, help="Super-resolution scale factor"
    )
    parser.add_argument(
        "--num_channels",
        type=int,
        default=16,
        help="Generator intermediate channels (official MyGenerator: kernels=16)",
    )
    parser.add_argument(
        "--num_residual_blocks",
        type=int,
        default=3,
        help="Number of residual blocks in generator (official forward uses 3)",
    )
    parser.add_argument(
        "--max_train_samples",
        type=int,
        default=1_280_000,
        help="Training sample cap (official MyDataset slices [0:1280000]). "
        "Pass a negative value to disable the cap.",
    )
    parser.add_argument(
        "--max_val_samples",
        type=int,
        default=320_000,
        help="Validation sample cap (official MyDataset slices [0:320000]). "
        "Pass a negative value to disable the cap.",
    )
    parser.add_argument(
        "--seed",
        type=int,
        default=-1,
        help="Random seed; if negative, draws a random one in [1, 10000] like "
        "the official train.py.",
    )
    parser.add_argument(
        "--patience",
        type=int,
        default=3,
        help="EarlyStopping patience (number of val epochs with no improvement "
        "before stopping). Set to 0 to disable early stopping.",
    )
    parser.add_argument(
        "--accelerator",
        type=str,
        default="auto",
        help="Lightning accelerator (auto/gpu/cpu)",
    )
    parser.add_argument("--devices", type=int, default=1, help="Number of devices")
    args = parser.parse_args()

    data_dir = Path(args.data_dir)

    # Validate data directory
    required_paths = [
        data_dir / "train_trajs",
        data_dir / "val_trajs",
        data_dir / "lr_train_trajs",
        data_dir / "lr_val_trajs",
    ]
    for path in required_paths:
        if not path.exists():
            raise FileNotFoundError(
                f"Required path not found: {path}. " "Run preprocessing.sh first."
            )

    # Match official train.py: random seed in [1, 10000], torch.manual_seed,
    # torch.cuda.manual_seed, cudnn.benchmark = True.
    seed = args.seed if args.seed >= 0 else random.randint(1, 10000)
    print(f"Random Seed: {seed}")
    L.seed_everything(seed, workers=True)
    if torch.cuda.is_available():
        cudnn.benchmark = True

    # Porto region boundary (WGS84), matching samples.py
    boundary = RectangleBoundary(
        min_point=wgs84(-8.7005, 41.1001),
        max_point=wgs84(-8.5192, 41.2086),
    )

    max_train_samples = None if args.max_train_samples < 0 else args.max_train_samples
    max_val_samples = None if args.max_val_samples < 0 else args.max_val_samples

    # DataModule (pin_memory=False to match official repo)
    data_module = TrjSRDataModule(
        train_hr_path=str(data_dir / "train_trajs"),
        train_lr_path=str(data_dir / "lr_train_trajs"),
        val_hr_path=str(data_dir / "val_trajs"),
        val_lr_path=str(data_dir / "lr_val_trajs"),
        boundary=boundary,
        batch_size=args.batch_size,
        num_workers=args.num_workers,
        max_train_samples=max_train_samples,
        max_val_samples=max_val_samples,
        pin_memory=False,
    )

    # Model
    model = TrjSRLightning(
        scale_factor=args.scale_factor,
        num_channels=args.num_channels,
        num_residual_blocks=args.num_residual_blocks,
        learning_rate=args.learning_rate,
    )

    print(
        f"Generator parameters: {sum(p.numel() for p in model.generator.parameters()):,}"
    )
    print(
        f"Discriminator parameters: {sum(p.numel() for p in model.discriminator.parameters()):,}"
    )

    # Checkpoint callback: save best by val_vec_loss
    checkpoint_dir = data_dir / "lightning_logs"
    checkpoint_callback = ModelCheckpoint(
        dirpath=str(checkpoint_dir),
        filename="trjsr-{epoch:02d}-{val_vec_loss:.4f}",
        monitor="val_vec_loss",
        mode="min",
        save_top_k=3,
        save_last=True,
    )

    # Early stopping: stop when val_vec_loss stops improving, matching the
    # official convention of selecting the best model by vec_mse (embedding
    # loss). This lets us train with a generous max_epochs (default 10) while
    # avoiding unnecessary late epochs where the generator overfits.
    callbacks = [checkpoint_callback, EpochLogPrinter()]
    if args.patience > 0:
        early_stop_callback = EarlyStopping(
            monitor="val_vec_loss",
            mode="min",
            patience=args.patience,
            verbose=True,
        )
        callbacks.append(early_stop_callback)

    # Trainer
    # Force-disable tqdm in headless environments so the auto-disabled progress
    # bar does not eat carriage-return updates that cloud job log viewers' cannot
    # render. We rely on EpochLogPrinter for visible per-epoch progress.
    trainer = L.Trainer(
        max_epochs=args.max_epochs,
        accelerator=args.accelerator,
        devices=args.devices,
        callbacks=callbacks,
        default_root_dir=str(data_dir),
        enable_progress_bar=False,
    )

    trainer.fit(model, datamodule=data_module)

    print(f"\nTraining completed. Best model: {checkpoint_callback.best_model_path}")
    print(f"Best val_vec_loss: {checkpoint_callback.best_model_score:.6f}")


if __name__ == "__main__":
    main()
