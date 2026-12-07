#!/usr/bin/env bash
# GMVSAE finetune: LightningCLI fit（透传 main.py）
# Usage: bash train.sh [--run_dir DIR]
set -euo pipefail

python ../../main.py fit \
    --model GMVSAE \
    --data GMVSAEDataModule \
    --config configs/base.yaml \
    --config configs/porto_train_config.yaml \
    "$@"
