#!/usr/bin/env bash
# STLSTM finetune: LightningCLI fit（透传 main.py）
# Usage: bash train.sh [--run_dir DIR]
set -euo pipefail

python ../../main.py fit \
    --config configs/gowalla_config.yaml \
    "$@"
