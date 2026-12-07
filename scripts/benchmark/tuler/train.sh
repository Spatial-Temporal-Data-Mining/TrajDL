#!/usr/bin/env bash
# TULER finetune: LightningCLI fit（DATASET 选择 gowalla/brightkite 配置）
# Usage: bash train.sh [--run_dir DIR]
set -euo pipefail

DATASET="${DATASET:-gowalla}"
python ../../main.py fit \
    --config "configs/${DATASET}_config.yaml" \
    "$@"
