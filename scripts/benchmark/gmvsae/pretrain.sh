#!/usr/bin/env bash
# GMVSAE pretrain: LightningCLI fit（透传 GMVSAEPretrainLightningCLI）
# Usage: bash pretrain.sh [--run_dir DIR]
set -euo pipefail

python scripts/pretrain.py fit \
    --config configs/base.yaml \
    --config configs/porto_pretrain_config.yaml \
    "$@"
