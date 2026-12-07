#!/usr/bin/env bash
# T2Vec finetune: LightningCLI fit（cell 配置由 run.sh 传入的 --config 等参数给定）
# Usage: bash train.sh --config <cfg> [--run_dir DIR]
set -euo pipefail

python ../../main.py fit \
    "$@"
