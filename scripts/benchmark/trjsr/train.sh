#!/usr/bin/env bash
# Train TrjSR model via the unified LightningCLI (scripts/main.py fit).
#
# Usage (from the trjsr benchmark directory or project root):
#   bash train.sh --run_dir /tmp/trjsr_dl
#
# Config: configs/trjsr_pretrain.yaml（数据/产物路径相对 --run_dir 解析）。
# Extra args are forwarded to LightningCLI, e.g.:
#   bash train.sh --run_dir ... --trainer.max_epochs 2 --seed_everything 7

set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
REPO_ROOT="$(cd "${SCRIPT_DIR}/../../.." && pwd)"
RUN_DIR="${RUN_DIR:-/tmp/trjsr_dl}"

python "${REPO_ROOT}/scripts/main.py" fit \
    --config "${SCRIPT_DIR}/configs/trjsr_pretrain.yaml" \
    --run_dir "${RUN_DIR}" \
    "$@"
