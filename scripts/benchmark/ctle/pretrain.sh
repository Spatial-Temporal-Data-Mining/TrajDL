#!/usr/bin/env bash
# CTLE pretrain: train the CTLE token+time embedding with LightningCLI.
# Cell config = configs/base.yaml + configs/city_${DATASET}_pretrain.yaml +
# configs/pretrain.yaml + CLI 双轴参数（assembly in config_layers.sh）。
set -euo pipefail

DATASET="${DATASET:-pek}"

BENCHMARK_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
source "${BENCHMARK_DIR}/config_layers.sh"
ctle_cell_load pretrain.yaml   # 组装失败即中止（fail-fast，见 config_layers.sh 头注）

# Extra args (e.g. --run_dir DIR) 透传 LightningCLI（scripts/main.py fit）。
python ../../main.py fit "${CELL_ARGS[@]}" "$@"
