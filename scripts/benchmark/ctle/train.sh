#!/usr/bin/env bash
# CTLE finetune: load the pre-trained ctle_emb (whole encoder) and train the
# injected ERPP predictor end-to-end.
# Cell config = configs/base.yaml + configs/city_${DATASET}_finetune.yaml +
# configs/finetune.yaml + CLI 双轴参数（assembly in config_layers.sh）。
set -euo pipefail

DATASET="${DATASET:-pek}"

BENCHMARK_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
source "${BENCHMARK_DIR}/config_layers.sh"
ctle_cell_load finetune.yaml   # 组装失败即中止（fail-fast，见 config_layers.sh 头注）

python ../../main.py fit "${CELL_ARGS[@]}" "$@"
