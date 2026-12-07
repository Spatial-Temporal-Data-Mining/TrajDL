#!/usr/bin/env bash
# TALE finetune: load the pre-trained token embedding and train the injected
# next-location predictor end-to-end.
#
# FINETUNE_CONFIG selects the variant overlay under configs/ (default
# "finetune.yaml"); e.g. set it to "finetune_author.yaml" for the
# author-protocol GRU runs, "finetune_w2v_{ns,hs}.yaml" / "random.yaml" for
# the baselines. The legacy full-name form "${DATASET}_finetune.yaml" is
# still accepted (config_layers.sh strips the dataset prefix). Cell assembly
# (base + variant + city + CLI 双轴参数) lives in config_layers.sh; the
# equivalence lock py_tests/benchmark/test_tale_ctle_overlay_equivalence.py
# pins every cell against the pre-conversion goldens.
set -euo pipefail

DATASET="${DATASET:-foursquare_nyc}"
FINETUNE_CONFIG="${FINETUNE_CONFIG:-finetune.yaml}"

BENCHMARK_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
source "${BENCHMARK_DIR}/config_layers.sh"
tale_cell_load "${FINETUNE_CONFIG}"   # 组装失败即中止（fail-fast，见 config_layers.sh 头注）
python ../../main.py fit "${CELL_ARGS[@]}" "$@"
