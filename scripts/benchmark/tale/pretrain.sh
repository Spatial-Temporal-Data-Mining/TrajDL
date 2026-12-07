#!/usr/bin/env bash
# TALE pretrain: build the offline slice-Huffman forest, then train the
# time-aware embedding with LightningCLI.
set -euo pipefail

DATASET="${DATASET:-foursquare_nyc}"
BENCHMARK_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
# build_huffman 的输出目录需要与 yaml 中 forest_path（相对 run_dir）指向同一位置。
# run.sh 以 `--run_dir <dir>` 传入产物根目录（ab36d55 统一约定）；兼容旧 RUN_DIR env。
RUN_DIR="${RUN_DIR:-${BENCHMARK_DIR}}"
if [ "${1:-}" = "--run_dir" ]; then
    RUN_DIR="${2}"
fi

# Step 1: 离线构建每个时间槽的 Huffman 森林（依赖 samples.py 产出的预训练语料与 tokenizer.pkl）
# foursquare_* 的预训练语料目录名是 pretrain_train_ds（run.sh 已按 DATASET 设置）
python scripts/build_huffman.py --output_folder "${RUN_DIR}/output/${DATASET}" \
    --train_ds_name "${PRETRAIN_DS_NAME:-train_ds}"

# Step 2: LightningCLI fit。cell 配置层组装（base + variant + city + CLI 双轴参数）
# 由 config_layers.sh 唯一决定，等价锁 py_tests/benchmark/
# test_tale_ctle_overlay_equivalence.py 看守；"$@" 排最后保持用户 CLI last-wins。
source "${BENCHMARK_DIR}/config_layers.sh"
tale_cell_load pretrain.yaml   # 组装失败（未知变体）即中止，不会带空参数启动 python
python ../../main.py fit "${CELL_ARGS[@]}" "$@"
