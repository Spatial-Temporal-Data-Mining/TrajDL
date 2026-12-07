#!/usr/bin/env bash
# Train TrajCL model (Style A train stage entry).
#
# Folded from steps/step4_train_trajcl.sh (P3 [37]): this single script now
# carries the former step4's dependency checks / env-knob handling plus the
# original top-level train.sh delegation to scripts/main.py fit.
#
# Usage:
#   bash scripts/benchmark/trajcl/train.sh                # run from project root
#   bash train.sh --run_dir /path/to/run_dir
#
# Artifact root: RUN_DIR (default WORK_DIR, default /tmp/trajcl_dl);
# artifacts live under ${RUN_DIR}/output/porto.
#
# Optional env:
#   RUN_DIR             artifact root override (cloud entries point it at a
#                       mounted data disk; default = stage_lib WORK_DIR)
#   MAX_EPOCHS          override max_epochs for quick smoke test
#   USE_SMALL_DATASET   small-corpus smoke knob（本脚本仅消费 batch-cap 面，见下方注释）
# Extra CLI args (e.g. --seed_everything / --data.aug_seed / --trainer.*) are
# forwarded to the main.py LightningCLI with last-wins precedence.

set -euo pipefail

# Get script directory
SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"

# RUN_DIR: artifact root (stage_lib WORK_DIR contract; see preprocessing.sh)
RUN_DIR="${RUN_DIR:-${WORK_DIR:-/tmp/trajcl_dl}}"
# run.sh 透传进来的 CLI 参数（--seed_everything / --data.aug_seed /
# --trainer.* 等）单独收集——循环结束后 "$@" 恒空，尾部不再有裸 "$@"（原为死代码）。
CLI_ARGS=""

while [[ $# -gt 0 ]]; do
    case $1 in
        --run_dir)
            RUN_DIR="$2"
            shift 2
            ;;
        *)
            CLI_ARGS="$CLI_ARGS $1"
            shift
            ;;
    esac
done

OUTPUT_FOLDER="${RUN_DIR}/output/porto"

echo "=== [trajcl] Train TrajCL ==="
echo "Training TrajCL model..."
echo "Output: ${OUTPUT_FOLDER}"

# Check dependencies（folded from step4）
if [ ! -d "${OUTPUT_FOLDER}/train_trajs" ]; then
    echo "Error: train_trajs/ not found. Please run preprocessing.sh first."
    exit 1
fi
if [ ! -f "${OUTPUT_FOLDER}/cell_embeddings.pt" ]; then
    echo "Error: cell_embeddings.pt not found. Please run pretrain.sh first."
    exit 1
fi

# MAX_EPOCHS（env 冒烟参数）派生参数在前、CLI_ARGS 在后：argparse last-wins 必须
# 判给显式 CLI 参数（全局约定，scripts/benchmark/README.md SEED/MAX_EPOCHS 透传口径）
MAX_EPOCHS_ARGS=""
if [ -n "${MAX_EPOCHS:-}" ]; then
    MAX_EPOCHS_ARGS="--trainer.max_epochs ${MAX_EPOCHS}"
    echo "[Override] MAX_EPOCHS=${MAX_EPOCHS}"
fi

# 无可缩数据面（训练语料已在 preprocessing 截断，轮数收缩归 MAX_EPOCHS），故不消费 USE_SMALL_DATASET
# （batch-cap 见下方 SMALL_BATCH_ARGS）

# batch floor（家规「train.sh 中保留 batch-cap 模板」）：小语料下 preprocessing 已把
# train/val 截到 N，而 config 的 train_batch_size=128 叠加 DataModule drop_last=True，
# N<128 时 fit 拿到零 batch（blue L2 同族）。knob 任意非空值即触发
# （shell 侧仅判非空，数值校验归 preprocessing 的 python int()）；未设 knob 时 argv 零变化。
# 置于 CLI_ARGS 之前：显式 CLI 覆盖保持 last-wins。
SMALL_BATCH_ARGS=""
if [ -n "${USE_SMALL_DATASET:-}" ]; then
    SMALL_BATCH_ARGS="--data.train_batch_size 8 --data.val_batch_size 8"
fi

# Run training
CONFIG="${TRAIN_CONFIG:-${SCRIPT_DIR}/configs/porto_config.yaml}"
python "${SCRIPT_DIR}/../../main.py" fit \
    --config "${CONFIG}" \
    --run_dir "${RUN_DIR}" \
    ${MAX_EPOCHS_ARGS} \
    ${SMALL_BATCH_ARGS} \
    ${CLI_ARGS}

echo ""
echo "=== Training completed ==="
echo "Generated:"
echo "  - lightning_logs/"
echo "  - Model checkpoints"
