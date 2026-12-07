#!/bin/bash
# TrajCL pretrain: train Node2Vec cell embeddings from grid adjacency edges.
#
# Stage entry (Style A flat script, folded from steps/step2_node2vec.sh).
# Dependencies: preprocessing.sh (edges.txt)
# Outputs: cell_embeddings.pt

set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
# Family top-level stage script: the benchmark dir IS this script's own dir
# (the fold moved the script out of steps/; depth+1 derivation resolves one
# level off and breaks every python call below).
BENCHMARK_DIR="$SCRIPT_DIR"

# RUN_DIR: artifact root (stage_lib WORK_DIR contract; see preprocessing.sh)
RUN_DIR="${RUN_DIR:-${WORK_DIR:-/tmp/trajcl_dl}}"
OUTPUT_FOLDER="${RUN_DIR}/output/porto"

echo "=== [trajcl] Train Node2Vec ==="
echo "Generating cell embeddings..."
echo "Output: ${OUTPUT_FOLDER}"

# 数据集资产种子：node2vec 底座是跨 5-seed run 共享的资产，
# ASSET_SEED 恒 42、不随 SEED 变；数值校验 fail-fast，非法值立即退出，
# 禁止静默回退默认值。
ASSET_SEED="${ASSET_SEED:-42}"
if [[ ! "${ASSET_SEED}" =~ ^[0-9]+$ ]]; then
    echo "Error: ASSET_SEED must be a non-negative integer, got '${ASSET_SEED}'" >&2
    exit 1
fi

# Check dependency
if [ ! -f "${OUTPUT_FOLDER}/edges.txt" ]; then
    echo "Error: edges.txt not found. Please run preprocessing.sh first."
    exit 1
fi

# Environment variables
ENV_ARGS=""
if [ -n "${USE_SMALL_DATASET:-}" ]; then
    ENV_ARGS="${ENV_ARGS} USE_SMALL_DATASET=${USE_SMALL_DATASET}"
    echo "[Small Dataset Mode] USE_SMALL_DATASET=${USE_SMALL_DATASET}"
fi
if [ -n "${MAX_EPOCHS:-}" ]; then
    ENV_ARGS="${ENV_ARGS} MAX_EPOCHS=${MAX_EPOCHS}"
    echo "[Override] MAX_EPOCHS=${MAX_EPOCHS}"
fi

# ── Train Node2Vec from scratch ─────────────────────────────────────────────
# (the former ORIGIN_EMBS_PKL injection branch — the one-shot tool that
# overwrote cell_embeddings.pt with the upstream authors' Node2Vec pickle —
# was removed once the alignment completed; the conversion is already
# materialized in cell_embeddings.pt, and the historical replay procedure is
# reconstructible from the trajcl alignment record.)
echo ""
echo "=== [trajcl] Training Node2Vec from scratch ==="
echo "[Asset Seed] ASSET_SEED=${ASSET_SEED}"

time env ${ENV_ARGS} \
    python "${BENCHMARK_DIR}/scripts/train_node2vec.py" --output_folder "${OUTPUT_FOLDER}" \
    --seed "${ASSET_SEED}"

echo ""
echo "=== Node2Vec completed ==="
echo "Generated:"
echo "  - cell_embeddings.pt (trained from scratch)"
