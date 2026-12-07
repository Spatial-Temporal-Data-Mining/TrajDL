#!/usr/bin/env bash
# One-click stability test for TULER benchmark.
# Steps: preprocessing -> pretrain (word2vec) -> train
#
# Usage (run from project root):
#   bash scripts/benchmark/tuler/run.sh
#
# Prerequisites:
#   The raw dataset files must be present before running:
#     processed_data/Gowalla/gowalla_scopus_1104.dat
#     processed_data/Brightkite/brightkite_scopus_tra_1215.dat
#   These files cannot be downloaded automatically (see benchmark README).
#
# Optional env vars:
#   DATASET            gowalla (default) or brightkite
#   WORK_DIR           中间产物/输出根目录（default: /tmp/tuler_dl，容器本地盘——
#                      产物不直接写网络挂载盘：负缓存/锁问题实证）
#   OUTPUT_DIR         产物回传目录（设置后 run 结束把 ${WORK_DIR}/output 整体
#                      cp 到 ${OUTPUT_DIR}/output；由容器入口设置，契约见 scripts/benchmark/README.md）
#   STAGES             逗号分隔: preprocess,pretrain,training（default: 全跑）)
#   MAX_EPOCHS         override trainer max_epochs for quick smoke test (default: unset, use config value)
#   SEED               训练层种子：翻译为 --seed_everything
#                      注入 training 阶段（word2vec pretrain 是数据集资产、恒 ASSET_SEED，
#                      不随 SEED 变）；未设时保持 yaml 现状默认 seed_everything
#   WORD2VEC_EPOCHS    override word2vec epochs (default: 100)
#   USE_SMALL_DATASET  limit dataset size in preprocessing for local testing (e.g. USE_SMALL_DATASET=100)
#
# Extra args after `--` are forwarded to LightningCLI (the underlying `python main.py fit ...`).
# Typical use is overriding the seed for multi-seed reproducibility runs:
#   bash scripts/benchmark/tuler/run.sh -- --seed_everything 42

set -euo pipefail

REPO_ROOT="$(pwd)"
source "${REPO_ROOT}/scripts/benchmark/common/stage_lib.sh"
init_run tuler

# 开场清理守卫（stage_lib，2026-12-05 家规）：删掉上一轮遗留的 lightning_logs 树，
# 同一 WORK_DIR 里复跑失败阶段时不可能再消费到旧一轮的假 ckpt。只删
# ${WORK_DIR}/output/**/lightning_logs（预处理产物与 word2vec.model 资产存活），幂等。
clean_stale_artifacts

STAGES="${STAGES:-preprocess,pretrain,training}"

# RUN_DIR: base directory for all outputs
# Config file paths are relative to this directory (e.g., output/gowalla/...)
DATASET="${DATASET:-gowalla}"

# ── SEED env knob ────────────────────────────────────
# 数值校验 fail-fast + [Override] 打点 + SEED_ARGS 组装均由 stage_lib seed_args
# 承担。刻意前置于数据前置检查之前——非法参数值不该等到数据报错。
# SEED env knob (unified convention, scripts/benchmark/README.md): translate to
# --seed_everything for the LightningCLI training stage. word2vec pretrain is an
# asset-layer stage (恒 ASSET_SEED) and never receives it.
# Appended before "$@" so explicit CLI overrides keep last-wins precedence.
# Unset SEED leaves the per-config yaml seed_everything in effect.
seed_args

case "${DATASET}" in
    gowalla)
        RAW_DATA="processed_data/Gowalla/gowalla_scopus_1104.dat"
        ;;
    brightkite)
        RAW_DATA="processed_data/Brightkite/brightkite_scopus_tra_1215.dat"
        ;;
    *)
        echo "ERROR: Unknown dataset '${DATASET}'. Supported: gowalla, brightkite"
        exit 1
        ;;
esac

# Check prerequisite data file
if [ ! -f "${REPO_ROOT}/${RAW_DATA}" ]; then
    echo "ERROR: Required data file not found: ${REPO_ROOT}/${RAW_DATA}"
    echo "Please download it from the original TULER repository and place it at the path above."
    exit 1
fi

# Ensure output directory exists
mkdir -p "${WORK_DIR}/output/${DATASET}"

# ── Step 1: Preprocessing ────────────────────────────────────────────────────
if has_stage "preprocess"; then
stage_start preprocess "Preprocessing"
# samples.py appends ${DATASET} to output_folder
bash preprocessing.sh \
    --dataset "${DATASET}" \
    --data_path "${REPO_ROOT}/${RAW_DATA}" \
    --output_folder "${WORK_DIR}/output"
stage_stop preprocess "Preprocessing"
fi

# ── Step 2: Pretrain word2vec ────────────────────────────────────────────────
if has_stage "pretrain"; then
stage_start pretrain "Pretrain (word2vec)"
bash pretrain.sh \
    --ds "${WORK_DIR}/output/${DATASET}/full_ds" \
    --output "${WORK_DIR}/output/${DATASET}/word2vec.model"
stage_stop pretrain "Pretrain (word2vec)"
fi

# ── Step 3: Train ────────────────────────────────────────────────────────────
if has_stage "training"; then
stage_start training "Training"
max_epochs_args "--trainer.max_epochs"
bash train.sh --run_dir "${WORK_DIR}" ${MAX_EPOCHS_ARGS[@]+"${MAX_EPOCHS_ARGS[@]}"} ${SEED_ARGS[@]+"${SEED_ARGS[@]}"} "$@"
stage_stop training "Training"
fi

# ── Resource Usage Summary ───────────────────────────────────────────────────
print_peak_resources "preprocess" "Preprocessing"
print_peak_resources "pretrain"   "Pre-training (word2vec)"
print_peak_resources "training"   "Training"
cleanup_monitor

echo ""
# ── Artifact Sync（OUTPUT_DIR 设置时把产物回传到该目录；未设=跳过回传）──────────────
finish_run

echo "=== [tuler] Benchmark run completed successfully ==="
echo "Output saved to: ${WORK_DIR}/output/${DATASET}"
