#!/usr/bin/env bash
# One-click stability test for t2vec benchmark.
# Steps: preprocessing -> train -> evaluate
#
# Usage (run from project root):
#   bash scripts/benchmark/t2vec/run.sh
#
# Optional env vars:
#   WORK_DIR           中间产物/输出根目录（default: /tmp/t2vec_dl，容器本地盘——
#                      产物不直接写网络挂载盘：负缓存/锁问题实证）
#   OUTPUT_DIR         产物回传目录（设置后 run 结束把 ${WORK_DIR}/output 整体
#                      cp 到 ${OUTPUT_DIR}/output；由容器入口设置，契约见 scripts/benchmark/README.md）
#   STAGES             逗号分隔: preprocess,training,evaluation（default: 全跑）)
#   MAX_EPOCHS         override trainer max_epochs for quick smoke test (default: unset, use config value)
#   SEED               训练层种子：翻译为 --seed_everything
#                      注入 training 阶段；未设时保持 yaml 现状默认 seed_everything
#   USE_SMALL_DATASET  limit dataset size in preprocessing for local testing (e.g. USE_SMALL_DATASET=100)

set -euo pipefail

REPO_ROOT="$(pwd)"
source "${REPO_ROOT}/scripts/benchmark/common/stage_lib.sh"
init_run t2vec

# 开场清理守卫（stage_lib，2026-12-05 家规）：删掉上一轮遗留的 lightning_logs 树，
# 同一 WORK_DIR 里复跑失败阶段时不可能再消费到旧一轮的假 ckpt。只删
# ${WORK_DIR}/output/**/lightning_logs（预处理产物存活），幂等。
clean_stale_artifacts

STAGES="${STAGES:-preprocess,training,evaluation}"

# ── SEED env knob ────────────────────────────────────
# 数值校验 fail-fast + [Override] 打点 + SEED_ARGS 组装均由 stage_lib seed_args
# 承担（校验置于所有阶段调用之前，避免重活之后才失败）。
# SEED env knob (unified convention, scripts/benchmark/README.md): translate to
# --seed_everything for the LightningCLI training stage. Appended before "$@" so
# explicit CLI overrides keep last-wins precedence. Unset SEED leaves the
# per-config yaml seed_everything in effect.
seed_args

# RUN_DIR: base directory for all outputs
# Config file paths are relative to this directory (e.g., output/porto/...)
# Ensure output directory exists
mkdir -p "${WORK_DIR}/output/porto"

# ── Step 1: Preprocessing ────────────────────────────────────────────────────
if has_stage "preprocess"; then
stage_start preprocess "Preprocessing"
# Export USE_SMALL_DATASET so that preprocessing.sh can access it
if [ -n "${USE_SMALL_DATASET:-}" ]; then
    export USE_SMALL_DATASET
fi
bash preprocessing.sh --output_folder "${WORK_DIR}/output/porto"
stage_stop preprocess "Preprocessing"
fi

# ── Step 2: Train ────────────────────────────────────────────────────────────
if has_stage "training"; then
stage_start training "Training"
max_epochs_args "--trainer.max_epochs"

TRAIN_CONFIG="configs/porto_config.yaml"

bash train.sh --config "${TRAIN_CONFIG}" --run_dir "${WORK_DIR}" ${MAX_EPOCHS_ARGS[@]+"${MAX_EPOCHS_ARGS[@]}"} ${SEED_ARGS[@]+"${SEED_ARGS[@]}"} "$@"
stage_stop training "Training"
fi

# ── Step 3: Evaluate ─────────────────────────────────────────────────────────
if has_stage "evaluation"; then
stage_start evaluation "Evaluation"
# 挑选器（stage_lib，2026-12-05 家规）：默认 logger 的 version_N 随重跑自增，按
# mtime 取最新一轮（命中多个先向 stderr 打 LOUD 告警）。尾斜杠剥掉——下面要把本目录
# 直接拼进 python 与 eval.sh 的参数面。
CKPT_DIR="$(pick_latest_ckpt_folder "${WORK_DIR}/output/porto")" || exit 1
CKPT_DIR="${CKPT_DIR%/}"
CKPT_PATH=$(python -c "
from trajdl.utils import find_best_checkpoint
print(find_best_checkpoint('${CKPT_DIR}'))
")
echo "Best checkpoint: ${CKPT_DIR}/${CKPT_PATH}"
bash eval.sh "${WORK_DIR}/output/porto" "${CKPT_DIR}/${CKPT_PATH}" "${WORK_DIR}"
stage_stop evaluation "Evaluation"
fi

# ── Resource Usage Summary ───────────────────────────────────────────────────
print_peak_resources "preprocess" "Preprocessing"
print_peak_resources "training"   "Training"
print_peak_resources "evaluation" "Evaluation"
cleanup_monitor

echo ""
# ── Artifact Sync（OUTPUT_DIR 设置时把产物回传到该目录；未设=跳过回传）──────────────
finish_run

echo "=== [t2vec] Benchmark run completed successfully ==="
echo "Output saved to: ${WORK_DIR}/output/porto"
