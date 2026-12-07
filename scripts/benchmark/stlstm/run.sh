#!/usr/bin/env bash
# One-click stability test for STLSTM benchmark.
# Steps: preprocessing -> pretrain (word2vec) -> train -> evaluate
#
# Usage (run from project root):
#   bash scripts/benchmark/stlstm/run.sh
#
# Optional env vars:
#   WORK_DIR           中间产物/输出根目录（default: /tmp/stlstm_dl，容器本地盘——
#                      产物不直接写网络挂载盘：负缓存/锁问题实证）
#   OUTPUT_DIR         产物回传目录（设置后 run 结束把 ${WORK_DIR}/output 整体
#                      cp 到 ${OUTPUT_DIR}/output；由容器入口设置，契约见 scripts/benchmark/README.md）
#   STAGES             逗号分隔: preprocess,pretrain,training,evaluation（default: 全跑）)
#   MAX_EPOCHS         override trainer max_epochs for quick smoke test (default: unset, use config value)
#   WORD2VEC_EPOCHS    override word2vec epochs (default: 100)
#   USE_SMALL_DATASET  limit dataset size in preprocessing for local testing (e.g. USE_SMALL_DATASET=100)

set -euo pipefail

REPO_ROOT="$(pwd)"
source "${REPO_ROOT}/scripts/benchmark/common/stage_lib.sh"
init_run stlstm

# 开场清理守卫（stage_lib，2026-12-05 家规）：删掉上一轮遗留的 lightning_logs 树，
# 同一 WORK_DIR 里复跑失败阶段时不可能再消费到旧一轮的假 ckpt。只删
# ${WORK_DIR}/output/**/lightning_logs（预处理产物与 word2vec.model 资产存活），幂等。
clean_stale_artifacts

STAGES="${STAGES:-preprocess,pretrain,training,evaluation}"

# ── SEED env knob ────────────────────────────────────
# 数值校验 fail-fast + [Override] 打点 + SEED_ARGS 组装均由 stage_lib seed_args
# 承担（校验置于所有阶段调用之前，避免重活之后才失败）。
# SEED 透传（word2vec pretrain 走 ASSET_SEED 共享嵌入资产、恒 42，仅训练步按种子变化）：
# seed_args 将 SEED 翻译为 --seed_everything 写入 SEED_ARGS 数组，training 阶段以
# ${SEED_ARGS[@]+"${SEED_ARGS[@]}"} 展开注入 train.sh。
seed_args

# RUN_DIR: base directory for all outputs
# Config file paths are relative to this directory (e.g., output/gowalla/...)
# Ensure output directory exists
mkdir -p "${WORK_DIR}/output/gowalla"

# ── Step 1: Preprocessing ────────────────────────────────────────────────────
if has_stage "preprocess"; then
stage_start preprocess "Preprocessing"
bash preprocessing.sh --output_folder "${WORK_DIR}/output/gowalla"
stage_stop preprocess "Preprocessing"
fi

# ── Step 2: Pretrain word2vec ────────────────────────────────────────────────
if has_stage "pretrain"; then
stage_start pretrain "Pretrain (word2vec)"
bash pretrain.sh \
    --ds "${WORK_DIR}/output/gowalla/train_ds" \
    --output "${WORK_DIR}/output/gowalla/word2vec.model"
stage_stop pretrain "Pretrain (word2vec)"
fi

# ── Step 3: Train ────────────────────────────────────────────────────────────
if has_stage "training"; then
stage_start training "Training"
max_epochs_args "--trainer.max_epochs"
# 家族内部变量（非环境变量）：赋值缩进进 has_stage 分支（统一 blue 惯例，
# 符合 BC-23 indent-dodge 分裂判据），BC-23 的 ^VAR= 判据只登记 col-0 环境变量。
    SMALL_BATCH_ARGS=""
if [ -n "${USE_SMALL_DATASET:-}" ]; then
    SMALL_BATCH_ARGS="--data.num_train_batches 10 --data.num_val_batches 10"
fi
bash train.sh --run_dir "${WORK_DIR}" ${MAX_EPOCHS_ARGS[@]+"${MAX_EPOCHS_ARGS[@]}"} ${SMALL_BATCH_ARGS} ${SEED_ARGS[@]+"${SEED_ARGS[@]}"}
stage_stop training "Training"
fi

# ── Step 4: Evaluate ─────────────────────────────────────────────────────────
if has_stage "evaluation"; then
stage_start evaluation "Evaluation"
    # 挑选器（stage_lib，2026-12-05 家规）：默认 logger 的 version_N 随重跑自增，
    # 按 mtime 取最新一轮；命中多个 version 先向 stderr 打 LOUD 告警。
    CKPT_FOLDER="$(pick_latest_ckpt_folder "${WORK_DIR}/output/gowalla")" || exit 1
bash eval.sh "${CKPT_FOLDER}" "${WORK_DIR}"
stage_stop evaluation "Evaluation"
fi

# ── Resource Usage Summary ───────────────────────────────────────────────────
print_peak_resources "preprocess" "Preprocessing"
print_peak_resources "pretrain"   "Pre-training (word2vec)"
print_peak_resources "training"   "Training"
print_peak_resources "evaluation" "Evaluation"
cleanup_monitor

echo ""
# ── Artifact Sync（OUTPUT_DIR 设置时把产物回传到该目录；未设=跳过回传）──────────────
finish_run

echo "=== [stlstm] Benchmark run completed successfully ==="
echo "Output saved to: ${WORK_DIR}/output/gowalla"
