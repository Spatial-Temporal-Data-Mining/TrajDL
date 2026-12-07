#!/usr/bin/env bash
# One-click stability test for GMVSAE benchmark.
# Steps: preprocessing -> pretrain -> train -> evaluate
#
# Usage (run from project root):
#   bash scripts/benchmark/gmvsae/run.sh
#
# Optional env vars:
#   WORK_DIR           中间产物/输出根目录（default: /tmp/gmvsae_dl，容器本地盘——
#                      产物不直接写网络挂载盘：负缓存/锁问题实证）
#   OUTPUT_DIR         产物回传目录（设置后 run 结束把 ${WORK_DIR}/output 整体
#                      cp 到 ${OUTPUT_DIR}/output；由容器入口设置，契约见 scripts/benchmark/README.md）
#   STAGES             逗号分隔: preprocess,pretrain,training,evaluation（default: 全跑）)
#   MAX_EPOCHS         override trainer max_epochs for quick smoke test (default: unset, use config value)
#   SEED               训练层种子：翻译为 --seed_everything
#                      注入 pretrain 与 train 两个 LightningCLI 阶段（同种子）；
#                      未设时保持各 yaml 现状默认 seed_everything
#   WORD2VEC_EPOCHS    N/A for gmvsae (no word2vec step)
#   USE_SMALL_DATASET  limit dataset size in preprocessing for local testing (e.g. USE_SMALL_DATASET=100)
#
# Extra args are forwarded to LightningCLI in both the pretrain and train steps
# (the GMM prior from pretrain is seed-dependent, so both steps must get the same seed).
# Typical use is overriding the seed for multi-seed reproducibility runs:
#   bash scripts/benchmark/gmvsae/run.sh --seed_everything 42

set -euo pipefail

REPO_ROOT="$(pwd)"
source "${REPO_ROOT}/scripts/benchmark/common/stage_lib.sh"
init_run gmvsae

# 开场清理守卫（stage_lib，2026-12-05 家规）：删掉上一轮遗留的 lightning_logs 树，
# 同一 WORK_DIR 里复跑失败阶段时不可能再消费到旧一轮的假 ckpt。只删
# ${WORK_DIR}/output/**/lightning_logs（预处理产物与 pretrained_init_mu_c.npy 存活），
# 幂等。
clean_stale_artifacts

STAGES="${STAGES:-preprocess,pretrain,training,evaluation}"

# ── SEED env knob ────────────────────────────────────
# 数值校验 fail-fast + [Override] 打点 + SEED_ARGS 组装均由 stage_lib seed_args
# 承担（校验置于所有阶段调用之前，避免重活之后才失败）。
# SEED env knob (unified convention, scripts/benchmark/README.md): translate to
# --seed_everything for both LightningCLI training stages. The GMM prior from
# pretrain is seed-dependent, so both steps must get the same seed (header note
# above). Appended before "$@" so explicit CLI overrides keep last-wins
# precedence. Unset SEED leaves the per-config yaml seed_everything in effect.
seed_args

# RUN_DIR: base directory for all outputs
# Config file paths are relative to this directory (e.g., output/porto/...)
# Ensure output directory exists
mkdir -p "${WORK_DIR}/output/porto"

# ── Step 1: Preprocessing ────────────────────────────────────────────────────
if has_stage "preprocess"; then
stage_start preprocess "Preprocessing"
bash preprocessing.sh --output_folder "${WORK_DIR}/output/porto"
stage_stop preprocess "Preprocessing"
fi

# ── Step 2: Pretrain ─────────────────────────────────────────────────────────
if has_stage "pretrain"; then
stage_start pretrain "Pretrain"
# 家族内部变量（非环境变量）：赋值缩进进 has_stage 分支（统一 blue 惯例，
# 符合 BC-23 indent-dodge 分裂判据），BC-23 的 ^VAR= 判据只登记 col-0 环境变量。
    PRETRAIN_MU_C_PATH="${WORK_DIR}/output/porto/pretrained_init_mu_c.npy"
    PRETRAIN_EXTRA_ARGS="--pretrained_mu_c_path ${PRETRAIN_MU_C_PATH}"
max_epochs_args "--trainer.max_epochs"
    SMALL_BATCH_ARGS=""
if [ -n "${USE_SMALL_DATASET:-}" ]; then
    SMALL_BATCH_ARGS="--data.num_train_batches 10 --data.num_val_batches 10"
fi
bash pretrain.sh --run_dir "${WORK_DIR}" ${PRETRAIN_EXTRA_ARGS} ${MAX_EPOCHS_ARGS[@]+"${MAX_EPOCHS_ARGS[@]}"} ${SMALL_BATCH_ARGS} ${SEED_ARGS[@]+"${SEED_ARGS[@]}"} "$@"
stage_stop pretrain "Pretrain"
fi

# ── Step 3: Train ────────────────────────────────────────────────────────────
if has_stage "training"; then
stage_start training "Training"
    # 挑选器（stage_lib，2026-12-05 家规）：默认 logger 的 version_N 随重跑自增，
    # 按 mtime 取最新一轮；命中多个 version 先向 stderr 打 LOUD 告警。
    PRETRAIN_CKPT_FOLDER="$(pick_latest_ckpt_folder "${WORK_DIR}/output/porto/pretrain")" || exit 1
    TRAIN_EXTRA_ARGS="--model.pretrain_ckpt_folder ${PRETRAIN_CKPT_FOLDER} --model.init_mu_c_pretrained_path ${PRETRAIN_MU_C_PATH}"
max_epochs_args "--trainer.max_epochs"
    SMALL_BATCH_ARGS=""
if [ -n "${USE_SMALL_DATASET:-}" ]; then
    SMALL_BATCH_ARGS="--data.num_train_batches 10 --data.num_val_batches 10"
fi
bash train.sh --run_dir "${WORK_DIR}" ${TRAIN_EXTRA_ARGS} ${MAX_EPOCHS_ARGS[@]+"${MAX_EPOCHS_ARGS[@]}"} ${SMALL_BATCH_ARGS} ${SEED_ARGS[@]+"${SEED_ARGS[@]}"} "$@"
stage_stop training "Training"
fi

# ── Step 4: Evaluate ─────────────────────────────────────────────────────────
if has_stage "evaluation"; then
stage_start evaluation "Evaluation"
    # 挑选器（stage_lib）：见 pretrain 侧同款注释——最新 version_N，多 version 出告警
    TRAIN_CKPT_FOLDER="$(pick_latest_ckpt_folder "${WORK_DIR}/output/porto/train")" || exit 1
    DATA_FOLDER="${WORK_DIR}/output/porto"
bash evaluate.sh --ckpt_folder "${TRAIN_CKPT_FOLDER}" --data_folder "${DATA_FOLDER}" --run_dir "${WORK_DIR}"
stage_stop evaluation "Evaluation"
fi

# ── Resource Usage Summary ───────────────────────────────────────────────────
print_peak_resources "preprocess" "Preprocessing"
print_peak_resources "pretrain"   "Pre-training"
print_peak_resources "training"   "Training"
print_peak_resources "evaluation" "Evaluation"
cleanup_monitor

echo ""
# ── Artifact Sync（OUTPUT_DIR 设置时把产物回传到该目录；未设=跳过回传）──────────────
finish_run

echo "=== [gmvsae] Benchmark run completed successfully ==="
echo "Output saved to: ${WORK_DIR}/output/porto"
