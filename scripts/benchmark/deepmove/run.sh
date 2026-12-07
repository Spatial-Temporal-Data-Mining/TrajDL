#!/usr/bin/env bash
# One-click benchmark run for DeepMove (WWW 2018).
# Steps: preprocessing -> train (val = test, Style B) -> eval (best val_acc1 ckpt)
#
# Usage (run from project root):
#   bash scripts/benchmark/deepmove/run.sh
#
# Optional env vars:
#   DATASET            foursquare_nyc（当前协议数据；TKY/JKT 结构相同，加 config 即可）
#                      （L3 作者数据不走本脚本：先跑 scripts/convert.py 把作者
#                      released foursquare.pk 转成开放产物，再 STAGES=training,evaluation
#                      跑后续，见 deepmove README 的 L3 复现路径）
#   WORK_DIR           中间产物/输出根目录（default: /tmp/deepmove_dl，容器本地盘——
#                      产物不直接写网络挂载盘：负缓存/锁问题实证）
#   OUTPUT_DIR         产物回传目录（设置后 run 结束把 ${WORK_DIR}/output 整体
#                      cp 到 ${OUTPUT_DIR}/output；由容器入口设置，契约见 scripts/benchmark/README.md）
#   STAGES             逗号分隔: preprocess,training,evaluation（default: 全跑）)
#   MAX_EPOCHS         override trainer max_epochs for quick smoke test (default: unset)
#   SEED               训练层种子：翻译为 --seed_everything
#                      注入 training 阶段；未设时保持 yaml 现状默认 seed_everything
#   USE_SMALL_DATASET  limit dataset size in preprocessing (e.g. USE_SMALL_DATASET=100)
#
# Extra args are forwarded to LightningCLI in the training step. Typical use is
# overriding the seed for multi-seed reproducibility runs:
#   bash scripts/benchmark/deepmove/run.sh --seed_everything 43

set -euo pipefail

REPO_ROOT="$(pwd)"
source "${REPO_ROOT}/scripts/benchmark/common/stage_lib.sh"
init_run deepmove

# 开场清理守卫（stage_lib，2026-12-05 家规）：删掉上一轮遗留的 lightning_logs 树，
# 同一 WORK_DIR 里复跑失败阶段时不可能再消费到旧一轮的假 ckpt。只删
# ${WORK_DIR}/output/**/lightning_logs（预处理产物存活），幂等。
clean_stale_artifacts

STAGES="${STAGES:-preprocess,training,evaluation}"

DATASET="${DATASET:-foursquare_nyc}"

# ── SEED env knob ────────────────────────────────────
# 数值校验 fail-fast + [Override] 打点 + SEED_ARGS 组装均由 stage_lib seed_args
# 承担（校验置于所有阶段调用之前，避免重活之后才失败）。
# SEED env knob (unified convention, scripts/benchmark/README.md): translate to
# --seed_everything for the LightningCLI training stage. Appended before "$@" so
# explicit CLI overrides keep last-wins precedence. Unset SEED leaves the
# per-config yaml seed_everything in effect.
seed_args

# Ensure output directory exists
mkdir -p "${WORK_DIR}/output/${DATASET}"

# ── Step 1: Preprocessing ────────────────────────────────────────────────────
if has_stage "preprocess"; then
stage_start preprocess "Preprocessing"
PREPROCESS_ARGS="--output_folder ${WORK_DIR}/output/${DATASET}"
bash preprocessing.sh ${PREPROCESS_ARGS}
stage_stop preprocess "Preprocessing"
fi

# ── Step 2: Training ─────────────────────────────────────────────────────────
if has_stage "training"; then
stage_start training "Training"
max_epochs_args "--trainer.max_epochs"
bash train.sh --run_dir "${WORK_DIR}" ${MAX_EPOCHS_ARGS[@]+"${MAX_EPOCHS_ARGS[@]}"} ${SEED_ARGS[@]+"${SEED_ARGS[@]}"} "$@"
stage_stop training "Training"
fi

# ── Step 3: Evaluation ───────────────────────────────────────────────────────
# 作者协议：test 集即模型选择集，eval 用 best val_acc1 ckpt 复算同口径指标
if has_stage "evaluation"; then
stage_start evaluation "Evaluation (best val_acc1 checkpoint)"
# 家族内部变量（非环境变量）：赋值缩进进 has_stage 分支（统一 blue 惯例，符合
# BC-23 indent-dodge 分裂判据），BC-23 的 ^VAR= 判据只登记 col-0 环境变量。
# 挑选器（stage_lib，2026-12-05 家规）：默认 logger 的 version_N 随重跑自增，
# 按 mtime 取最新一轮；命中多个 version 先向 stderr 打 LOUD 告警。
    TRAIN_CKPT_FOLDER="$(pick_latest_ckpt_folder "${WORK_DIR}/output/${DATASET}/train")" || exit 1
bash eval.sh \
    --ckpt_folder "${TRAIN_CKPT_FOLDER}" \
    --data_folder "${WORK_DIR}/output/${DATASET}"
stage_stop evaluation "Evaluation (best val_acc1 checkpoint)"
fi

# ── Resource Usage Summary ───────────────────────────────────────────────────
print_peak_resources "preprocess" "Preprocessing"
print_peak_resources "training"   "Training"
print_peak_resources "evaluation" "Evaluation"

cleanup_monitor

# ── Artifact Sync（OUTPUT_DIR 设置时把产物回传到该目录；未设=跳过回传）──────────────
finish_run

echo ""
echo "=== [deepmove] Benchmark run completed successfully ==="
echo "Output saved to: ${WORK_DIR}/output"
