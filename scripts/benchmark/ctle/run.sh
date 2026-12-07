#!/usr/bin/env bash
# One-click benchmark run for CTLE.
# Steps: preprocessing -> pretrain (CTLE embedding) -> train (finetune ERPP) -> eval
#
# Stages (resource monitored):
#   1. preprocess  — LocSeqDataset 切分 + tokenizer 拟合（pek 走 PekDataset hub 缓存 cache_ctle_pek/）
#   2. pretrain    — CTLE embedding（temporal encoding，mlm+mh，200 epochs）
#   3. training    — finetune（ERPP predictor 全参数联合训练，val_acc1 早停）
#   4. evaluation  — test_ds 独立评估（acc1/acc5/mrr/macro_f1）
#
# Usage (run from project root):
#   DATASET=pek bash scripts/benchmark/ctle/run.sh
#
# Optional env vars:
#   DATASET            pek（default，作者协议）| foursquare_nyc、gowalla（hub 探索协议）
#   WORK_DIR           中间产物/输出根目录（default: /tmp/ctle_dl，容器本地盘——
#                      产物绝不直接写网络挂载盘：负缓存 + fcntl 锁问题实证）
#   OUTPUT_DIR         产物回传目录（设置后 run 结束把 ${WORK_DIR}/output 整体
#                      cp 到 ${OUTPUT_DIR}/output；由容器入口设置，契约见 scripts/benchmark/README.md）
#   STAGES             逗号分隔: preprocess,pretrain,training,evaluation（default: 全跑）
#   MAX_EPOCHS         override trainer max_epochs for quick smoke test (both stages)
#   SEED               训练层种子：翻译为 --seed_everything
#                      注入 pretrain 与 finetune 两个 LightningCLI 阶段（同种子）；
#                      未设时保持各 yaml 现状默认 seed_everything
#   USE_SMALL_DATASET  limit dataset size in preprocessing for local testing
#   TRAJDL_DATASET_SOURCE  pek hub 数据源开关（huggingface | modelscope，默认 huggingface）；
#                      作者 Mobile-PEK h5 经 PekDataset 从 hub（Davidham3/ctle-pek）
#                      下载并缓存到 cache_ctle_pek/（数据溯源见
#                      docs/supplementary/benchmarking.md 的 CTLE 节 + 上游作者仓库
#                      https://github.com/Logan-Lin/CTLE）
#
# Extra args are forwarded to LightningCLI in both stages (the finetune loads the
# pretrain encoder, so both steps must get the same seed). Typical use is
# overriding the seed for multi-seed reproducibility runs:
#   DATASET=pek bash scripts/benchmark/ctle/run.sh --seed_everything 42

set -euo pipefail

REPO_ROOT="$(pwd)"
source "${REPO_ROOT}/scripts/benchmark/common/stage_lib.sh"
init_run ctle

# 开场清理守卫（stage_lib，2026-12-05 家规）：删掉上一轮遗留的 lightning_logs 树，
# 同一 WORK_DIR 里复跑失败阶段时不可能再消费到旧一轮的假 ckpt。只删
# ${WORK_DIR}/output/**/lightning_logs（预处理产物与 tokenizer 存活），幂等。
clean_stale_artifacts

STAGES="${STAGES:-preprocess,pretrain,training,evaluation}"

DATASET="${DATASET:-pek}"

# ── SEED env knob ────────────────────────────────────
# 数值校验 fail-fast + [Override] 打点 + SEED_ARGS 组装均由 stage_lib seed_args
# 承担（校验置于所有阶段调用之前，避免重活之后才失败）。
# SEED env knob (unified convention, scripts/benchmark/README.md): translate to
# --seed_everything for both LightningCLI training stages. The finetune loads the
# pretrain encoder, so both steps must get the same seed (header note above).
# Appended before "$@" so explicit CLI overrides keep last-wins precedence.
# Unset SEED leaves the per-config yaml seed_everything in effect.
seed_args

mkdir -p "${WORK_DIR}/output/${DATASET}"

# pek 数据经产品装载器 PekDataset 获取（hub 下载 + cache_ctle_pek/ Parquet 缓存，
# 数据源由 TRAJDL_DATASET_SOURCE 切换）；脚本层不再持有作者 h5 路径。

# ── Step 1: Preprocessing ────────────────────────────────────────────────────
if has_stage "preprocess"; then
stage_start preprocess "Preprocessing"
bash preprocessing.sh --output_folder "${WORK_DIR}/output/${DATASET}"
stage_stop preprocess "Preprocessing"
fi

# ── Step 2: Pretrain ─────────────────────────────────────────────────────────
if has_stage "pretrain"; then
stage_start pretrain "Pretrain"
max_epochs_args "--trainer.max_epochs"
bash pretrain.sh --run_dir "${WORK_DIR}" ${MAX_EPOCHS_ARGS[@]+"${MAX_EPOCHS_ARGS[@]}"} ${SEED_ARGS[@]+"${SEED_ARGS[@]}"} "$@"
stage_stop pretrain "Pretrain"
fi

# ── Step 3: Finetune ─────────────────────────────────────────────────────────
if has_stage "training"; then
stage_start training "Finetuning"
# 挑选器（stage_lib）：默认 logger 的 version_N 随重跑自增，按 mtime 取最新一轮
PRETRAIN_CKPT_FOLDER="$(pick_latest_ckpt_folder "${WORK_DIR}/output/${DATASET}/pretrain")" || exit 1
max_epochs_args "--trainer.max_epochs"
bash train.sh --run_dir "${WORK_DIR}" --model.init_args.pretrained_ckpt_folder "${PRETRAIN_CKPT_FOLDER}" ${MAX_EPOCHS_ARGS[@]+"${MAX_EPOCHS_ARGS[@]}"} ${SEED_ARGS[@]+"${SEED_ARGS[@]}"} "$@"
stage_stop training "Finetuning"
fi

# ── Step 4: Evaluate ─────────────────────────────────────────────────────────
if has_stage "evaluation"; then
stage_start evaluation "Evaluation"
# 挑选器（stage_lib）：见 pretrain 侧同款注释——最新 version_N，多 version 出告警
TRAIN_CKPT_FOLDER="$(pick_latest_ckpt_folder "${WORK_DIR}/output/${DATASET}/train")" || exit 1
bash eval.sh --ckpt_folder "${TRAIN_CKPT_FOLDER}" \
    --data_folder "${WORK_DIR}/output/${DATASET}" --pre_len 3
stage_stop evaluation "Evaluation"
fi

# ── Resource Usage Summary ───────────────────────────────────────────────────
print_peak_resources "preprocess" "Preprocessing"
print_peak_resources "pretrain"   "Pre-training"
print_peak_resources "training"   "Training"
print_peak_resources "evaluation" "Evaluation"
cleanup_monitor

# ── Artifact Sync（OUTPUT_DIR 设置时把产物回传到该目录；未设=跳过回传）──────────────
finish_run

echo ""
echo "=== [ctle] Benchmark run completed successfully ==="
echo "Output saved to: ${WORK_DIR}/output/${DATASET}"
