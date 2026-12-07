#!/usr/bin/env bash
# 全流程编排本体（本目录自持）。WS2 合流后 python 阶段脚本为 common/scripts/ 下
# 单实现（stage 脚本经 COMMON_SCRIPTS 接线），"与 unite 同名文件同步修改"约定退役。
# One-click benchmark for TransferTraj downstream evaluation (TrajDL side).
# Steps: preprocessing -> pretrain -> eval (wo_finetune, 4 tasks)
#
# Usage (run from project root):
#   bash scripts/benchmark/transfertraj/run.sh
#
# Optional env vars:
#   WORK_DIR           中间产物/输出根目录（default: /tmp/transfertraj_dl，容器本地盘——
#                      产物不直接写网络挂载盘：负缓存/锁问题实证）
#   OUTPUT_DIR         产物回传目录（设置后 run 结束把 ${WORK_DIR}/output 整体
#                      cp 到 ${OUTPUT_DIR}/output；由容器入口设置，契约见 scripts/benchmark/README.md）
#   STAGES             逗号分隔: preprocess,pretrain,eval（default: 全跑）)
#   CITY               chengdu (default) | xian
#   BRANCH             road（固化：TransferTraj-only 管线不走 grid 分支）
#   ADAPTER            transfertraj（固化：本管线即 TransferTraj 复现账）
#   TRAJDL_DATASET_SOURCE  modelscope (default, 国内直连) | huggingface
#   MAX_EPOCHS         smoke knob: override trainer.max_epochs for every
#                      training stage (default: unset, per-config yaml value)
#   SEED               random seed: translated to --seed_everything for the
#                      main.py-based training stages (default: unset, per-config
#                      yaml seed_everything)
#   USE_SMALL_DATASET  smoke knob: cap preprocessing to first N trip rows
#                      (unit: N = trip 行数，行序前 N 截断；preprocessing.sh 经
#                      stage_lib small_dataset_args 翻译为 samples.py unite
#                      --max-samples; default: unset, full data)
#   (extra args are forwarded to pretrain.sh after the MAX_EPOCHS/SEED env
#    knobs, so an explicit --trainer.max_epochs/--seed_everything here wins)
#
# Stages (resource monitored):
#   1. preprocess  — hub 下载 h5 + 双载体转换 + tokenizer 拟合
#   2. pretrain    — TransferTraj 预训练（LightningCLI）
#   3. eval        — wo_finetune 下游 4 任务评估
set -euo pipefail

REPO_ROOT="$(pwd)"
source "${REPO_ROOT}/scripts/benchmark/common/stage_lib.sh"
init_run transfertraj

STAGES="${STAGES:-preprocess,pretrain,eval}"

export WORK_DIR="${WORK_DIR:-/tmp/transfertraj_dl}"
# stage 脚本（pretrain/eval/preprocessing）统一从 RUN_DIR/output 读产物；
# 产物自 WORK_DIR 迁移后 RUN_DIR 必须等于 WORK_DIR（stage 脚本里
# `$(pwd)/scripts/benchmark/transfertraj` 的旧默认在 run.sh cd 之后会拼出翻倍路径）
export RUN_DIR="${RUN_DIR:-${WORK_DIR}}"

# 开场清理守卫（stage_lib，2026-12-05 家规）：本家产物根是 RUN_DIR（未显式设置时即
# WORK_DIR），删掉上一轮遗留的 lightning_logs 树，eval.sh 不可能再挑到旧一轮的假
# ckpt。只删 ${RUN_DIR}/output/**/lightning_logs（转换后的 split 与 tokenizer 存活，
# Step 1 的幂等跳过判定不受影响），幂等。
clean_stale_artifacts "${RUN_DIR}"

export CITY="${CITY:-chengdu}"
export BRANCH="road"
export ADAPTER="transfertraj"
export TRAJDL_DATASET_SOURCE="${TRAJDL_DATASET_SOURCE:-modelscope}"

mkdir -p "${WORK_DIR}/output"

# MAX_EPOCHS smoke knob (unified convention, scripts/benchmark/README.md):
# translate once here for the whole chain. Only the pretrain stage trains
# (eval is wo_finetune, preprocess has no epochs), so a single translation
# covers "override all training stages". Appended before "$@" so explicit
# CLI overrides keep last-wins precedence over this env knob.
# （数组组装由 stage_lib max_epochs_args 承担；[Override] 打点为本家特有，留 run.sh）
max_epochs_args "--trainer.max_epochs"
if [ -n "${MAX_EPOCHS:-}" ]; then
    echo "[Override] MAX_EPOCHS=${MAX_EPOCHS}"
fi

# SEED env knob (unified convention, scripts/benchmark/README.md): translate to
# --seed_everything for the main.py LightningCLI stages (all adapters, incl.
# the transfertraj adapter reached via scripts/benchmark/transfertraj/run.sh).
# Translated here so both the bare transfertraj chain and the transfertraj entry
# honor the env var; placed before "$@" so explicit CLI overrides keep last-wins
# precedence. Unset SEED leaves the per-config yaml seed_everything in effect.
# 数值校验 fail-fast + [Override] 打点 + SEED_ARGS 组装均由 stage_lib seed_args
# 承担（数值守卫统一收口到 seed_args，非法 SEED 立即退出）。
seed_args

# 幂等守卫：目标分支的转换产物与分支 tokenizer 已齐（种子化或断点续跑）则跳过 Step 1。
# 分支标记区分 grid/road；tokenizer 按分支分文件（tokenizer_${BRANCH}.json），
# 避免"种子了 grid 数据却跑 road"时误跳过或串用词表。
# 数据集产物是目录（内含 core_table.parquet），旧判据 `-f 目录` 恒 false，
# 种子化/断点续跑时会重转换并 FileExistsError（波次六 A4 探针实证），改判内部文件。
SPLIT_MARKER="locseq_grid.parquet"
TOK_NAME="tokenizer_grid.json"
if [[ "${BRANCH}" == "road" ]]; then
    SPLIT_MARKER="locseq.parquet"
    TOK_NAME="tokenizer_road.json"
fi
if ! has_stage "preprocess"; then
    stage_skipped 1 "Preprocessing"
elif [[ -f "${WORK_DIR}/output/${CITY}/train/${SPLIT_MARKER}/core_table.parquet" \
    && -f "${WORK_DIR}/output/${CITY}/test/${SPLIT_MARKER}/core_table.parquet" \
    && -f "${WORK_DIR}/output/${CITY}/${TOK_NAME}" ]]; then
    stage_skipped 1 "Preprocessing"
else
    stage_start preprocess "Preprocessing (${CITY})"
    bash preprocessing.sh
    stage_stop preprocess "Preprocessing (${CITY})"
fi

if has_stage "pretrain"; then
stage_start pretrain "Pretrain (${ADAPTER} on ${CITY}/${BRANCH})"
bash pretrain.sh \
    ${MAX_EPOCHS_ARGS[@]+"${MAX_EPOCHS_ARGS[@]}"} \
    ${SEED_ARGS[@]+"${SEED_ARGS[@]}"} \
    "$@"
stage_stop pretrain "Pretrain (${ADAPTER} on ${CITY}/${BRANCH})"
fi

if has_stage "eval"; then
stage_start eval "Eval (wo_finetune, 4 tasks)"
bash eval.sh
stage_stop eval "Eval (wo_finetune, 4 tasks)"
fi

print_peak_resources "preprocess" "Preprocessing"
print_peak_resources "pretrain"   "Pre-training"
print_peak_resources "eval"       "Evaluation"
cleanup_monitor

# ── Artifact Sync（OUTPUT_DIR 设置时把产物回传到该目录；未设=跳过回传）──────────────
finish_run

echo "=== [transfertraj] Benchmark run completed successfully ==="
