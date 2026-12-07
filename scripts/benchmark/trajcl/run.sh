#!/usr/bin/env bash
# One-click benchmark run for TrajCL.
# Steps (flat stage scripts, one per stage): preprocess → node2vec →
# training → evaluation.
#
# Pipeline Overview:
# ==================
#
#   preprocess (preprocessing.sh)
#      ↓ (generates train_trajs/, val_trajs/, db_trajs/, tokenizer.json, edges.txt)
#   node2vec (pretrain.sh)
#      ↓ (generates cell_embeddings.pt)
#   training (train.sh)
#      ↓ (generates lightning_logs/, checkpoints)
#   evaluation (eval.sh)
#      ↓ (generates newsimi_*.parquet, prints mean rank metrics)
#
# Dependencies:
#   - preprocess: None
#   - node2vec: Depends on preprocess (edges.txt)
#   - training: Depends on preprocess (train_trajs/, tokenizer.json) + node2vec (cell_embeddings.pt)
#   - evaluation: Depends on preprocess (db_trajs/) + training (model checkpoint)
#
# Usage (run from project root):
#   bash scripts/benchmark/trajcl/run.sh
#
# Run individual stages:
#   bash scripts/benchmark/trajcl/preprocessing.sh
#   bash scripts/benchmark/trajcl/pretrain.sh
#   bash scripts/benchmark/trajcl/train.sh
#   bash scripts/benchmark/trajcl/eval.sh
#
# Optional env vars:
#   WORK_DIR           本地工作目录（default: /tmp/trajcl_dl，容器本地盘；init_run
#                      mkdir 之，产物根 RUN_DIR 未显式设置时即默认取 WORK_DIR，
#                      产物落 ${WORK_DIR}/output/porto）
#   RUN_DIR            产物根目录（default: WORK_DIR）；显式设置时产物直接落在
#                      ${RUN_DIR}/output/porto（如挂载数据盘的运行环境直写挂载路径、
#                      不经回传，此时需要调用方自行安排产物位置）
#   OUTPUT_DIR         产物回传目录（设置后 run 结束把 ${WORK_DIR}/output 整体
#                      cp 到 ${OUTPUT_DIR}/output；由容器入口设置，契约见 scripts/benchmark/README.md）
#   STAGES             逗号分隔: preprocess,node2vec,training,evaluation（default: 全跑）
#   USE_SMALL_DATASET  enable small dataset mode for quick smoke test (e.g. USE_SMALL_DATASET=100)
#   MAX_EPOCHS         override trainer max_epochs for quick smoke test
#   SEED               训练层种子：翻译为 --seed_everything +
#                      --data.aug_seed 注入 training 阶段；未设时保持各 yaml 现状默认
#   ASSET_SEED         数据集资产种子（恒 42）：node2vec 底座播种，不随 SEED 变

set -euo pipefail

REPO_ROOT="$(pwd)"
source "${REPO_ROOT}/scripts/benchmark/common/stage_lib.sh"
init_run trajcl

# RUN_DIR: artifact root for all stages（WORK_DIR 默认 /tmp/trajcl_dl + mkdir
# 由 init_run 完成；RUN_DIR 未显式设置时对齐 WORK_DIR 契约——各 stage 脚本
# 统一读 RUN_DIR，产物恒为 ${RUN_DIR}/output/porto，OUTPUT_DIR 回传的
# ${WORK_DIR}/output 与产物根同路径，finish_run 拷贝成立。显式 RUN_DIR 覆盖
# 保留，用于产物直写挂载路径的场景。）
export RUN_DIR="${RUN_DIR:-${WORK_DIR}}"

# 开场清理守卫（stage_lib，2026-12-05 家规）：本家产物根是 RUN_DIR（未显式设置时即
# WORK_DIR），删掉上一轮遗留的 lightning_logs 树；只删 ${RUN_DIR}/output/**/lightning_logs
# （预处理产物与 node2vec/cell_embeddings 资产存活），幂等。
clean_stale_artifacts "${RUN_DIR}"

STAGES="${STAGES:-preprocess,node2vec,training,evaluation}"

# ── Seed knobs ────────────────────────
# 数值校验 fail-fast：SEED / ASSET_SEED 必须是十进制非负整数，非法值立即退出，
# 禁止静默回退默认值（通用要求；pretrain.sh 消费 ASSET_SEED，这里提前拦截，避免
# 跑完整个预处理才失败）。主 SEED 守卫另由下方 seed_args（stage_lib）承担，
# 双保险且两处报错字符串逐字一致；ASSET_SEED 不经 seed_args（seed_args 只校验
# SEED），其守卫固定留在本循环位。
for _knob in SEED ASSET_SEED; do
    _val="${!_knob:-}"
    if [ -n "${_val}" ] && [[ ! "${_val}" =~ ^[0-9]+$ ]]; then
        echo "Error: ${_knob} must be a non-negative integer, got '${_val}'" >&2
        exit 1
    fi
done
unset _knob _val

# SEED env knob (unified convention, scripts/benchmark/README.md): translate to
# --seed_everything for the main.py LightningCLI training stage, plus
# --data.aug_seed so the online-augmentation RNG follows SEED.
# Why --data.aug_seed: LightningCLI's seed_everything only seeds Python / NumPy /
# torch and cannot reach the Rust-side global AUG_RNG consumed by the online aug
# ops; TrajCLDataModule.__post_init__ re-seeds AUG_RNG with whatever aug_seed the
# yaml pins (porto_config_aligned.yaml pins 2000), which would otherwise keep the
# augmentation stream constant across the 5-seed batch (training-layer randomness
# must follow SEED). The dotlist override is only appended when SEED is set —
# unset SEED leaves the yaml-pinned behavior byte-identical.
# Placed before "$@" so explicit CLI overrides keep last-wins precedence.
# 机制（stage_lib seed_args）：SEED 数字守卫（与上方循环双保险、报错逐字一致）+
# [Override] 打点 + SEED_ARGS=(--seed_everything <n> --data.aug_seed <n>) 组装——
# EXTRA dotlist 追加在 --seed_everything 之后，argv 序与迁移前逐字节一致。
# set -u 下 "${SEED}" 的展开发生在 seed_args 调用之前，故非空判断留在调用侧。
if [ -n "${SEED:-}" ]; then
    seed_args --data.aug_seed "${SEED}"
fi


# ── Stage: Preprocessing ─────────────────────────────────────────────────────
if has_stage "preprocess"; then
stage_start preprocess "Preprocessing"
bash preprocessing.sh
stage_stop preprocess "Preprocessing"
fi

# ── Stage: Train Node2Vec (with optional upstream-embedding injection) ───────
if has_stage "node2vec"; then
stage_start node2vec "Node2Vec"
bash pretrain.sh
stage_stop node2vec "Node2Vec"
fi

# ── Stage: Train TrajCL ──────────────────────────────────────────────────────
if has_stage "training"; then
    stage_start training "Training"
    # 额外 CLI 参数（如 --trainer.xxx）透传给 train.sh → main.py LightningCLI；
    # SEED_ARGS 在前、"$@" 在后（train.sh 内 env 派生参数在前、CLI 参数保持
    # last-wins，见其文件内注释）
    bash train.sh --run_dir "${RUN_DIR}" ${SEED_ARGS[@]+"${SEED_ARGS[@]}"} "$@"
    stage_stop training "Training"
fi

# ── Stage: Evaluate TrajCL ───────────────────────────────────────────────────
if has_stage "evaluation"; then
    stage_start evaluation "Evaluation"
    bash eval.sh
    stage_stop evaluation "Evaluation"
fi

# ── Resource Usage Summary ───────────────────────────────────────────────────
print_peak_resources "preprocess" "Preprocessing"
print_peak_resources "node2vec"   "Node2Vec"
print_peak_resources "training"   "Training"
print_peak_resources "evaluation" "Evaluation"
cleanup_monitor

echo ""
# ── Artifact Sync（OUTPUT_DIR 设置时把产物回传到该目录；未设=跳过回传）──────────────
finish_run

echo "=== [trajcl] Benchmark run completed successfully ==="
echo "Output saved to: ${RUN_DIR}/output/porto"
echo ""
echo "Generated files:"
echo "  - train_trajs/                Training trajectories"
echo "  - val_trajs/                  Val trajectories (for trajsimi)"
echo "  - db_trajs/                   Database trajectories"
echo "  - tokenizer.json               TrajCLTokenizer instance"
echo "  - edges.txt                   Grid adjacency edge list"
echo "  - cell_embeddings.pt          Node2vec cell embeddings"
echo "  - lightning_logs/             Model checkpoints and logs (if training ran)"
echo "  - newsimi_*.parquet             Similarity retrieval test datasets (if evaluation ran)"
