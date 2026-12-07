#!/usr/bin/env bash
# One-click benchmark for TrjSR (Trajectory Super-Resolution).
# Steps: preprocessing -> train -> generate embeddings -> evaluate
#
# Usage (run from project root):
#   bash scripts/benchmark/trjsr/run.sh
#
# Optional env vars:
#   WORK_DIR           中间产物/输出根目录（default: /tmp/trjsr_dl，容器本地盘）
#   OUTPUT_DIR         产物回传目录（设置后 run 结束把 ${WORK_DIR}/output 整体
#                      cp 到 ${OUTPUT_DIR}/output；由容器入口设置，契约见 scripts/benchmark/README.md）
#   STAGES             逗号分隔: preprocess,training,evaluation（default: 全跑）
#   MAX_EPOCHS         override trainer max_epochs for quick smoke test (default: unset)
#   SEED               训练层种子：翻译为 --seed_everything
#                      注入 training 阶段；未设时保持 yaml 现状默认 seed_everything
#   USE_SMALL_DATASET  limit dataset size in preprocessing for local testing (e.g. USE_SMALL_DATASET=100)

set -euo pipefail

REPO_ROOT="$(pwd)"
source "${REPO_ROOT}/scripts/benchmark/common/stage_lib.sh"
init_run trjsr

# 开场清理守卫（stage_lib，2026-12-05 家规）：删掉上一轮遗留的 lightning_logs 树，
# 同一 WORK_DIR 里复跑失败阶段时不可能再消费到旧一轮的假 ckpt（本家 evaluation 用
# pick_best_ckpt.py 扫 ${DATA_DIR}/lightning_logs，旧树会混进 val-loss 比选）。只删
# ${WORK_DIR}/output/**/lightning_logs（train_trajs / lr_*_trajs 等预处理产物与
# "预处理一次、五跑共享"的逃逸判据存活），幂等。
clean_stale_artifacts

STAGES="${STAGES:-preprocess,training,evaluation}"

# RUN_DIR: base directory for all outputs（WORK_DIR 默认值由 init_run 承担）
DATA_DIR="${WORK_DIR}/output/porto"

# ── SEED env knob ────────────────────────────────────
# 数值校验 fail-fast + [Override] 打点 + SEED_ARGS 组装均由 stage_lib seed_args
# 承担（校验置于所有阶段调用之前，避免重活之后才失败）。
# SEED env knob (unified convention, scripts/benchmark/README.md): translate to
# --seed_everything for the LightningCLI training stage. Appended before "$@" so
# explicit CLI overrides keep last-wins precedence. Unset SEED leaves the
# per-config yaml seed_everything in effect (trjsr_pretrain.yaml: 42).
seed_args

# Ensure output directory exists
mkdir -p "${DATA_DIR}"

# ── Step 1: Preprocessing ────────────────────────────────────────────────────
# Skip preprocessing if all required datasets already exist: the data-randomness
# isolation rule is preprocess once, share across a run series.
# Set SKIP_PREPROCESSING=1 to force-skip even if detection fails.
_PREPROCESS_MARKER="${DATA_DIR}/train_trajs"
if has_stage "preprocess"; then _stage_preprocess_on=1; else _stage_preprocess_on=0; fi
if [[ "${SKIP_PREPROCESSING:-}" == "1" || "${_stage_preprocess_on}" == "0" ]]; then
    echo ""
    stage_skipped 1 "Preprocessing"
elif [ "${_stage_preprocess_on}" == "1" ] && [ -d "${_PREPROCESS_MARKER}" ]; then
    echo ""
    stage_skipped 1 "Preprocessing"
    echo "  To force re-run, delete ${DATA_DIR}/{train_trajs,val_trajs,lr_*_trajs} or unset SKIP_PREPROCESSING"
else
    stage_start preprocess "Preprocessing (filter + LR parquet generation)"
    if [ -n "${USE_SMALL_DATASET:-}" ]; then
        export USE_SMALL_DATASET
    fi
    bash preprocessing.sh --output_folder "${DATA_DIR}"
    stage_stop preprocess "Preprocessing (filter + LR parquet generation)"
fi

# If PREPROCESS_ONLY=1, stop after preprocessing (useful for CPU-only jobs).
if [[ "${PREPROCESS_ONLY:-}" == "1" ]]; then
    echo ""
    echo "=== [trjsr] PREPROCESS_ONLY=1 — stopping after preprocessing ==="
    echo "Output saved to: ${DATA_DIR}"
    exit 0
fi

# ── Step 2: Training ─────────────────────────────────────────────────────────
if has_stage "training"; then
stage_start training "Training (Generator + Discriminator GAN)"
# main.py fit 形态：yaml 内路径相对 RUN_DIR 解析（DATA_DIR = ${WORK_DIR}/output/porto）
# max_epochs 翻译经 stage_lib max_epochs_args 写入 MAX_EPOCHS_ARGS 数组
max_epochs_args "--trainer.max_epochs"
# Forward any extra args (e.g. --seed_everything <N> forwarded by the cloud-platform entry)
env RUN_DIR="${WORK_DIR}" bash train.sh ${MAX_EPOCHS_ARGS[@]+"${MAX_EPOCHS_ARGS[@]}"} ${SEED_ARGS[@]+"${SEED_ARGS[@]}"} "$@"
stage_stop training "Training (Generator + Discriminator GAN)"
fi

if has_stage "evaluation"; then

# Locate the best checkpoint produced by training (lowest val_vec_loss).
# The ModelCheckpoint callback saves checkpoints as: trjsr-epoch=NN-val_vec_loss=XXXX.ckpt
# and also writes ``last.ckpt``; we prefer the val-loss-best one.
# Selection lives in trajdl.utils.find_best_checkpoint (the old
# inline pattern captured the trailing dot of ``...0.0560.ckpt``, every
# float() failed and the run silently scored last.ckpt). pick_best_ckpt.py
# is only CLI + last.ckpt fallback; the fallback warns on stderr.
echo ""
echo "Locating best checkpoint…"
CKPT_DIR="${DATA_DIR}/lightning_logs"
BEST_CKPT=""
if [ -d "${CKPT_DIR}" ]; then
    BEST_CKPT="$(python "${REPO_ROOT}/scripts/benchmark/trjsr/scripts/pick_best_ckpt.py" "${CKPT_DIR}")" || BEST_CKPT=""
fi
if [ -z "${BEST_CKPT}" ] || [ ! -f "${BEST_CKPT}" ]; then
    echo "Could not locate a TrjSR checkpoint under ${CKPT_DIR}" >&2
    exit 1
fi
echo "Using checkpoint: ${BEST_CKPT}"

# ── Step 3 & 4: Eval-data generation + Embedding extraction + Mean rank ──────
echo ""
echo "=== [trjsr] Eval data + embeddings (unmonitored prep, no monitor phase) ==="
EVAL_ARGS=(--data_dir "${DATA_DIR}" --ckpt_path "${BEST_CKPT}")
if [ -n "${NUM_EVAL:-}" ]; then
    EVAL_ARGS+=(--num_eval "${NUM_EVAL}")
fi
if [ -n "${EVAL_BATCH_SIZE:-}" ]; then
    EVAL_ARGS+=(--batch_size "${EVAL_BATCH_SIZE}")
fi
if [ -n "${EVAL_NUM_WORKERS:-}" ]; then
    EVAL_ARGS+=(--num_workers "${EVAL_NUM_WORKERS}")
fi

stage_start evaluation "Compute mean-rank metrics"
bash evaluate.sh "${EVAL_ARGS[@]}"
stage_stop evaluation "Compute mean-rank metrics"
fi

# ── Resource Usage Summary ───────────────────────────────────────────────────
print_peak_resources "preprocess" "Preprocessing"
print_peak_resources "training"   "Training"
print_peak_resources "evaluation" "Evaluation"
cleanup_monitor

echo ""
# ── Artifact Sync（OUTPUT_DIR 设置时把产物回传到该目录；未设=跳过回传）──────────────
finish_run

echo "=== [trjsr] Benchmark run completed successfully ==="
echo "Output saved to: ${DATA_DIR}"
