#!/usr/bin/env bash
# TrajMamba benchmark preprocessing step (TrajDL side).
# Author compressed corpora (keep-0/keep-5) -> TrajDL columnar stores + model inputs.
#
# Env vars:
#   CITY           chengdu (default) | xian
#   AUTHOR_PROCESSED_DIR  作者 processed_data 目录（作者参考实现 run.sh Step1 回传产物；
#                  外部调度器: <共享挂载盘>/tmp/trajmamba_output/processed_data）
#   DATA_DIR       列式存储与模型输入输出目录
#   OUTPUT_FOLDER  统一环境变量约定：等价 DATA_DIR（DATA_DIR 未设时生效）
#   USE_SMALL_DATASET  冒烟开关：置 1 时用 small_chengdu 小样本语料
set -euo pipefail

CITY="${CITY:-chengdu}"
if [[ -n "${USE_SMALL_DATASET:-}" && "${USE_SMALL_DATASET}" != "0" && "${CITY}" == "chengdu" ]]; then
    CITY="small_chengdu"
fi
DATA_DIR="${DATA_DIR:-${OUTPUT_FOLDER:-}}"
DATA_DIR="${DATA_DIR:?DATA_DIR (or OUTPUT_FOLDER) is required}"
AUTHOR_PROCESSED_DIR="${AUTHOR_PROCESSED_DIR:-}"
DATA_DIR="${DATA_DIR:?DATA_DIR is required}"

EXTRA_ARGS=()
if [[ -n "${AUTHOR_PROCESSED_DIR}" ]]; then
    EXTRA_ARGS+=(--author-processed-dir "${AUTHOR_PROCESSED_DIR}")
fi
# search meta 再生参数（作者 search_data_params；缺省 1000/5000/50 与
# eval.py 默认一致；作者 small 面为 30/17/50，两侧须同值）
EXTRA_ARGS+=(--num-target "${NUM_TARGET:-1000}")
EXTRA_ARGS+=(--num-negative "${NUM_NEGATIVE:-5000}")
EXTRA_ARGS+=(--same-OD-thres "${SAME_OD_THRES:-50}")

python scripts/benchmark/trajmamba/scripts/preprocessing.py \
    --city "${CITY}" \
    --out-dir "${DATA_DIR}" \
    "${EXTRA_ARGS[@]}"
