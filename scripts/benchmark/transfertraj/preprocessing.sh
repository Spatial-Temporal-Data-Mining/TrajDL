#!/usr/bin/env bash
# Cross-reference: this dir is the self-contained TransferTraj reproduction
# ledger; the former matrix-side twin copy was retired with the unified
# matrix (owner ruling 2026-11-17) — no sync obligation remains.
# UniTE preprocessing: hub 多表缓存（缺缓存自动下载/转换）-> 双载体转换 -> LocSeqTokenizer 拟合.
# 分段幂等：双载体转换与 tokenizer 拟合各自判存在（种子化目录只缺 road tokenizer 时
# 不重跑转换；tokenizer 按分支分文件，grid/road 词表不同不可共用）。
set -euo pipefail

# WS2 合流：python 阶段脚本单实现位于 common/scripts/，本目录副本已删除
COMMON_SCRIPTS="$(cd "$(dirname "${BASH_SOURCE[0]}")/../common/scripts" && pwd)"

CITY="${CITY:-chengdu}"
BRANCH="${BRANCH:-grid}"
SOURCE="${TRAJDL_DATASET_SOURCE:-modelscope}"
RUN_DIR="${RUN_DIR:-$(pwd)/scripts/benchmark/transfertraj}"

MARKER="locseq_grid.parquet"
if [ "${BRANCH}" = "road" ]; then
    MARKER="locseq.parquet"
fi
TOK="${RUN_DIR}/output/${CITY}/tokenizer_${BRANCH}.json"

# 样本加工走数据集类多表缓存（Porto 同款流程）；原始 h5 不再经 benchmark 层直读
# 数据集产物是目录；判内部 core_table.parquet（旧 `-f 目录` 恒 false，见 run.sh 同注）
# USE_SMALL_DATASET 冒烟参数（N 翻译为下游参数，unit = trip 行数，行序前 N 截断）：
# 与 unite/preprocessing.sh 同款接线（samples.py 单实现共用）——run.sh 子进程内
# source 零副作用的 stage_lib，本地组装 SMALL_DATASET_ARGS；非法值快速失败于任何 python 前。
# shellcheck source=../common/stage_lib.sh
source "$(cd "$(dirname "${BASH_SOURCE[0]}")/../common" && pwd)/stage_lib.sh"
small_dataset_args "--max-samples"
if [ ! -f "${RUN_DIR}/output/${CITY}/train/${MARKER}/core_table.parquet" ]; then
    python "${COMMON_SCRIPTS}/samples.py" unite \
        --dataset "${CITY}" --source "${SOURCE}" --output-folder "${RUN_DIR}/output" \
        "${SMALL_DATASET_ARGS[@]}"
else
    echo "=== [transfertraj] conversion output present, skip ${COMMON_SCRIPTS}/samples.py ==="
fi

if [ ! -f "${TOK}" ]; then
    python "${COMMON_SCRIPTS}/fit_locseq_tokenizer.py" \
        --converted-dir "${RUN_DIR}/output/${CITY}" --branch "${BRANCH}" \
        --output "${TOK}"
else
    echo "=== [transfertraj] ${BRANCH} tokenizer present, skip fit ==="
fi
