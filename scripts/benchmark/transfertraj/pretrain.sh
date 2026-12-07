#!/usr/bin/env bash
# Cross-reference: this dir is the self-contained TransferTraj reproduction
# ledger; the former matrix-side twin copy was retired with the unified
# matrix (owner ruling 2026-11-17) — no sync obligation remains.
# UniTE pretrain: LightningCLI fit，按 ADAPTER 分发（ctle / t2vec / ...）.
set -euo pipefail

# WS2 合流：python 阶段脚本单实现位于 common/scripts/，本目录副本已删除
COMMON_SCRIPTS="$(cd "$(dirname "${BASH_SOURCE[0]}")/../common/scripts" && pwd)"

CITY="${CITY:-chengdu}"
RUN_DIR="${RUN_DIR:-$(pwd)/scripts/benchmark/transfertraj}"
ADAPTER="${ADAPTER:-ctle}"
BRANCH="${BRANCH:-grid}"

# MAX_EPOCHS smoke knob (unified convention, scripts/benchmark/README.md).
# run.sh also translates this env, but standalone entry points (step scripts,
# manual reruns) must honor it too. Both layers emit the identical flag, so
# double application is value-idempotent (argparse keeps the last one);
# placed before "$@" so explicit CLI overrides still win.
MAX_EPOCHS_ARGS=()
if [ -n "${MAX_EPOCHS:-}" ]; then
    MAX_EPOCHS_ARGS=(--trainer.max_epochs "${MAX_EPOCHS}")
fi

# 共享 LocSeqTokenizer（ctle/gmvsae/tale）按分支分文件：grid/road 词表不同，
# 同一 tokenizer.json 会串分支（road 种子化时误用 grid 拟合的 tokenizer）
TOK="${RUN_DIR}/output/${CITY}/tokenizer_${BRANCH}.json"
DS_NAME="locseq_grid.parquet"
if [ "${BRANCH}" = "road" ]; then
    DS_NAME="locseq.parquet"
fi

if [ ! -f "${TOK}" ]; then
    echo "=== [transfertraj] fit locseq ${BRANCH} tokenizer ==="
    python "${COMMON_SCRIPTS}/fit_locseq_tokenizer.py" \
        --converted-dir "${RUN_DIR}/output/${CITY}" \
        --branch "${BRANCH}" \
        --output "${TOK}"
fi

case "${ADAPTER}" in
  transfertraj)
    # 作者协议（settings/chengdu_pretrain.json）：30ep / lr 1e-3 / bs=5（OOM 约束）
    # 数据 = 本目录转换产物 trajectory.parquet（GPS + 逐点 ts，与 locseq 行对齐）
    TT_DIR="${RUN_DIR}/output/${CITY}/transfertraj"
    if [ ! -f "${TT_DIR}/poi_embed.npy" ]; then
        echo "=== [transfertraj] transfertraj assets (poi/road embed + UTM coors) ==="
        mkdir -p "${TT_DIR}"
        python -m trajdl.datasets.open_source.transfertraj_assets --city "${CITY}" --output-dir "${TT_DIR}"
    fi
    python ../../main.py fit --config "configs/${CITY}_transfertraj_pretrain.yaml" \
        --model.init_args.poi_embed_path "${TT_DIR}/poi_embed.npy" \
        --model.init_args.poi_coors_path "${TT_DIR}/poi_coors.npy" \
        --model.init_args.road_embed_path "${TT_DIR}/road_embed.npy" \
        --model.init_args.road_coors_path "${TT_DIR}/road_coors.npy" \
        --data.init_args.train_ds_path "${RUN_DIR}/output/${CITY}/train/trajectory.parquet" \
        --data.init_args.val_ds_path "${RUN_DIR}/output/${CITY}/valid/trajectory.parquet" \
        --trainer.default_root_dir "${RUN_DIR}/output/${CITY}/pretrain/transfertraj" \
        ${MAX_EPOCHS_ARGS[@]+"${MAX_EPOCHS_ARGS[@]}"} "$@"
    ;;
  *)
    echo "pretrain.sh: adapter '${ADAPTER}' 尚未接入（本管线仅支持 transfertraj）" >&2
    exit 2
    ;;
esac
