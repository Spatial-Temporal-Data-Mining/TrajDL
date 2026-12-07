#!/usr/bin/env bash
# Word2Vec pretraining script for STLSTM
# Use WORD2VEC_EPOCHS env var to override epochs (default: 100)
# Usage: bash pretrain.sh --ds <arrow dataset dir>（其余参数透传 word2vec.py）
set -euo pipefail

# w2v 底座是跨 seed 复用的数据集资产：恒 ASSET_SEED、不随 SEED 变；
# 数值校验 fail-fast，禁止静默回退
[[ "${ASSET_SEED:-42}" =~ ^[0-9]+$ ]] || { echo "ASSET_SEED must be a non-negative integer" >&2; exit 1; }

# --workers 1（2026-12-03 复现性约定）：gensim 的 list-corpus 训练在 workers>1 时以
# 多线程 Hogwild 无锁更新共享权重，线程交织使同一语料同一 seed 的产物逐 run
# 逐位不同（gensim 官方文档明示完全可复现需 workers=1）。w2v 底座是训练锚点
# 消费的钉死资产，可复现性优先于训练速度，降速代价已接受；机器看守见
# py_tests/benchmark/test_tuler_determinism.py。
python ../../word2vec.py \
    --vector_size 250 \
    --window 5 \
    --min_count 0 \
    --sample 0.001 \
    --negative 5 \
    --alpha 0.025 \
    --hs 0 \
    --sg 1 \
    --epochs "${WORD2VEC_EPOCHS:-100}" \
    --workers 1 \
    --seed "${ASSET_SEED:-42}" \
    "$@"
