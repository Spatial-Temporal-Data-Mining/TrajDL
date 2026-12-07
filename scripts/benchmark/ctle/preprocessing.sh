#!/usr/bin/env bash
# CTLE preprocessing: build LocSeqDataset splits + tokenizer.
# Branches: pek（作者协议，作者 h5）/ foursquare_nyc、gowalla（hub 探索协议）。
set -euo pipefail
# Usage: bash preprocessing.sh --output_folder <DIR>（其余参数原样透传 scripts/samples.py）

DATASET="${DATASET:-pek}"

python scripts/samples.py --dataset "${DATASET}" "$@"
