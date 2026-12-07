#!/usr/bin/env bash
# t2vec preprocessing: Porto 轨迹 → 网格 token 序列语料（透传 samples.py）.
set -euo pipefail
# Usage: bash preprocessing.sh --output_folder <DIR>（其余参数原样透传 scripts/samples.py）

python scripts/samples.py "$@"
