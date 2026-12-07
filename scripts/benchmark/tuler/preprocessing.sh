#!/usr/bin/env bash
# TULER preprocessing: 原始数据 → 作者格式语料（run.sh 传 --dataset/--data_path/--output_folder）.
set -euo pipefail
# Usage: bash preprocessing.sh --output_folder <DIR>（其余参数原样透传 scripts/samples.py）

python scripts/samples.py "$@"
