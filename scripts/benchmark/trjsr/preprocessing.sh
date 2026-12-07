#!/usr/bin/env bash
# TrjSR preprocessing: Porto CSV → TrajectoryDataset 划分 + LR 退化轨迹预生成（透传 samples.py）.
set -euo pipefail
# Usage: bash preprocessing.sh --output_folder <DIR>（其余参数原样透传 scripts/samples.py）

python scripts/samples.py "$@"
