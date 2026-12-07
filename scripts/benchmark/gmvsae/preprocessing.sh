#!/usr/bin/env bash
# GMVSAE preprocessing: Porto 出租车轨迹 → LocSeqDataset 划分（透传 samples.py）.
set -euo pipefail
# Usage: bash preprocessing.sh --output_folder <DIR>（其余参数原样透传 scripts/samples.py）

python scripts/samples.py "$@"
