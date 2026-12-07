#!/usr/bin/env bash
# STLSTM preprocessing: Gowalla check-ins → LocSeqDataset 会话切分（透传 samples.py）.
set -euo pipefail
# Usage: bash preprocessing.sh --output_folder <DIR>（其余参数原样透传 scripts/samples.py）

python scripts/samples.py "$@"
