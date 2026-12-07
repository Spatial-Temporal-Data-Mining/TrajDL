#!/usr/bin/env bash
# Usage: bash preprocessing.sh --output_folder <DIR>（其余参数原样透传 scripts/samples.py）
set -euo pipefail

DATASET="${DATASET:-foursquare_nyc}"

python scripts/samples.py --dataset "${DATASET}" "$@"
