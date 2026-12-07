#!/bin/bash
# TrajCL preprocessing: build train/val/db datasets, tokenizer, and edges.
#
# Stage entry (Style A flat script, folded from steps/step1_preprocess.sh).
# Dependencies: none
# Outputs: train_trajs/, val_trajs/, db_trajs/, tokenizer.json, edges.txt

set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
# Family top-level stage script: the benchmark dir IS this script's own dir
# (the fold moved the script out of steps/; depth+1 derivation resolves one
# level off and breaks every python call below).
BENCHMARK_DIR="$SCRIPT_DIR"

# RUN_DIR: artifact root — defaults to the stage_lib WORK_DIR contract
# (${WORK_DIR}/output/porto); standalone runs without WORK_DIR fall back to
# the stage_lib default /tmp/trajcl_dl. run.sh exports RUN_DIR="${RUN_DIR:-
# ${WORK_DIR}}", so an explicit RUN_DIR (cloud mount path) still wins.
RUN_DIR="${RUN_DIR:-${WORK_DIR:-/tmp/trajcl_dl}}"
OUTPUT_FOLDER="${RUN_DIR}/output/porto"

echo "=== [trajcl] Preprocessing ==="
echo "Generating train/val/db datasets, tokenizer, and edges..."
echo "Output: ${OUTPUT_FOLDER}"

mkdir -p "${OUTPUT_FOLDER}"

# Small dataset argument
SMALL_DATASET_ARG=""
if [ -n "${USE_SMALL_DATASET:-}" ]; then
    SMALL_DATASET_ARG="USE_SMALL_DATASET=${USE_SMALL_DATASET}"
    echo "[Small Dataset Mode] USE_SMALL_DATASET=${USE_SMALL_DATASET}"
fi

time env ${SMALL_DATASET_ARG} \
    python "${BENCHMARK_DIR}/scripts/samples.py" --output_folder "${OUTPUT_FOLDER}"

echo ""
echo "=== Preprocessing completed ==="
echo "Generated:"
echo "  - train_trajs/"
echo "  - val_trajs/"
echo "  - db_trajs/"
echo "  - tokenizer.json"
echo "  - edges.txt"
