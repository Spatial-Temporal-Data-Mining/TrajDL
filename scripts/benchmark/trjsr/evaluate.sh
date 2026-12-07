#!/usr/bin/env bash
# Evaluate a trained TrjSR model.
#
# This wraps three steps:
#   1) generate_eval_data.py     — build query/db × {downsample, distort} variants
#   2) generate_embeddings.py    — render LR → G(LR) → D(SR) → save .npy embeddings
#   3) evaluate.py               — compute mean-rank metrics + DB-size ablation
#
# Usage (from the trjsr benchmark directory):
#   bash evaluate.sh --data_dir output/porto --ckpt_path <path-to-checkpoint.ckpt>
#
# Optional flags:
#   --eval_pairs_dir <dir>   Override eval_pairs/ location (default: <data_dir>/eval_pairs)
#   --embeddings_dir <dir>   Override embeddings/ location (default: <data_dir>/embeddings)
#   --batch_size <int>       Embedding batch size (default: 128)
#   --num_workers <int>      DataLoader workers for embedding step (default: 4)
#   --num_eval <int>         Override how many eval trajs to use (default: 101000)

set -euo pipefail

DATA_DIR=""
CKPT_PATH=""
EVAL_PAIRS_DIR=""
EMBEDDINGS_DIR=""
BATCH_SIZE="128"
NUM_WORKERS="4"
NUM_EVAL=""

while [[ $# -gt 0 ]]; do
    case "$1" in
        --data_dir)         DATA_DIR="$2"; shift 2 ;;
        --ckpt_path)        CKPT_PATH="$2"; shift 2 ;;
        --eval_pairs_dir)   EVAL_PAIRS_DIR="$2"; shift 2 ;;
        --embeddings_dir)   EMBEDDINGS_DIR="$2"; shift 2 ;;
        --batch_size)       BATCH_SIZE="$2"; shift 2 ;;
        --num_workers)      NUM_WORKERS="$2"; shift 2 ;;
        --num_eval)         NUM_EVAL="$2"; shift 2 ;;
        *) echo "Unknown arg: $1" >&2; exit 2 ;;
    esac
done

if [[ -z "${DATA_DIR}" || -z "${CKPT_PATH}" ]]; then
    echo "Usage: bash evaluate.sh --data_dir <dir> --ckpt_path <ckpt>" >&2
    exit 2
fi

if [[ ! -f "${CKPT_PATH}" ]]; then
    echo "Checkpoint not found: ${CKPT_PATH}" >&2
    exit 1
fi

EVAL_PAIRS_DIR="${EVAL_PAIRS_DIR:-${DATA_DIR}/eval_pairs}"
EMBEDDINGS_DIR="${EMBEDDINGS_DIR:-${DATA_DIR}/embeddings}"

echo "=== [trjsr-eval] Step 1/3: Generate eval pairs ==="
GEN_EVAL_ARGS=(--data_dir "${DATA_DIR}" --output_dir "${EVAL_PAIRS_DIR}")
if [[ -n "${NUM_EVAL}" ]]; then
    GEN_EVAL_ARGS+=(--num_eval "${NUM_EVAL}")
fi
python scripts/generate_eval_data.py "${GEN_EVAL_ARGS[@]}"

echo ""
echo "=== [trjsr-eval] Step 2/3: Generate embeddings ==="
python scripts/generate_embeddings.py \
    --eval_pairs_dir "${EVAL_PAIRS_DIR}" \
    --ckpt_path "${CKPT_PATH}" \
    --output_dir "${EMBEDDINGS_DIR}" \
    --batch_size "${BATCH_SIZE}" \
    --num_workers "${NUM_WORKERS}"

echo ""
echo "=== [trjsr-eval] Step 3/3: Compute mean-rank metrics ==="
python scripts/evaluate.py --embeddings_dir "${EMBEDDINGS_DIR}"
