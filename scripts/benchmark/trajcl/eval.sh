#!/bin/bash
# TrajCL evaluation on the similarity retrieval task.
# Generates test data and computes mean rank metrics.
#
# Stage entry (Style A flat script, folded from steps/step4b_evaluate.sh).
# Dependencies: preprocessing.sh (db_trajs/), train.sh (model checkpoint)
# Outputs: newsimi_*.parquet (test datasets), evaluation metrics printed to stdout
# Metric lines (mean_rank:) are a machine contract (tiers.json stdout
# keyword) — the python calls below must stay byte-identical in output.
# (acc1: was a never-implemented claim; excised in the stdout-keybook sweep.)

set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
# Family top-level stage script: the benchmark dir IS this script's own dir
# (the fold moved the script out of steps/; depth+1 derivation resolves one
# level off and breaks every python call below).
BENCHMARK_DIR="$SCRIPT_DIR"

# RUN_DIR: artifact root (stage_lib WORK_DIR contract; see preprocessing.sh)
RUN_DIR="${RUN_DIR:-${WORK_DIR:-/tmp/trajcl_dl}}"
OUTPUT_FOLDER="${RUN_DIR}/output/porto"

echo "=== [trajcl] Evaluate TrajCL ==="
echo "Generating test data and evaluating similarity retrieval..."
echo "Output: ${OUTPUT_FOLDER}"

# Check dependencies
if [ ! -d "${OUTPUT_FOLDER}/db_trajs" ]; then
    echo "Error: db_trajs/ not found. Please run preprocessing.sh first."
    exit 1
fi

# Small dataset mode
N_QUERY_ARG=""
N_DB_ARG=""
if [ -n "${USE_SMALL_DATASET:-}" ]; then
    N_QUERY_ARG="--n_query ${USE_SMALL_DATASET}"
    N_DB_ARG="--n_db ${USE_SMALL_DATASET}"
    echo "[Small Dataset Mode] n_query=${USE_SMALL_DATASET}, n_db=${USE_SMALL_DATASET}"
fi

# Testset seeding — data randomness isolation:
# evaluation testsets must be generated with a FIXED seed so that all runs
# (and both implementations) evaluate on identical data. Default seed is 42.
# Set EVAL_SEED to another int to use a different canonical testset, or to an
# empty string (EVAL_SEED= ) to generate a fresh random testset — the latter
# is only for variance-quantification experiments, never for benchmarking.
EVAL_SEED="${EVAL_SEED:-42}"
SEED_ARG=""
if [ -n "${EVAL_SEED}" ]; then
    SEED_ARG="--seed ${EVAL_SEED}"
    echo "[Reproducible Mode] EVAL_SEED=${EVAL_SEED}"
else
    echo "[Variance Mode] EVAL_SEED unset; testset will be fresh on every run"
fi

# ── Generate test datasets ─────────────────────────────────────────────────
if [ -n "${FIXED_TESTSET_DIR:-}" ]; then
    # Reuse a pre-generated testset (alignment experiment): copy newsimi_*.parquet
    # from FIXED_TESTSET_DIR instead of regenerating, so all runs evaluate on
    # exactly the same test sets.
    echo ""
    echo "Reusing fixed testset from: ${FIXED_TESTSET_DIR}"
    # Open-format parquet pair (P6): legacy newsimi_*.pkl testsets are refused
    # by generate_embeddings.py without --i-trust-this-pickle; regenerate the
    # fixed dir with the current generate_test_data.py if it still holds .pkl.
    if ! ls "${FIXED_TESTSET_DIR}"/newsimi_*.parquet > /dev/null 2>&1; then
        echo "Error: no newsimi_*.parquet found in ${FIXED_TESTSET_DIR}" >&2
        echo "(legacy newsimi_*.pkl testsets are no longer accepted here;" >&2
        echo " regenerate the fixed dir with scripts/generate_test_data.py)" >&2
        exit 1
    fi
    cp "${FIXED_TESTSET_DIR}"/newsimi_*.parquet "${OUTPUT_FOLDER}/"
else
    echo ""
    echo "Generating similarity retrieval test datasets..."
    time python "${BENCHMARK_DIR}/scripts/generate_test_data.py" \
        --output_folder "${OUTPUT_FOLDER}" \
        ${N_QUERY_ARG} ${N_DB_ARG} ${SEED_ARG}
fi

# ── Run inference to generate embeddings ────────────────────────────────────
echo ""
echo "Generating embeddings for evaluation..."

LIGHTNING_DIR="${OUTPUT_FOLDER}/lightning_logs"
if [ ! -d "${LIGHTNING_DIR}" ]; then
    echo "Error: lightning_logs/ not found in ${OUTPUT_FOLDER}. Please run train.sh first."
    exit 1
fi

# Generate embeddings for all test types in a single run (loads model once)
echo "--- Generating embeddings: raw + downsampling + distort ---"
time python "${BENCHMARK_DIR}/scripts/generate_embeddings.py" \
    --output_folder "${OUTPUT_FOLDER}" \
    --test_type raw downsampling distort \
    --rate 0.1 0.2 0.3 0.4 0.5

# ── Run evaluation ─────────────────────────────────────────────────────────
echo ""
echo "Evaluating similarity retrieval (calculating mean rank)..."

# Evaluate on raw dataset (varying db sizes, matching original TrajCL)
echo ""
echo "--- Raw dataset evaluation (varying db sizes) ---"
python "${BENCHMARK_DIR}/scripts/evaluate.py" \
    --output_folder "${OUTPUT_FOLDER}" \
    --test_type raw \
    --db_sizes 20000 40000 60000 80000 100000

# Evaluate on downsampling datasets
echo ""
echo "--- Downsampling evaluation ---"
python "${BENCHMARK_DIR}/scripts/evaluate.py" \
    --output_folder "${OUTPUT_FOLDER}" \
    --test_type downsampling \
    --rate 0.1 0.2 0.3 0.4 0.5

# Evaluate on distort datasets
echo ""
echo "--- Distort evaluation ---"
python "${BENCHMARK_DIR}/scripts/evaluate.py" \
    --output_folder "${OUTPUT_FOLDER}" \
    --test_type distort \
    --rate 0.1 0.2 0.3 0.4 0.5

echo ""
echo "=== Evaluation completed ==="
