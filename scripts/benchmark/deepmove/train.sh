#!/usr/bin/env bash
# DeepMove training: author-protocol session-level fit (val = test, Style B).
set -euo pipefail

DATASET="${DATASET:-foursquare_nyc}"
TRAIN_CONFIG="${TRAIN_CONFIG:-deepmove_${DATASET#foursquare_}.yaml}"

python ../../main.py fit --config "configs/${TRAIN_CONFIG}" "$@"
