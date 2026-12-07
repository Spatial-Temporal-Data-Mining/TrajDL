#!/usr/bin/env bash
# STLSTM evaluation：在 $1 指向的 ckpt 目录里择最佳 checkpoint 后 main.py test。
# Usage: bash eval.sh <ckpt_folder> [run_dir]
set -euo pipefail

folder="${1:?usage: bash eval.sh <ckpt_folder> [run_dir]}"
RUN_DIR="${2:-}"

ckpt_filename=$(python -c "from trajdl.utils import find_best_checkpoint;print(find_best_checkpoint('$folder'))")

echo $ckpt_filename

RUN_DIR_ARG=""
if [ -n "${RUN_DIR}" ]; then
    RUN_DIR_ARG="--run_dir ${RUN_DIR}"
fi

python ../../main.py test \
    --config configs/gowalla_config.yaml \
    --trainer.logger=False \
    --trainer.default_root_dir=None \
    --ckpt_path $folder/$ckpt_filename \
    ${RUN_DIR_ARG}
