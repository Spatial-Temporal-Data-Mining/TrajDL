#!/usr/bin/env bash
# T2Vec evaluation：三个 split_traj 实验 + 三组指标评估，全部为真实计算步骤——
# 任何一步非零退出都必须中止（严格模式下不再吞失败半跑），run.sh 的 set -e
# 依赖本脚本的真实退出码。
# Usage: bash eval.sh <folder> <ckpt_path> [run_dir]
set -euo pipefail

folder="${1:?usage: bash eval.sh <folder> <ckpt_path> [run_dir]}"
ckpt_path="${2:?usage: bash eval.sh <folder> <ckpt_path> [run_dir]}"
run_dir="${3:-}"

echo $folder
echo $ckpt_path

RUN_DIR_ARG=""
if [ -n "${run_dir}" ]; then
    RUN_DIR_ARG="--run_dir ${run_dir}"
fi

python scripts/split_traj.py --exp exp1 --batch_size 1024 --folder $folder --ckpt_path $ckpt_path ${RUN_DIR_ARG}
python scripts/split_traj.py --exp exp2 --batch_size 1024 --folder $folder --ckpt_path $ckpt_path --rate 0.2 0.3 0.4 0.5 0.6 ${RUN_DIR_ARG}
python scripts/split_traj.py --exp exp3 --batch_size 1024 --folder $folder --ckpt_path $ckpt_path --rate 0.2 0.3 0.4 0.5 0.6 ${RUN_DIR_ARG}

python scripts/evaluate.py --folder $folder --exp exp1
python scripts/evaluate.py --folder $folder --exp exp2 --rate 0.2 0.3 0.4 0.5 0.6
python scripts/evaluate.py --folder $folder --exp exp3 --rate 0.2 0.3 0.4 0.5 0.6
