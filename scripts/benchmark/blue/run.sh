#!/usr/bin/env bash
# One-click benchmark run for BLUE (Porto).
# Steps: preprocess (特征物化) -> pretrain -> downstream (classification + similarity)
#
# 与作者参考实现 run.sh（容器化拷贝侧的 BLUE/scripts/run.sh，贡献者层维护）的协议对应：
#   G3 = DATA_VARIANT=author（作者数据 × TrajDL 实现）
#   G4 = DATA_VARIANT=regen（逆向数据 × TrajDL 实现；检索三件套恒用作者文件）
#
# Usage (run from project root):
#   bash scripts/benchmark/blue/run.sh
#
# Optional env vars:
#   WORK_DIR       中间产物/输出根目录（default: /tmp/blue_dl，容器本地盘——
#                  产物不直接写网络挂载盘；RUN_DIR 由 --run_dir "${WORK_DIR}" 承载）
#   DATA_DIR       数据根目录（容器入口挂载的数据卷，含
#                  BLUE_porto.zip + BLUE_porto_regen/）
#   DATA_VARIANT   author | regen（default: author）
#   SEED           训练层种子：翻译为 --seed_everything 注入
#                  pretrain + downstream 两个 LightningCLI 调用（同种子；5-seed 协议
#                  传 42-46）。未设时不注入，保持 yaml seed_everything: 42 现状默认
#                  （porto_pretrain.yaml:32 / porto_classification.yaml:37）
#   STAGES         逗号分隔：preprocess,pretrain,downstream（default: 全跑）
#   OUTPUT_DIR     产物回传目录（条件回传：设置后 run 结束把 ${WORK_DIR}/output 整体
#                  cp 到 ${OUTPUT_DIR}/output/；未设置则跳过——产物只留在 WORK_DIR，
#                  不再默认落 ${BENCHMARK_DIR}/output；由容器入口设置，契约见 scripts/benchmark/README.md）
#   MAX_EPOCHS     覆盖 trainer.max_epochs（冒烟用）
#   USE_SMALL_DATASET  冒烟参数（N 翻译为下游参数）：N = 轨迹行数（per-parquet
#                  max-rows，四张 parquet 各取行序前 N）。小模式额外两件事：
#                  ① WORK_DIR 内作者 index 三件套按原比例行序重导出（否则越界）；
#                  ② pretrain/classification 的 --data.batch_size 下调至 4
#                  （N < 256 时 train loader drop_last 下限）。未设 = 零行为变化。
#                  tiny-N 下限：N < 7 属未定义行为区，快速失败拒绝（见下方 L0 下限守卫，
#                  定义见 README 小模式段）

set -euo pipefail

REPO_ROOT="$(pwd)"
source "${REPO_ROOT}/scripts/benchmark/common/stage_lib.sh"
init_run blue

STAGES="${STAGES:-preprocess,pretrain,downstream}"

# ── SEED env knob ────────────────────────────────────
# 数值校验 fail-fast + [Override] 打点 + SEED_ARGS 组装均由 stage_lib seed_args
# 承担（校验置于 DATA_DIR 必填检查之前——非法参数值不该等资源报错，同原顺序语义）。
# SEED env knob（unified convention）：仅在 SEED 已设置时翻译为
# --seed_everything，注入 pretrain 与 downstream 两个 LightningCLI 调用（同种子）。
# 未设时不注入——run.sh 不硬编码 SEED=42（unified convention 禁止），unset 路径由 yaml
# seed_everything: 42（porto_pretrain.yaml:32 / porto_classification.yaml:37）
# 兜底，生效值与原硬编码逐字一致。
seed_args

# ── USE_SMALL_DATASET 冒烟参数（N 翻译为下游参数）────────────────────────────
# 正整数快速失败 + [Override] 打点 + SMALL_DATASET_ARGS 组装均由 stage_lib
# small_dataset_args 承担（自原手工 SMALL_ROWS_ARGS 拼串迁移——禁用形态清除）；
# 置于 DATA_DIR 必填检查之前：非法参数值不该等资源报错（同 seed_args 先例）。
small_dataset_args "--max-rows"

# L0 tiny-N 下限守卫：N 低于下限时本家小模式机械件
# 落在未定义行为区——作者比例 680155/226719/226719 下 N<5 使 eval/test 段重导出为
# 空段、N<7 使 train 段小于 L2 batch 下限 4（drop_last 后零训练 batch；eval/test
# loader drop_last=False，空段=空 eval）。契约 = 把下限以下声明为不支持并快速失败
# （stage_lib 正整数守卫同款形态：逐字 stderr + exit 1，先于任何 python）。
# 下限 7 = 同时满足 train≥4 ∧ eval≥1 ∧ test≥1 的最小 N（7 → 4/1/2）。
# 用字符串 case 而非算术 -lt：bash 整数宽度不足，30 位数字串做算术比较会以
# "integer expression expected" 炸——字符串判据让超长数字串原样透传给消费方，维持
# shell 层不做长度预检（test_stage_lib 钉死该契约）。多位数必然 >7，
# 单位数 1..6 即全部低于下限的取值。Band：现役链路只用 N=100（ws4 台账）或未设。
case "${USE_SMALL_DATASET:-}" in
    [1-6])
        echo "USE_SMALL_DATASET must be >= 7 for blue (below the tiny-N floor the index re-derivation yields an empty eval/test segment or a sub-batch train segment): '${USE_SMALL_DATASET}' (smoke convention: 100)" >&2
        exit 1
        ;;
esac

DATA_DIR="${DATA_DIR:?DATA_DIR is required}"
DATA_VARIANT="${DATA_VARIANT:-author}"

# MAX_EPOCHS 冒烟参数：数组组装由 stage_lib max_epochs_args 承担，在此一次翻译
# 供 pretrain 与 downstream 两处调用共用；[Override] 打点为本家特有，留 run.sh。
max_epochs_args "--trainer.max_epochs"
if [ -n "${MAX_EPOCHS:-}" ]; then
    echo "[Override] MAX_EPOCHS=${MAX_EPOCHS}"
fi

# L2 batch 下限（仅小模式）：N=100 时 train 段约 60 行 < batch_size 256 且 train
# loader drop_last=True → 零训练 batch（WS3 缺陷断点二）。BlueDataConfig 只有
# batch_size 一个 batch 键（无独立 eval batch 键，blue.py::BlueDataConfig 实况），
# 下调 --data.batch_size 同时作用于 train/eval/test。未设 = 空数组，argv 零变化。
# （赋值缩进进分支：避开 BC-23 的 ^VAR= 行首判据——它是内部数组而非环境变量。）
if [ -n "${USE_SMALL_DATASET:-}" ]; then
    SMALL_BATCH_ARGS=(--data.batch_size 4)
else
    SMALL_BATCH_ARGS=()
fi

PORTO_DIR="${WORK_DIR}/data/porto"

# ── 作者 zip 溯源摘要钉（census batch-review 零钱一，2026-12-03）─────────────
# BLUE_porto.zip 是 BLUE（KDD25）作者发布的处理包，唯一发布渠道为作者仓库
# README 给出的 Google Drive（见本目录 README「数据获取」节），不走 hub、
# 无逐文件摘要登记。登记形态照 open_source conf 的 house shape（pinned
# constant + provenance comment）：sha256 + size，2026-12-03 从控制器本地
# 副本（2026-09-18 收取）实测登记。作用 = 溯源核对：解包前校验，摘要或体积
# 与钉不符即以 expected-vs-found 终止，拒绝把非作者工件喂进 benchmark。
BLUE_PORTO_ZIP_SHA256="33f7ca8edc22d78af233a1ee69a6fb436d03dbbe439bd6c00195400c54bcf9fb"
BLUE_PORTO_ZIP_SIZE=219401589

# ── 数据 staging（作者 zip 内为 porto/ 目录布局）────────────────────────────
# 本家族不调 stage_lib clean_stale_artifacts（2026-12-05「挑选器统一 + 清理守卫」
# 家规的例外）：下面的 staging 块在数据未就位时整目录 rm -rf "${WORK_DIR}"（摘要钉
# 校验之前不删，见该块注释），已经是全场最狠的开场清理；且本家的产物挑选器是
# find + ls -t 的新序逻辑（last.ckpt / best-*.ckpt 两个 find），不是 version_0 写死
# 形态，无假树可言。
if [ ! -f "${PORTO_DIR}/traj.parquet" ]; then
    echo "=== [blue] Staging data (${DATA_VARIANT} variant) ==="
    # 摘要钉校验焊在解包之前（也先于本块的 rm -rf：摘要不符不该销毁既有
    # WORK_DIR 半成品）。流式 sha256，不整包读内存。
    python - "${DATA_DIR}/BLUE_porto.zip" "${BLUE_PORTO_ZIP_SHA256}" "${BLUE_PORTO_ZIP_SIZE}" <<'PYEOF'
import hashlib
import os
import sys

path, expected, expected_size = sys.argv[1], sys.argv[2], int(sys.argv[3])
if not os.path.isfile(path):
    sys.exit(
        f"[blue] FATAL: {path} not found; DATA_DIR must carry the authors' "
        "BLUE_porto.zip (see scripts/benchmark/blue/README.md 数据获取)"
    )
h = hashlib.sha256()
with open(path, "rb") as f:
    for chunk in iter(lambda: f.read(1 << 20), b""):
        h.update(chunk)
digest = h.hexdigest()
size = os.path.getsize(path)
if size != expected_size or digest != expected:
    sys.exit(
        f"[blue] FATAL: {path} does not match the registered provenance pin: "
        f"expected sha256 {expected} / size {expected_size}, "
        f"found sha256 {digest} / size {size}. Refuse to stage a package that "
        "is not the authors' BLUE_porto.zip release."
    )
print("[blue] BLUE_porto.zip verified against the registered sha256 pin")
PYEOF
    rm -rf "${WORK_DIR}"
    mkdir -p "${PORTO_DIR}" "${WORK_DIR}/data/author_zip"
    # 运行环境若无 unzip 可执行文件，改用 venv 的 python zipfile 模块解包
    python -c "import zipfile; zipfile.ZipFile('${DATA_DIR}/BLUE_porto.zip').extractall('${WORK_DIR}/data/author_zip')"
    ZIP_PORTO="$(find "${WORK_DIR}/data/author_zip" -maxdepth 2 -type d -name porto | head -1)"
    cp -a "${ZIP_PORTO}/." "${PORTO_DIR}/"
    if [ "${DATA_VARIANT}" = "regen" ]; then
        for f in traj.parquet train_index.npy eval_index.npy test_index.npy; do
            cp "${DATA_DIR}/BLUE_porto_regen/${f}" "${PORTO_DIR}/"
        done
    fi
fi
ls -la "${PORTO_DIR}"

# ── L2 转换（traj.parquet + 检索三件套 → *_arrow/，幂等）────────────────────
# USE_SMALL_DATASET=<N>：--max-rows 由上方 small_dataset_args 翻译进 SMALL_DATASET_ARGS
# （未设为空数组——argv 零变化）。
if [ ! -f "${PORTO_DIR}/traj_arrow/core_table.parquet" ]; then
    echo "=== [blue] Converting parquet -> L2 TrajectoryDataset ==="
    python -u "${REPO_ROOT}/scripts/benchmark/blue/scripts/convert_to_arrow.py" \
        "${PORTO_DIR}" ${SMALL_DATASET_ARGS[@]+"${SMALL_DATASET_ARGS[@]}"}
fi

# ── L1 索引重导出（仅小模式；plan Task 4 Step 1：run.sh 侧，convert_to_arrow.py
# 保持只做 arrow，不背索引语义）──────────────────────────────────────────────
# 作者 *_index.npy 三件套 = range(traj.parquet 行数) 的 int64 行位置互斥全划分
# （train/eval/test = 680155/226719/226719，两两不交、并集全覆盖、顺序乱序；
# blue.py::_load_index 直接 np.load 消费）。--max-rows 把 arrow store 截到 N 行后
# 全量索引越界（WS3 缺陷断点一）——按覆写前原索引长度（非硬编码魔数，regen 变体
# 自适应）对 N 行行序连续重切分：train=floor(N·Lt/L)、eval=floor(N·Le/L)、
# test=余数，保持原 dtype，原地覆写 WORK_DIR 内解包的三件套（文件名/目录不动）。
# 幂等：对已重导出的索引重跑自相似（59/20/21 长度即新比例读数）；参数未设不进入。
if [ -n "${USE_SMALL_DATASET:-}" ]; then
    echo "=== [blue] Re-deriving index npys (small mode, N=${USE_SMALL_DATASET}) ==="
    python - "${PORTO_DIR}" "${USE_SMALL_DATASET}" <<'PYEOF'
import sys
from pathlib import Path

import numpy as np

porto_dir, n = Path(sys.argv[1]), int(sys.argv[2])
names = ("train", "eval", "test")
paths = {name: porto_dir / f"{name}_index.npy" for name in names}
orig = {name: np.load(paths[name]) for name in names}
total = sum(len(a) for a in orig.values())
sizes = {
    "train": n * len(orig["train"]) // total,
    "eval": n * len(orig["eval"]) // total,
}
sizes["test"] = n - sizes["train"] - sizes["eval"]
start = 0
for name in names:
    stop = start + sizes[name]
    np.save(paths[name], np.arange(start, stop, dtype=orig[name].dtype))
    print(f"    {name}_index.npy: {len(orig[name])} -> {sizes[name]} rows", flush=True)
    start = stop
PYEOF
fi

# ── Step 1: Preprocess（特征物化）────────────────────────────────────────────
if has_stage preprocess; then
stage_start preprocess "Preprocess"
python -u "${BENCHMARK_DIR}/scripts/build_features.py" --data_dir "${PORTO_DIR}"
stage_stop preprocess "Preprocess"
fi

# ── Step 2: Pretrain ────────────────────────────────────────────────────────
if has_stage pretrain; then
stage_start pretrain "Pretrain"
python -u "${REPO_ROOT}/scripts/main.py" fit \
    --config "${BENCHMARK_DIR}/configs/porto_pretrain.yaml" \
    --run_dir "${WORK_DIR}" \
    ${SEED_ARGS[@]+"${SEED_ARGS[@]}"} \
    ${MAX_EPOCHS_ARGS[@]+"${MAX_EPOCHS_ARGS[@]}"} \
    ${SMALL_BATCH_ARGS[@]+"${SMALL_BATCH_ARGS[@]}"}
stage_stop pretrain "Pretrain"
fi

# ── Step 3: Downstream（classification + similarity）─────────────────────────
if has_stage downstream; then
stage_start downstream "Downstream"
# 本阶段的监控按既有的 classification / similarity 两个子相位名分列（收尾逐相位
# re-echo 同此口径）：stage_start 起的阶段级采样器立即停掉，由子相位名重新
# start_monitor 接管，保住既有的 per-phase peak 粒度。
stop_monitor
# L3 空 find 守卫（WS3 缺陷断点三：空 find 时 xargs 无 -r 会裸跑 `ls -t` 列 cwd，
# 把 README.md 一类垃圾当 ckpt 传参）：`xargs -r` 让空 find 得到空串，空串即快速失败；
# 非空路径的 find | ls -t 新序逻辑原样保留。
CKPT="$(find "${WORK_DIR}/output/porto/pretrain" -name last.ckpt 2>/dev/null | xargs -r ls -t 2>/dev/null | head -1 || true)"
if [ -z "${CKPT}" ]; then
    echo "no checkpoint found under ${WORK_DIR}/output/porto/pretrain" >&2
    exit 1
fi
echo "pretrain ckpt: ${CKPT}"

start_monitor "classification"
python -u "${REPO_ROOT}/scripts/main.py" fit \
    --config "${BENCHMARK_DIR}/configs/porto_classification.yaml" \
    --run_dir "${WORK_DIR}" \
    ${SEED_ARGS[@]+"${SEED_ARGS[@]}"} \
    --model.pretrained_ckpt_path "${CKPT}" \
    ${MAX_EPOCHS_ARGS[@]+"${MAX_EPOCHS_ARGS[@]}"} \
    ${SMALL_BATCH_ARGS[@]+"${SMALL_BATCH_ARGS[@]}"}
BEST_CLS="$(find "${WORK_DIR}/output/porto/classification" -name 'best-*.ckpt' 2>/dev/null | xargs -r ls -t 2>/dev/null | head -1 || true)"
if [ -z "${BEST_CLS}" ]; then
    echo "no checkpoint found under ${WORK_DIR}/output/porto/classification" >&2
    exit 1
fi
python -u "${BENCHMARK_DIR}/scripts/classification_eval.py" \
    --ckpt "${BEST_CLS}" --data_dir "${PORTO_DIR}"
stop_monitor

start_monitor "similarity"
python -u "${BENCHMARK_DIR}/scripts/similarity_eval.py" \
    --ckpt "${CKPT}" --data_dir "${PORTO_DIR}"
stop_monitor
stage_stop downstream "Downstream"

    # 指标汇总打 stdout（云任务日志 grep 口令与作者侧一致）
    echo "=== [blue] metrics summary (seed=${SEED:-yaml default}) ==="
    echo "--- task=classification ---"
    echo "（Test results 行见上方 classification_eval 输出）"
    echo "--- task=similarity ---"
    echo "（MR / HR 行见上方 similarity_eval 输出）"
fi

# ── Resource Usage Summary ──────────────────────────────────────────────────
print_peak_resources "preprocess" "Preprocess"
print_peak_resources "pretrain" "Pretrain"
print_peak_resources "classification" "Classification"
print_peak_resources "similarity" "Similarity"
cleanup_monitor

# ── Artifact Sync（OUTPUT_DIR 设置时把产物回传到该目录；未设=跳过回传）──
finish_run

echo ""
echo "=== [blue] Benchmark run completed successfully ==="
