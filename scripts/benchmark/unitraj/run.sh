#!/usr/bin/env bash
# One-click benchmark run for UniTraj (WorldTrace sample corpus).
# Steps: pretrain（发布版无下游；下游走 UniTE 矩阵 eval.sh 的 unitraj adapter）
#
# 与作者参考实现 run.sh（容器化拷贝侧 UniTraj/scripts/run.sh，贡献者层维护）的协议对应：
#   同一份 worldtrace_sample.pkl、bs=1024、Adam 1e-3、ReduceLROnPlateau(0.5,2)、
#   early stop patience 20；种子对齐作者侧（SEED=42 起步）。
#
# Usage (run from project root):
#   bash scripts/benchmark/unitraj/run.sh
#
# Optional env vars:
#   WORK_DIR       中间产物/输出根目录（default: /tmp/unitraj_dl，容器本地盘——
#                  产物不直接写网络挂载盘；RUN_DIR 由 --run_dir "${WORK_DIR}" 承载）
#   DATA_DIR       数据根目录（容器入口挂载的数据卷，含
#                  worldtrace_sample.pkl + model.pt（作者 released 权重））
#   WORLDTRACE_SOURCE  语料来源：hub（推荐口径，open_source hub 口径：
#                  WorldTraceDataset 摘要钉下载 Trajectory.zip 后流式转换，
#                  全量约 27 GB，任何 pickle 都不再被读取）或 sample
#                  （小样例桥接口径：DATA_DIR/worldtrace_sample.pkl，作者
#                  样例语料，经 --allow-third-party-pickle 信任门转换）
#                  （default: sample——保持既有容器入口与 parity 链路零变化；
#                  本地直跑推荐显式设 hub）
#   SEED           训练层种子：翻译为 --seed_everything 注入
#                  预训练（5-seed 协议传 42-46）。未设时不注入，保持 yaml
#                  seed_everything: 42 现状默认（worldtrace_pretrain.yaml:25）
#   STAGES         逗号分隔：pretrain（default: pretrain）
#   OUTPUT_DIR     产物回传目录（条件回传：设置后 run 结束把 ${WORK_DIR}/output 整体
#                  cp 到 ${OUTPUT_DIR}/output/；未设置则跳过——产物只留在 WORK_DIR，
#                  不再默认落 ${BENCHMARK_DIR}/output；由容器入口设置，契约见 scripts/benchmark/README.md）
#   MAX_EPOCHS     覆盖 trainer.max_epochs（冒烟用）

set -euo pipefail

REPO_ROOT="$(pwd)"
source "${REPO_ROOT}/scripts/benchmark/common/stage_lib.sh"
init_run unitraj

# 开场清理守卫（stage_lib，2026-12-05 家规）：删掉上一轮遗留的 lightning_logs 树，
# 同一 WORK_DIR 里复跑时不可能再消费到旧一轮的假 ckpt。只删
# ${WORK_DIR}/output/**/lightning_logs（data/ 下的转换产物与 sample.pkl 存活），幂等。
clean_stale_artifacts

STAGES="${STAGES:-pretrain}"

# ── SEED env knob ────────────────────────────────────
# 数值校验 fail-fast + [Override] 打点 + SEED_ARGS 组装均由 stage_lib seed_args
# 承担（校验置于 DATA_DIR 必填检查之前——非法参数值不该等资源报错，同原顺序语义）。
# SEED env knob（unified convention）：仅在 SEED 已设置时翻译为
# --seed_everything，注入预训练 LightningCLI 调用。未设时不注入——run.sh 不再硬编码
# SEED=42（unified convention 禁止），unset 路径由 yaml seed_everything: 42
# （worldtrace_pretrain.yaml:25）兜底，生效值与原硬编码逐字一致。
seed_args

# ── USE_SMALL_DATASET 冒烟参数（N 翻译为下游参数）────────────────────────────
# 正整数快速失败 + [Override] 打点 + SMALL_DATASET_ARGS 组装均由 stage_lib
# small_dataset_args 承担（自原手工 SMALL_ROWS_ARGS 拼串迁移——禁用形态清除）；
# 置于 DATA_DIR 必填检查之前：非法参数值不该等资源报错（同 seed_args/blue 先例）。
small_dataset_args "--max-rows"

DATA_DIR="${DATA_DIR:?DATA_DIR is required}"

# MAX_EPOCHS 冒烟参数：数组组装由 stage_lib max_epochs_args 承担；
# [Override] 打点为本家特有，留 run.sh。
max_epochs_args "--trainer.max_epochs"
if [ -n "${MAX_EPOCHS:-}" ]; then
    echo "[Override] MAX_EPOCHS=${MAX_EPOCHS}"
fi

# ── 数据 staging（语料来源二选一：hub 摘要钉下载 / 作者样例 pkl 桥接）────────
mkdir -p "${WORK_DIR}/data/UniTraj"
if [ "${WORLDTRACE_SOURCE:-sample}" = "hub" ]; then
    # hub 口径：WorldTraceDataset（HF/MS OpenTrace/WorldTrace，size+sha256
    # 逐文件摘要钉）下载 Trajectory.zip 后逐条目流式转换为 L2 Arrow；整条
    # 链路只读开放格式（csv/zip），不读任何 pickle。
    if [ ! -f "${WORK_DIR}/data/UniTraj/worldtrace_arrow/core_table.parquet" ]; then
        echo "=== [unitraj] Downloading + converting WorldTrace corpus (hub face) ==="
        python -u "${REPO_ROOT}/scripts/benchmark/unitraj/scripts/convert_from_hub.py" \
            "${WORK_DIR}/data/UniTraj/worldtrace_arrow" \
            ${SMALL_DATASET_ARGS[@]+"${SMALL_DATASET_ARGS[@]}"}
    fi
else
    if [ ! -f "${WORK_DIR}/data/UniTraj/worldtrace_sample.pkl" ]; then
        echo "=== [unitraj] Staging data ==="
        cp "${DATA_DIR}/worldtrace_sample.pkl" "${WORK_DIR}/data/UniTraj/"
    fi
fi
if [ -n "${USE_SMALL_DATASET:-}" ]; then
    # 冒烟参数：USE_SMALL_DATASET=<N> 限制转换轨迹条数（正整数校验与 [Override]
    # 打点已由上方 small_dataset_args 承担，此处仅保留本家特有的转换阶段提示）
    echo "=== [unitraj] USE_SMALL_DATASET=${USE_SMALL_DATASET} (capped conversion) ==="
fi
if [ ! -f "${WORK_DIR}/data/UniTraj/worldtrace_arrow/core_table.parquet" ] \
    && [ "${WORLDTRACE_SOURCE:-sample}" != "hub" ]; then
    echo "=== [unitraj] Converting pickle -> L2 TrajectoryDataset ==="
    # 本配方的输入就是用户按 README「数据获取」亲手从作者渠道下载并放入
    # DATA_DIR 的第三方 pickle，信任决策由配方显式作出：--allow-third-party-pickle
    # 是本脚本一侧的固定 argv，不是对外暴露的开关（unpickle 会执行文件内任意代码，
    # 库层与直连 CLI 默认拒绝）。
    python -u "${REPO_ROOT}/scripts/benchmark/unitraj/scripts/convert_to_arrow.py" \
        "${WORK_DIR}/data/UniTraj/worldtrace_sample.pkl" \
        "${WORK_DIR}/data/UniTraj/worldtrace_arrow" \
        --allow-third-party-pickle \
        ${SMALL_DATASET_ARGS[@]+"${SMALL_DATASET_ARGS[@]}"}
fi
ls -la "${WORK_DIR}/data/UniTraj"

# ── Step 1: Pretrain ────────────────────────────────────────────────────────
if has_stage pretrain; then
stage_start pretrain "Pretrain"
python -u "${REPO_ROOT}/scripts/main.py" fit \
    --config "${BENCHMARK_DIR}/configs/worldtrace_pretrain.yaml" \
    --run_dir "${WORK_DIR}" \
    ${SEED_ARGS[@]+"${SEED_ARGS[@]}"} \
    ${MAX_EPOCHS_ARGS[@]+"${MAX_EPOCHS_ARGS[@]}"}
stage_stop pretrain "Pretrain"
fi

# ── Resource Usage Summary ──────────────────────────────────────────────────
print_peak_resources "pretrain" "Pretrain"
cleanup_monitor

# ── Artifact Sync（OUTPUT_DIR 设置时把 best/last ckpt + logs 回传到该目录；未设=跳过。
# released 对照由 DATA_DIR/model.pt 提供）───────────────
finish_run

echo ""
echo "=== [unitraj] Benchmark run completed successfully ==="
