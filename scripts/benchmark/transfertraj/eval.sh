#!/usr/bin/env bash
# 评估入口薄壳（SD-2 钉本文件）。WS2 合流后 python 阶段脚本为 common/scripts/ 下
# 单实现，本目录同名 Python 副本已删除，"与 unite 同名文件同步修改"约定退役。
# 契约：合并后 evaluate.py 的 --adapter choices 为全 7 adapter 注册表，本入口硬钉
# ADAPTER=transfertraj（见下），choices 面扩大判定可接受。
# UniTE eval: wo_finetune 下游评估（4 任务），stdout 打印 [UNIT-EVAL] 关键词.
set -euo pipefail

# WS2 合流：python 阶段脚本单实现位于 common/scripts/，本目录副本已删除
COMMON_SCRIPTS="$(cd "$(dirname "${BASH_SOURCE[0]}")/../common/scripts" && pwd)"

# ckpt 选点走各家 run.sh 同源的 stage_lib 共享挑选器（source 零副作用，
# 与本家 preprocessing.sh 的 source 形制一致）。ALGO 仅供挑选器的多 version
# 告警署名（run.sh 里由 init_run 设置，eval.sh 可被单独调用，此处自带）。
ALGO="transfertraj"
# shellcheck source=../common/stage_lib.sh
source "$(cd "$(dirname "${BASH_SOURCE[0]}")/../common" && pwd)/stage_lib.sh"

CITY="${CITY:-chengdu}"
BRANCH="${BRANCH:-grid}"
ADAPTER="transfertraj"
RUN_DIR="${RUN_DIR:-$(pwd)/scripts/benchmark/transfertraj}"
DEVICE="${EVAL_DEVICE:-cuda}"

# 评估测量层种子：EVAL_SEED 默认钉 42
# 钉住 evaluate.py 内 torch RNG，使 SCMoE randn 路由噪声逐位
# 可复现——评估由"默认走 OS 熵"改为"默认确定性"；EVAL_SEED 可覆盖，正式 5-seed 批
# 保持默认 42。数值校验 fail-fast，非法值立即退出，禁止静默回退默认值。本块刻意
# 置于 ckpt 解析（共享挑选器|python -c）与评估循环之前：拼错的 seed 秒级失败，不空耗重活。
EVAL_SEED="${EVAL_SEED:-42}"
if [[ ! "${EVAL_SEED}" =~ ^[0-9]+$ ]]; then
    echo "Error: EVAL_SEED must be a non-negative integer, got '${EVAL_SEED}'" >&2
    exit 1
fi
SEED_ARGS=(--seed "${EVAL_SEED}")

# ctle/t2vec/gmvsae 的 tokenizer 烤在 ckpt hparams 里；tale/trajcl 需显式传入。
# 共享 LocSeqTokenizer 按分支分文件（与 pretrain.sh 的 TOK 命名一致）。
# unitraj：ckpt 不走 pretrain 输出目录——三变体由 UNITRAJ_CKPT 指定
# （作者 model.pt / 我方 worldtrace 预训练 best.ckpt / random=wo_pretrain）。
if [[ "${ADAPTER}" == "unitraj" ]]; then
    CKPT="${UNITRAJ_CKPT:-random}"
else
    # 共享挑选器（stage_lib，与各家 run.sh 同一件）：mtime 主序取 lightning_logs
    # 最新一轮 version_N（撞秒以编号序兜底），多轮在场出 LOUD 告警，一轮都没有
    # 则 rc 1 带解释拒退。原先手写的 ls|sort -V 只有编号序、无告警、报错只剩
    # ls 的 glob 失败，且属全仓已退役的选点自实现形态。
    # 入参是产物 parent（其下有 lightning_logs/），回显带尾斜杠的 checkpoints/ 路径。
    CKPT_DIR="$(pick_latest_ckpt_folder "${RUN_DIR}/output/${CITY}/pretrain/${ADAPTER}")" || exit 1
    CKPT_DIR="${CKPT_DIR%/}"
    CKPT_NAME=$(python -c "from trajdl.utils import find_best_checkpoint; print(find_best_checkpoint('${CKPT_DIR}', is_maximizing=False))")
    CKPT="${CKPT_DIR}/${CKPT_NAME}"
    echo "eval ckpt: ${CKPT}"
fi

# ctle/t2vec/gmvsae 的 tokenizer 烤在 ckpt hparams 里；tale/trajcl 需显式传入。
# 共享 LocSeqTokenizer 按分支分文件（与 pretrain.sh 的 TOK 命名一致）
EXTRA_ARGS=()
case "${ADAPTER}" in
  tale)
    EXTRA_ARGS+=(
        --tokenizer "${RUN_DIR}/output/${CITY}/tokenizer_${BRANCH}.json"
        --embedding-dim "${TALE_EMB_DIM:-128}"
    )
    ;;
  trajcl)
    EXTRA_ARGS+=(
        --tokenizer "${RUN_DIR}/output/${CITY}/trajcl/tokenizer.json"
        --cell-embeddings "${RUN_DIR}/output/${CITY}/trajcl/cell_embeddings.pt"
    )
    ;;
  transfertraj)
    EXTRA_ARGS+=(
        --assets-dir "${RUN_DIR}/output/${CITY}/transfertraj"
    )
    ;;
esac

# 评估档位：逗号分隔（wo_finetune=冻结 probe；full=L3 联合微调）。
# json 按 mode 加后缀（eval_{task}.json / eval_{task}_full.json），两档互不覆盖。
EVAL_MODES="${EVAL_MODES:-wo_finetune}"
EVAL_FINETUNE_EPOCHS="${EVAL_FINETUNE_EPOCHS:-10}"

for MODE in $(echo "${EVAL_MODES}" | tr ',' ' '); do
    MODE_SUFFIX=""
    if [[ "${MODE}" == "full" ]]; then
        MODE_SUFFIX="_full"
    fi
    for TASK in classification destination tte search; do
        python "${COMMON_SCRIPTS}/evaluate.py" \
            --adapter "${ADAPTER}" --ckpt "${CKPT}" \
            --converted-dir "${RUN_DIR}/output/${CITY}" --branch "${BRANCH}" \
            --task "${TASK}" --run-mode "${MODE}" \
            --finetune-epochs "${EVAL_FINETUNE_EPOCHS}" \
            --device "${DEVICE}" \
            --output-json "${RUN_DIR}/output/${CITY}/eval_${TASK}${MODE_SUFFIX}.json" \
            "${EXTRA_ARGS[@]}" ${SEED_ARGS[@]+"${SEED_ARGS[@]}"}
    done
done
