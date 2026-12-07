#!/usr/bin/env bash
# One-click benchmark run for TALE.
# Steps: preprocessing -> pretrain (build_huffman + embedding) -> train (finetune ERPP) -> eval
#
# Stages (resource monitored):
#   1. preprocess  — 样本构建 + tokenizer 拟合（foursquare_nyc 含 hub 数据下载）
#   2. pretrain    — build_huffman 离线森林 + TALE embedding 训练
#   3. training    — finetune（ERPP predictor 端到端联合训练，含 validation）
#   4. evaluation  — test_ds 独立评估
#
# Usage (run from project root):
#   bash scripts/benchmark/tale/run.sh
#
# Optional env vars:
#   DATASET            foursquare_{nyc,tky,jkt,ist}（default: foursquare_nyc；作者协议：全局按天 60/20/20 + 12h 会话 next-loc）
#   WORK_DIR           中间产物/输出根目录（default: /tmp/tale_dl，容器本地盘——
#                      产物不直接写网络挂载盘：负缓存/锁问题实证）
#   OUTPUT_DIR         产物回传目录（设置后 run 结束把 ${WORK_DIR}/output 整体
#                      cp 到 ${OUTPUT_DIR}/output；由容器入口设置，契约见 scripts/benchmark/README.md）
#   STAGES             逗号分隔: preprocess,pretrain,training,evaluation（default: 全跑）)
#   MAX_EPOCHS         override trainer max_epochs for quick smoke test (default: unset, use config value)
#   SEED               训练层种子：翻译为 --seed_everything
#                      注入 pretrain 与 finetune 两个 LightningCLI 阶段（同种子）；
#                      未设时保持各 yaml 现状默认 seed_everything。与下方 CLI
#                      --seed_everything 等价入口，同给时 CLI last-wins
#   ASSET_SEED         数据集资产种子（恒 42）：w2v 底座（ns/hs 分支）播种，不随 SEED 变
#   USE_SMALL_DATASET  limit dataset size in preprocessing for local testing (e.g. USE_SMALL_DATASET=100)
#
# Extra args are forwarded to LightningCLI in both the pretrain and finetune steps
# (the finetune loads the pretrain embedding, so both steps must get the same seed).
# Typical use is overriding the seed for multi-seed reproducibility runs — either
# via the SEED env knob (translated to --seed_everything at both stages) or via
# explicit CLI passthrough (last-wins over the env knob):
#   SEED=43 bash scripts/benchmark/tale/run.sh
#   bash scripts/benchmark/tale/run.sh --seed_everything 42

set -euo pipefail

REPO_ROOT="$(pwd)"
source "${REPO_ROOT}/scripts/benchmark/common/stage_lib.sh"
init_run tale

# 开场清理守卫（stage_lib，2026-12-05 家规）：删掉上一轮遗留的 lightning_logs 树，
# 同一 WORK_DIR 里复跑失败阶段时不可能再消费到旧一轮的假 ckpt。只删
# ${WORK_DIR}/output/**/lightning_logs（预处理产物、huffman 森林与 word2vec_* 资产存活），
# 幂等。本家族 evaluation 侧的陈旧树守卫（见 Step 4）保留，双层冗余。
clean_stale_artifacts

STAGES="${STAGES:-preprocess,pretrain,training,evaluation}"

DATASET="${DATASET:-foursquare_nyc}"

# ── SEED env knob ────────────────────────────────────
# 数值校验 fail-fast + [Override] 打点 + SEED_ARGS 组装均由 stage_lib seed_args
# 承担（校验置于所有阶段调用之前，避免重活之后才失败）。
# SEED env knob (unified convention, scripts/benchmark/README.md): translate to
# --seed_everything for both LightningCLI training stages (pretrain + finetune).
# The finetune loads the pretrain embedding, so both steps must get the same
# seed (header note above). The w2v 底座 branch (ns/hs) is asset-layer and stays
# on ASSET_SEED, untouched by this translation. Appended
# before "$@" so explicit CLI overrides keep last-wins precedence. Unset SEED
# leaves the per-config yaml seed_everything in effect.
seed_args

# Ensure output directory exists
mkdir -p "${WORK_DIR}/output/${DATASET}"

# Protocol knobs (all supported datasets are foursquare_*):
#   PRETRAIN_DS_NAME  预训练语料目录名（作者协议语料是 pretrain_train_ds）
#   PRE_LEN           下游预测步数（next-loc 协议预测 1 条签到）
#   EMBED_IMPL        嵌入预训练实现：tale（默认，作者主实验）| ns | hs
#                     （gensim word2vec 基线：sg=1、window=2、10 epoch、lr 1e-3、
#                      min_count=1 全词表、sample=0 关输入降采样、workers=1 确定性；
#                      ns 用 negative=5，hs 关负采样。变体 overlay
#                      configs/finetune_w2v_{ns,hs}.yaml 由 FINETUNE_CONFIG 按
#                      EMBED_IMPL 自动派生（入口级不变量守卫，见下），
#                      输出目录 train_w2v_*）
PRETRAIN_DS_NAME="${PRETRAIN_DS_NAME:-pretrain_train_ds}"
PRE_LEN="${PRE_LEN:-1}"
EMBED_IMPL="${EMBED_IMPL:-tale}"
export PRETRAIN_DS_NAME PRE_LEN EMBED_IMPL

# ── 入口级不变量守卫：EMBED_IMPL × FINETUNE_CONFIG（审计 F-2）────────────────
# EMBED_IMPL=ns|hs 建的是 w2v_${EMBED_IMPL} 底座资产，finetune 必须消费对应的
# configs/finetune_w2v_${EMBED_IMPL}.yaml（其输出目录 train_w2v_${EMBED_IMPL}
# 即下方 evaluation 段 TRAIN_DIR_NAME 的默认值，三段同源）。未显式设置
# FINETUNE_CONFIG 时自动派生该变体 overlay；显式设置且与之冲突（旧全名拼写
# 按 config_layers.sh 剥前缀归一后比较）即 fail-fast——否则 training 会 fit 进
# tale 臂的 train/，evaluation 再去 train_w2v_*/ 取 ckpt：轻则全量 finetune 后
# no-checkpoint 白烧 GPU，重则同 WORK_DIR 原地重跑时静默消费上一轮遗留的
# 假 ckpt 树（错误指标）。
source "${BENCHMARK_DIR}/config_layers.sh"   # 无副作用，仅函数定义
tale_finetune_variant="${FINETUNE_CONFIG:-}"
case "${tale_finetune_variant}" in
    "${DATASET}_"*) tale_finetune_variant="${tale_finetune_variant#"${DATASET}_"}" ;;
esac
if [ "${EMBED_IMPL}" != tale ]; then
    tale_expected_finetune="finetune_w2v_${EMBED_IMPL}.yaml"
    if [ -z "${tale_finetune_variant}" ]; then
        FINETUNE_CONFIG="${tale_expected_finetune}"
        export FINETUNE_CONFIG
        echo "[Override] EMBED_IMPL=${EMBED_IMPL} → FINETUNE_CONFIG=${FINETUNE_CONFIG}"
    elif [ "${tale_finetune_variant}" != "${tale_expected_finetune}" ]; then
        echo "run.sh: EMBED_IMPL=${EMBED_IMPL} builds the w2v_${EMBED_IMPL} asset, but FINETUNE_CONFIG=${FINETUNE_CONFIG} does not consume it (expected ${tale_expected_finetune}) — unset FINETUNE_CONFIG to auto-derive or set it to the matching overlay" >&2
        exit 1
    fi
fi

# 陈旧树守卫的时间基准（见 evaluation 段）：本次行走的起始戳。
RUN_START_STAMP="${WORK_DIR}/.tale_run_start"
: > "${RUN_START_STAMP}"

# ── Step 1: Preprocessing ────────────────────────────────────────────────────
if has_stage "preprocess"; then
stage_start preprocess "Preprocessing"
bash preprocessing.sh --output_folder "${WORK_DIR}/output/${DATASET}"
stage_stop preprocess "Preprocessing"
fi

# ── Step 2: Pretrain ─────────────────────────────────────────────────────────
if has_stage "pretrain"; then
stage_start pretrain "Pretrain (embed_impl=${EMBED_IMPL})"
if [ "${EMBED_IMPL}" = "tale" ]; then
    max_epochs_args "--trainer.max_epochs"
    bash pretrain.sh --run_dir "${WORK_DIR}" ${MAX_EPOCHS_ARGS[@]+"${MAX_EPOCHS_ARGS[@]}"} ${SEED_ARGS[@]+"${SEED_ARGS[@]}"} "$@"
else
    # w2v 底座是跨 seed 复用的数据集资产：恒 ASSET_SEED、不随 SEED 变；
    # 数值校验 fail-fast，禁止静默回退
    [[ "${ASSET_SEED:-42}" =~ ^[0-9]+$ ]] || { echo "ASSET_SEED must be a non-negative integer" >&2; exit 1; }
    # 框架构造 TaleEmbedding 强依赖 forest.npz（即使 w2v 基线不使用它的权重），
    # 而 ns/hs 分支跳过了 TALE pretrain，需要先补建森林
    python scripts/build_huffman.py --output_folder "${WORK_DIR}/output/${DATASET}" \
        --train_ds_name "${PRETRAIN_DS_NAME}"
    # W2V_TRAINER 选择训练器：trajdl（默认，逐行移植作者 w2v.py，SparseAdam 常量
    # lr，±1 std 对照作者基准数值）| gensim（scripts/word2vec.py，与 trajdl 移植版实现有差异）
    W2V_HS=0
    W2V_NEG=5
    [ "${EMBED_IMPL}" = "hs" ] && W2V_HS=1 && W2V_NEG=0
    if [ "${W2V_TRAINER:-trajdl}" = "trajdl" ]; then
        # 种子协议声明：本分支不消费
        # ASSET_SEED，w2v 资产阶段的种子由 configs/base.yaml 的
        # `seed_everything: 42` 钉死——恒 42（跨 seed 固定的资产种子）即协议本身，
        # pins 即协议真源，由 py_tests/benchmark/test_tale_w2v_seed_protocol.py
        # 机器看守；改任一 pin 会先在那里红灯，而不是悄悄移动 5-seed 指标带。
        tale_cell_load "w2v_${EMBED_IMPL}_pretrain.yaml"
        python ../../main.py fit "${CELL_ARGS[@]}" --run_dir "${WORK_DIR}"
    else
        python "${REPO_ROOT}/scripts/word2vec.py" \
            --ds "${WORK_DIR}/output/${DATASET}/${PRETRAIN_DS_NAME}" \
            --output "${WORK_DIR}/output/${DATASET}/word2vec_${EMBED_IMPL}.model" \
            --vector_size 128 --window 2 --epochs 10 --alpha 1e-3 \
            --min_count 1 --sample 0 --sg 1 --hs "${W2V_HS}" --negative "${W2V_NEG}" \
            --min_alpha "${W2V_MIN_ALPHA:-0.0001}" --shrink_windows "${W2V_SHRINK_WINDOWS:-1}" \
            --seed "${ASSET_SEED:-42}" --workers 1
    fi
fi
stage_stop pretrain "Pretrain (embed_impl=${EMBED_IMPL})"
fi

# ── Step 3: Finetune ─────────────────────────────────────────────────────────
if has_stage "training"; then
stage_start training "Finetuning"
TRAIN_EXTRA_ARGS=""
if [ "${EMBED_IMPL}" = "tale" ]; then
    # 挑选器（stage_lib，2026-12-05 家规）：默认 logger 的 version_N 随重跑自增，
    # 按 mtime 取最新一轮；命中多个 version 先向 stderr 打 LOUD 告警。
    PRETRAIN_CKPT_FOLDER="$(pick_latest_ckpt_folder "${WORK_DIR}/output/${DATASET}/pretrain")" || exit 1
    TRAIN_EXTRA_ARGS="--model.pretrained_ckpt_folder ${PRETRAIN_CKPT_FOLDER}"
fi
max_epochs_args "--trainer.max_epochs"
bash train.sh --run_dir "${WORK_DIR}" ${TRAIN_EXTRA_ARGS} ${MAX_EPOCHS_ARGS[@]+"${MAX_EPOCHS_ARGS[@]}"} ${SEED_ARGS[@]+"${SEED_ARGS[@]}"} "$@"
stage_stop training "Finetuning"
fi

# ── Step 4: Evaluate ─────────────────────────────────────────────────────────
if has_stage "evaluation"; then
stage_start evaluation "Evaluation"
# TRAIN_DIR_NAME 选择 finetune 输出目录名（tale 默认 train；作者协议跑批传
# train_author；ns/hs 基线默认 train_w2v_{ns,hs}）。
if [ "${EMBED_IMPL}" = "tale" ]; then
    TRAIN_DIR_NAME="${TRAIN_DIR_NAME:-train}"
else
    TRAIN_DIR_NAME="${TRAIN_DIR_NAME:-train_w2v_${EMBED_IMPL}}"
fi
# 挑选器（stage_lib，2026-12-05 家规）：默认 logger 的 version_N 随重跑自增，按
# mtime 取最新一轮；命中多个 version 先向 stderr 打 LOUD 告警。
TRAIN_CKPT_FOLDER="$(pick_latest_ckpt_folder "${WORK_DIR}/output/${DATASET}/${TRAIN_DIR_NAME}")" || exit 1
DATA_FOLDER="${WORK_DIR}/output/${DATASET}"
# ns/hs 基线的 eval 需要重建 gensim 嵌入层（predictor_embedding=w2v）；嵌入文件
# 是本仓 w2v 底座阶段自产（来源完整），eval.py 的 gensim pickle 读取显式放行
if [ "${EMBED_IMPL}" != "tale" ]; then
    EVAL_EXTRA_ARGS="${EVAL_EXTRA_ARGS:-} --predictor_embedding w2v --word2vec_model_path ${WORK_DIR}/output/${DATASET}/word2vec_${EMBED_IMPL}.model --allow_gensim_pickle"
fi
# ── 陈旧树守卫（审计 F-2）：evaluation 只许消费本次行走产出的 ckpt 目录 ──────
# training 是同走成员时，finetune 收尾后其 ckpt 目录必然存在且非空，且目录
# mtime 晚于本次 run 的起始戳。任一不满足即 loudly 失败——静默吞掉同 WORK_DIR
# 上一轮遗留的假 ckpt 树会产出错误指标，比报错危险得多。开场清理守卫
# （clean_stale_artifacts）已把这类树删在门外，本守卫是消费点的第二层。
if has_stage "training"; then
    if [ ! -d "${TRAIN_CKPT_FOLDER}" ] || [ -z "$(ls -A "${TRAIN_CKPT_FOLDER}" 2>/dev/null)" ]; then
        echo "run.sh: evaluation: no checkpoint under ${TRAIN_CKPT_FOLDER} — the training stage of this walk wrote elsewhere (check EMBED_IMPL / FINETUNE_CONFIG / TRAIN_DIR_NAME) or produced nothing" >&2
        exit 1
    fi
    if [ -z "$(find "${TRAIN_CKPT_FOLDER}" -maxdepth 0 -newer "${RUN_START_STAMP}" 2>/dev/null)" ]; then
        echo "run.sh: evaluation: checkpoint tree ${TRAIN_CKPT_FOLDER} predates this run — stale tree from an earlier walk in the same WORK_DIR, refusing to consume it" >&2
        exit 1
    fi
fi
bash eval.sh --ckpt_folder "${TRAIN_CKPT_FOLDER}" --data_folder "${DATA_FOLDER}" --pre_len "${PRE_LEN}" ${EVAL_EXTRA_ARGS:-}
stage_stop evaluation "Evaluation"
fi

# ── Resource Usage Summary ───────────────────────────────────────────────────
print_peak_resources "preprocess" "Preprocessing"
print_peak_resources "pretrain"   "Pre-training"
print_peak_resources "training"   "Training"
print_peak_resources "evaluation" "Evaluation"
cleanup_monitor

echo ""
# ── Artifact Sync（OUTPUT_DIR 设置时把产物回传到该目录；未设=跳过回传）──────────────
finish_run

echo "=== [tale] Benchmark run completed successfully ==="
echo "Output saved to: ${WORK_DIR}/output/${DATASET}"
