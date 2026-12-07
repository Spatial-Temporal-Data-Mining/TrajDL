#!/usr/bin/env bash
# One-click TrajMamba benchmark (TrajDL side): stage-contract orchestration glue.
# Training runs through LightningCLI (../../main.py fit + configs/*.yaml); the
# library owns every model/data/metric detail, this file only sequences stages.
#
# Steps: preprocessing (idempotent) -> pretrain (teacher CLIP fit + teacher
#        embeds materialization + student MEC distill fit) -> finetune ->
#        test (destination prediction) -> search (optional, pretrain weights).
#
# Stages (resource monitored): preprocess pretrain finetune test search
#   preprocess is an idempotent step (skipped when the columnar stores exist),
#   not a STAGES member; STAGES gates pretrain,finetune,test,search.
#
# Usage (from project root):
#   CITY=chengdu AUTHOR_PROCESSED_DIR=/path/to/processed_data DATA_DIR=/path/out \
#       bash scripts/benchmark/trajmamba/run.sh
#
# Env vars:
#   CITY                  chengdu (default) | xian
#   AUTHOR_PROCESSED_DIR  作者 processed_data 目录（压缩语料 h5 + road_meta npz）
#   DATA_DIR              列式存储/模型输入目录（必填；幂等：已有 Arrow store 则跳过 preprocessing）
#   WORK_DIR              训练产物根目录（default: /tmp/trajmamba_dl，容器本地盘；
#                         ckpt/metrics 在 ${WORK_DIR}/output/${CITY}）
#   OUTPUT_DIR            产物回传目录（设置后 run 结束整体 cp；由容器入口设置，契约见 scripts/benchmark/README.md）
#   STAGES                逗号分隔: pretrain,finetune,test,search（默认 pretrain,finetune,test）
#   SEED                  训练层种子：seed_args 翻译为 --seed_everything 注入全部 fit 阶段
#   MAX_EPOCHS            冒烟参数：覆盖每个 fit 阶段（teacher/student/finetune）的
#                         trainer.max_epochs（student 的 MEC λ-schedule horizon
#                         num_epoch 同步注入，保持等长；finetune 无 MEC，不注入）
#   USE_SMALL_DATASET     冒烟开关（语料替换型）：非空且≠0 时用 small_chengdu 小样本语料
#                         （模型参数沿用 chengdu，CONFIG_CITY=chengdu）
#   CUDNN_DETERMINISTIC   本脚本恒 export 1（精确对齐实验的 cuDNN 确定性开关）
#
# Extra args are forwarded to every LightningCLI fit stage ("$@" last-wins).
# Passthrough must NOT override batch_size/max_epochs without co-overriding the
# MEC horizon (model.init_args.num_iter / model.init_args.num_epoch): num_iter
# is derived here from batch_size=16 and the student lambda-schedule length is
# num_epoch*num_iter, so a bare --data.init_args.batch_size / --trainer.max_epochs
# passthrough silently breaks the schedule. Use the SEED/MAX_EPOCHS env knobs
# (they apply the co-overrides) instead.
# --student-ckpt / --teacher-ckpt are consumed by run.sh itself (weight reuse):
#   --teacher-ckpt <stage-1 Lightning ckpt>  skip the teacher fit, reuse weights
#   --student-ckpt <stage-2 Lightning ckpt>  skip pretrain entirely; finetune /
#                                            search start from these weights
set -euo pipefail

REPO_ROOT="$(pwd)"
source "${REPO_ROOT}/scripts/benchmark/common/stage_lib.sh"
init_run trajmamba

# 开场清理守卫（stage_lib，2026-12-05 家规）：删掉上一轮遗留的 lightning_logs 树，
# 同一 WORK_DIR 里复跑失败阶段时不可能再消费到旧一轮的假 ckpt。只删
# ${WORK_DIR}/output/**/lightning_logs（DATA_DIR 侧的预处理列存与 meta 旁路文件存活），
# 幂等。--teacher-ckpt/--student-ckpt 传入的工作外权重不受影响。
clean_stale_artifacts

export CUDNN_DETERMINISTIC=1

CITY="${CITY:-chengdu}"
if [[ -n "${USE_SMALL_DATASET:-}" && "${USE_SMALL_DATASET}" != "0" && "${CITY}" == "chengdu" ]]; then
    CITY="small_chengdu"
    CONFIG_CITY="chengdu"
fi
CONFIG_CITY="${CONFIG_CITY:-${CITY}}"
if [[ "${CONFIG_CITY}" == "small_chengdu" ]]; then CONFIG_CITY="chengdu"; fi  # 冒烟沿用 chengdu 模型参数（路网为全量 4315）

# ── SEED env knob ────────────────────────────────────
# 数值校验 fail-fast + [Override] 打点 + SEED_ARGS 组装均由 stage_lib seed_args
# 承担（校验置于所有阶段调用之前，避免重活之后才失败）。未设时保持各 yaml 的
# seed_everything 默认；SEED_ARGS 置于 CLI "$@" 之前，显式覆盖 last-wins。
seed_args

DATA_DIR="${DATA_DIR:?DATA_DIR is required}"
STAGES="${STAGES:-pretrain,finetune,test}"

# ── CLI arg split: consume the weight-reuse flags, forward the rest ──────────
cli_args=()
student_ckpt=""
teacher_ckpt=""
while [ $# -gt 0 ]; do
    case "$1" in
        --student-ckpt) student_ckpt="$2"; shift 2 ;;
        --teacher-ckpt) teacher_ckpt="$2"; shift 2 ;;
        --student-ckpt=*) student_ckpt="${1#*=}"; shift ;;
        --teacher-ckpt=*) teacher_ckpt="${1#*=}"; shift ;;
        *) cli_args+=("$1"); shift ;;
    esac
done

# ── Stage-weight guard（纯 shell，先于 preprocessing 与任何 python 调用）─────
# 声明阶段必须有可行的权重来源：test 的 pred_head 权重只由 in-process finetune
# 产生；finetune/search 需要训练过的 student 权重（pretrain 或 --student-ckpt）。
# 否则 STAGES=test 会拿随机初始化权重打分——假效果比崩溃更糟。
_stage_errors=()
IFS=',' read -r -a _declared_stages <<< "${STAGES}"
for _s in "${_declared_stages[@]}"; do
    case ",pretrain,finetune,test,search," in
        *",${_s},"*) ;;
        *) _stage_errors+=("unknown stage '${_s}'; valid stages: pretrain,finetune,test,search") ;;
    esac
done
if has_stage test && ! has_stage finetune; then
    _stage_errors+=("stage 'test' needs the in-process 'finetune' stage — pred_head weights are only produced there (no ckpt flag exists for them)")
fi
if { has_stage finetune || has_stage search; } && ! has_stage pretrain && [ -z "${student_ckpt}" ]; then
    _stage_errors+=("stage 'finetune'/'search' needs trained student weights: include 'pretrain' in STAGES or pass --student-ckpt")
fi
if [ "${#_stage_errors[@]}" -gt 0 ]; then
    printf 'Error: %s\n' "${_stage_errors[@]}" >&2
    exit 1
fi

# ── Preprocessing（幂等，非 STAGES 成员）─────────────────────────────────────
if [[ -f "${DATA_DIR}/train_keep0.arrow" && -f "${DATA_DIR}/road_neighbors.npz" ]]; then
    stage_skipped 1 "Preprocessing (columnar stores present)"
else
    stage_start preprocess "Preprocessing"
    # preprocessing.sh 以仓库根相对路径调用 preprocessing.py → 在子 shell 里回根执行
    (cd "${REPO_ROOT}" && CITY="${CITY}" DATA_DIR="${DATA_DIR}" bash "${BENCHMARK_DIR}/preprocessing.sh")
    stage_stop preprocess "Preprocessing"
fi

# ── Run dir + meta sidecar + num_iter ────────────────────────────────────────
run_dir="${WORK_DIR}/output/${CITY}"
mkdir -p "${run_dir}"
# 每次 run 从空指标起步（partial-STAGES 重跑不残留上一轮的 task 键）
printf '{\n  "metrics": {}\n}\n' > "${run_dir}/metrics.json"
printf '{}\n' > "${run_dir}/stage_time_s.json"
num_trips=$(python -c 'import json, sys
from trajdl.datasets.modules.trajmamba import trajmamba_meta
meta = trajmamba_meta(sys.argv[1])
with open(sys.argv[2], "w") as fp:
    json.dump(meta, fp)
print(meta["num_trips"])' "${DATA_DIR}" "${run_dir}/meta.json")
# MEC λ-schedule 的 it 计数：ceil(num_trips / batch_size)，batch_size=16
# 与 configs/*_student.yaml 的 data/model batch_size 一致（accumulate_grad_batches=1）
num_iter=$(( (num_trips + 16 - 1) / 16 ))

# 逐阶段计时落盘（stage_stop 只 echo elapsed，不导出变量 → 自持 now_sec 包夹）
_stage_time_entries=""
record_stage_time() {
    local phase="$1" t0="$2" elapsed
    elapsed=$(( $(now_sec) - t0 ))
    _stage_time_entries+="\"${phase}\": ${elapsed}, "
    printf '{%s}\n' "${_stage_time_entries%, }" > "${run_dir}/stage_time_s.json"
}

# 取最新一次 fit 的 last.ckpt（lightning_logs/version_N 随重跑递增）。2026-12-05
# 挑选器统一：该形制上收进 stage_lib pick_latest_last_ckpt（命中多个 version_N 时
# 额外向 stderr 打 LOUD 告警）；|| true 保留本家语义——空返回值由下面各阶段的显式
# 守卫负责点名报错，不在挑选器里 exit。
latest_last_ckpt() {
    pick_latest_last_ckpt "$@" || true
}

# ── Stage: pretrain（teacher CLIP fit → embeds 物化 → student MEC fit）───────
pretrain_student_ckpt="${student_ckpt}"
if has_stage pretrain; then
    _t0=$(now_sec)
    stage_start pretrain "Pretrain"
    if [ -n "${student_ckpt}" ]; then
        echo "[trajmamba] pretrain fits skipped (--student-ckpt=${student_ckpt})"
    else
        max_epochs_args "--trainer.max_epochs"
        teacher_last="${teacher_ckpt}"
        if [ -z "${teacher_last}" ]; then
            python ../../main.py fit --config "configs/${CONFIG_CITY}_teacher.yaml" \
                --run_dir "${run_dir}" \
                --data.init_args.data_dir "${DATA_DIR}" \
                --model.init_args.road_embed_path "${DATA_DIR}/road_embed.npy" \
                --model.init_args.poi_embed_path "${DATA_DIR}/poi_embed.npy" \
                --model.init_args.poi_coors_path "${DATA_DIR}/poi_coors.npy" \
                --model.init_args.road_neighbors_path "${DATA_DIR}/road_neighbors.npz" \
                --trainer.default_root_dir "${run_dir}/teacher" \
                ${SEED_ARGS[@]+"${SEED_ARGS[@]}"} ${MAX_EPOCHS_ARGS[@]+"${MAX_EPOCHS_ARGS[@]}"} \
                ${cli_args[@]+"${cli_args[@]}"}
            teacher_last="$(latest_last_ckpt "${run_dir}/teacher")"
            if [ -z "${teacher_last}" ]; then
                echo "Error: teacher fit produced no last.ckpt under ${run_dir}/teacher/lightning_logs/version_*/checkpoints/" >&2
                exit 1
            fi
        fi
        python scripts/materialize.py --teacher-ckpt "${teacher_last}" \
            --data-dir "${DATA_DIR}" --batch-size 16 --out "${run_dir}/teacher_embeds.pt"
        # MAX_EPOCHS 冒烟时 MEC λ-schedule horizon 必须等于 trainer.max_epochs
        _student_epoch_args=()
        if [ -n "${MAX_EPOCHS:-}" ]; then
            _student_epoch_args=(--model.init_args.num_epoch "${MAX_EPOCHS}")
        fi
        python ../../main.py fit --config "configs/${CONFIG_CITY}_student.yaml" \
            --run_dir "${run_dir}" \
            --data.init_args.data_dir "${DATA_DIR}" \
            --data.init_args.teacher_embeds_path "${run_dir}/teacher_embeds.pt" \
            --model.init_args.teacher_ckpt_path "${teacher_last}" \
            --model.init_args.num_iter "${num_iter}" \
            --trainer.default_root_dir "${run_dir}/student" \
            ${SEED_ARGS[@]+"${SEED_ARGS[@]}"} ${MAX_EPOCHS_ARGS[@]+"${MAX_EPOCHS_ARGS[@]}"} \
            ${_student_epoch_args[@]+"${_student_epoch_args[@]}"} ${cli_args[@]+"${cli_args[@]}"}
        pretrain_student_ckpt="$(latest_last_ckpt "${run_dir}/student")"
        if [ -z "${pretrain_student_ckpt}" ]; then
            echo "Error: student fit produced no last.ckpt under ${run_dir}/student/lightning_logs/version_*/checkpoints/" >&2
            exit 1
        fi
    fi
    stage_stop pretrain "Pretrain"
    record_stage_time pretrain "${_t0}"
fi

# ── Stage: finetune（destination head，val_acc1 早停 + best ckpt）────────────
if has_stage finetune; then
    _t0=$(now_sec)
    stage_start finetune "Finetune"
    # MAX_EPOCHS 按 fit 阶段逐个注入；finetune 无 MEC schedule，
    # 只注入 trainer.max_epochs，不 co-override num_epoch（student 专属）。
    # 此处重新组装，保证 STAGES=finetune --student-ckpt（跳过 pretrain）时同样生效。
    max_epochs_args "--trainer.max_epochs"
    python ../../main.py fit --config "configs/${CONFIG_CITY}_finetune.yaml" \
        --run_dir "${run_dir}" \
        --data.init_args.data_dir "${DATA_DIR}" \
        --model.init_args.pretrained_ckpt_path "${pretrain_student_ckpt}" \
        --trainer.default_root_dir "${run_dir}/finetune" \
        ${SEED_ARGS[@]+"${SEED_ARGS[@]}"} ${MAX_EPOCHS_ARGS[@]+"${MAX_EPOCHS_ARGS[@]}"} \
        ${cli_args[@]+"${cli_args[@]}"}
    stage_stop finetune "Finetune"
    record_stage_time finetune "${_t0}"
fi

# ── Stage: test（destination prediction，finetune best ckpt）─────────────────
if has_stage test; then
    _t0=$(now_sec)
    stage_start test "Test (destination prediction)"
    python scripts/eval.py --task destination --ckpt "${run_dir}/finetune" \
        --data-dir "${DATA_DIR}" --run-dir "${run_dir}"
    stage_stop test "Test (destination prediction)"
    record_stage_time test "${_t0}"
fi

# ── Stage: search（作者协议固定用 PRETRAIN 权重，不吃 finetune 结果）─────────
if has_stage search; then
    _t0=$(now_sec)
    stage_start search "Search (similar trajectories)"
    python scripts/eval.py --task search --ckpt "${pretrain_student_ckpt}" \
        --data-dir "${DATA_DIR}" --run-dir "${run_dir}" \
        --num-target "${NUM_TARGET:-1000}" --num-negative "${NUM_NEGATIVE:-5000}" \
        --same-OD-thres "${SAME_OD_THRES:-50}"
    stage_stop search "Search (similar trajectories)"
    record_stage_time search "${_t0}"
fi

# ── Final aggregation: metrics.json + stage_time_s.json → 统一 stdout JSON ───
python - "${run_dir}" "${CITY}" <<'PYEOF'
import json
import sys
from pathlib import Path

run_dir, city = Path(sys.argv[1]), sys.argv[2]
doc = json.loads((run_dir / "metrics.json").read_text())
times = json.loads((run_dir / "stage_time_s.json").read_text())
doc["stage_time_s"] = times
(run_dir / "metrics.json").write_text(json.dumps(doc, indent=2) + "\n")
print(json.dumps({"city": city, "metrics": doc["metrics"], "stage_time_s": times}, indent=2))
PYEOF
echo "=== [trajmamba] metrics saved to ${run_dir}/metrics.json"

# ── Resource Usage Summary ───────────────────────────────────────────────────
print_peak_resources "preprocess" "Preprocessing"
print_peak_resources "pretrain"   "Pretrain"
print_peak_resources "finetune"   "Finetune"
print_peak_resources "test"       "Test"
print_peak_resources "search"     "Search"
cleanup_monitor

# ── Artifact Sync（OUTPUT_DIR 设置时把产物回传到该目录；未设=跳过回传）──────────────
finish_run

echo ""
echo "=== [trajmamba] Benchmark run completed successfully ==="
echo "Output saved to: ${run_dir}"