#!/usr/bin/env bash
# scripts/benchmark/common/stage_lib.sh — run-lifecycle helpers shared by all
# scripts/benchmark/<algo>/run.sh (WS3 stage-library work).
#
# Usage (the three-line header idiom in every run.sh; BC-9/BC-12 stay intact —
# `set -euo pipefail` remains owned by each run.sh, this file has ZERO side
# effects when sourced, it only defines functions):
#
#   REPO_ROOT="$(pwd)"
#   source "${REPO_ROOT}/scripts/benchmark/common/stage_lib.sh"
#   init_run t2vec            # family = the lowercase benchmark directory name
#
# Functions provided:
#   init_run <family>                 — validate family, set ALGO/BENCHMARK_DIR/
#                                       WORK_DIR (default /tmp/<algo>_dl) + mkdir,
#                                       source common/monitor.sh, cd into the
#                                       benchmark dir, print the welcome banner,
#                                       reset the stage counter
#   has_stage <name>                  — byte-identical to the 13 hand-copied defs
#   stage_start <phase> "<Label>"     — echo "" + "=== [algo] Step N/M: Label ==="
#                                       + start_monitor <phase> + timer start
#                                       (M lazily counted from the *current*
#                                       $STAGES commas — families set their
#                                       STAGES default after init_run)
#   stage_stop <phase> "<Label>"      — stop_monitor + print_peak_resources +
#                                       one elapsed-time line
#   stage_skipped <N> "<Label>"       — "(skipped)" banner variant; syncs the
#                                       stage counter to N, touches nothing else
#   finish_run                        — OUTPUT_DIR tri-state sentinel contract
#                                       (the sole authority is the section
#                                       "OUTPUT_DIR 哨兵契约" in
#                                       scripts/benchmark/README.md): unset =
#                                       skip sync (silent no-op); set = banner +
#                                       mkdir + cp -r (NO `|| true` — copy
#                                       errors surface); empty = illegal state,
#                                       fail-fast resolved in the container
#                                       wrapper layer before run.sh runs, so it
#                                       never reaches finish_run.
#   seed_args [EXTRA_DOTLIST...]      — writes global array SEED_ARGS (never
#                                       stdout-captured): unset SEED -> empty +
#                                       silent; non-negative int -> prints
#                                       "[Override] SEED=<n>" and sets
#                                       ( --seed_everything <n> [EXTRA...] );
#                                       invalid SEED -> stderr + return 1
#   max_epochs_args "<flag>"          — writes global array MAX_EPOCHS_ARGS to
#                                       ( <flag> <n> ) when MAX_EPOCHS is set,
#                                       empty + silent otherwise
#   small_dataset_args "<flag>"       — writes global array SMALL_DATASET_ARGS
#                                       to ( <flag> <n> ) when USE_SMALL_DATASET
#                                       is a positive int (prints "[Override]
#                                       USE_SMALL_DATASET=<n>"); unset/empty ->
#                                       empty + silent; invalid -> stderr +
#                                       exit 1 (fail-fast, see below)
#   clean_stale_artifacts [ROOT]      — startup clean guard (run.sh opens with
#                                       it): delete the PREVIOUS walk's
#                                       <ROOT>/output/**/lightning_logs trees.
#                                       ROOT defaults to WORK_DIR. Refuses (rc 1,
#                                       stderr) when ROOT is unset/empty, not
#                                       absolute, or the filesystem root. Idem-
#                                       potent: no trees -> zero deletions.
#   pick_latest_ckpt_folder <PARENT>  — newest <PARENT>/lightning_logs/version_N/
#                                       checkpoints/ by mtime (with trailing
#                                       slash, the --ckpt_folder form); LOUD
#                                       stderr warning when >1 version matched;
#                                       rc 1 + stderr when none exists
#   pick_latest_last_ckpt <PARENT>    — same newest-version picking, echoes the
#                                       version's checkpoints/last.ckpt (rc 1 when
#                                       no such file)
#
# The [Override]/fail-fast strings are copied verbatim from the current run.sh
# files (e.g. t2vec/run.sh:37-50); test_seed_env_translation.py pins them and
# must stay green across the migration.

# Directory of this file (resolved via BASH_SOURCE, no caller-variable dependency)
# — used only to locate monitor.sh from within init_run.
_STAGE_LIB_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"

init_run() {
    local family="${1:-}"
    if [ -z "${family}" ]; then
        echo "Error: init_run requires a benchmark family name" >&2
        return 1
    fi
    if [ -z "${REPO_ROOT:-}" ] || [ ! -d "${REPO_ROOT}/scripts/benchmark/${family}" ]; then
        echo "Error: unknown benchmark family '${family}' (no scripts/benchmark/${family} under REPO_ROOT='${REPO_ROOT:-}'*)" >&2
        return 1
    fi
    ALGO="${family}"
    BENCHMARK_DIR="${REPO_ROOT}/scripts/benchmark/${ALGO}"
    WORK_DIR="${WORK_DIR:-/tmp/${ALGO}_dl}"
    mkdir -p "${WORK_DIR}"
    _STAGE_CUR=0
    # Load shared resource-monitor functions. Sourced here (not at library-source
    # time) to preserve the exact moment monitor.sh became active in today's
    # run.sh files — top of the script, before cd into the benchmark dir.
    # shellcheck source=./monitor.sh
    source "${_STAGE_LIB_DIR}/monitor.sh"
    echo "=== [${ALGO}] Starting benchmark run ==="
    echo "Working directory: ${BENCHMARK_DIR}"
    echo "Run directory: ${WORK_DIR}"
    cd "${BENCHMARK_DIR}"
}

# Byte-identical to the definition shared by 13 of the 14 current run.sh files
# (e.g. t2vec/run.sh:31). Comma-wrapping keeps 'train' from matching 'training'.
has_stage() { [[ ",${STAGES}," == *",${1},"* ]]; }

stage_start() {
    local phase="$1"
    local label="$2"
    # Lazy stage total: count commas in the caller's *current* STAGES. Snapshot
    # at init_run time would race each family's `STAGES="${STAGES:-...}"`
    # default line, which runs after init_run.
    local _csv="${STAGES:-}"
    local _commas="${_csv//[!,]/}"
    local _total=$(( ${#_commas} + 1 ))
    _STAGE_CUR=$(( _STAGE_CUR + 1 ))
    # A stage_skipped call pins the counter past the selected-stage total
    # (partial STAGES + skip branch); clamp so the banner never prints Step 2/1.
    (( _total < _STAGE_CUR )) && _total=${_STAGE_CUR}
    echo ""
    echo "=== [${ALGO}] Step ${_STAGE_CUR}/${_total}: ${label} ==="
    start_monitor "${phase}"
    _STAGE_T0=$(now_sec)
}

stage_stop() {
    local phase="$1"
    local label="$2"
    stop_monitor
    print_peak_resources "${phase}" "${label}"
    local _now _elapsed
    _now=$(now_sec)
    _elapsed=$(( _now - ${_STAGE_T0:-$_now} ))
    echo "  [${ALGO}] ${label} elapsed: ${_elapsed}s"
}

stage_skipped() {
    local n="$1"
    local label="$2"
    local _csv="${STAGES:-}"
    local _commas="${_csv//[!,]/}"
    local _total=$(( ${#_commas} + 1 ))
    # Skip banners consume their step number (the unite/transfertraj pattern:
    # the skipped branch replaces stage_start for the same N), so sync the counter.
    _STAGE_CUR="${n}"
    # Same clamp as stage_start: an explicit N beyond the selected-stage total
    # must never print an absurd Step 3/2.
    (( _total < n )) && _total=${n}
    echo "=== [${ALGO}] Step ${n}/${_total}: ${label} (skipped) ==="
}

finish_run() {
    # Standard guard template (12 families' tail block, e.g. t2vec/run.sh:112-116).
    # The cp deliberately has NO `|| true`: artifact-sync failures must abort the run.
    if [[ -n "${OUTPUT_DIR:-}" ]]; then
        echo "=== [${ALGO}] Syncing artifacts to ${OUTPUT_DIR} ==="
        mkdir -p "${OUTPUT_DIR}/output"
        cp -r "${WORK_DIR}/output/." "${OUTPUT_DIR}/output/"
    fi
}

seed_args() {
    # Writes the global SEED_ARGS array directly — never via stdout capture: the
    # "[Override]" line below goes to stdout and would otherwise pollute a
    # `SEED_ARGS=( $(seed_args) )` command substitution (argv corruption).
    SEED_ARGS=()
    if [ -z "${SEED:-}" ]; then
        return 0
    fi
    # 数值校验 fail-fast（逐字同各家 run.sh，先于任何 python 启动）：SEED 必须是
    # 十进制非负整数，非法值立即退出，禁止静默回退默认值（等价断链）。
    if [[ ! "${SEED}" =~ ^[0-9]+$ ]]; then
        echo "Error: SEED must be a non-negative integer, got '${SEED}'" >&2
        return 1
    fi
    echo "[Override] SEED=${SEED}"
    SEED_ARGS=(--seed_everything "${SEED}" "$@")
}

max_epochs_args() {
    # Same array-writing discipline as seed_args; mirrors the current
    # `if [ -n "${MAX_EPOCHS:-}" ]; then ...; fi` guard (no numeric validation
    # in the existing scripts — the value forwards straight to the CLI).
    local flag="$1"
    MAX_EPOCHS_ARGS=()
    if [ -n "${MAX_EPOCHS:-}" ]; then
        MAX_EPOCHS_ARGS=("${flag}" "${MAX_EPOCHS}")
    fi
}

small_dataset_args() {
    # Same array-writing discipline as seed_args — writes the global
    # SMALL_DATASET_ARGS directly, NEVER via stdout capture: the "[Override]"
    # line below goes to stdout and would otherwise pollute a
    # `SMALL_DATASET_ARGS=( $(small_dataset_args ...) )` command substitution
    # (argv corruption).  Callers expand bare: "${SMALL_DATASET_ARGS[@]}".
    local flag="$1"
    SMALL_DATASET_ARGS=()
    # 未设或空串 = 正式路径零行为变化（冒烟参数家规：空数组、零输出）
    if [ -z "${USE_SMALL_DATASET:-}" ]; then
        return 0
    fi
    # 数值校验 fail-fast（先于任何 python 启动）：USE_SMALL_DATASET
    # 必须是十进制正整数，非法值立即退出——exit 直接终止 run.sh，与 seed_args 的
    # 守卫在 set -euo pipefail 下 kill 语义等效，禁止非法值静默全量跑完。
    if [[ ! "${USE_SMALL_DATASET}" =~ ^[1-9][0-9]*$ ]]; then
        echo "USE_SMALL_DATASET must be a positive integer: '${USE_SMALL_DATASET}'" >&2
        exit 1
    fi
    echo "[Override] USE_SMALL_DATASET=${USE_SMALL_DATASET}"
    SMALL_DATASET_ARGS=("${flag}" "${USE_SMALL_DATASET}")
}

# ── 挑选器（latest-version picking）与开场清理守卫 ────────────────────────────
# 家规（2026-12-05）「挑选器统一 + 清理守卫」，依据「产物目录布局确定性」条。
# 事实基线：yaml 级 logger 显式化已撤销（2026-12-05 契约对齐现实），
# 家规 = 默认 TensorBoardLogger，于是产物
# 恒落 <default_root_dir>/lightning_logs/version_N，N 每次 fit 自增。任何写死
# version_0 的挑选器在同一 WORK_DIR 复跑失败阶段时，会静默消费上一轮遗留的假树并
# 产出错误指标——比报错危险得多（tale/run.sh 陈旧树守卫的同款判据）。家规两条：
#   1. 取产物只走本文件的挑选器：按 mtime 取最新 version_N（trajmamba 的
#      ``ls -t .../version_*/checkpoints/last.ckpt | head -1`` 先例形制）；命中多个
#      version 时先向 stderr 打 LOUD 告警（在场目录 + 实际选中项），告警不致命。
#   2. run.sh 开场调用 clean_stale_artifacts 清掉上一轮的 logger 树（幂等）。

# 内部件：echo <parent>/lightning_logs 下 mtime 最新的 version_N 目录（不带尾斜杠）。
# 命中多个 → stderr 告警（非致命）；一个都没有 → rc 1 且零 stdout，由调用方定措辞。
_latest_version_dir() {
    local parent="${1:-}"
    if [ -z "${parent}" ]; then
        echo "pick ckpt: missing the parent directory argument (the directory whose lightning_logs/ holds the runs)" >&2
        return 1
    fi
    local runs newest count
    # stat -c 一行一个「mtime 目录」（空格分列；目录名里的空格由 cut -d ' ' -f 2- 整段保留）。
    # sort 主序 = 第 1 列 mtime 倒序（家规：取最新一轮，即 trajmamba 的 ls -t 先例形制）；
    # 次序 = 路径的 version 序倒序（-V）——NAS 上秒级时间戳会让相邻两次 fit 撞进同一秒，
    # 纯 mtime 撞平时会退化成字典序把 version_0 当成最新，编号最大才是最后一次 fit。
    runs="$(stat -c '%Y %n' "${parent}"/lightning_logs/version_*/ 2>/dev/null |
        LC_ALL=C sort -k1,1nr -k2,2rV |
        cut -d ' ' -f 2- |
        sed -e 's#/$##' || true)"
    if [ -z "${runs}" ]; then
        return 1
    fi
    newest="$(printf '%s\n' "${runs}" | head -1)"
    count="$(printf '%s\n' "${runs}" | wc -l)"
    if [ "${count}" -gt 1 ]; then
        {
            echo "WARNING [${ALGO:-benchmark}]: ${count} Lightning logger runs under ${parent}/lightning_logs (a re-run in an existing WORK_DIR adds version_N; the startup clean guard would have removed them):"
            printf '%s\n' "${runs}" | sed -e 's#^#    #'
            echo "WARNING [${ALGO:-benchmark}]: picking the newest run (mtime, then version_N): ${newest}"
        } >&2
    fi
    printf '%s\n' "${newest}"
}

# 目录形态的挑选器：echo <parent>/lightning_logs/version_N/checkpoints/（尾斜杠），
# 即各家 --ckpt_folder / --model.*_ckpt_folder 的取值形态。无产物时 rc 1 + 逐字
# stderr（点名的路径就是它扫过的那个前缀，绝不回退到某个具体的 version_0）。
pick_latest_ckpt_folder() {
    local parent="${1:-}"
    local version_dir
    if ! version_dir="$(_latest_version_dir "${parent}")"; then
        echo "Error: no Lightning logger run (lightning_logs/version_*/) under ${parent:-<empty>} — the stage that trains this folder produced nothing in this walk, or its artifacts were removed by the startup clean guard. Include that stage in STAGES, or copy the artifacts you want to reuse into this path before re-running." >&2
        return 1
    fi
    printf '%s/checkpoints/\n' "${version_dir}"
}

# 文件形态的挑选器：echo 最新 version_N 的 checkpoints/last.ckpt。语义与 trajmamba
# 原有 latest_last_ckpt 一致（mtime 最新），额外收益：多 version 时同样出告警，且
# 不再越过"最新的 version_N 没有 last.ckpt"去静默取更旧一轮的权重（该情形 rc 1）。
pick_latest_last_ckpt() {
    local parent="${1:-}"
    local version_dir
    if ! version_dir="$(_latest_version_dir "${parent}")"; then
        return 1
    fi
    local last="${version_dir}/checkpoints/last.ckpt"
    if [ ! -f "${last}" ]; then
        echo "Error: the newest Lightning logger run (${version_dir}) has no checkpoints/last.ckpt — refusing to fall back to an older run's weights (that would silently evaluate a stale checkpoint)." >&2
        return 1
    fi
    printf '%s\n' "${last}"
}

# 开场清理守卫：删掉上一轮遗留的 Lightning logger 树。ROOT = 产物根（默认 WORK_DIR；
# trajcl 家族产物根是 RUN_DIR，调用处显式传入）。三条硬约束：
#   1. 删除面钉死在 <ROOT>/output/**/lightning_logs —— 预处理产物、tokenizer、
#      跨 seed 复用的 w2v/node2vec 资产、数据 staging 一律不碰（blue 的清理块把
#      删除面钉在 WORK_DIR 内，同款纪律，此处再收一层到 logger 子树）；
#   2. ROOT 未设/空串/非绝对路径/文件系统根 → 拒绝执行（rc 1 + stderr），rm 一行
#      都不跑；
#   3. 幂等：没有 logger 树在场就是零删除，重复调用无害（"Output saved to" 之类
#      的尾屏不受影响）。
clean_stale_artifacts() {
    local root="${1:-${WORK_DIR:-}}"
    if [ -z "${root}" ]; then
        echo "Error: clean_stale_artifacts refuses to run: the artifact root (WORK_DIR) is unset or empty" >&2
        return 1
    fi
    # 相对路径先拒（归一化之前）：run.sh 会 cd 进算法目录，相对根的落点随 cwd 漂移，
    # 契约上就不合法——不能靠 readlink -m 拿当前 cwd 把它"解释"成某个绝对路径再放行。
    case "${root}" in
        /*) ;;
        *)
            echo "Error: clean_stale_artifacts refuses to run: the artifact root must be an absolute path, got '${root}'" >&2
            return 1
            ;;
    esac
    # 归一化：readlink -m 吃掉 .. 与多余斜杠（路径不存在也能算），挡住 '//'、'/.'、
    # '/x/../..' 这类"拼写上是绝对路径、解析后却是文件系统根"的逃逸形态。
    local abs=""
    if command -v readlink >/dev/null 2>&1; then
        abs="$(readlink -m -- "${root}" 2>/dev/null || true)"
    fi
    if [ -n "${abs}" ]; then
        root="${abs}"
    fi
    local trimmed="${root%/}"
    if [ -z "${trimmed}" ]; then
        echo "Error: clean_stale_artifacts refuses to run: the artifact root is the filesystem root ('${root}')" >&2
        return 1
    fi
    local out="${trimmed}/output"
    if [ ! -d "${out}" ]; then
        return 0
    fi
    local removed=0 dir
    while IFS= read -r dir; do
        [ -n "${dir}" ] || continue
        rm -rf -- "${dir}"
        removed=$(( removed + 1 ))
        echo "[${ALGO:-benchmark}] Clean guard: removed stale logger tree ${dir}"
    done < <(find "${out}" -maxdepth 8 -type d -name lightning_logs -prune || true)
    if [ "${removed}" -gt 0 ]; then
        echo "[${ALGO:-benchmark}] Clean guard: ${removed} stale logger tree(s) removed under ${out} (idempotent: only */lightning_logs is ever deleted; data, tokenizer and shared embedding assets survive, re-running the clean is harmless)"
    fi
    return 0
}
