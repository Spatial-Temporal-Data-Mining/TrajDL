#!/usr/bin/env bash
# scripts/benchmark/common/monitor.sh — Shared resource monitoring functions for TrajDL benchmarks.
#
# Adapted from the utils/monitor.sh reference copy maintained in this project's contributor layer.
# Provides lightweight background sampling of CPU, memory, and GPU usage
# during benchmark phases (preprocessing, training, evaluation, etc.).
#
# Usage: source this file in any algorithm's run.sh, then call the functions.
#
#   REPO_ROOT="$(pwd)"
#   source "${REPO_ROOT}/scripts/benchmark/common/monitor.sh"
#
#   start_monitor "preprocess"
#   <do preprocessing>
#   stop_monitor
#
#   start_monitor "training"
#   <do training>
#   stop_monitor
#
#   print_peak_resources "preprocess" "Preprocessing"
#   print_peak_resources "training"   "Training"
#   cleanup_monitor
#
# Functions provided:
#   now_sec                                  — echo seconds since epoch
#   start_monitor <phase_name>               — start background sampler
#   stop_monitor                             — stop background sampler
#   print_peak_resources <phase> <label>     — print peak CPU/Mem/GPU for a phase
#   cleanup_monitor                          — remove temp log file
#
# Output keywords (grep-friendly). Peak values are absolute-first so that
# numbers stay comparable across containers with different resource quotas
# (percentages are kept only as a parenthetical for the live console):
#   max_cpu_usage:          Peak CPU usage, cores / vCPU quota (e.g. 0.47/8 core)
#   max_memory_usage:       Peak memory usage, GB / memory quota (e.g. 6.7/32 GB)
#   max_gpu_usage:          Peak GPU compute utilization (% of the card itself)
#   max_gpu_memory_usage:   Peak GPU memory, used/total MiB

# Idempotent re-source guard: stage_lib's init_run already sources this file;
# families that keep an explicit source line (trajmamba: BC-11 literal arm,
# no stage_start/stop by design) would otherwise mktemp a second orphan log.
if [[ -n "${_MONITOR_LIB_SOURCED:-}" ]]; then
    return 0
fi
_MONITOR_LIB_SOURCED=1

set -euo pipefail

# Core-dump guard: a DataLoader worker killed by SIGBUS (e.g. /dev/shm
# exhaustion) or SIGSEGV otherwise writes a full process core into the
# current working directory — inside the repo for benchmark runs (observed:
# 11 x 14 GiB core files after a single shm crash). Disable core dumps for
# this shell and every child process.
ulimit -c 0 2>/dev/null || true

MONITOR_LOG=$(mktemp /tmp/trajdl_resource_monitor.XXXXXX)
_monitor_pid=""

# 兜底：set -e 在 start/stop_monitor 之间终止脚本时，后台采样器会成为孤儿
# 并持有 stdout 管道写端，令 `... | tee` 永远等不到 EOF——外部调度容器因此挂成
# 僵尸（实测两个 V100 pod 各被占 5 小时）。EXIT 时杀掉当前采样器，并删除
# MONITOR_LOG 临时文件（正常路径 cleanup_monitor 已删，rm -f 幂等；阶段中途
# 死亡时不再泄漏 /tmp/trajdl_resource_monitor.*）。
_cleanup_monitor_on_exit() {
    if [[ -n "${_monitor_pid}" ]] && kill -0 "${_monitor_pid}" 2>/dev/null; then
        kill "${_monitor_pid}" 2>/dev/null || true
    fi
    if [[ -n "${MONITOR_LOG:-}" ]]; then
        rm -f "${MONITOR_LOG}" 2>/dev/null || true
    fi
}
trap _cleanup_monitor_on_exit EXIT

now_sec() {
    date +%s
}

start_monitor() {
    local phase_name="$1"
    local ncpu
    ncpu=$(nproc 2>/dev/null || echo 0)
    (
        echo "phase: ${phase_name}" >> "${MONITOR_LOG}"
        while true; do
            ts=$(date +%s)
            # GPU utilization & memory (if nvidia-smi is available)
            if command -v nvidia-smi &>/dev/null; then
                gpu_line=$(nvidia-smi --query-gpu=utilization.gpu,memory.used,memory.total --format=csv,noheader,nounits 2>/dev/null || echo "0, 0, 0")
            else
                gpu_line="0, 0, 0"
            fi
            # CPU: use top for a 1-second snapshot (percent of the container's cores)
            cpu_pct=$(top -bn1 2>/dev/null | grep "Cpu(s)" | awk '{print $2}' || echo "0")
            # Memory from /proc/meminfo (kB)
            mem_total=$(awk '/^MemTotal:/{print $2}' /proc/meminfo 2>/dev/null || echo "0")
            mem_avail=$(awk '/^MemAvailable:/{print $2}' /proc/meminfo 2>/dev/null || echo "0")
            mem_used=$((mem_total - mem_avail))
            if [ "${mem_total}" -gt 0 ] 2>/dev/null; then
                mem_pct=$((mem_used * 100 / mem_total))
            else
                mem_pct=0
            fi
            echo "${ts} ${phase_name} cpu=${cpu_pct} ncpu=${ncpu} mem_pct=${mem_pct} mem_used_kb=${mem_used} mem_total_kb=${mem_total} gpu=${gpu_line}" >> "${MONITOR_LOG}"
            sleep 5
        done
    ) &
    _monitor_pid=$!
}

stop_monitor() {
    if [[ -n "${_monitor_pid}" ]] && kill -0 "${_monitor_pid}" 2>/dev/null; then
        kill "${_monitor_pid}" 2>/dev/null || true
        wait "${_monitor_pid}" 2>/dev/null || true
    fi
    _monitor_pid=""
}

# Print peak resource usage for a given phase from the monitor log.
print_peak_resources() {
    local phase_name="$1"
    local phase_label="$2"
    echo ""
    echo "===== Resource Usage: ${phase_label} ====="
    local lines
    lines=$(grep " ${phase_name} " "${MONITOR_LOG}" 2>/dev/null || true)
    if [[ -z "${lines}" ]]; then
        echo "  (no samples collected)"
        return
    fi
    # Use a leading-space anchor when extracting fields: ' cpu=' must not
    # match the 'ncpu=' field on the same lines.
    # `|| true`: with long phases (>~4KB of matches) `head -1` exits early
    # and grep dies with SIGPIPE(141); under `set -o pipefail` that would
    # abort the whole run.sh right here (observed on IST pretrain).
    local ncpu
    ncpu=$(echo "${lines}" | grep -o ' ncpu=[^ ]*' | head -1 | cut -d= -f2 || true)
    if [[ -z "${ncpu}" || "${ncpu}" -eq 0 ]] 2>/dev/null; then
        ncpu=$(nproc 2>/dev/null || echo 1)
    fi
    local peak_cpu_pct
    peak_cpu_pct=$(echo "${lines}" | grep -o ' cpu=[^ ]*' | cut -d= -f2 | sort -n | tail -1)
    local peak_cpu_core
    peak_cpu_core=$(awk -v p="${peak_cpu_pct}" -v n="${ncpu}" 'BEGIN{printf "%.2f", p * n / 100}')
    local peak_mem_pct
    peak_mem_pct=$(echo "${lines}" | grep -o ' mem_pct=[^ ]*' | cut -d= -f2 | sort -n | tail -1)
    local peak_mem_kb
    peak_mem_kb=$(echo "${lines}" | grep -o ' mem_used_kb=[^ ]*' | cut -d= -f2 | sort -n | tail -1)
    local mem_total_kb
    mem_total_kb=$(echo "${lines}" | grep -o ' mem_total_kb=[^ ]*' | head -1 | cut -d= -f2 || true)
    local peak_mem_gb
    peak_mem_gb=$(awk -v kb="${peak_mem_kb}" 'BEGIN{printf "%.1f", kb / 1048576}')
    local mem_total_gb
    mem_total_gb=$(awk -v kb="${mem_total_kb}" 'BEGIN{printf "%.1f", kb / 1048576}')
    local peak_gpu
    peak_gpu=$(echo "${lines}" | sed 's/.*gpu=\([^,]*\).*/\1/' | tr -d ' ' | sort -n | tail -1)
    local peak_gpu_mem_used
    peak_gpu_mem_used=$(echo "${lines}" | sed 's/.*gpu=[^,]*, *\([^,]*\).*/\1/' | tr -d ' ' | sort -n | tail -1)
    local gpu_mem_total
    gpu_mem_total=$(echo "${lines}" | sed 's/.*gpu=[^,]*, *[^,]*, *\([^ ]*\).*/\1/' | tr -d ' ' | sort -n | tail -1)
    local peak_gpu_mem_pct=0
    if [[ "${gpu_mem_total}" -gt 0 ]] 2>/dev/null; then
        peak_gpu_mem_pct=$((peak_gpu_mem_used * 100 / gpu_mem_total))
    fi
    echo "  max_cpu_usage: ${peak_cpu_core}/${ncpu} core (${peak_cpu_pct}%)"
    echo "  max_memory_usage: ${peak_mem_gb}/${mem_total_gb} GB (${peak_mem_pct}%)"
    echo "  max_gpu_usage: ${peak_gpu}%"
    echo "  max_gpu_memory_usage: ${peak_gpu_mem_used}/${gpu_mem_total} MiB (${peak_gpu_mem_pct}%)"
}

cleanup_monitor() {
    rm -f "${MONITOR_LOG}"
}
