#!/usr/bin/env bash
# CTLE cell 配置组装的单一真源（base+overlay 分层配置）。
#
# 10 个 cell（DATASET × stage）的 LightningCLI 参数由本文件唯一决定：
#
#   ctle_cell_args <stage>.yaml
#     → NUL 分隔打印：--config base + --config stage + --config city
#       + shell CLI 双轴参数（--trainer.default_root_dir，取值同时依赖
#       DATASET 与 stage，jsonargparse 无值插值，故只能走 CLI）。
#
# 层语义（组装顺序 base → stage → city，受 jsonargparse subclass spec 约束）：
#   configs/base.yaml                  家族常量（seed_everything: 42 在此）
#   configs/<stage>.yaml               stage 超参 + data class_path（pretrain | finetune）
#   configs/city_${DATASET}_<stage>.yaml 该城市该 stage 随城市变化的路径 token
#
# 等价锁：py_tests/benchmark/test_tale_ctle_overlay_equivalence.py 直接 source
# 本文件逐 cell 比对 golden（改造前 10 份整抄配置的解析后有效配置）。
# 调用方约定 cwd 为 scripts/benchmark/ctle/（与 ../../main.py 契约一致）。
#
# 调用方一律用 ctle_cell_load（而非 mapfile < <(ctle_cell_args …)）：后者的
# 进程替换退出码不会传回父 shell，失败会留下空数组并继续启动 python
# （fail-open）；ctle_cell_load 以临时文件实装退出码，失败即非零返回。

ctle_cell_args() {
    local stage="${1:?usage: ctle_cell_args <stage>.yaml}"
    local ds="${DATASET:?ctle_cell_args requires DATASET env}"
    local dir
    case "${stage}" in
        pretrain.yaml) dir=pretrain ;;
        finetune.yaml) dir=train ;;
        *)
            echo "ctle_cell_args: unknown stage ${stage} (expected pretrain.yaml|finetune.yaml)" >&2
            return 2
            ;;
    esac
    # 顺序说明：stage 层必须在 city 层之前——jsonargparse 的 subclass spec 要求
    # 携带某 class 段 init_args 的层出现在该段 class_path 之后（data.class_path
    # 按 stage 不同，由 stage overlay 给出）。
    printf '%s\0' \
        --config "configs/base.yaml" \
        --config "configs/${stage}" \
        --config "configs/city_${ds}_${stage%.yaml}.yaml" \
        --trainer.default_root_dir "output/${ds}/${dir}"
}

ctle_cell_load() {
    # 组装 ctle_cell_args "$@" 的 NUL 分隔输出 → 全局数组 CELL_ARGS。
    # 用临时文件而非 mapfile < <(…)：进程替换的退出码回不到父 shell，
    # 失败会静默留下空数组（fail-open）。这里失败即清空数组并非零返回，
    # 调用方 set -e 立即中止；牙齿见等价锁测试的 fail-fast 段。
    local tmp rc=0
    tmp="$(mktemp "${TMPDIR:-/tmp}/ctle_cell_load.XXXXXX")"
    ( ctle_cell_args "$@" >"${tmp}" ) || rc=$?
    if [ "${rc}" -eq 0 ]; then
        mapfile -d '' -t CELL_ARGS <"${tmp}"
    else
        CELL_ARGS=()
    fi
    rm -f "${tmp}"
    return "${rc}"
}
