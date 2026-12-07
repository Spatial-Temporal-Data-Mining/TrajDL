#!/usr/bin/env bash
# TALE cell 配置组装的单一真源（base+overlay 分层配置）。
#
# 42→25 份 yaml 收敛后，一个 cell（DATASET × 变体）的 LightningCLI 参数由本
# 文件唯一决定：
#
#   tale_cell_args <variant>.yaml
#     → NUL 分隔打印：--config base + --config variant + --config city（组粒度）
#       + shell CLI 双轴参数（default_root_dir、word2vec model_path——取值同时
#       依赖 DATASET 与变体，jsonargparse 无值插值，故只能走 CLI）。
#
# 层语义（组装顺序 base → variant → city，受 jsonargparse subclass spec 约束）：
#   configs/base.yaml                 家族常量（seed_everything: 42 在此）
#   configs/<variant>.yaml            变体超参 + model/data class_path
#   configs/city_${DATASET}_<组>.yaml 组内随城市变化的路径 token
#       组：pretrain | finetune | baseline（w2v/随机下游）| w2v（底座）
#
# 等价锁：py_tests/benchmark/test_tale_ctle_overlay_equivalence.py 直接 source
# 本文件逐 cell 比对 golden（改造前 32 份整抄配置的解析后有效配置）。
# 调用方约定 cwd 为 scripts/benchmark/tale/（与 ../../main.py 契约一致）。
#
# 调用方一律用 tale_cell_load（而非 mapfile < <(tale_cell_args …)）：后者的
# 进程替换退出码不会传回父 shell，未知变体会留下空数组并继续启动 python
# （fail-open）；tale_cell_load 以临时文件实装退出码，失败即非零返回。

tale_cell_args() {
    local variant="${1:?usage: tale_cell_args <variant>.yaml}"
    local ds="${DATASET:?tale_cell_args requires DATASET env}"
    local group dir embed
    # 兼容旧 FINETUNE_CONFIG 全名写法（整抄时代 "${DATASET}_<variant>.yaml"）
    case "${variant}" in
        "${ds}_"*)
            echo "tale_cell_args: warning: legacy full-name variant '${variant}'" \
                "accepted as '${variant#"${ds}_"}' — FINETUNE_CONFIG now takes the" \
                "overlay filename under configs/ directly" >&2
            variant="${variant#"${ds}_"}" ;;
    esac
    group="" dir="" embed=""
    case "${variant}" in
        pretrain.yaml)         group=pretrain; dir=pretrain ;;
        finetune.yaml)         group=finetune; dir=train ;;
        finetune_author.yaml)  group=finetune; dir=train_author ;;
        finetune_w2v_ns.yaml)  group=baseline; dir=train_w2v_ns; embed=ns ;;
        finetune_w2v_hs.yaml)  group=baseline; dir=train_w2v_hs; embed=hs ;;
        random.yaml)           group=baseline; dir=train_random ;;
        w2v_ns_pretrain.yaml)  group=w2v; dir=w2v_ns; embed=ns ;;
        w2v_hs_pretrain.yaml)  group=w2v; dir=w2v_hs; embed=hs ;;
        *)
            echo "tale_cell_args: unknown variant ${variant} (expected one of the 8 overlay files)" >&2
            return 2
            ;;
    esac
    # 顺序说明：variant 必须在 city 之前——jsonargparse 的 subclass spec 要求
    # 携带某 class 段 init_args 的层出现在该段 class_path 之后（class_path 由
    # variant overlay 给出），否则 city 的 init_args 会挂到默认子类型上校验失败。
    printf '%s\0' \
        --config "configs/base.yaml" \
        --config "configs/${variant}" \
        --config "configs/city_${ds}_${group}.yaml" \
        --trainer.default_root_dir "output/${ds}/${dir}"
    case "${variant}" in
        w2v_*_pretrain.yaml)
            # w2v 底座产物路径（W2VTrainingFramework.on_train_end 导出目标）
            printf '%s\0' --model.init_args.model_path "output/${ds}/word2vec_${embed}.model"
            ;;
        finetune_w2v_*.yaml)
            # 下游加载的 gensim/trajdl w2v 嵌入文件（Word2VecEmbedding.model_path）
            printf '%s\0' \
                --model.init_args.predictor.init_args.embedding_layer.init_args.model_path \
                "output/${ds}/word2vec_${embed}.model"
            ;;
    esac
}

tale_cell_load() {
    # 组装 tale_cell_args "$@" 的 NUL 分隔输出 → 全局数组 CELL_ARGS。
    # 用临时文件而非 mapfile < <(…)：进程替换的退出码回不到父 shell，
    # 未知变体会静默留下空数组（fail-open）。这里失败即清空数组并非零返回，
    # 调用方 set -e 立即中止；牙齿见等价锁测试的 fail-fast 段。
    local tmp rc=0
    tmp="$(mktemp "${TMPDIR:-/tmp}/tale_cell_load.XXXXXX")"
    ( tale_cell_args "$@" >"${tmp}" ) || rc=$?
    if [ "${rc}" -eq 0 ]; then
        mapfile -d '' -t CELL_ARGS <"${tmp}"
    else
        CELL_ARGS=()
    fi
    rm -f "${tmp}"
    return "${rc}"
}
