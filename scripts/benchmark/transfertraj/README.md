# TransferTraj benchmark（chengdu/xian，NeurIPS 2025 Oral 表征学习）

**Style**: A（自包含管线：run.sh 全流程编排 + preprocessing/pretrain/eval 三段脚本 + 独立 configs。stage-set 例外：管线在 pretrain 阶段内完成训练，按设计**无独立 train.sh**）

作者：TransferTraj *Learning Unified Trajectory Representations*（arXiv:2505.12672）。

## 两本账边界声明（防误读，先读这段）

1. **本目录 = TransferTraj 在 TrajDL 侧的复现自包含账**：运行入口、shell 脚本、
   configs 自持。WS2 合流后 python 阶段脚本（samples / fit_locseq_tokenizer / evaluate）
   为 `scripts/benchmark/common/scripts/` 下的**单实现**；transfertraj 资产物化
   （`trajdl.datasets.open_source.transfertraj_assets`）与出题组、adapter 注册表
   （`trajdl.evaluation`）住框架包。本目录 stage 脚本经 `COMMON_SCRIPTS` 直接引用。
2. **语料血缘 = UniTE 项目发布的 chengdu/xian h5**：数据链路沿用
   `UniteChengduDataset` / `UniteXianDataset` 等名分——这是研究对象的数据来源
   事实（研究事实），不是对 unite 目录的执行依赖。

## Pipeline Overview

```
preprocess  — UniTE 发布语料双载体转换（locseq + trajectory 表 + tokenizer）
pretrain    — TransferTraj 预训练（tp span mask，UTM 相对首点 + poi/road 嵌入）
eval        — 统一 4 任务评估（classification / destination / tte / search），
              两档协议：wo_finetune（冻结 probe）/ full（L3 FinetuneHead 联合微调）
```

运行入口为本目录 `run.sh`（全量管线本体）；资源监控
source benchmark 公共设施 `../common/monitor.sh`。python 阶段脚本走
`../common/scripts/` 单实现（`COMMON_SCRIPTS`）。作者参考实现（容器化拷贝，
贡献者层维护）协议为 pretrain 30ep + tp/odtte/rec finetune 50ep，
双侧对齐结论见 [`../../../docs/supplementary/benchmarking.md`](../../../docs/supplementary/benchmarking.md) 的 TransferTraj 段。

## Prerequisites

- UniTE 发布数据集（hub: modelscope 国内直连 / huggingface）
- transfertraj 资产目录（poi/road 嵌入 + UTM zone，由
  `python -m trajdl.datasets.open_source.transfertraj_assets` 在 pretrain 段自动物化）

## Quick Start

### Run end-to-end

```bash
bash scripts/benchmark/transfertraj/run.sh
```

### Quick smoke test (limit epochs)

```bash
MAX_EPOCHS=1 EVAL_MODES=wo_finetune,full EVAL_FINETUNE_EPOCHS=1 \
    bash scripts/benchmark/transfertraj/run.sh
```

### Use small dataset for local testing

支持（WS4/GAP-27 起，共用 `scripts/benchmark/common/scripts/samples.py` 单实现）：

```bash
USE_SMALL_DATASET=100 MAX_EPOCHS=1 SEED=42 bash scripts/benchmark/transfertraj/run.sh
```

单位与语义声明：`N = trip 行数，行序前 N 截断`
（实现点：preprocessing 阶段 samples.py `unite --max-samples`，翻译件 stage_lib
`small_dataset_args`，非正整数 shell 侧逐字快速失败；未设 = 全量）。
小 N 档位下 search 任务可能退化（ksegsimidx 锚点窗口空），eval 打印
`[UNIT-EVAL] task=search SKIPPED (degenerate small corpus)` + `hit@1: nan`，
属预期冒烟行为（正式全量零触发）。

## Step-by-step (advanced)

`STAGES=preprocess,pretrain,eval` 逗号分隔跳段；断点续跑依赖
`WORK_DIR/output/<city>` 幂等守卫（转换产物 + 分支 tokenizer 齐则跳过 Step 1，
eval-only 复跑可 `STAGES=eval` 直接进评估）。stage 脚本可单独执行
（`bash preprocessing.sh` / `bash pretrain.sh` / `bash eval.sh`，CWD=本目录）。

## Output Structure

```
${RUN_DIR}/output/<city>/
├── train|valid|test/     # 双载体转换产物（locseq_grid|locseq.parquet + trajectory.parquet）
├── tokenizer_<branch>.json
├── transfertraj/         # poi/road 嵌入资产 + pretrain ckpt
└── eval_{task}[_full].json
```

## Environment Variables

见 `run.sh` 头注（CITY / SEED / EVAL_MODES / EVAL_FINETUNE_EPOCHS / WORK_DIR /
RUN_DIR / OUTPUT_DIR / STAGES / MAX_EPOCHS / USE_SMALL_DATASET / TRAJDL_DATASET_SOURCE）。
`USE_SMALL_DATASET` 单位声明见上文 "Use small dataset for local testing"。

算法专属变量登记（均为脚本内部量或固化项，非用户参数）：

| Variable | 说明 |
|----------|------|
| `BRANCH` | 固化 `road`（run.sh 硬导出，TransferTraj-only 管线不走 grid） |
| `ADAPTER` | 固化 `transfertraj`（run.sh / eval.sh 硬导出） |
| `MAX_EPOCHS_ARGS` | `MAX_EPOCHS` 的翻译数组（内部，flags 置于 `"$@"` 前保 last-wins） |
| `SEED_ARGS` | `SEED` 的翻译数组（内部，同上） |

## Metrics

stdout grep 关键词 `[UNIT-EVAL]`（带 `mode=` 区分档位）：

- classification / destination：acc@1/5/10 + macro_f1
- tte：mae / rmse / mape
- search：hit@1（L2，UniTE 口径）

## Troubleshooting

- 网络挂载盘（FUSE 类）写吞吐差且有负缓存陷阱：中间产物一律走容器本地盘 WORK_DIR
- transfertraj 显存大头是 (B, T, N_poi) 距离矩阵：encoder `encode_batched`
  chunk 固定 64，勿调大
- 评估 ckpt 选择：`find_best_checkpoint`（val_loss 最小）；冒烟时 1 epoch 也能出 ckpt
- 与共享阶段脚本的关系：开放式城市口径的 python 阶段脚本（samples /
  fit_locseq_tokenizer / evaluate）单实现位于
  `scripts/benchmark/common/scripts/`（本目录 shell 经 `COMMON_SCRIPTS`
  直接引用），计算语义修改只有一份，无需再双侧同步

## See Also

- 双侧对齐记录（作者源码侧 / TrajDL 侧对齐 + Wave 1/2 跑批）：贡献者层留档
- 管线契约：贡献者层维护
- `scripts/benchmark/common/scripts/`（开放式城市口径两管线共享的 python
  阶段脚本单实现）
