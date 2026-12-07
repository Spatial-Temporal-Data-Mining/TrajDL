# CTLE

**Style**: A（LightningCLI + YAML 驱动）

Pre-training Context and Time Aware Location Embeddings (AAAI'21)。TrajDL 侧实现：
预训练（token + temporal/positional embedding + Transformer encoder，mlm+mh 双目标）
+ 下游 next-location prediction（ERPP predictor，LSTM seq2seq，teacher-forcing）。

作者侧（baseline）适配版为作者公开参考实现的容器化拷贝（贡献者层维护）；Mobile-PEK 5-seed
作者侧基准数值 acc@1 = 0.0768 ± 0.0004（复现结论见 `docs/supplementary/benchmarking.md` 的 CTLE 节）。

## 数据集分支

| DATASET | 协议 | 说明 |
|---------|------|------|
| `pek`（默认） | **作者协议** | Mobile-PEK 信令数据（作者 h5，12,691 users / 7,279 locs / 5 days）；全局按天 60/20/20（3/1/1 = 论文 train/val/test）；每 split 内按 (user, day) 聚合序列（baseline `gen_sequence` 语义，不过天界）；tokenizer 覆盖全量 split（对齐 baseline `dataset.num_loc`） |
| `foursquare_nyc` / `foursquare_tky` / `foursquare_jkt` | 探索协议 | hub Foursquare → 作者行集合复现（NYC/TKY 精确 ≡ TALE release h5；jkt 为 TIST2015 拟合圆统计对齐）→ 与 pek 同协议（(user, day) 序列 + 全局按天 60/20/20）；**hub 数据可用性验证**（历史动因：PEK 当时未上 hub），非论文口径。IST 跳过（TIST2015 体量大） |
| `gowalla` | 探索协议（走法 C） | per-(user, day) 会话切分，用户 ≥100 天，按天序 60/20/20；与 TULER/STLSTM benchmark 横向可比 |

> CTLE 论文实际评测数据是 Mobile-PEK / Mobile-SHE（SHE 未公开，永不复现）；
> Foursquare/Gowalla 属可选扩展实验，不作为论文复现口径。

## Prerequisites

- `pek`：hub 数据集（默认无需自备数据）——作者发布的 `pek.h5` 已上双 hub
  （`Davidham3/ctle-pek`），由 `PekDataset` 首次运行自动下载并缓存到
  `cache_ctle_pek/`（Parquet）；hub 端点切换用 `TRAJDL_DATASET_SOURCE`
  （`huggingface` | `modelscope`，默认 `huggingface`）；数据溯源见
  `docs/supplementary/benchmarking.md` 的 CTLE 节，上游仓库
  [Logan-Lin/CTLE](https://github.com/Logan-Lin/CTLE) 捆绑 `pek.h5`
- `foursquare_*` / `gowalla`：hub 数据集（首次运行自动下载，hub-only 分发）

## 快速开始

```bash
# 一键全流程（在项目根目录执行，默认 pek；hub 数据集，首次运行自动下载）
DATASET=pek bash scripts/benchmark/ctle/run.sh

# 快速冒烟（小数据集 + 2 轮；hub 数据集姿势，零自备数据前提，首次自动下载）
USE_SMALL_DATASET=100 MAX_EPOCHS=2 DATASET=foursquare_nyc bash scripts/benchmark/ctle/run.sh

# 快速冒烟（作者协议数据，同为 hub 数据集，首次自动下载）
USE_SMALL_DATASET=50 MAX_EPOCHS=2 DATASET=pek bash scripts/benchmark/ctle/run.sh

# 分步执行（在 scripts/benchmark/ctle 目录下）
bash preprocessing.sh --output_folder output/pek
bash pretrain.sh --run_dir .
bash train.sh --run_dir . \
    --model.init_args.pretrained_ckpt_folder output/pek/pretrain/lightning_logs/version_0/checkpoints/
bash eval.sh --ckpt_folder output/pek/train/lightning_logs/version_0/checkpoints/ \
    --data_folder output/pek --pre_len 3
```

## 环境变量

| 变量 | 默认 | 说明 |
|------|------|------|
| `DATASET` | `pek` | `pek` / `foursquare_nyc` / `foursquare_tky` / `foursquare_jkt` / `gowalla` |
| `RUN_DIR` | `scripts/benchmark/ctle` | 输出根目录（外部调度器设到挂载盘） |
| `MAX_EPOCHS` | yaml 值（pretrain 200 / finetune 50） | 冒烟测试用，两阶段同时覆盖 |
| `USE_SMALL_DATASET` | 未设置 | 设值则只取前 N 个用户做预处理（unit = 用户数；非数字值由 `samples.py` 的 `int()` 报错快速失败） |
| `TRAJDL_DATASET_SOURCE` | `huggingface` | pek hub 数据源开关（`huggingface` / `modelscope`）；`PekDataset` 从 hub 下载作者 h5 并缓存到 `cache_ctle_pek/`，数据溯源见 `docs/supplementary/benchmarking.md` CTLE 节，上游仓库 [Logan-Lin/CTLE](https://github.com/Logan-Lin/CTLE) 捆绑 `pek.h5` |

## 目录结构

```
scripts/benchmark/ctle/
├── preprocessing.sh / pretrain.sh / train.sh / eval.sh / run.sh
├── config_layers.sh  # cell 组装单一真源（ctle_cell_args）
├── configs/          # 组合式分层（等价锁 py_tests/benchmark/test_tale_ctle_overlay_equivalence.py）
│   ├── base.yaml                       # 家族常量（seed_everything: 42）
│   ├── pretrain.yaml / finetune.yaml   # stage 超参
│   └── city_<dataset>_<stage>.yaml     # 城市 token（pek / foursquare_{nyc,tky,jkt} / gowalla）
└── scripts/
    ├── samples.py    # pek（作者协议）/ foursquare_nyc、tky、jkt、gowalla（探索协议）
    └── eval.py       # 重建 framework → 加载 finetune ckpt → test 指标
```

运行产物（`${RUN_DIR}/output/${DATASET}/`）：`{pretrain_train_ds, pretrain_val_ds,
train_ds, val_ds, test_ds}`（LocSeqDataset）、`tokenizer.json`、
`pretrain/lightning_logs/`、`train/lightning_logs/`。

## 关键超参（对齐作者 run.py / 论文 Settings）

| 参数 | 值 | 来源 |
|------|-----|------|
| embedding_dim | 128 | 论文 |
| num_layers / n_heads | 4 / 8 | 论文 |
| hidden_size（FFN） | 512 = 4×128 | 论文 |
| mask_prop | 0.2 | 论文 |
| pretrain epochs | 200 | 论文（代码默认 5 不可用） |
| pretrain lr | 1e-4（Adam） | 作者代码 `train_ctle`（修正旧 yaml 的 1e-3） |
| predictor | ERPP：LSTM hidden 512 × 2 层，teacher-forcing | 作者 `ErppLocPredictor` |
| finetune lr | 1e-4（Adam，全参数联合训练，`ctle_detach=false`） | 作者 `loc_prediction` |
| pre_len | 3 | 论文 |
| batch | 64（两阶段） | 作者代码 |
| 下游早停 | val 逐位置 acc 选最优、恢复后单测 test | 论文 Settings（作者发布代码缺早停） |

## 批量跑批入口

外部调度器入口是贡献者层脚本（bootstrap + 环境变量默认值；镜像含 trajdl 依赖），
例如以作者协议数据起跑：`DATASET=pek SEED=42` 经入口环境变量转发给 run.sh。

## Metrics

| 阶段 | 关键词 |
|------|--------|
| pretrain | `train_loss` / `val_loss`（Lightning 日志） |
| eval | `acc1:` / `acc5:` / `mrr:` / `macro_f1:`（另有 macro_precision / macro_recall） |

`acc1` 为逐位置 micro accuracy，与 baseline 适配版 FINAL RESULTS 的 `acc@1` 同口径。

## See Also

- 作者侧适配与修改清单：贡献者层留档
- PEK 5-seed 作者侧基准数值与资源表：贡献者层留档（复现结论见 `docs/supplementary/benchmarking.md`）
- 集成方案：贡献者层留档
- 标准：管线契约 / config YAML 标准 / run-dir 标准（贡献者层维护）
