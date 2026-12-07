# TALE

TALE（Time-Aware Location Embedding）的时间感知层级 softmax 位置嵌入复现。支持的数据集：

- **Foursquare 四城**（`DATASET=foursquare_{nyc,tky,jkt,ist}`，默认 `foursquare_nyc`）：走 TALE 作者协议（见下节）。NYC/TKY 与作者 h5 逐行 parity（严格可比）；JKT/IST 为统计一致（作者城市边界不可唯一还原，数字对比仅供参考）

**Paper**: *Pre-training Time-Aware Location Embeddings from Spatial-Temporal Trajectories* (TKDE 2021)
**Original Repo**: `https://github.com/Logan-Lin/TALE`
**复现状态**：与作者参考实现（容器化拷贝）四城 × 5-seed 双侧对照完成，权威报告见 [`../../../docs/supplementary/benchmarking.md`](../../../docs/supplementary/benchmarking.md) `## TALE` 段
**Style**: A（4 步均可由 LightningCLI + YAML 驱动）

流水线分四步：

1. **preprocessing**：check-in 记录切分为位置序列（`python/trajdl/datasets/split.py`），tokenizer 拟合
2. **pretrain**：`build_huffman.py` 离线构建每个时间槽的 Huffman 森林（`slice_len=240` 分钟、`influ_len=0`，对齐作者 `run.py`），再训练 `TaleTrainingFramework`（`TaleDataModule` 提供 (center, context, paths, codes, props) 批数据）
3. **train（finetune）**：加载 pretrain 最优 checkpoint 的 token embedding，与注入的 `ErppNextLocPredictor`（hidden=512，作者基准 4×embed_size）端到端联合训练（`NextLocPredDataModule` 提供通用 next-loc 批数据）
4. **eval**：在 test_ds 上评估 acc@1/2/3/4/5/10/20 + macro-P/R/F1 + MRR（作者源码超集，见下 Metrics 一节）；`--device auto`（默认）有 GPU 走 GPU、无 GPU 回退 CPU

## Foursquare 协议（对齐作者源码，四城通用）

Foursquare 城市是 TALE 论文的原生 benchmark（作者 5-seed 基准数值：NYC acc@1=0.0636±0.0018 / TKY 0.1233±0.0013 / JKT 0.0620±0.0036 / IST 0.0519±0.0007，复现结论见 [`../../../docs/supplementary/benchmarking.md`](../../../docs/supplementary/benchmarking.md) `## TALE` 段），因此数据协议逐条对齐作者 `dataset.py` / `run.py`：

| 环节 | 作者实现 | 本仓库对应 |
|------|---------|-----------|
| train/val/test 切分 | 全局按天索引 60/20/20（`set_splits`，全部用户共享边界日） | `_common/locseq_split.py::split_checkins_by_global_day` |
| 预训练语料 | train 天内每用户一条完整序列（`gen_full_sequence`） | `to_user_sequences` → `pretrain_train_ds` / `pretrain_val_ds` |
| 下游 next-loc 样本 | 12h 会话切分 + 会话内增长前缀，预测下一条签到（`gen_split_session`，history_length=0） | `to_session_prefixes` → `train_ds` / `val_ds` / `test_ds`，`pre_len=1` |
| 词表 | 全量 POI（`num_loc = len(poi_index_map)`） | tokenizer `min_count=0` 且三个 split 全部参与 fit |

已知协议差异（数字对齐时注意）：作者下游 next-loc 用 GRU hidden 256 / lr 1e-3 / val-acc 早停 / embedding 冻结，本仓库默认 ERPP downstream 协议（2 层 LSTM hidden 512 / lr 1e-4 / val-loss 早停 / embedding 联合微调）。**作者协议复现**用变体 overlay `finetune_author.yaml`（`GruLocPredictor` 单层 GRU 256 + lr 1e-3 + val_acc1 早停 patience 5 + `freeze_embedding: true`），经 `FINETUNE_CONFIG=finetune_author.yaml TRAIN_DIR_NAME=train_author EVAL_EXTRA_ARGS="--predictor gru --is_maximizing"` 启用，两套协议并存（旧全名写法 `foursquare_nyc_finetune_author.yaml` 仍被兼容接受，但会在 stderr 提示改用变体文件名）。

## Prerequisites

- **Raw Data**：无需手工准备。`foursquare_*` 走 `Foursquare*Dataset`（hub `Davidham3/FourSquare_NYC_TKY` 等），首次运行自动下载并缓存
- **Compute**：单卡即可（作者侧基准硬件为 1 × V100-16G；NYC 全量 GPU 显存峰值 ~1.3 GB 量级）。主机内存 16 GB+；注意 IST 量级数据的下游会话样本物化内存峰值很高（作者侧需 96 GB 规格），跑批时选大内存机型规格
- **Time**：NYC 全量单 seed（含 hub 下载 + pretrain + finetune + eval）预计 10–30 分钟；`USE_SMALL_DATASET` 冒烟 1–2 分钟

## 快速开始

```bash
# 一键全流程（在项目根目录执行，默认 foursquare_nyc）
bash scripts/benchmark/tale/run.sh

# 换城市
DATASET=foursquare_tky bash scripts/benchmark/tale/run.sh

# 快速冒烟（小数据集 + 2 轮）
USE_SMALL_DATASET=100 MAX_EPOCHS=2 bash scripts/benchmark/tale/run.sh

# 分步执行（在 scripts/benchmark/tale 目录下）
bash preprocessing.sh --output_folder output/foursquare_nyc
bash pretrain.sh                       # 内部先跑 build_huffman.py 再 LightningCLI fit
bash train.sh --model.pretrained_ckpt_folder output/foursquare_nyc/pretrain/lightning_logs/version_0/checkpoints
bash eval.sh --ckpt_folder output/foursquare_nyc/train/lightning_logs/version_0/checkpoints --data_folder output/foursquare_nyc
```

## 配置分层（base + variant + city）

P3 起 42 份整抄配置收敛为 base+overlay 组合，cell 级等价性由
`py_tests/benchmark/test_tale_ctle_overlay_equivalence.py` 逐 cell 对照改造前
golden 锁死。一个 cell（DATASET × 变体）的 LightningCLI 参数由 `config_layers.sh`
的 `tale_cell_args` 唯一组装，层序 base → variant → city（jsonargparse 的
subclass spec 要求 class_path 层先于携带 init_args 的层）：

| 层 | 文件 | 内容 |
|----|------|------|
| base | `configs/base.yaml` | 家族常量（`seed_everything: 42` 在此，无 class_path） |
| variant | `configs/<variant>.yaml` | 变体超参 + model/data class_path |
| city | `configs/city_${DATASET}_<组>.yaml` | 组内随城市变化的路径 token（组：`pretrain` / `finetune` / `baseline`（w2v/随机下游）/ `w2v`（底座）） |

variant overlay 全集（8 个）：`pretrain.yaml`、`finetune.yaml`（ERPP 主协议）、
`finetune_author.yaml`（作者协议 GRU）、`finetune_w2v_ns.yaml` /
`finetune_w2v_hs.yaml` / `random.yaml`（下游基线）、`w2v_ns_pretrain.yaml` /
`w2v_hs_pretrain.yaml`（w2v 底座）。`FINETUNE_CONFIG` 即 finetune 阶段的
variant overlay **文件名**（configs/ 下，默认 `finetune.yaml`）；整抄时代的
全名写法 `${DATASET}_<variant>.yaml` 仍被兼容接受（`config_layers.sh` 剥掉数据集
前缀后组装）。同时依赖 DATASET 与变体的双轴取值（`trainer.default_root_dir`、
word2vec `model_path`）由 `tale_cell_args` 以 CLI 参数补齐（jsonargparse 无值插值）。

## 环境变量

| 变量名 | 默认值 | 说明 |
|--------|--------|------|
| `RUN_DIR` | `scripts/benchmark/tale` | 基准输出目录，所有输出文件将存放于此目录下 |
| `DATASET` | `foursquare_nyc` | 数据集名称（`foursquare_{nyc,tky,jkt,ist}`；run.sh 会设置 `PRETRAIN_DS_NAME` 与 `PRE_LEN`） |
| `MAX_EPOCHS` | 使用配置文件值 | 覆盖训练轮数，用于快速测试 |
| `USE_SMALL_DATASET` | 未设置 | 设置为整数 N 时仅取前 N 个用户，用于本地冒烟（tokenizer 的 `min_count` 同步降为 0） |
| `PRETRAIN_DS_NAME` | `pretrain_train_ds` | 预训练语料目录名 |
| `PRE_LEN` | `1` | 下游预测步数（作者协议预测下一条签到），eval 阶段同步使用 |
| `FINETUNE_CONFIG` | `finetune.yaml` | finetune 变体 overlay 文件名（configs/ 下）；作者协议跑批传 `finetune_author.yaml`（旧全名 `foursquare_nyc_finetune_author.yaml` 兼容接受，stderr 会提示改用新语义）。**入口级不变量**：`EMBED_IMPL=ns\|hs` 时未显式设置则自动派生 `finetune_w2v_${EMBED_IMPL}.yaml`（run.sh 打 `[Override]` 行）；显式设置与之冲突即 fail-fast |
| `TRAIN_DIR_NAME` | `train` | finetune 输出目录名（作者协议跑批传 `train_author`，避免覆盖 ERPP 结果；`EMBED_IMPL=ns\|hs` 时默认 `train_w2v_${EMBED_IMPL}`，与派生出的 finetune 变体输出目录同源）。evaluation 带陈旧树守卫：`training` 在同走 STAGES 内时，只消费本次行走产出（mtime 晚于本次 run 起始）的 ckpt 目录，命中遗留假树即报错退出 |
| `EVAL_EXTRA_ARGS` | 空 | 透传 eval.sh 的额外参数（作者协议需 `--predictor gru --is_maximizing`） |

## 目录结构

```
/run_dir/
└── output/
    └── <dataset>/
        ├── train_ds/           # 训练数据集目录（LocSeqDataset，含 ts_seq）
        ├── val_ds/             # 验证数据集目录
        ├── test_ds/            # 测试数据集目录
        ├── pretrain_train_ds/  # （仅 foursquare_*）作者协议预训练语料
        ├── pretrain_val_ds/    # （仅 foursquare_*）预训练验证语料
        ├── tokenizer.pkl       # 分词器
        ├── forest.npz          # SliceHuffmanForest（离线构建）
        ├── pretrain/           # pretrain 阶段 Lightning 输出（lightning_logs）
        └── train/              # finetune 阶段 Lightning 输出（lightning_logs）
```

## 关键超参（对齐作者 run.py）

| 参数 | 值 | 说明 |
|------|-----|------|
| embed_size | 128 | 嵌入维度 |
| window_size | 2 | context 窗口 |
| slice_len | 240 min | 时间槽长度 |
| influ_len | 0 | 影响跨度 |
| pretrain lr | 1e-3（Adam） | 稠密 Embedding，不用 SparseAdam |
| pretrain epochs | 10 + EarlyStopping(patience=3) | |
| pretrain batch_size | 64 | |
| finetune lr | 1e-4 | 默认 ERPP 协议（作者协议 yaml 为 1e-3） |
| finetune hidden | 512 = 4×embed_size | 默认 ERPP 协议（作者协议 yaml 为单层 GRU 256） |
| finetune 早停 | val_loss patience 10 | 默认 ERPP 协议（作者协议为 val_acc1 patience 5） |
| pre_len | 1 | 预测步数（作者协议预测下一条签到） |

## 批量跑批入口

外部调度器入口是贡献者层脚本（bootstrap + 环境变量默认值 + 启动前自动清理
产物目录）。评测结果打印到任务 log 的 stdout，grep 关键词见下表 Metrics 一节。

## Metrics

评估口径为作者源码（`downstream/next_loc.py::CLASSIFY_TOP_N_LIST` + `utils.py::cal_classify_metric`）的**超集**：acc@1/2/3/4/5/10/20 + macro-P/R/F1 + MRR。acc 系列按批加权平均（线性精确）；macro 三项在全量 test 上全局计算，对齐作者 `cal_classify_metric` 口径。

stdout 中的 grep 关键词（机器名遵循 unified snake_case 白名单约定）：

| Metric | grep keyword | 参考区间（作者源码 NYC 5-seed 基准数值¹） |
|--------|--------------|--------------------------------------|
| acc1 | `acc1:` | 0.0636 ± 0.0018 |
| acc2 / acc3 / acc4 | `acc2:` / `acc3:` / `acc4:` | —（作者侧未记录） |
| acc5 | `acc5:` | 0.1360 – 0.1448 |
| acc10 / acc20 | `acc10:` / `acc20:` | 作者基准数值已留档（贡献者层） |
| mrr | `mrr:` | —（作者侧未记录） |
| macro_precision / macro_recall | `macro_precision:` / `macro_recall:` | —（作者侧未记录，只记 macro-F1） |
| macro_f1 | `macro_f1:` | 0.0146 – 0.0174 |

> ¹ 作者基准数据已留档（贡献者层）。作者协议已对齐，但下游 predictor 不同（作者 LSTM hidden 256 / lr 1e-3，本仓库 ERPP 512 / lr 1e-4），区间仅作量级参考。

## Troubleshooting

- **重复运行报 `FileExistsError`**：`LocSeqDataset.save()` 拒绝覆盖已有数据集目录。清理 `${RUN_DIR}/output/<dataset>` 或更换 `RUN_DIR`（外部调度器入口已内置启动前自动清理）
- **eval 阶段 state_dict 键不匹配**：主实验 checkpoint 不带 `--predictor_embedding`（默认按 TaleEmbedding 重建）；random baseline checkpoint 必须带 `--predictor_embedding simple`
- **pretrain 报 forest / 数据集路径错误**：确认 `pretrain.sh` 传给 `build_huffman.py` 的 `--train_ds_name` 与 preprocessing 产物一致（默认 `pretrain_train_ds`，由 run.sh 设置）

## Random baseline（L3 验收对照）

四城的 `foursquare_*_random.yaml`：不加载预训练权重，
predictor 直接挂随机初始化的 `SimpleEmbedding`，下游协议（数据 / 优化器 /
early stopping）与主实验 config 完全一致，用于验证 TALE 预训练的增益
（验收线：TALE acc@1 ≥ random baseline acc@1 × 1.20）。

foursquare 的 random run 复用同 RUN_DIR 的预处理产物，eval 需带 `--pre_len 1`：

```bash
cd scripts/benchmark/tale && \
FINETUNE_CONFIG=random.yaml bash train.sh --run_dir <RUN_DIR> && \
python scripts/eval.py \
    --ckpt_folder <RUN_DIR>/output/foursquare_nyc/train_random/lightning_logs/version_0/checkpoints \
    --data_folder <RUN_DIR>/output/foursquare_nyc --pre_len 1 --predictor_embedding simple
```

注意 eval 必须带 `--predictor_embedding simple`，否则按 TALE 主实验路径
重建 predictor（TaleEmbedding）会因 state_dict 键不匹配而失败。

## See Also

- 算法实现：`python/trajdl/algorithms/tale.py`、`python/trajdl/algorithms/embeddings/tale.py`
- 单元测试：`py_tests/algorithms/test_tale.py`；parity 测试：`py_tests/algorithms/parity/test_tale_parity.py`（`-m slow`）
- 集成方案：贡献者层留档
- 完整 benchmark 报告：[`../../../docs/supplementary/benchmarking.md`](../../../docs/supplementary/benchmarking.md)（`## TALE` 段已落地，含四城 × 5-seed 双侧对照结果）
- 作者侧 5-seed 基准数值：贡献者层留档
- 框架契约：管线契约 / benchmarking 标准（贡献者层维护）
