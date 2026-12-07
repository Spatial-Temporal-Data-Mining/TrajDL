# BLUE benchmark（Porto，KDD25 表征学习）

**Style**: A（LightningCLI + YAML 驱动，数据转换在 run.sh 内串联；stage-set 例外：全部 stage 内嵌 run.sh 编排，按设计**无独立 preprocessing.sh/train.sh/eval.sh**，评估入口为 scripts/classification_eval.py + similarity_eval.py——tiers.json script-eval）

作者：BLUE *Blurred Encoding for Trajectory Representation Learning*（KDD 2025）。

## 目录结构

```
configs/porto_pretrain.yaml       # 预训练（作者协议 30ep / bs256 / Adam 1e-4 / cosine warmup 5ep）
configs/porto_classification.yaml # 下游分类（probe_linear，EarlyStopping patience 7）
run.sh                            # 一键编排（stages 见下）
scripts/convert_to_arrow.py       # 作者 traj.parquet + 检索三件套 → L2 TrajectoryDataset（run.sh 幂等转换）
scripts/build_features.py         # 特征物化（从 L2 构建，与作者 _get_features 逐位等价）
scripts/similarity_eval.py        # 相似度检索评测（MR / HR@{1,5,10,50}）
scripts/classification_eval.py    # 分类评测（multi_cls_evaluation，Test results 打印）
```

## 运行（约定见 `scripts/benchmark/README.md`）

```bash
# 本地 / 容器通用：stages 逗号分隔（preprocess,pretrain,downstream）
# DATA_DIR/OUTPUT_DIR 为通用占位形态（指向自备数据目录 / 期望的回传目录即可），
# 回传语义见 scripts/benchmark/README.md 的 OUTPUT_DIR 哨兵契约一节
DATA_DIR=/path/to/your/data OUTPUT_DIR=/path/to/your/output DATA_VARIANT=author SEED=42 \
bash scripts/benchmark/blue/run.sh
```

- `DATA_VARIANT`：author（作者数据）| regen（逆向数据；检索三件套恒用作者文件）
- 冒烟：`USE_SMALL_DATASET=100 MAX_EPOCHS=1`（全链路可用，WS4 Task 4 起；`N < 7` 为
  已声明的不支持区、快速失败退出，见环境变量表 tiny-N 下限行）；多种子：`SEED=43..46`
- 中间产物在 `WORK_DIR`（默认 `/tmp/blue_dl`）；产物为**条件回传**——若设置了
  `OUTPUT_DIR`，结束时整体回传 `OUTPUT_DIR/output/`，未设置则不回传（产物只
  留在 `WORK_DIR`，不再默认落本目录 `output/`）
- 外部调度器入口：贡献者层脚本（bootstrap + 环境变量默认值）

## 环境变量

| 变量 | 含义 | 默认 |
|---|---|---|
| `WORK_DIR` | 中间产物/输出根目录（开发机必须显式覆盖，勿写 /tmp） | `/tmp/blue_dl` |
| `DATA_DIR` | 预置 `BLUE_porto.zip`（regen 轴另需 `BLUE_porto_regen/`），必填 | — |
| `DATA_VARIANT` | `author`（作者数据）\| `regen`（逆向数据；检索三件套恒用作者文件） | `author` |
| `STAGES` | 逗号分隔：`preprocess,pretrain,downstream` | 全跑 |
| `SEED` | 训练层种子，注入 pretrain + downstream 两个 LightningCLI 调用 | yaml `42` |
| `MAX_EPOCHS` | 覆盖 `trainer.max_epochs` | yaml `30` |
| `USE_SMALL_DATASET` | N = 轨迹行数（per-parquet max-rows）：四张 parquet 各取行序前 N（`convert_to_arrow.py --max-rows`，`small_dataset_args` 翻译，非正整数快速失败）。**tiny-N 下限（已定义行为）**：`N < 7` 快速失败退出（run.sh L0 守卫，先于任何 python）——作者比例 680155/226719/226719 下 N<5 使 eval/test 索引段重导出为空、N<7 使 train 段小于小模式 batch 下限 4（train loader `drop_last=True` → 零训练 batch），属未定义行为区，本家契约为**不支持**而非静默空 eval；下限 7 = train≥4 ∧ eval≥1 ∧ test≥1 的最小 N（7→4/1/2），冒烟惯例 N=100 远离下限。实现点：小模式下 run.sh ① 按覆写前原索引长度将 WORK_DIR 内作者 `train/eval/test_index.npy` 重导出为 range(N) 行序划分（否则截断 store 索引越界）；② pretrain/classification 追加 `--data.batch_size 4`（N < 256 时 train loader `drop_last=True` 下限；BlueDataConfig 无独立 eval batch 键，主键同管 eval） | 未设（全量） |
| `OUTPUT_DIR` | 条件回传：设置则结束时回传 `OUTPUT_DIR/output/` | 未设（不回传） |

## 数据获取（非 hub 分发，须先自备）

`DATA_DIR`（自备数据目录占位，指向存放该 zip 的路径即可）需预置 `BLUE_porto.zip`：
BLUE 作者（KDD25）发布的处理包——`porto/traj.parquet` + train/eval/test 划分
`*_index.npy` + 相似度检索三件套（`database/query/query_sim_traj.parquet`）。

- **获取渠道**：作者仓库 README 给出的 Google Drive（唯一渠道），
  下载后打包为 zip 放入 `DATA_DIR`；
  版权再分发状态未明，**本项目 open_source hub 渠道不分发该包**（conf.py 无对应
  数据集类）。
- **不可由 hub 数据替代**：底层 Kaggle Porto（Porto 挑战赛 zip）虽在 hub
  （`PortoDataset`），但作者选样未公开，其发布包无法从原始数据无损重建（缺口与
  处理链已在贡献者层留档实证）。
- regen 轴：`DATA_DIR/BLUE_porto_regen/`（traj.parquet + 三个 index.npy）可用
  `scripts/benchmark/blue/build_porto_from_kaggle.py` 从 hub Porto 自行生成（与
  作者包的差集已在贡献者层留档）。

## 协议组

| 组 | 含义 |
|---|---|
| G1 | 作者参考实现（容器化拷贝，由贡献者层维护；作者数据 × 源码实现） |
| G2 | 作者源码 regen（作者源码 × 逆向数据） |
| G3 | TrajDL author（作者数据 × TrajDL 实现） |
| G4 | TrajDL regen（逆向数据 × TrajDL 实现） |

作者发布版 5 个 bug（collate center、similarity data_preprocess、分类优化器缺
head、probe_linear 未暴露、patchify 缺 yaml）的处置记录在贡献者层留档。
