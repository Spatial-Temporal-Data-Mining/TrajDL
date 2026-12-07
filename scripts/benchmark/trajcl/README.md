# TrajCL

**Style**: A（标准 stage 脚本编排：preprocessing.sh / pretrain.sh / train.sh / eval.sh，由 run.sh 一键串联）

TrajCL (Trajectory Contrastive Learning) 复现脚本。

## 快速开始

### 一键运行

```bash
# 完整流程：预处理 -> node2vec -> 训练
bash scripts/benchmark/trajcl/run.sh

# 快速冒烟测试
USE_SMALL_DATASET=100 MAX_EPOCHS=2 bash scripts/benchmark/trajcl/run.sh
```

### 分步执行（Step-by-step）

各 stage 均可脱离 run.sh 单独运行（产物根 `RUN_DIR` 默认取 `WORK_DIR`，再默认 `/tmp/trajcl_dl`）：

```bash
# 数据预处理
bash scripts/benchmark/trajcl/preprocessing.sh

# 训练 node2vec
bash scripts/benchmark/trajcl/pretrain.sh

# 训练 TrajCL
bash scripts/benchmark/trajcl/train.sh

# 评估（相似性检索）
bash scripts/benchmark/trajcl/eval.sh
```

### 执行流程与依赖关系

```
preprocess (preprocessing.sh)
   ↓ (generates train_trajs/, val_trajs/, db_trajs/, tokenizer.json, edges.txt)
node2vec (pretrain.sh)
   ↓ (generates cell_embeddings.pt)
training (train.sh)
   ↓ (generates lightning_logs/, checkpoints)
evaluation (eval.sh)
   ↓ (generates newsimi_*.parquet, prints mean_rank: metric lines)
```

| Stage | 脚本 | 依赖 | 输出 |
|-------|------|------|------|
| preprocess | `preprocessing.sh` | None | train_trajs/, val_trajs/, db_trajs/, tokenizer.json, edges.txt |
| node2vec | `pretrain.sh` | preprocess (edges.txt) | cell_embeddings.pt |
| training | `train.sh` | preprocess + node2vec | lightning_logs/, checkpoints |
| evaluation | `eval.sh` | preprocess (db_trajs/) + training (checkpoint) | newsimi_*.parquet, stdout 指标 |

> 注：trajsimi 标签生成（原 step3）与 TrajSimi 微调（原 step5）从未进入
> run.sh 的编排路径（仅存在被注释的调用块），已随 P3 归整退役删除；
> 其独立工具 `scripts/generate_trajsimi_labels.py` 与配套 `configs/trajsimi_porto_config.yaml`
> 因无活消费者，已随 P3 收口一并删除。
>
> 注（owner ruling 7 退役波）：库侧的 legacy pickle 相似度字典臂
> （`TrajSimiDataModule` / `load_simi_dict` 的 `allow_legacy_pickle_simi` 信任旗标）
> 已整体拆除——`traj_simi_dict_{metric}.npz`（开放格式，`save_simi_dict` 写）
> 是唯一服务面；`data_dir` 里放着 `.pkl` 会直接报错（点名退役与再生路径，
> 任何旗标都打不开）。DR1-P8 pickle 棘轮随之 7→6。

### 快速冒烟测试

使用 `USE_SMALL_DATASET` 环境变量进行快速测试：

```bash
# 冒烟测试（小数据集 + 简化训练参数）
USE_SMALL_DATASET=100 python samples.py --output_folder /tmp/trajcl_test
USE_SMALL_DATASET=1 python train_node2vec.py --output_folder /tmp/trajcl_test
MAX_EPOCHS=2 bash train.sh --run_dir /tmp/trajcl_test
```

## 依赖安装

公开源优先（PyPI + PyG 官方 wheel 索引），与根 README 的安装口径一致：

```bash
# 安装 PyTorch Geometric 及相关库
uv pip install torch_geometric
uv pip install pyg_lib torch_scatter torch_sparse torch_cluster torch_spline_conv \
    -f https://data.pyg.org/whl/torch-2.6.0+cpu.html
```

> 注意：请根据你的 PyTorch 版本和 CUDA 版本选择对应的 wheel URL。
> 可参考：https://pytorch-geometric.readthedocs.io/en/latest/install/installation.html
> 下载慢时可按根 README「Optional Acceleration (Mainland China Networks)」一节自行替换索引源——镜像只是下载
> 加速器，不是本项目的供应链组成部分，依赖解析与版本以 `pyproject.toml` 声明及
> `uv.lock` 为准。

## 环境变量

| 变量名 | 适用 Stage | 说明 |
|--------|-----------|------|
| `USE_SMALL_DATASET` | preprocess, node2vec, training, evaluation | 值 = 样本量 N（**轨迹数**，正整数）：preprocessing 按 N 截断语料——N 为 train/val/db 三分区各自的轨迹数上限（每分区取 ≤N 条；读取侧仅按 `4N` 行预读 Porto 源作过滤前预留，实得条数再经 MISSING_DATA / 长度 20–200 / boundary 过滤收敛，见 `scripts/samples.py`）。真实消费点三处：preprocessing 语料截断（`scripts/samples.py` 读环境变量）、node2vec 轻量训练参数（`scripts/train_node2vec.py` 命中即换 lightweight params）、evaluation 评估 n_query/n_db 上限（`eval.sh` 翻译为 `--n_query/--n_db`）；另 `train.sh` 的 batch-cap 模板在 knob 任意非空值时下探 `--data.train_batch_size/--data.val_batch_size` 至 8（避免 N<128 时 drop_last 零 batch） |
| `MAX_EPOCHS` | node2vec, training | 覆盖训练的最大 epoch 数，用于快速测试 |
| `WORK_DIR` | 全部 | stage_lib 契约的本地工作目录（default `/tmp/trajcl_dl`），产物根 `RUN_DIR` 未显式设置时默认取它 |
| `RUN_DIR` | 全部 | 产物根目录（default: `WORK_DIR`），产物恒落 `${RUN_DIR}/output/porto`；显式设置时直写该路径（如挂载数据盘的运行环境） |
| `STAGES` | — | run.sh 编排的阶段列表，逗号分隔：`preprocess,node2vec,training,evaluation`（default: 全跑） |
| `SEED` | training | 训练层种子：`run.sh` 翻译为 `--seed_everything ${SEED}` + `--data.aug_seed ${SEED}` 注入 LightningCLI——后者让在线增广的 Rust 共享增强 RNG（`AUG_RNG`）跟随 SEED（`seed_everything` 只播 Python/NumPy/torch，触不到 Rust 侧；`porto_config_aligned.yaml` 钉死的 `aug_seed: 2000` 会在 DataModule 构造时重播 `AUG_RNG`，SEED 已设置时经 dotlist 覆盖）。未设 `SEED` 时上述参数均不出现，yaml 行为逐字不变；非负整数校验 fail-fast，非法值立即退出 |
| `ASSET_SEED` | node2vec | 数据集资产种子（恒 `42`、不随 `SEED` 变）：从零训练 node2vec 底座时经 `--seed` 播种 `torch`/`random`/`numpy`（随机游走、shuffle、负采样）；5 个 SEED 的 run 共享同一份底座。非负整数校验 fail-fast |
| `EVAL_SEED` | evaluation | 评估测试集生成种子，默认 `42`。设置后 `generate_test_data.py --seed` 会同时播种 Python 和 Rust 侧 RNG，测试集逐字节可复现（数据随机性隔离约定）。设为空字符串（`EVAL_SEED= `）则每次运行生成全新随机测试集，仅用于方差分析 |
| `FIXED_TESTSET_DIR` | evaluation | 复用预生成的 newsimi_*.parquet 而非重新生成（对齐实验用） |

## 评估测试集的可复现性

`eval.sh` 默认以 `EVAL_SEED=42` 生成评估测试集：Python 侧（`random`/`numpy`）与 Rust 侧（`trajdl.ops.seed_augmentation_rng` 控制的共享增强 RNG，作用于 `random_subsample` / `truncated_gaussian_distort`）同时播种，因此任意两次运行产生的 newsimi_*.parquet 完全一致。多次 run（不同训练 seed）之间共享同一份测试集，符合数据随机性隔离要求——mean±std 只反映模型训练随机性，不混入测试集抽样方差。

## 输出文件

运行完成后，产物根 `${RUN_DIR}/output/porto`（`RUN_DIR` 未显式设置时默认取
`WORK_DIR`，见上文环境变量表）目录下包含：

| 文件 | 生成 Stage | 说明 |
|-------|-----------|------|
| `train_trajs/` | preprocess | 训练集轨迹（目录，含 core_table.parquet 等） |
| `val_trajs/` | preprocess | val 集轨迹（用于 trajsimi 任务） |
| `db_trajs/` | preprocess | 检索数据库轨迹 |
| `tokenizer.json` | preprocess | TrajCLTokenizer 实例 |
| `edges.txt` | preprocess | 网格相邻边表 (cell_id 对) |
| `cell_embeddings.pt` | node2vec | node2vec 学到的 cell embedding |
| `lightning_logs/` | training | 模型 checkpoint 和训练日志 |
| `newsimi_*.parquet` | evaluation | 相似性检索测试集（EVAL_SEED 播种，见上节；开放格式 parquet，不走 pickle） |

## 数据划分逻辑

与原始 TrajCL 保持一致：

- **train**: `[0, 200000)` - 前 20 万条过滤后的轨迹，用于 TrajCL 对比学习训练
- **val**: `[70%l, 70%l+10000)` - 从 70% 处开始的 1 万条，用于 trajsimi 任务（内部再划分 trains/evals/tests）
- **db**: `[80%l, 80%l+100000)` - 从 80% 处开始的 10 万条，用于相似性检索测试

其中 `l` 为过滤后的总轨迹数。

## 模型配置

训练配置文件位于 `configs/porto_config.yaml`，主要参数：

| 参数 | 默认值 | 说明 |
|------|--------|------|
| `embedding_dim` | 256 | Cell embedding 维度 |
| `hidden_dim` | 2048 | Transformer feedforward 维度 |
| `num_heads` | 4 | 注意力头数 |
| `num_layers` | 2 | Transformer 层数 |
| `proj_dim` | 128 | 对比学习投影维度 |
| `queue_size` | 2048 | MoCo 负样本队列大小 |
| `temperature` | 0.05 | 对比学习温度 |
| `train_batch_size` | 128 | 训练 batch size |

## 使用 TrajCLLightning

```python
import torch
from trajdl.tokenizers.trajcl import TrajCLTokenizer
from trajdl.algorithms.trajcl import TrajCLLightning

# 加载 tokenizer 和 cell_embeddings
tokenizer = TrajCLTokenizer.load_pretrained("output/porto/tokenizer.json")

# 构建模型
model = TrajCLLightning(
    tokenizer=tokenizer,
    embedding_dim=256,
    hidden_dim=2048,
    num_heads=4,
    num_layers=2,
    attn_dropout=0.1,
    pos_dropout=0.1,
    proj_dim=128,
    queue_size=2048,
    temperature=0.05,
    cell_embeddings_path="output/porto/cell_embeddings.pt",
    freeze_embedding=False,
)

# 推理
# embeddings = model(batch)
```
