# TrjSR

**Style**: B（Python 驱动 + thin wrapper；train.sh 已接 scripts/main.py fit）

TrjSR (Trajectory Super-Resolution) 复现脚本。

基于论文 *"On Accurate Computation of Trajectory Similarity via Single Image Super-Resolution"*。

## 快速开始

### 一键测试

```bash
# 从项目根目录执行
bash scripts/benchmark/trjsr/run.sh
```

### 分步执行

```bash
# 切换到 benchmark 目录
cd scripts/benchmark/trjsr

# 数据预处理（生成 HR + LR TrajectoryDataset）
time bash preprocessing.sh --output_folder output/porto

# 模型训练（GAN：Generator + Discriminator）
time bash train.sh --data_dir output/porto

# 评测（生成 query/db 退化数据 → 提取 embedding → 计算 mean rank）
time bash evaluate.sh \
    --data_dir output/porto \
    --ckpt_path output/porto/lightning_logs/<best-checkpoint.ckpt>
```

## 环境变量

| 变量名 | 默认值 | 说明 |
|--------|--------|------|
| `RUN_DIR` | `scripts/benchmark/trjsr` | 基准输出目录，所有输出文件将存放于此目录下 |
| `MAX_EPOCHS` | 由 `pretrain.py` 默认值决定（10） | 覆盖训练轮数，用于快速冒烟测试 |
| `USE_SMALL_DATASET` | 未设置 | 设置数值（如 `100`）启用小数据集预处理模式（冒烟测试） |

> 评估阶段的 `--num_eval` / `--batch_size` / `--num_workers` 是 `evaluate.sh` 的 CLI 参数（见下文"评估 CLI 参数"），而不是冒烟测试推荐的环境变量；`run.sh` 默认使用官方设置（NUM_EVAL=101000）。

### 快速测试示例

```bash
# 快速测试：10000 条轨迹预处理 + 2 个 epoch 训练
USE_SMALL_DATASET=10000 MAX_EPOCHS=2 bash scripts/benchmark/trjsr/run.sh

# 自定义输出目录并限制训练轮数
RUN_DIR=/tmp/trjsr_test MAX_EPOCHS=5 bash scripts/benchmark/trjsr/run.sh
```

## 核心流程

```
原始轨迹 (Porto CSV)
  ↓ [preprocessing.sh] 过滤 + 区域裁剪 + LR 退化
TrajectoryDataset
  ├── train_trajs/, val_trajs/, eval_trajs/    (HR)
  └── lr_train_trajs/, lr_val_trajs/           (LR + traj_idx feature)
  ↓ [train.sh → pretrain.py] SR 网络训练（GAN）
Checkpoint (lightning_logs/)
  ↓ [evaluate.sh] 评估 3 步
    ├─ generate_eval_data.py:    eval_trajs → query/db × {downsample, distort}
    ├─ generate_embeddings.py:   LR → G(LR) → D(SR) → embeddings/*.npy
    └─ evaluate.py:              L1 距离 mean rank + dbsize ablation
```

## 当前进度

- [x] Step 1: 数据预处理（`preprocessing.sh`）
- [x] Step 2: 模型训练（`train.sh` → `pretrain.py`）
- [x] Step 3: 评估（`evaluate.sh` → `generate_eval_data.py` + `generate_embeddings.py` + `evaluate.py`）

## 预处理说明

预处理脚本复用 TrajDL 的 `PortoDataset` 自动下载 Porto 数据集，应用原始 TrjSR 的过滤条件：

- **MISSING_DATA 过滤**：排除缺失数据的记录
- **长度过滤**：仅保留 GPS 点数 ≥ 60 的轨迹
- **区域过滤**：仅保留完全落在 Porto 区域内的轨迹
  - 经度：[-8.7005, -8.5192]
  - 纬度：[41.1001, 41.2086]

### 数据划分

- **train**: 80% × 前 200,000 条过滤后轨迹
- **val**: 20% × 前 200,000 条过滤后轨迹
- **eval**: 后续 101,000 条（1,000 query + 100,000 database）

### 预处理输出

| 文件 | 说明 |
|------|------|
| `train_trajs/` | 训练集 HR 轨迹（TrajectoryDataset） |
| `val_trajs/` | 验证集 HR 轨迹（TrajectoryDataset） |
| `eval_trajs/` | 评估集 HR 轨迹（TrajectoryDataset） |
| `lr_train_trajs/` | 训练集 LR 轨迹（4×4=16 种退化组合，feature_table 含 `traj_idx`） |
| `lr_val_trajs/` | 验证集 LR 轨迹（同上） |

## 训练说明

### 算法对齐

训练严格对齐官方源码（`train.py` + `model.py` + `dataset.py`）：

- **Generator**：SRResNet 架构，3 个 ResidualBlock，16 个中间通道，PixelShuffle ×2 上采样
- **Discriminator**：嵌入网络，HR 输入 256×324 → 1280 维 embedding（`view(-1, 32*40)`）
- **训练循环**（每个 step）：
  1. `sr = G(lr)`
  2. **D 步**：`d_loss = L1Loss_sum(D(hr), D(sr.detach()))` → backward → `optimizerD.step()`
  3. **G 步**：`image_loss = MSE_sum(sr, hr)`；`g_loss = 0.1 * image_loss + d_loss.data * 1.0` → backward → `optimizerG.step()`
- **优化器**：Adam，`lr=1e-4`（G 和 D 共用）
- **数据切片**：训练取前 1,280,000 条 LR 样本，验证取前 320,000 条（与官方 `MyDataset[0:1280000]` / `[0:320000]` 一致）

### 训练 CLI 参数

`pretrain.py` 暴露的常用参数：

| 参数 | 默认值 | 说明 |
|------|--------|------|
| `--data_dir` | （必填） | 预处理输出目录 |
| `--max_epochs` | `10` | 训练轮数 |
| `--batch_size` | `32` | batch size（与官方一致） |
| `--learning_rate` | `1e-4` | 学习率（与官方一致） |
| `--num_workers` | `8` | DataLoader 工作进程数 |
| `--max_train_samples` | `1_280_000` | 训练样本上限（传 `-1` 关闭） |
| `--max_val_samples` | `320_000` | 验证样本上限（传 `-1` 关闭） |
| `--seed` | `-1` | 随机种子；负值时随机抽 `[1, 10000]`（对齐官方 `random.randint(1, 10000)`） |
| `--accelerator` | `auto` | Lightning accelerator（`auto`/`gpu`/`cpu`） |
| `--devices` | `1` | 训练设备数 |

### 训练输出

| 路径 | 说明 |
|------|------|
| `output/porto/lightning_logs/` | Lightning checkpoint 与 TensorBoard 日志 |
| `output/porto/lightning_logs/trjsr-epoch={epoch:02d}-val_vec_loss={val_vec_loss:.4f}.ckpt` | 按 `val/vec_loss` 选优的 top-3 checkpoint + last |

### 直接调用 `pretrain.py`（不走 `train.sh`）

```bash
cd scripts/benchmark/trjsr

/root/.venv/bin/python -u scripts/pretrain.py \
    --data_dir output/porto \
    --max_epochs 10 \
    --num_workers 8

# 用更小的样本量做对齐对比
/root/.venv/bin/python -u scripts/pretrain.py \
    --data_dir output/porto \
    --max_epochs 5 \
    --max_train_samples 3200 \
    --max_val_samples 320 \
    --seed 42
```

## 评估说明

### 评估流水线

`evaluate.sh` 串起 3 个 Python 脚本，严格对齐官方 `generate_data.py` + `mutilprocess_test.py`：

1. **`generate_eval_data.py`** — 从 `eval_trajs/` 生成评估数据
   - 取前 `NUM_EVAL`（默认 101,000）条轨迹，每条 `traj[::2]` → `query`、`traj[1::2]` → `db`
   - 前 `NUM_QUERY`（默认 1000）条同时贡献 query 和 db；其余只贡献 db
   - 对 `(query, db)` 分别应用退化：
     - **downsample** rates：`[0.0, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7]`（共 7 种）
     - **distort** rates：`[0.2, 0.3, 0.4, 0.5, 0.6, 0.7]`（共 6 种）
   - 退化算子直接用 numpy / `random` 实现（**不走 Rust ops**），保证与官方 byte-for-byte 一致：
     - `downsample`：`randint(0,9)/10 >= rate` 时保留点，强制最终长度 ≥ 10
     - `distort`：`randint(0,9)/10 < rate` 时给该点加 `100·N(0,1)` 米噪声（Web Mercator）
   - `random.seed(3)` + `np.random.seed(3)`（官方设置）
   - 输出：`<data_dir>/eval_pairs/<transform>_<rate>/{query,db}/`（每个都是 `TrajectoryDataset`）

2. **`generate_embeddings.py`** — 提取 embedding
   - 加载 `pretrain.py` 保存的 `TrjSRLightning` checkpoint
   - 对每个 `eval_pairs/<transform>_<rate>/{query,db}` 子目录：用 `traj_to_image` 渲染 LR → `G(LR)` → `D(SR)` → 保存为 `.npy`
   - 输出：`<data_dir>/embeddings/<transform>_<rate>_{query,db}.npy`，每个 shape = `(N, 1280)`

3. **`evaluate.py`** — 计算 mean rank
   - 对每个 `<transform>_<rate>` 文件：用 `torch.cdist(p=1)` 算 query × db 的 L1 距离矩阵
   - ground truth：`query[i]` 的真值是 `db[i]`（行索引配对，源自 even/odd 切分）
   - rank：`sum(dists[i, :] <= dists[i, i])`（悲观 rank，对齐官方 `np.where(np.sort==score)[0][-1]`）
   - 同时输出 dbsize ablation：在 `downsample_0.0` 上以 `[0, 20k, 40k, 60k, 80k]` 的 amount 截断 db，重复计算 mean rank
   - 关键日志会打印 `mean_rank: XXX` 行，方便 `grep` 提取（与 t2vec/gmvsae 风格一致，遵循 unified snake_case 机器名规范）

### 评估 CLI 参数

`evaluate.sh` 暴露的参数：

| 参数 | 默认值 | 说明 |
|------|--------|------|
| `--data_dir` | （必填） | 预处理输出目录 |
| `--ckpt_path` | （必填） | `pretrain.py` 保存的 checkpoint 路径 |
| `--eval_pairs_dir` | `<data_dir>/eval_pairs` | 评估数据保存位置（已存在则跳过生成） |
| `--embeddings_dir` | `<data_dir>/embeddings` | embedding 保存位置（已存在的 `.npy` 跳过） |
| `--batch_size` | `128` | embedding 抽取 batch size |
| `--num_workers` | `4` | DataLoader 工作进程数 |
| `--num_eval` | `101000` | 评估使用的轨迹数（小数据集时自动 clamp） |

`run.sh` 会自动从 `lightning_logs/` 中按 `val/vec_loss` 选最优 checkpoint。冒烟测试只需 `MAX_EPOCHS` + `USE_SMALL_DATASET`；如需进一步缩短评估时间，可手动调用 `evaluate.sh --num_eval 300 --batch_size 32 --num_workers 0`。

### 评估输出

| 路径 | 说明 |
|------|------|
| `output/porto/eval_pairs/<transform>_<rate>/{query,db}/` | 13 组退化后的 `TrajectoryDataset` |
| `output/porto/embeddings/<transform>_<rate>_{query,db}.npy` | 26 个 embedding 张量（`float32`，shape = `(N, 1280)`） |
| stdout `mean_rank: ...` | 每个 `<transform>_<rate>` 的 mean rank + dbsize ablation 结果 |

### 直接调用底层脚本

```bash
cd scripts/benchmark/trjsr

# 1) 生成评估数据
python scripts/generate_eval_data.py \
    --data_dir output/porto \
    --output_dir output/porto/eval_pairs

# 2) 生成 embedding
python scripts/generate_embeddings.py \
    --eval_pairs_dir output/porto/eval_pairs \
    --ckpt_path output/porto/lightning_logs/<best>.ckpt \
    --output_dir output/porto/embeddings \
    --batch_size 128

# 3) 计算 mean rank
python scripts/evaluate.py --embeddings_dir output/porto/embeddings

# 仅评估某个子集 / 跳过 dbsize ablation
python scripts/evaluate.py \
    --embeddings_dir output/porto/embeddings \
    --transforms downsample_0.0 distort_0.4 \
    --no_ablation
```
