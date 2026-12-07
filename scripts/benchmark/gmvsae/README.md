# GMVSAE

**Paper**: *Online Anomalous Trajectory Detection with Deep Generative Sequence Modeling* (ICDE 2020)
**Original Repo**: `https://github.com/liuyiding1993/ICDE2020_GMVSAE`（实际入口为论文同期版本 `old_version/`，选该版本入口的理由见其 README）
**复现状态**：与作者参考实现（容器化拷贝）双侧 5-seed mean±std 对照完成，权威报告见 [`../../../docs/supplementary/benchmarking.md`](../../../docs/supplementary/benchmarking.md) `## GMVSAE` 段
**Style**: A（LightningCLI + YAML 驱动）

## 快速开始

### 一键测试

```bash
# 从项目根目录执行
bash scripts/benchmark/gmvsae/run.sh
```

### 分步执行

```bash
# 数据预处理
time bash preprocessing.sh

# pretrain（生成用于初始化聚类中心的 mu_c 文件）
time bash pretrain.sh

# 模型训练
time bash train.sh --model.pretrain_ckpt_folder "output/porto/pretrain/lightning_logs/version_0/checkpoints/"

# 评测
time bash evaluate.sh \
    --ckpt_folder "output/porto/train/lightning_logs/version_0/checkpoints/" \
    --data_folder "output/porto"
```

## 环境变量

| 变量名 | 默认值 | 说明 |
|--------|--------|------|
| `RUN_DIR` | `scripts/benchmark/gmvsae` | 基准输出目录，所有输出文件将存放于此目录下 |
| `STAGES` | `preprocess,pretrain,training,evaluation` | 逗号分隔 stage 门控（run.sh 头声明，`has_stage` 逐段跳过） |
| `MAX_EPOCHS` | 使用配置文件值 | 覆盖 pretrain 和 train 的训练轮数，用于快速测试 |
| `USE_SMALL_DATASET` | 未设置 | 冒烟参数（实现点：preprocessing 阶段 `scripts/samples.py` 读环境变量，N = train/val 各分区样本数上限——各自前 N 条）。**预读上限语义**：设定该参数即触发 Porto 读取侧固定 50000 行上限，与 N 解耦（50000 行足以让过滤后的 OD 对达到有效性门槛 `min_od_traj_num=25` 所需）。**batch-cap 副作用**：任意非空值即触发 pretrain 与 train 段 `--data.num_train_batches 10 --data.num_val_batches 10` 注入（run.sh shell 侧仅判非空，先于 python `int()` 数值校验） |

### 快速测试示例

```bash
# 自定义输出目录并限制 pretrain/train 轮数
RUN_DIR=/tmp/gmvsae_test MAX_EPOCHS=2 bash scripts/benchmark/gmvsae/run.sh
```

## 文件说明

1. 预处理的数据集会存放在 `output/porto` 目录下
2. pretrain 阶段的 checkpoint 存储在 `output/porto/pretrain/lightning_logs` 目录下
3. pretrain 结束后会运行 KMeans 聚类，生成 `output/porto/pretrained_init_mu_c.npy`
4. train 阶段的 checkpoint 存储在 `output/porto/train/lightning_logs` 目录下

## Metrics

评测输出到 job log stdout，grep 关键词（机器名遵循 unified snake_case 白名单约定）：

| Metric | grep keyword | 参考值（5-seed mean±std） |
|--------|--------------|---------------------------|
| detour PR-AUC（anomaly class） | `auc:` | TrajDL 0.9706 ± 0.0057 / Original 0.9727 ± 0.0054 |

## 已知对齐问题

~~TrajDL 实现与作者源码存在若干待确认的逻辑差异~~ ✅ **已在当前实现中全部对齐关闭**（pretrain 权重加载、`mem_num`、后验符号、cate loss、`log_sigmoid`、tokenizer 词表覆盖 6 项）；协议层面的对齐决策已全部在贡献者层留档，双侧 5-seed 重跑结果见 `benchmarking.md` `## GMVSAE` 段。

