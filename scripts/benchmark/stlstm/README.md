# STLSTM

**Style**: A（LightningCLI + YAML 驱动）

## 快速开始

### 一键测试

```bash
# 从项目根目录执行
bash scripts/benchmark/stlstm/run.sh
```

### 分步执行

```bash
# 数据预处理
time bash preprocessing.sh

# word2vec 预训练
time bash pretrain.sh --ds output/gowalla/train_ds --output output/gowalla/word2vec.model

# 模型训练
time bash train.sh

# 评测
time bash eval.sh "output/gowalla/lightning_logs/version_0/checkpoints/"
```

## 环境变量

| 变量名 | 默认值 | 说明 |
|--------|--------|------|
| `RUN_DIR` | `scripts/benchmark/stlstm` | 基准输出目录，所有输出文件将存放于此目录下 |
| `STAGES` | `preprocess,pretrain,training,evaluation` | 逗号分隔 stage 门控（run.sh 头声明，`has_stage` 逐段跳过） |
| `MAX_EPOCHS` | 使用配置文件值 | 覆盖训练轮数，用于快速测试 |
| `USE_SMALL_DATASET` | 未设置 | 冒烟参数：N = 样本行数（train/val/test 各自前 N）；实现点：preprocessing 阶段 `scripts/samples.py` 读环境变量后对各 split 的 locseqs/features 切片；副作用：任意非空值触发 training 阶段 `--data.num_train_batches 10 --data.num_val_batches 10`（run.sh，先于 python `int()` 校验） |
| `WORD2VEC_EPOCHS` | `100` | Word2Vec 预训练轮数 |
| `FAST_DEV_RUN` | 未设置 | 设置任意值启用 Lightning 的 fast_dev_run 模式，仅运行2个 batch 用于快速验证 |

### 快速测试示例

```bash
# 快速测试（1轮word2vec + fast_dev_run）
WORD2VEC_EPOCHS=1 FAST_DEV_RUN=1 bash scripts/benchmark/stlstm/run.sh

# 自定义输出目录并限制训练轮数
RUN_DIR=/tmp/stlstm_test MAX_EPOCHS=5 bash scripts/benchmark/stlstm/run.sh
```

## 文件说明

1. 预处理的数据会存放在 `output/gowalla` 目录下
2. word2vec 预训练模型存储在 `output/gowalla` 目录下
3. 训练的模型和日志存储在 `output/gowalla/lightning_logs` 目录下
