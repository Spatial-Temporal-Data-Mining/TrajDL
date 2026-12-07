# TULER

**Style**: A（LightningCLI + YAML 驱动；stage-set 例外：val-only 形态无下游 test 阶段，按设计**无独立 eval.sh/evaluate.sh**，下游分类指标于 validation 期打印——tiers.json scope-declared 同声明）

对于TULER算法，需要先从原作者的仓库里面下载数据集，放到如下目录：
```
processed_data/Gowalla/gowalla_scopus_1104.dat
processed_data/Brightkite/brightkite_scopus_tra_1215.dat
```

因为作者没有提供数据集的具体处理代码，所以TrajDL无法复现作者处理后的数据，需要自行下载。

## 快速开始

### 基础用法

```bash
# samples
time bash preprocessing.sh --dataset gowalla --data_path processed_data/Gowalla/gowalla_scopus_1104.dat

# pretrain
time bash pretrain.sh --ds output/gowalla/full_ds --output output/gowalla/word2vec.model

# train
time bash train.sh
```

### 使用 run_dir 参数

支持通过 `--run_dir` 参数指定统一的输出目录，所有生成的文件（数据集、模型、日志等）都会输出到该目录下：

```bash
# 方式1：通过环境变量设置
export RUN_DIR=/path/to/output
time bash scripts/benchmark/tuler/run.sh

# 方式2：直接调用 train.sh 并传入 run_dir
bash scripts/benchmark/tuler/train.sh fit \
    --config scripts/benchmark/tuler/configs/gowalla_config.yaml \
    --run_dir /path/to/output/gowalla
```

`--run_dir` 参数会自动将所有相对路径解析为以 run_dir 为基底的绝对路径，适用于需要统一管理实验输出的场景。

## 文件说明

1. 预处理的数据都会存放到 `output/gowalla` 目录下（或使用 `run_dir` 指定的目录）
2. 预训练使用 `full_ds` 数据集（包含161万条数据）训练 word2vec 模型，与作者论文代码一致
3. 训练好的模型会存储到 `output/gowalla` 目录下（或使用 `run_dir` 指定的目录）
4. 训练脚本在每轮训练结束后，在测试集上评估论文里面的三个指标（Acc@1, Acc@5, Macro-F1）
5. 由于论文没有使用验证集，这里也不提供验证集的实现

## 目录结构

使用 `run_dir` 后的输出结构示例：

```
/run_dir/
├── output/
│   └── gowalla/
│       ├── train_ds/          # 训练数据集目录
│       ├── test_ds/           # 测试数据集目录
│       ├── full_ds/           # 完整数据集目录
│       ├── tokenizer.pkl      # 分词器
│       ├── user_map.json       # 用户映射
│       └── word2vec.model     # 预训练词向量
└── lightning_logs/            # 训练日志
```

## 环境变量

| 变量名 | 默认值 | 说明 |
|--------|--------|------|
| `RUN_DIR` | `scripts/benchmark/tuler` | 基准输出目录，所有输出文件将存放于此目录下 |
| `DATASET` | `gowalla` | 数据集名称，可选 `gowalla` 或 `brightkite` |
| `MAX_EPOCHS` | 使用配置文件值 | 覆盖训练轮数，用于快速测试 |
| `USE_SMALL_DATASET` | 未设置 | 冒烟参数：N = 轨迹数（train/test 各前 N；tokenizer 与 full_ds 仍按全量数据构建——samples.py 实况）；实现点：preprocessing 阶段 `scripts/samples.py` 读环境变量后切片 |
| `WORD2VEC_EPOCHS` | `100` | Word2Vec 预训练轮数 |
| `FAST_DEV_RUN` | 未设置 | 设置任意值启用 Lightning 的 fast_dev_run 模式，仅运行2个 batch 用于快速验证 |

### 快速测试示例

```bash
# 快速测试（1轮word2vec + 2 batch训练）
WORD2VEC_EPOCHS=1 FAST_DEV_RUN=1 bash scripts/benchmark/tuler/run.sh

# 使用 brightkite 数据集进行快速测试
DATASET=brightkite WORD2VEC_EPOCHS=1 FAST_DEV_RUN=1 bash scripts/benchmark/tuler/run.sh

# 自定义输出目录并限制训练轮数
RUN_DIR=/tmp/tuler_test MAX_EPOCHS=5 bash scripts/benchmark/tuler/run.sh
```