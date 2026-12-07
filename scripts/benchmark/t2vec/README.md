# t2vec

**Paper**: *Deep Sequence Learning with Auxiliary Information for Traffic Prediction* (KDD 2018)
**Original Repo**: `https://github.com/boathit/t2vec`
**复现状态**：与作者参考实现（容器化拷贝）双侧 5-seed mean±std 对照完成，权威报告见 [`../../../docs/supplementary/benchmarking.md`](../../../docs/supplementary/benchmarking.md) `## T2VEC` 段
**Style**: A（LightningCLI + YAML 驱动）

流水线为 **3 步**：preprocessing → training → evaluation。T2VEC 的位置嵌入是模型内部参数、随训练联合学习，无独立 w2v 预训练阶段。

## 快速开始

### 一键测试

```bash
# 从项目根目录执行
bash scripts/benchmark/t2vec/run.sh
```

### 分步执行

```bash
# 数据预处理
time bash preprocessing.sh

# 模型训练
time bash train.sh

# 评测
time bash eval.sh "output/porto" "output/porto/lightning_logs/version_0/checkpoints/"
```

## 环境变量

| 变量名 | 默认值 | 说明 |
|--------|--------|------|
| `RUN_DIR` | `scripts/benchmark/t2vec` | 基准输出目录，所有输出文件将存放于此目录下 |
| `MAX_EPOCHS` | 使用配置文件值 | 覆盖训练轮数，用于快速测试 |
| `USE_SMALL_DATASET` | 未设置 | 设置为行数时只用小子集跑通管线（CI 冒烟） |

### 快速测试示例

```bash
# 自定义输出目录并限制训练轮数
RUN_DIR=/tmp/t2vec_test MAX_EPOCHS=5 bash scripts/benchmark/t2vec/run.sh
```

## Metrics

评测输出到 job log stdout，grep 关键词（机器名遵循 unified snake_case 白名单约定）：

| Metric | grep keyword |
|--------|--------------|
| mean rank | `mean_rank:` |

参考值见 `docs/supplementary/benchmarking.md` `## T2VEC` 段（exp1 db size / exp2 downsample / exp3 distort 三组双侧 mean±std）。

## 文件说明

1. 预处理会构建训练、验证、测试集，tokenizer 存储在 `output/porto` 目录下
2. 模型训练的 checkpoint 和日志会存储在 `output/porto/lightning_logs` 目录下
3. 评测时生成的内容会存储到 `output/porto/eval` 目录下
