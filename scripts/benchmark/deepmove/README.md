# DeepMove (WWW 2018) Benchmark

**Style**: B（Python 驱动 + thin wrapper；val=test、best-epoch 选型为作者协议例外）

DeepMove（Attention-based Recurrent Mobility Predictor）的 TrajDL 集成与复现基准。
源码：`vonfeng/DeepMove`（作者公开参考实现，py3/torch1.6 适配版）。

模型变体：`TrajPreSimple`（simple / simple_long）、`TrajPreAttnAvgLongUser`（headline，
long-history mean-pool attention + uid embedding）、`TrajPreLocalAttnLong`、以及
Markov 一阶转移对照基线。

## 文件清单

```
scripts/benchmark/deepmove/
├── run.sh               # 一键：preprocess → train → eval（资源监控）
├── preprocessing.sh     # 调 scripts/samples.py
├── train.sh             # LightningCLI fit（configs/deepmove_<city>.yaml）
├── eval.sh              # 调 scripts/eval.py
├── configs/
│   └── deepmove_nyc.yaml  # 作者 res.txt 超参（attn_avg_long_user）
└── scripts/
    ├── samples.py       # hub foursquare_nyc 协议预处理（管线本体零 pickle）
    ├── convert.py       # L3 一次性转换边界：作者 released foursquare.pk → 开放产物
    └── eval.py          # best val_acc1 ckpt → FINAL RESULTS acc@1
```

## 协议（作者 sparse_traces.py 口径，参数取作者 released foursquare.pk 记录值）

- 过滤：用户原始轨迹 > 10 条；POI 全局访问 > 10 次 **或** 该用户访问 > 1 次；
  用户有效会话 ≥ 5
- 会话：签到按时间排序后，间隔 > 72h 或当前会话 > 10 条开新会话；间隔 ≤ 10min
  的签到**丢弃**（作者 `else: pass`）
- 切分：per-user 会话序前缀 80/20（无独立 val，作者用 test acc 选 best epoch）
- 时间特征：tim48 = 工作日 hour / 周末 hour+24（48 维）；`ts_seq` 编码为
  `position * 100 + tim48`，DataModule 侧 `% 100` 还原
- long-history 组装：history 按会话序展平（**不按时间重排**），mean-pool 组 =
  相邻同 tim48。**复刻作者缺陷**：`history_count` 计数循环缺少末次 flush，
  最后一个 run 只计首记录、尾部记录不参与 pooling（L1 code-form golden
  `gold_deepmove.py` 逐位锁定）
- 损失：每会话 NLL 均值 → 会话间等权平均；指标：user-macro acc@1

## 数据分支

- `foursquare_nyc`（默认，也是 `run.sh` 唯一管线分支）：hub `FoursquareNYCDataset`
  （TSMC2014 NYC）→ 上述协议；`local_time = utc_time + tz_offset_min`
- L3 作者数据（`convert.py`，一次性转换边界，非管线分支）：直接消费作者
  released `foursquare.pk`（886 users / 10,497 locs），会话/切分原样转换，
  不做任何重切。已验证 `train 6745 / test 2126` 会话数与作者 `data_neural`
  完全一致。守卫三重：released 工件 SHA-256 pin（失配在 unpickle 之前拒绝）、
  默认拒绝的 `--i_trust_this_pickle` 信任旗标（放行即 RuntimeWarning）、
  载入后作者形状核对（886/10497/6745/2126，形状不符拒绝且零落盘）。转换
  产物与 hub 分支同构（`train_ds` / `test_ds` / `*_meta.parquet` /
  `tokenizer.json`），此后的训练/评估流程读的全是开放格式——管线本体零 pickle。

## L3 复现路径（三步）

```bash
# 1) 下载作者 released pk（作者公开参考实现 vonfeng/DeepMove，
#    data/foursquare.pk；SHA-256 必须等于 convert.py 的 AUTHOR_PK_SHA256 pin）
# 2) 一次性转换（唯一触达 pickle 的步骤）
python scripts/benchmark/deepmove/scripts/convert.py \
    --pk_path /path/to/foursquare.pk \
    --output_folder /tmp/deepmove_dl/output/foursquare_nyc \
    --i_trust_this_pickle
# 3) 训练 + 评估（跳过 preprocess 阶段，直接消费第 2 步的开放产物）
STAGES=training,evaluation bash scripts/benchmark/deepmove/run.sh
```

## 用法

```bash
# hub NYC 全流程
bash scripts/benchmark/deepmove/run.sh

# 多种子（forward 给 LightningCLI）
bash scripts/benchmark/deepmove/run.sh --seed_everything 43

# L3 作者数据复现：见上节「L3 复现路径（三步）」（convert.py 一次性转换 +
# STAGES=training,evaluation；run.sh 不再有 AUTHOR_PK 分支）

# 快速冒烟
MAX_EPOCHS=2 USE_SMALL_DATASET=100 bash scripts/benchmark/deepmove/run.sh
```

## 环境变量

| 变量名 | 默认值 | 说明 |
|--------|--------|------|
| `USE_SMALL_DATASET` | 未设置 | 冒烟参数：N = 用户数（`user_id` 升序取前 N 用户，保留其全部会话）；实现点：preprocessing 阶段 `scripts/samples.py` 读环境变量过滤 |

## TrajDL 侧实现要点与差异声明

1. **批化**：作者 batch=1 逐会话 python 循环；TrajDL 批内 padding +
   packed RNN。attn 模型 = 单 RNN over (history+会话) 拼接 + 会话位置 gather
   （等价作者 `out[-target_len:]`）；local 模型 = encoder/decoder 双独立 RNN，
   decoder 输入 gather 左移对齐
2. **向量化 attention / mean-pool**：作者双层 python 循环 → 批量矩阵运算 /
   scatter_add；L1 fixture 断言 atol 1e-5（mean-pool 逐位相等）
3. **优化器**：作者在 clip 后有 manual-SGD + Adam 双重更新的历史遗留
   （try/except 包裹），本框架按意图语义取 `gradient_clip_val=5.0` +
   单次 Adam step
4. **初始化**：复刻作者 Keras 默认口径（xavier_uniform ih / orthogonal hh /
   0 偏置，仅 RNN 权重）
5. **pad id**：TrajDL tokenizer 的 special token 位于词表尾部（`pad` 非零），
   collate 与 `ignore_index` 均从 `tokenizer.pad` 派生，无硬编码

## 测试与 parity

- 单测：`py_tests/algorithms/test_deepmove.py`（22 项：三模型形状/反向、
  attention 向量化 vs 循环参考、mean-pool vs 循环、markov 手算、DataModule
  组装/分组/collate、框架步骤）
- L1 parity：`py_tests/algorithms/parity/test_deepmove_parity.py`（9 项，fixtures
  由贡献者层 parity 生成器生成——attn 能量 3 种
  attn_type、三模型批化 forward/loss/grad、mean-pool 逐位、markov 精确、
  协议会话链/tim48/切分精确）

## 作者侧基准与结果

| 项 | 数值 | 说明 |
|---|---|---|
| 作者 runs.csv（attn_avg_long_user） | 0.1337 | 论文环境（py2 + torch 0.2 时代） |
| baseline py3 适配版 5 seeds | 0.1288 ± 0.0009 | seeds 42-46，专用 GPU 环境（V100/torch 1.6） |
| markov 对照 | 0.0823 vs 作者 0.082 | py3 port 数据协议正确性证据 |
| TrajDL L3 对照（author pk，seeds 42-46） | **0.1293 ± 0.0020** | 落入 baseline 带（Δmean = +0.0005 ≪ 双方噪声）；逐 seed 0.1298 / 0.1298 / 0.1265 / 0.1287 / 0.1320，best epoch 2/2/2/2/3 |

## 性能（V100 单卡）

| 阶段 | TrajDL | baseline py3 port | 说明 |
|---|---|---|---|
| 预处理 | 7.5s | — | author pk 886 users → 6745/2126 会话 |
| 训练 | 5.5s/epoch（20 epoch 共 109.2s） | 932.9s/epoch | TrajDL batch=64（92 steps/epoch，含逐 epoch val）；baseline batch=1 python 循环（含逐 epoch test），**~171×** |
| 评估 | 13.2s | — | best val_acc1 ckpt 复算 |

> TrajDL 侧数值取自 20-epoch 正式跑批（`time` 实测）；
> baseline 数值取自 5-seed 跑批日志 `single epoch time cost`（932.94s）。
