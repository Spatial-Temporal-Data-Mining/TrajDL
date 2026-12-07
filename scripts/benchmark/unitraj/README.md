# UniTraj benchmark（WorldTrace，NeurIPS 2025 轨迹基础模型）

**Style**: A（统一 YAML + LightningCLI，run.sh 编排；stage-set 例外：发布版仅预训练、数据转换内嵌 run.sh，按设计**无独立 preprocessing.sh/train.sh/eval.sh**——下游经 UniTE 矩阵的席位随统一矩阵退役——tiers.json scope-declared 同声明）

作者：*UniTraj: Learning a Universal Trajectory Foundation Model from
Billion-Scale Worldwide Traces*（NeurIPS 2025）。发布版只有预训练（无下游
代码）；下游曾挂靠 UniTE 统一矩阵（第 6 个 encoder adapter），该矩阵席位已随
统一矩阵退役——本目录的发布范围即
**pretrain-only**。

## 目录结构

```
configs/worldtrace_pretrain.yaml  # 预训练（作者协议 bs1024 / Adam 1e-3 /
                                  # ReduceLROnPlateau(0.5,2) / early stop 20）
run.sh                            # 一键编排（stages 见下）
scripts/convert_to_arrow.py       # CLI 薄壳（argparse）→ trajdl.datasets.modules.unitraj_convert
scripts/convert_from_hub.py       # CLI 薄壳（argparse）→ open_source hub 口径：WorldTraceDataset 摘要钉下载 + 逐条目流式转换（不读任何 pickle）
scripts/gen_dataset_parity_fixtures.py  # 数据层 parity fixtures 生成（一次性；import-only，逻辑在 trajdl.datasets.modules.unitraj_convert / unitraj_legacy）
```

## 运行（约定见 `scripts/benchmark/README.md`）

```bash
# DATA_DIR/OUTPUT_DIR 为通用占位形态（指向自备数据目录 / 期望的回传目录即可），
# 回传语义见 scripts/benchmark/README.md 的 OUTPUT_DIR 哨兵契约一节
DATA_DIR=/path/to/your/data OUTPUT_DIR=/path/to/your/output SEED=42 \
bash scripts/benchmark/unitraj/run.sh
```

- 语料来源 `WORLDTRACE_SOURCE`（见「数据获取」）：
  - `hub`（推荐）：`WorldTraceDataset` 摘要钉下载全量语料后逐条目流式转换，
    全程无 pickle；
  - `sample`（默认，桥接参照口径）：`worldtrace_sample.pkl`（作者样例 2000
    条）首跑自动转换为 L2 `TrajectoryDataset`，数据层 parity 由
    `py_tests/algorithms/parity/test_unitraj_dataset_parity.py` 锁定
  两口径产物同为 `worldtrace_arrow/`（L2 `TrajectoryDataset`），DataModule
  消费与 RNG 消费顺序逐位不变；hub↔sample 两口径的转换校准（同一轨迹逐位
  等价）由 `py_tests/datasets/open_source/test_worldtrace_bridge.py` 锁定；
  `model.pt` 为作者发布权重（退役前三变体快评的 released 变体消费，见下文留档）
  ——作者官方渠道（Yasoz/UniTraj 仓库）发布工件，指纹已登记（sha256
  `0573caf8…904cc`，9 567 243 B，见 `trajdl.evaluation.adapters.
  UNITRAJ_MODEL_PT_SHA256`；`--ckpt` 读取面走 `weights_only=True` 不设运行门，
  核对工具在贡献者层）
- 冒烟：`MAX_EPOCHS=1`；**显存 ≥ V100-32G**（bs=1024，16G OOM 实证，
  GPU 峰值 63%/32G）
- 冒烟参数：`USE_SMALL_DATASET=<N>`，N = 轨迹行数（`--max-rows` 行序前 N，
  首跑转换即截断）；实现点：run.sh 经 stage_lib
  `small_dataset_args "--max-rows"` 翻译 → 转换 CLI（`sample` 面
  `scripts/convert_to_arrow.py` / `hub` 面 `scripts/convert_from_hub.py`，
  同一 `--max-rows` 契约），校验由 stage_lib small_dataset_args 承担
  （非正整数 fail-fast）
- 产物为**条件回传**：若设置 `OUTPUT_DIR`，结束时整体回传 `OUTPUT_DIR/output/`，
  未设置则不回传（产物只留在 `WORK_DIR`，不再默认落本目录 `output/`）
- 外部调度器入口：贡献者层脚本

## 数据获取（推荐：本项目 hub 口径；样例 pkl 已降级为桥接参照）

**推荐口径（`WORLDTRACE_SOURCE=hub`）**：全量 WorldTrace 语料走本项目
open_source 数据集类 `WorldTraceDataset`（HF/MS `OpenTrace/WorldTrace`，
两文件 Trajectory.zip / Meta.zip，逐文件 size + SHA-256 摘要钉，两 hub 发布
值交叉核验一致）。`run.sh` 的 hub 分支经 `scripts/convert_from_hub.py`
完成「摘要钉下载 → 逐条目流式转换为 L2 Arrow」，整条链路只读开放格式，
**不读任何 pickle**，也不需要 `DATA_DIR` 预置语料。全量约 35 GB，冒烟用
`USE_SMALL_DATASET=<N>`（经同一 `--max-rows` 语义截断转换条目数）。

**样例口径（默认，桥接参照）**：`DATA_DIR/worldtrace_sample.pkl`（作者样例
2000 条）与 `model.pt`（作者发布预训练权重）来自 WorldTrace/UniTraj **作者
官方渠道** [Yasoz/UniTraj](https://github.com/Yasoz/UniTraj)（`data/` 目录），
须手工下载后放入 `DATA_DIR`。样例 pkl 的定位是**小样例桥接参照**：数据层
parity 链与 converter 校准测试（`py_tests/datasets/open_source/
test_worldtrace_bridge.py`）以它对齐 hub 口径的转换产物；其本地指纹已登记
（sha256 `2a52f8d2…14d95a`，19 018 422 B，见 `trajdl.datasets.open_source.
worldtrace.WORLDTRACE_SAMPLE_PKL_SHA256`），桥接腿对漂移文件拒绝校准。
作者 README 称样例为 1,000 条，实际发布文件为 2,000 行（已实证）。

### 第三方 pickle 信任门（`--allow-third-party-pickle`）

`worldtrace_sample.pkl` 是第三方文件，而 pickle 反序列化会**执行文件内的任意
代码**，因此本项目的转换入口默认**拒绝**读取任何 pickle：

- 库层：`trajdl.datasets.modules.unitraj_convert.convert` /
  `convert_worldtrace_pickle` 默认抛 `ValueError`，需显式传
  `allow_third_party_pickle=True`；
- CLI：`scripts/convert_to_arrow.py` 需显式带 `--allow-third-party-pickle`；
  parity fixture 生成端 `gen_dataset_parity_fixtures.py` 同一旗标；
- `run.sh`：本配方首跑的转换固定携带该旗标——输入正是你按下文「数据获取」
  从作者官方渠道亲手下载并放入 `DATA_DIR` 的文件，信任决策由配方显式作出。

显式放行时会发 `RuntimeWarning` 提示风险。放行只对**来源可信**的 pickle 有意
义；若担心下载文件被篡改，请从作者仓库固定渠道获取并自行校验。转换**产物**
（`worldtrace_arrow/`，L2 `TrajectoryDataset` 的 Arrow/parquet 开放格式）不受
门控影响，后续训练链路不再读取任何 pickle。

## UniTE 下游（已退役，历史留档）

下游矩阵评测入口已随 UniTE 统一矩阵退役，本目录不再
提供可运行的下游评测入口；以下为退役前的历史口径，仅作留档：

- adapter：`trajdl.evaluation.adapters.UnitrajEncoder`（框架层公开 API，不随
  矩阵退役；cls 位输出、恒定顺序 + 全量可见自定口径；`--ckpt` 三态：
  `*.ckpt` Lightning / 裸 state_dict（model.pt）/ `random`；坐标归一化统计量经
  `--norm-mean`/`--norm-std` 显式传入二元组，须与 ckpt 训练配置同源）
- 作者侧收敛基准：val loss 0.0085（作者源码 s42）；TrajDL 侧 ours 0.0099（训练
  随机流不同，非逐位对齐场景）；快评 dest acc@1 released 0.113 / ours 0.106 /
  random 0.069（chengdu grid）——移植有效性闭环

## 已知发布版限制

变长 indices：语料重采样后 >200 点的样本掩码数 >100，默认 collate 会崩
（样例语料恰好全 ≤200 点未暴露）。全量语料预训练前需两侧定方案，
已在贡献者层留档（发布缺口 5）。
