# TrajDL Benchmark 约定（全算法统一）

所有算法目录（`scripts/benchmark/<algo>/`）遵循同一套运行约定。新算法接入
必须按本约定实现；老算法已在 0.2.0 重跑前统一到此。

## 目录结构

```
scripts/benchmark/<algo>/
├── README.md            # 必备：数据/协议组/用法/已知限制
├── configs/             # LightningCLI yaml（作者超参，注释注明协议出处）
├── preprocessing.sh     # 阶段脚本（按算法拆分；数据为重来时幂等）
├── pretrain.sh / train.sh / eval.sh
└── run.sh               # 一键编排（唯一入口，遵循下述运行约定）
```

## run.sh 运行约定（统一模板）

**骨架唯一来源（CI 门禁）**：run.sh 的公共骨架只允许来自共享库
`scripts/benchmark/common/stage_lib.sh`——文件头三件套：

```bash
REPO_ROOT="$(pwd)"
source "${REPO_ROOT}/scripts/benchmark/common/stage_lib.sh"
init_run <family>        # family = 小写目录名；置 ALGO/BENCHMARK_DIR/WORK_DIR 并 mkdir、
                         # source monitor.sh、cd 进算法目录、打欢迎横幅、重置阶段计数
```

三件套之后**紧随** `STAGES="${STAGES:-...}"` 默认行；阶段包裹一律
`stage_start <phase> "<Label>"` / `stage_stop <phase> "<Label>"`；条件跳过的编号横幅用
`stage_skipped <N> "<Label>"`；种子/轮数翻译用 `seed_args` / `max_epochs_args "<flag>"`；
取上一阶段的 ckpt 只许用 `pick_latest_ckpt_folder` / `pick_latest_last_ckpt`；
产物回传用 `finish_run`。在 run.sh 里复制上述任何一环的等价实现（本地定义
`has_stage`、手写回传段、手工组装 `SEED_ARGS`、手写 `lightning_logs/version_*` 路径）
都会被 CI 门禁拒绝；改共享行为
的唯一途径是改 stage_lib.sh。成熟样例：`scripts/benchmark/t2vec/run.sh`。

开场清理守卫 `clean_stale_artifacts`（见下文「产物挑选与开场清理」）是骨架头部唯一
允许的额外行：位置钉在产物根定稿处之后（普通家是 `init_run`，以 `RUN_DIR` 为产物根的
两家是 `export RUN_DIR=...`）、**第一个 `stage_start` 之前**；骨架头部（`init_run` 与
`STAGES` 默认行之间）不允许出现任何其它实现——`STAGES=` 声明的正则按行锚定，插行即破门禁。

1. **WORK_DIR（中间产物）**：`init_run` 内置 `WORK_DIR="${WORK_DIR:-/tmp/<algo>_dl}"`
   并 mkdir——所有中间产物/输出只写容器本地盘。**绝不直接写网络挂载盘**（负缓存、
   fcntl 锁、symlink 限制均实证踩坑）。**该默认值只为一次性容器设计**（容器一次性，
   产物由 OUTPUT_DIR 回传，容器销毁即弃）；在开发机上直接跑 run.sh 必须显式覆盖
   `WORK_DIR`（如指向大容量数据盘路径）——开发机 `/tmp` 与系统盘共用且多人共享，
   容量小，写满会影响整机。
2. **OUTPUT_DIR（产物回传）**：run 末尾调 `finish_run`——未设 OUTPUT_DIR 时静默
   no-op（本地开发）；设置后打印 `=== [<algo>] Syncing artifacts to <OUTPUT_DIR> ===`
   并 `mkdir -p "${OUTPUT_DIR}/output"` + `cp -r "${WORK_DIR}/output/."
   "${OUTPUT_DIR}/output/"`（无 `|| true`，拷贝失败即致命，禁止静默吞掉）。回传
   一律走 `finish_run`，run.sh 内不得自写 echo + cp 段。OUTPUT_DIR 的完整取值
   语义（含空串非法态）由下文「OUTPUT_DIR 哨兵契约」一节唯一定义。
3. **STAGES 门控**：`STAGES="${STAGES:-preprocess,pretrain,training,evaluation}"`
   （按算法微调命名）紧随头部三件套；每个阶段块用 `if has_stage "<name>"; then ... fi`
   包裹（`has_stage` 由库提供，run.sh 内不得本地定义）。
4. **监控三件套（库接管）**：`init_run` source `common/monitor.sh`；`stage_start`
   调 `start_monitor <phase>` 并启动计时，`stage_stop` 调 `stop_monitor` +
   `print_peak_resources <phase> "<Label>"` 并打 elapsed 行。**家族侧保留件
   （留在 run.sh）**：尾部逐阶段 `print_peak_resources` 重打印块
   （phase 列表各家不同）+ 收尾 `cleanup_monitor`（必须调用）。合法特例：
   blue 的 classification/similarity 嵌套子相位 monitor 对。
5. **冒烟**：`MAX_EPOCHS=<n>` 覆盖所有训练阶段的 trainer.max_epochs；参数由
   `max_epochs_args "<flag>"` 组装为 `MAX_EPOCHS_ARGS` 数组，未设时为空数组。
   `USE_SMALL_DATASET=<N>` 限预处理样本数为 N（单位各家 README 声明），翻译由
   `small_dataset_args "<flag>"` 组装为 `SMALL_DATASET_ARGS` 数组（未设为空数组、
   非正整数快速失败），冒烟 SLA ≤10 分钟。
6. **种子**：run.sh 接受 `--seed_everything <n>` 透传（双阶段算法两个阶段必须同
   种子）；`SEED` 环境变量由 `seed_args` 翻译——置于所有阶段调用之前：未设时静默
   （yaml 默认种子生效）；设置时先做非负整数校验（非法值 fail-fast，先于任何 python
   启动），再打印 `[Override] SEED=<n>` 并组装 `SEED_ARGS`。
7. **stdout 现形态（由库打印，日志 diff 以此为准）**：
   - 欢迎三行横幅（`init_run`）：`=== [<algo>] Starting benchmark run ===`、
     `Working directory: <BENCHMARK_DIR>`、`Run directory: <WORK_DIR>`
     （家族标签为小写目录名）；
   - 阶段横幅（`stage_start`）：`=== [<algo>] Step N/M: <Label> ===`，M = 当前
     STAGES 选中阶段数（动态），skip 分支用 `stage_skipped <N> "<Label>"` 打
     `... (skipped) ===` 变体且**消耗步号 N**，N 超出选中总数时分母 clamp，
     不会出现 `Step 2/1` 这类 absurd 分母；
   - `stage_stop` 尾部 elapsed 行：`  [<algo>] <Label> elapsed: <N>s`；
   - 开场清理守卫行（`clean_stale_artifacts`，仅在有可删物时打印）：逐条
     `[<algo>] Clean guard: removed stale logger tree <dir>` + 一行汇总
     `[<algo>] Clean guard: <N> stale logger tree(s) removed under <WORK_DIR>/output (...)`；
     全新 `WORK_DIR` 下零输出；
   - 每阶段 Resource Usage 打印（stage_stop + 尾部重打印块双打印，家族侧保留件）+
     `finish_run` 的 `Syncing artifacts to` 回传横幅（守卫见约定 2）；
   - 收尾 `=== [<algo>] Benchmark run completed successfully ===`；评测指标用可
     grep 的稳定关键词（如 `[UNIT-EVAL]`、`Test  results:`、`MR / HR`）。

## OUTPUT_DIR 哨兵契约（产物回传的唯一权威）

各家 run.sh 头注里的"契约见 scripts/benchmark/README.md"指向的就是本节——契约
语义只在此处维护，run.sh 与家族 README 不复述细节。

run.sh 本体对 OUTPUT_DIR **永不设默认值**；是否回传只由 `finish_run` 的守卫决定
（实现见 `scripts/benchmark/common/stage_lib.sh` 头部 finish_run 条目与函数体）。
OUTPUT_DIR 是**三态哨兵**：

| 状态 | 语义 | 行为 |
|------|------|------|
| 未设（unset） | 本地开发 / 无需回传 | `finish_run` 静默 no-op——产物只留在 `WORK_DIR` |
| 设为非空路径 | 产物回传目标 | 打 `=== [<algo>] Syncing artifacts to <OUTPUT_DIR> ===` 横幅 + `mkdir -p "${OUTPUT_DIR}/output"` + `cp -r "${WORK_DIR}/output/." "${OUTPUT_DIR}/output/"`（无 `\|\| true`，拷贝失败即致命） |
| 设为空串（`""`） | **非法态** | 禁止到达 run.sh：由外部调度器接入层（贡献者层 wrapper）在任何重活开始前 fail-fast 退出，非法空串永远不会出现在 `finish_run` 处 |

入口层（wrapper，即下文「外部调度器接入约定」一节的主体）实现约束：

- **禁止** `OUTPUT_DIR="${OUTPUT_DIR:-<默认值}"` 写法——bash `:-` 把调用方显式
  传入的空串当未设，会静默回退到共享默认产物路径（实证踩坑：曾覆盖共享目录下的
  基准产物）；必须用 `${OUTPUT_DIR+set}` 区分"未设"与"空串"。
- wrapper 层可以在自己的命名空间里增设"显式禁用回传"类 sentinel（解析后以**未设**
  状态传给 run.sh）；传给 run.sh 的永远只有上表前两个合法状态。
- 入口层为 OUTPUT_DIR 计算默认回传路径是合法的（仅在"未设"时生效），但默认值本身
  属于贡献者层部署约定，不进主干 run.sh。

回传目标目录（`<your-artifact-dir>`）由部署方自行选择——只要能持久保存产物即可；
run.sh 与 `finish_run` 对目标路径本身零假设。

## 产物挑选与开场清理（RUN_DIR / WORK_DIR 契约的姊妹条款）

家规：「挑选器统一 + 清理守卫」。事实基线：yaml 级 logger 显式化已撤销，家规是
**默认 TensorBoardLogger**——产物因此恒落
`<trainer.default_root_dir>/lightning_logs/version_N`，而 `N` 在同一输出目录里每次 fit
自增。于是"写死 `version_0`"是错的：在没清空的 `WORK_DIR` 里复跑失败阶段，脚本会静默
消费上一轮遗留的 ckpt 树，**产出错误指标**（比报错危险得多）。两条家规都由
`scripts/benchmark/common/stage_lib.sh` 承担，run.sh 只调用：

1. **挑选器只走共享件**（`pick_latest_ckpt_folder` / `pick_latest_last_ckpt`）：按 mtime
   取最新一轮 `version_N`（trajmamba 的先例形制），mtime 撞秒时以 `version_N` 数值序兜底
   （NAS 上秒级时间戳会让相邻两次 fit 撞进同一秒）。目录形态的返回值即各家
   `--ckpt_folder` 的取值形态（`.../version_N/checkpoints/`，带尾斜杠）。命中多个 version
   时先向 **stderr** 打 LOUD 告警（列出在场目录 + 实际选中项），**非致命**；一个都没有时
   rc 1 + 点名扫描过的前缀，绝不回退成某个具体的 `version_0` 路径。形制门禁：
   `py_tests/benchmark/test_ckpt_pick_gate.py` 禁止任何 benchmark shell 出现
   `lightning_logs/version_<digits>`。
2. **开场清理守卫**（`clean_stale_artifacts`，run.sh 在第一个 stage 之前调用）：删掉上一轮
   遗留的 `<产物根>/output/**/lightning_logs`。删除面钉死在这个子树——预处理产物、tokenizer、
   跨 seed 复用的 w2v/node2vec 资产与数据 staging 全部存活；产物根未设/空串/相对路径/文件系统
   根一律拒绝执行（rc 1，一个字节都不删）。幂等：没有 logger 树在场就是零删除，重复调用无害。（先 `readlink -m` 归一化再判，`/abs/.../../../..` 这种绝对拼写→根解析同样拒）
   唯一登记豁免：blue（其 staging 块在数据未就位时整目录 `rm -rf "${WORK_DIR}"`，且挑选器
   本就是 `find` + `ls -t` 的新序形态）。

**迁移须知**：复跑失败阶段现在评估的是**本次行走**的最新一轮产物；想在旧 `WORK_DIR` 里
复用上一轮的 ckpt（例如单独重跑 evaluation、或跨作业 pretrain→eval 分离），必须先自己把
产物树拷到消费路径上，否则会撞见挑选器/守卫的 loud fail。

同理适用于各家 README 的「手动分步命令」：那里的示例按**首跑**形态写死 `version_0`
（BC-23 要求示例与 run.sh 的 argv 同形，形制门禁只扫 shell 件，不扫文档）。在复用过的
`WORK_DIR` 里照抄这些示例，等于手工踩回本节描述的静默错位——要么走 run.sh，要么自己取
最新一轮：`ls -1dt <产物目录>/lightning_logs/version_*/ | head -1`。

## 外部调度器接入约定

外部调度器经环境变量把参数传入 run.sh：`WORK_DIR`、
`OUTPUT_DIR`（解析必须遵守上文哨兵契约）、`SEED`（转发给 `seed_args`）与算法特定
参数。薄壳三段式：`source` 运行环境 setup 脚本 → 激活 Python 虚拟环境 →
导出默认环境变量 → `bash scripts/benchmark/<algo>/run.sh`。
一次性实验入口不进主干（用完即删）。

## 评估框架约定

- 下游统一走 `trajdl.evaluation` 三层抽象（EmbeddingSource 协议 → TaskHead
  → DownstreamAdapter）；产品内置算法 adapter 位于
  `trajdl.evaluation.adapters`，新 adapter 用 `@register_embedding_source` 注册，
  runner 对具体算法零感知。
- 载体 `EmbeddingBatch`（tokens/coords/timestamps ragged 行对齐）；padding
  与池化是 adapter 职责；出口统一 `to_numpy`。
- 指标：分类 acc@{1,5,10}+macro-F1、回归 MAE/RMSE/MAPE、检索 hit@k（L2）。
- **公平比较口径**：开放式城市口径的 python 阶段脚本（samples /
  fit_locseq_tokenizer / evaluate）单实现位于
  `scripts/benchmark/common/scripts/`，各家族 shell 经 `COMMON_SCRIPTS` 引用，
  不再有"评估框架宿主 + 矩阵对比"双角色目录；全仓效果数字的比较台账
  （谁能和谁比、各算法复现口径与已声明偏差）以
  `docs/supplementary/benchmarking.md` 的 **Fair-comparison declaration**
  一节为唯一权威。

## 新算法接入 checklist（0.2.0 实操顺序）

1. Source study of the algorithm (model / data / training protocol / release gaps);
   write down the integration plan before touching code.
2. Study the author's reference implementation: pin the upstream repo and revision,
   and record any upstream bugs you must work around, so parity checks have a fixed
   reference point.
3. TrajDL 移植：`python/trajdl/algorithms/<algo>/` + 数据模块 + Lightning 封装。
   DataModule 约定：构造参数拍平（jsonargparse 不收嵌套 dataclass，blue 实证）、
   路径参数显式 `str | None`，且必须在类上声明
   `path_params: ClassVar[tuple[str, ...]]`（相对路径由 TrajDLCLI 按 run_dir
   自动前缀化，见 `trajdl.utils.path_params`）；继承 `BaseSeqDataModule` 的
   只需声明特有键（tokenizer/ds_path 已由基类覆盖）
4. Parity：确定性 fixtures（贡献者层维护）逐位对齐 + 单测
5. benchmark：按本 README 约定建目录 + 容器冒烟 + formal + seed 批
6. perf ledger + 对齐结论落档（贡献者层维护）

## Docker

- The published runtime image is defined by `docker/py312_cu124_runtime.dockerfile`;
  keep the torch build and CUDA version aligned with the author protocol, and after
  installing dependencies always double-check with
  `python -c "import torch; assert '+cu124' in torch.__version__"`.
- Install runtime-only dependencies with `uv pip install --no-deps` so that
  installing extras can never pull torch along for an upgrade.
