# TrajMamba Benchmark (TrajDL side)

**Style**: B（变体：pretrain/finetune/test/search 内嵌 stage-contract run.sh，经 LightningCLI `main.py fit` + `configs/*.yaml` 编排，无独立 train.sh/evaluate.sh）

TrajMamba 的 TrajDL 原生实现：两阶段蒸馏预训练（TrajClip teacher → Trajectory_Mamba
student + MEC loss）→ destination-prediction finetune/test → 可选 similar-trajectory search。
训练循环在包内 LightningFramework（`python/trajdl/algorithms/trajmamba/framework.py`：
TrajClipPretrainFramework / TrajMambaDistillFramework / TrajMambaFinetuneFramework），
模型代码在 `python/trajdl/algorithms/trajmamba/`（mamba-ssm 经 `trajdl[mamba]` extras 懒加载），
列式数据层在 `python/trajdl/datasets/modules/trajmamba.py`（TripColumnarStore，向量化 collate）。
benchmark 目录只剩编排 glue：run.sh（阶段编排/守卫/计时/聚合）+ scripts/eval.py
（destination/search 评测）+ scripts/materialize.py（teacher embeds 物化）。

## 与作者参考实现（容器化拷贝）的关系

- 语料：作者 `compress_traj`（stay-point/steady-pace 启发式）产物 h5 直接复用
  （`AUTHOR_PROCESSED_DIR`，来自作者参考实现 run 的 processed_data 回传，容器化拷贝由贡献者层维护），
  保证双臂逐位同语料；本侧加工为 Arrow IPC store（border 统计语义 = 作者 train_traj_df）。
- road_neighbors：**恒由本仓重建**——road_info（hub）+ train 语料的向量化等价实现
  （作者 construct_road_neighbor_sets 的输出，普通 int64/float64 数组），作者
  road_meta npz 的 copyfile 捷径已删除。读取面焊死 `allow_pickle=False`
  （`load_road_neighbors`，P2 过渡性信任位 `trust_external_assets` 已随作者
  pickle 资产一起移除）；object-dtype 的遗留作者产物会在读取前被 magic-sniff
  拒绝，报错直接给出重生命令。
- search meta（qrytgt/neg_indices）：同理由本仓**确定性再生**——
  `scripts/search_meta.py` 按作者 `construct_STS_meta` 协议逐位移植（trip 采样
  用作者硬编码 `random.seed(10)`；负样本抽取作者从未给 numpy RNG 播种、其原始
  npz 本就不可复现，本端口在协议相对位置显式播种 `neg_seed=10`），输入是回传
  的 SimTrips 表 + test 语料表（经 `h5_frame` 开放表通道读取），产物为普通
  ndarray npz，读取面（`_load_search_meta`）同样焊死 `allow_pickle=False`。
- poi/road 文本 embedding：TrajDL hub（`unite_{city}_embedding`，与作者 samples npy 逐位一致）。

## 数据获取（processed 产物非 hub 分发）

`AUTHOR_PROCESSED_DIR`（作者产物目录占位，指向作者 processed_data 的回传位置即可）指向作者
`compress_traj` 处理产物（压缩语料 h5 + `search_meta/` 的 SimTrips 表），该产物**不经本项目
hub 渠道分发**（conf.py 无对应数据集类）：

- 唯一现成获取途径 = 先跑作者参考实现（容器化拷贝 trajmamba `scripts/run.sh`，贡献者层维护）
  产出并回传 processed_data（preprocessing.sh 头注「作者参考实现 run.sh Step1 回传产物」）。
- 原始 chengdu.h5 / xian.h5 在 hub（`UniteChengduDataset` / `UniteXianDataset`），
  poi/road embedding 资产同在 hub（`unite_{city}_embedding`）。轨迹语料只吃
  processed 产物；pois / road_info 与 embedding 旁路资产经 hub loader 读取为
  框架帧（首次使用自动下载缓存，P3 [39] 起不再直读本地 h5）——仅有 hub 原始数据
  不足以起跑。

## 本地流程

```bash
# 1) 预处理（CPU）：作者 processed_data -> Arrow IPC store + 模型输入
CITY=chengdu DATA_DIR=/tmp/tm_data \
AUTHOR_PROCESSED_DIR=/path/to/author_processed_data \
    bash scripts/benchmark/trajmamba/preprocessing.sh

# 2) 训练 + 测试（stage-contract：pretrain → finetune → test，search 可选）
CITY=chengdu DATA_DIR=/tmp/tm_data WORK_DIR=/tmp/tm_run \
    bash scripts/benchmark/trajmamba/run.sh
# 可选阶段/权重复用：
#   STAGES=pretrain,finetune,test,search ...（默认 pretrain,finetune,test）
#   --teacher-ckpt <stage-1 Lightning ckpt>  跳过 teacher fit
#   --student-ckpt <stage-2 Lightning ckpt>  跳过 pretrain，finetune/search 从该权重起步
```

外部调度器一键入口（含 uv sync + mamba 依赖安装 + 数据 staging + 产物回传）：

```bash
bash <外部调度器入口脚本 trajmamba>   # CITY/SEED/STAGES env 可覆盖
```

## 冒烟（local_test）

preprocessing.py 的 `--city small_chengdu --small-samples-dir <作者 samples 目录>` 走作者小样本
（small_chengdu.h5 + small_*_embed.npy），几分钟内完成 pretrain/finetune/test 全链路。
注意 `--small-samples-dir` 模式现在同样依赖 `unite_chengdu` 的 hub 缓存：P3 [39]
loader 路由后 pois/road_info 恒经 hub loader 帧读取（作者 samples h5 里的这两张表
与 hub loader 输出逐帧相等，由 `py_tests/benchmark/test_trajmamba_loader_routing.py`
锁定），samples 目录只提供 small 语料 h5 与 small_*_embed.npy。search 需要
search meta：现由 preprocessing.py 在数据阶段**再生**（`search_meta.regenerate_search_meta`，
输入 = 作者 local_test run 回传 `search_meta/` 里的 SimTrips 表 + traj_meta 语料表；
作者生成的 qrytgt_negidx/sim_indices npz 本身不再被接受也不需要——仓内生成器
按作者采样协议产出逐位一致的 qrytgt），CLI 面参数
`--num-target/--num-negative/--same-OD-thres` 与 `eval.py` 同名参数决定产物命名
（默认 1000/5000/50；作者 small 面用 30/17/50）。两个 npz 资产面均无信任位：
读取焊死 `allow_pickle=False`，遗留作者 object-dtype 产物会被拒绝并提示重生命令。

`USE_SMALL_DATASET=<任意非 0 值> bash scripts/benchmark/trajmamba/run.sh` 自动
命中该小语料（CITY→small_chengdu，模型参数沿用 chengdu：CONFIG_CITY=chengdu），
无需手工传 `--city`。

冒烟下限：`MAX_EPOCHS` 必须 ≥ MEC λ-schedule warmup（`mec_warmup_epoch`，configs
默认 5）——`MAX_EPOCHS < mec_warmup_epoch` 会使 λ-schedule horizon 出负、finetune
阶段以 negative dimensions 报错退出（作者协议既有的参数下限，P3 冒烟暴露）。

## 环境变量

| 变量名 | 默认值 | 说明 |
|--------|--------|------|
| `CITY` | `chengdu` | `chengdu` / `xian`（`small_chengdu` 由 USE_SMALL_DATASET 改写命中） |
| `CONFIG_CITY` | 同 CITY | 模型参数城市（configs/${CONFIG_CITY}_{teacher,student,finetune}.yaml）；small_chengdu 自动回落 chengdu |
| `DATA_DIR` | 必填 | 列式存储/模型输入目录；已有 train_keep0.arrow + road_neighbors.npz 时跳过 preprocessing（幂等） |
| `AUTHOR_PROCESSED_DIR` | 未设置 | 作者 processed_data 目录（压缩语料 h5 + search_meta/ SimTrips 表），preprocessing 输入；road_meta/search npz 产物不再被读取 |
| `WORK_DIR` | `/tmp/trajmamba_dl` | 训练产物根目录；ckpt/metrics 在 `${WORK_DIR}/output/${CITY}` |
| `OUTPUT_DIR` | 未设置 | 产物回传目录（设置后 run 结束整体 cp） |
| `STAGES` | `pretrain,finetune,test` | 逗号分隔：pretrain,finetune,test,search；test 需 finetune 同程，finetune/search 需 pretrain 或 --student-ckpt（纯 shell 守卫先于一切重活） |
| `NUM_TARGET` / `NUM_NEGATIVE` / `SAME_OD_THRES` | `1000` / `5000` / `50` | search meta 再生与 eval.py search 的同名参数（决定 qrytgt_negidx 产物命名，两侧必须一致；作者 small 面为 30/17/50） |
| `SEED` | 未设置 | 训练层种子，seed_args 翻译为 `--seed_everything` 注入全部 fit 阶段（非负整数校验 fail-fast） |
| `MAX_EPOCHS` | 未设置 | 冒烟参数：覆盖每个 fit 阶段（teacher/student/finetune）的 `trainer.max_epochs`；student 的 MEC λ-schedule horizon（`model.init_args.num_epoch`）同步注入保持等长（finetune 无 MEC schedule，只注入 `trainer.max_epochs`） |
| `CUDNN_DETERMINISTIC` | run.sh 恒 export `1` | 精确对齐实验的 cuDNN 确定性开关（framework 侧 apply_cudnn_determinism 消费） |
| `USE_SMALL_DATASET` | 未设置 | 布尔语料替换——值仅判非空且≠0，命中后 CITY→small_chengdu，不参与计数（实现点：run.sh / preprocessing.sh 头部 CITY 改写，仅 CITY=chengdu 默认态生效）。取值约束是语料替换型：值不参与正整数校验，非数字值同样命中替换 |

## 输出（stage-contract）

run 结束 stdout 打印统一 JSON：`{city, metrics: {destination_prediction, search},
stage_time_s: {pretrain, finetune, test, search}}`；同内容落盘
`${WORK_DIR}/output/${CITY}/metrics.json`（`{metrics, stage_time_s}`）。
search 协议固定使用 **pretrain** student 权重（不吃 finetune 结果）。

## 依赖

`uv sync --extra cu124 --extra mamba`：mamba-ssm 2.2.4 / causal-conv1d 1.5.0.post8
为 pyproject 版本 pin（PyPI 仅有 sdist、无任何平台 wheel），安装需本地 CUDA 编译
工具链（nvcc + 环境中已装兼容 torch）；免编译路径用贡献者层 wheel 构建脚本产出的源码编译 wheel；
旧 wheel 直链已收进贡献者层留档
（GitHub Releases wheel feed 落地前的过渡）。GPU 必需（triton kernel）。
