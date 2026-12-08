# Copyright 2024 All authors of TrajDL
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#    http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.

"""run.sh 的 SEED env 翻译单测（WS1 Task 7/8，unified SEED 翻译约定）。

覆盖 ctle / deepmove / gmvsae / t2vec / tuler / trjsr / blue / tale / unitraj /
stlstm 十家（trajcl 已有专测 test_trajcl_seed_chain；trajmamba 迁 LightningCLI 后
同为 seed_args 形态，但预处理幂等标记不同，见文件末 TestTrajmambaSeedTranslation
专属类）。手段 =
``test_trajcl_seed_chain`` 的 PATH python stub：run.sh 的
训练调用（经 train.sh / pretrain.sh 或直接 python）最终都 exec 裸 ``python``，stub 把
每次实收参数逐行落盘，即可免数据、免 torch 断言注入。

逐家断言：

1. ``SEED=99`` → 每条训练调用（``main.py fit`` / ``pretrain.py fit``）都带
   ``--seed_everything 99``（两阶段算法 ctle/gmvsae/tale 两阶段同种子；blue
   pretrain+downstream；单阶段家恰一条）；
2. ``SEED=99`` + CLI ``--seed_everything 7`` → 最右出现值为 7（argparse
   last-wins，CLI 显式值赢过 env 翻译）。blue / unitraj 的 run.sh 无 ``"$@"``
   透传（硬编码参数面），不适用该断言，显式 skip；
3. SEED 未设 → 训练调用里不出现 ``--seed_everything``（run.sh 不注入）。对
   blue / unitraj 这是"收敛 off 硬编码 SEED:-42"的行为证明：unset 不会
   硬发 ``--seed_everything 42``，该路径交还 yaml 默认；
4. ``SEED=abc`` → rc=1 且 stderr 点名 "SEED must be a non-negative integer"，
   stub 日志零落盘（失败发生在任何 python 拉起之前）。

tale 附加守门：w2v 底座（ns/hs 分支）仍携带 ``--seed "${ASSET_SEED:-42}"``
（资产种子恒 42），防未来编辑把 ASSET_SEED 误接进 SEED 链。
"""

import subprocess
from dataclasses import dataclass, field
from pathlib import Path

import pytest

REPO_ROOT = Path(__file__).resolve().parents[2]


@dataclass(frozen=True)
class ScriptSpec:
    """一家 run.sh 的免数据干跑配方。

    stages:        只放行训练 stage 的 STAGES 逃逸值（跳过 preprocess/evaluation 等
                   需要真实数据的阶段）。
    train_calls:   SEED 已设置时预期捕获到的训练调用（``fit``）条数。
    cli_forward:   run.sh 是否把 CLI "$@" 透传进 LightningCLI（blue/unitraj 否）。
    extra_env:     该家必需额外 env（WORK_DIR/HOME 等由 runner 统一注入）。
    preseed:       训练调用之前的无阶段门控块的数据逃逸：
                   - "porto": WORK_DIR/data/porto/{traj.parquet,traj_arrow}（blue）
                   - "unitraj": WORK_DIR/data/UniTraj/{worldtrace_sample.pkl,worldtrace_arrow}（unitraj）
                   - "tuler_raw": 以符号链接拼出 fake REPO_ROOT，喂 processed_data 前置检查（tuler）
    fit_ckpt_parent:
                   干跑放行到了"消费上一个 fit 产物"的 stage 时（ctle/tale/gmvsae 的
                   training 读 pretrain 的 ckpt 目录），stub 必须真的把 Lightning 产物
                   落在 WORK_DIR 内的这个相对目录上——run.sh 的挑选器
                   （stage_lib ``pick_latest_ckpt_folder``，2026-12-05 家规）只认在场
                   的 ``lightning_logs/version_*/checkpoints``，无产物即 fail-fast，
                   绝不回退到写死的 version_0 假树。同 trajmamba 干跑 shim 的先例。
    """

    stages: str
    train_calls: int
    cli_forward: bool = True
    extra_env: dict = field(default_factory=dict)
    preseed: str = ""
    fit_ckpt_parent: str = ""


SPECS = {
    # DATASET=gowalla 绕开 pek 分支的 hub 数据下载（首次运行需网络，测试须离线）
    "ctle": ScriptSpec(
        stages="pretrain,training",
        train_calls=2,
        extra_env={"DATASET": "gowalla"},
        fit_ckpt_parent="output/gowalla/pretrain",
    ),
    "deepmove": ScriptSpec(stages="training", train_calls=1),
    "gmvsae": ScriptSpec(
        stages="pretrain,training",
        train_calls=2,
        fit_ckpt_parent="output/porto/pretrain",
    ),
    "t2vec": ScriptSpec(stages="training", train_calls=1),
    "tale": ScriptSpec(
        stages="pretrain,training",
        train_calls=2,
        fit_ckpt_parent="output/foursquare_nyc/pretrain",
    ),
    "trjsr": ScriptSpec(stages="training", train_calls=1),
    "tuler": ScriptSpec(stages="training", train_calls=1, preseed="tuler_raw"),
    "blue": ScriptSpec(
        stages="pretrain,downstream", train_calls=2, cli_forward=False, preseed="porto"
    ),
    "unitraj": ScriptSpec(
        stages="pretrain", train_calls=1, cli_forward=False, preseed="unitraj"
    ),
    # stlstm（shape 2：字符串拼接翻译）：训练行无 "$@" 透传，cli_forward=False；
    # w2v pretrain 属 ASSET 层资产步，不在 training stage 内
    "stlstm": ScriptSpec(stages="training", train_calls=1, cli_forward=False),
    # transfertraj（WS3 Task 4 补测）：export flavor 的 SEED 数值守卫
    # 经 stage_lib seed_args 统一收口，自带 fail-fast。STAGES=pretrain 走
    # pretrain.sh → main.py fit；transfertraj 资产的存在性幂等守卫在
    # 空 WORK_DIR 下全部落到 shim 分支（shim 不落盘 fit token），零数据依赖。
    # （unite 同 shape 条目随统一矩阵退役删除。）
    "transfertraj": ScriptSpec(stages="pretrain", train_calls=1),
}

ALGOS = list(SPECS)


def _run_sh(algo: str, tmp_path: Path, seed: str | None, cli_args=(), env_extra=None):
    """免数据干跑一家 run.sh：PATH stub python 把每次实收参数逐行落盘。

    返回 (CompletedProcess, 训练调用行列表)——训练调用 = 参数中含裸 ``fit`` token
    的 python 拉起（main.py fit / scripts/pretrain.py fit）。
    """
    spec = SPECS[algo]
    shim_dir = tmp_path / "shim"
    shim_dir.mkdir(exist_ok=True)
    log = tmp_path / "python_args.txt"
    work_dir = tmp_path / "work"
    shim = [
        "#!/bin/bash",
        f'echo "$@" >> "{log}"',
    ]
    if spec.fit_ckpt_parent:
        # 每次 fit 调用都在 WORK_DIR 内落下 Lightning 产物树（版本目录固定 version_0，
        # 与真实 logger 的自增语义一致：同一目录反复覆写，挑选器只会看到一个 version）。
        ckpt_dir = (
            work_dir / spec.fit_ckpt_parent / "lightning_logs/version_0/checkpoints"
        )
        shim += [
            'for a in "$@"; do [ "$a" = "fit" ] && _is_fit=1; done',
            'if [ "${_is_fit:-0}" = 1 ]; then',
            f'    mkdir -p "{ckpt_dir}"',
            f'    : > "{ckpt_dir}/last.ckpt"',
            "fi",
        ]
    shim.append("exit 0")
    shim_script = shim_dir / "python"
    shim_script.write_text("\n".join(shim) + "\n")
    shim_script.chmod(0o755)

    cwd = REPO_ROOT
    env = {
        "PATH": f"{shim_dir}:/usr/bin:/bin",
        "HOME": str(tmp_path),
        "WORK_DIR": str(work_dir),
        "STAGES": spec.stages,
        **spec.extra_env,
        **(env_extra or {}),
    }
    if seed is not None:
        env["SEED"] = seed

    if spec.preseed == "porto":
        # blue：staging/L2 转换两个无阶段门控块按文件存在性幂等跳过；downstream
        # 的 ckpt find 需要 pretrain/classification 输出目录存在。WS4 Task 4 后
        # run.sh 的空 find 快速失败守卫（no checkpoint found）要求 ckpt 文件真实在场，
        # 故预置两个空 ckpt stub 文件（原空目录下 `xargs ls -t` 列 cwd 的垃圾兜底形态
        # 已被守卫禁止）。
        (work_dir / "data" / "porto" / "traj_arrow").mkdir(parents=True, exist_ok=True)
        (work_dir / "data" / "porto" / "traj.parquet").write_bytes(b"stub")
        (work_dir / "output" / "porto" / "pretrain" / "checkpoints").mkdir(
            parents=True, exist_ok=True
        )
        (
            work_dir / "output" / "porto" / "pretrain" / "checkpoints" / "last.ckpt"
        ).write_bytes(b"stub")
        (work_dir / "output" / "porto" / "classification" / "checkpoints").mkdir(
            parents=True, exist_ok=True
        )
        (
            work_dir
            / "output"
            / "porto"
            / "classification"
            / "checkpoints"
            / "best-epoch=000-val_loss=1.000000.ckpt"
        ).write_bytes(b"stub")
        env["DATA_DIR"] = str(tmp_path / "data_dir")
    elif spec.preseed == "unitraj":
        (work_dir / "data" / "UniTraj" / "worldtrace_arrow").mkdir(
            parents=True, exist_ok=True
        )
        (work_dir / "data" / "UniTraj" / "worldtrace_sample.pkl").write_bytes(b"stub")
        env["DATA_DIR"] = str(tmp_path / "data_dir")
    elif spec.preseed == "tuler_raw":
        # tuler：run.sh 在一切阶段之前强制 REPO_ROOT/processed_data/*.dat 存在；
        # 以 scripts 符号链接拼 fake REPO_ROOT（cwd），不污染真实仓库的 processed_data
        fake_root = tmp_path / "fake_repo"
        fake_root.mkdir(exist_ok=True)
        (fake_root / "scripts").symlink_to(REPO_ROOT / "scripts")
        raw = fake_root / "processed_data" / "Gowalla"
        raw.mkdir(parents=True, exist_ok=True)
        (raw / "gowalla_scopus_1104.dat").write_bytes(b"")
        cwd = fake_root

    run_sh = REPO_ROOT / "scripts" / "benchmark" / algo / "run.sh"
    proc = subprocess.run(
        ["bash", str(run_sh), *cli_args],
        cwd=cwd,
        env=env,
        capture_output=True,
        text=True,
        timeout=120,
    )
    fits = []
    if log.exists():
        fits = [line for line in log.read_text().splitlines() if "fit" in line.split()]
    return proc, fits


@pytest.mark.subprocess
class TestSeedEnvTranslation:
    """SEED=99 → 每条训练调用都收到 --seed_everything 99（两阶段家两阶段同种子）。"""

    @pytest.mark.parametrize("algo", ALGOS)
    def test_seed_env_reaches_every_training_call(self, algo, tmp_path):
        proc, fits = _run_sh(algo, tmp_path, seed="99")
        assert proc.returncode == 0, proc.stderr
        assert "[Override] SEED=99" in proc.stdout
        assert len(fits) == SPECS[algo].train_calls, fits
        for line in fits:
            assert "--seed_everything 99" in line, line

    @pytest.mark.parametrize("algo", ALGOS)
    def test_cli_seed_everything_wins_last(self, algo, tmp_path):
        """SEED=99 + CLI --seed_everything 7 → 环境翻译在前、CLI 值最右（last-wins）。"""
        if not SPECS[algo].cli_forward:
            pytest.skip(f'{algo}/run.sh 无 CLI "$@" 透传（blue/unitraj 硬编码参数面）')
        proc, fits = _run_sh(
            algo, tmp_path, seed="99", cli_args=("--seed_everything", "7")
        )
        assert proc.returncode == 0, proc.stderr
        assert fits
        for line in fits:
            tokens = line.split()
            positions = [i for i, t in enumerate(tokens) if t == "--seed_everything"]
            assert len(positions) >= 2, line
            assert tokens[positions[-1] + 1] == "7", line
            assert tokens[positions[0] + 1] == "99", line


@pytest.mark.subprocess
class TestUnsetSeedInjectsNothing:
    """SEED 未设 → run.sh 不发 --seed_everything（yaml seed_everything 兜底）。

    blue / unitraj 收敛证明：两家都不硬编码 SEED:-42，unset 不会
    --seed_everything 42；Task 7 后 unset 路径与其余七家同构——不注入。
    """

    @pytest.mark.parametrize("algo", ALGOS)
    def test_unset_seed_no_injection(self, algo, tmp_path):
        proc, fits = _run_sh(algo, tmp_path, seed=None)
        assert proc.returncode == 0, proc.stderr
        assert "[Override] SEED" not in proc.stdout
        assert len(fits) == SPECS[algo].train_calls, fits
        for line in fits:
            assert "seed_everything" not in line, line


@pytest.mark.subprocess
class TestInvalidSeedFailsFast:
    """SEED=abc → rc=1、点名 SEED、且发生在任何 python 拉起（stub 落盘）之前。"""

    @pytest.mark.parametrize("algo", ALGOS)
    def test_non_numeric_seed_aborts_before_heavy_work(self, algo, tmp_path):
        proc, fits = _run_sh(algo, tmp_path, seed="abc")
        assert proc.returncode == 1
        assert "SEED must be a non-negative integer" in proc.stderr
        assert fits == []


class TestTaleAssetSeedGuardRail:
    """tale w2v 底座守门：数据集资产 --seed 仍走 ASSET_SEED 表达式（资产种子恒 42）。"""

    def test_w2v_branch_still_carries_asset_seed_expression(self):
        text = (REPO_ROOT / "scripts" / "benchmark" / "tale" / "run.sh").read_text()
        assert '--seed "${ASSET_SEED:-42}"' in text


@pytest.mark.subprocess
class TestTrajmambaSeedTranslation:
    """trajmamba（LightningCLI seed_args 形态）专属干跑。

    Task 8 后 run.sh 不再走 train.py 的 JSON config patch，而是与十家同构：
    seed_args 翻译 SEED → ``--seed_everything`` 注入全部三条 fit 调用
    （teacher / student / finetune，默认 STAGES=pretrain,finetune,test）。
    预处理幂等标记为 DATA_DIR/{train_keep0.arrow,road_neighbors.npz} 双文件。
    """

    @staticmethod
    def _run(tmp_path: Path, seed: str | None, cli_args=()):
        shim_dir = tmp_path / "shim"
        shim_dir.mkdir(exist_ok=True)
        log = tmp_path / "python_args.txt"
        shim = shim_dir / "python"
        # smart shim (same pattern as test_trajmamba_run_contract._dry_run):
        # answer the trajmamba_meta sidecar call with num_trips and simulate the
        # Lightning fit artifact (last.ckpt) the teacher/student fail-fasts expect.
        shim.write_text(
            "#!/bin/bash\n"
            f'echo "$@" >> "{log}"\n'
            'if [[ "$*" == *trajmamba_meta* ]]; then echo 33; fi\n'
            'prev=""\n'
            'for a in "$@"; do\n'
            '    if [ "$prev" = "--trainer.default_root_dir" ]; then\n'
            '        mkdir -p "$a/lightning_logs/version_0/checkpoints"\n'
            '        touch "$a/lightning_logs/version_0/checkpoints/last.ckpt"\n'
            "    fi\n"
            '    prev="$a"\n'
            "done\n"
            "exit 0\n"
        )
        shim.chmod(0o755)
        data_dir = tmp_path / "data"
        data_dir.mkdir()
        # 预处理幂等标记：两文件在场即跳过预处理，全程无数据依赖
        (data_dir / "train_keep0.arrow").write_bytes(b"stub")
        (data_dir / "road_neighbors.npz").write_bytes(b"stub")
        env = {
            "PATH": f"{shim_dir}:/usr/bin:/bin",
            "HOME": str(tmp_path),
            "WORK_DIR": str(tmp_path / "work"),
            "DATA_DIR": str(data_dir),
        }
        if seed is not None:
            env["SEED"] = seed
        proc = subprocess.run(
            [
                "bash",
                str(REPO_ROOT / "scripts" / "benchmark" / "trajmamba" / "run.sh"),
                *cli_args,
            ],
            cwd=REPO_ROOT,
            env=env,
            capture_output=True,
            text=True,
            timeout=120,
        )
        lines = log.read_text().splitlines() if log.exists() else []
        fits = [line for line in lines if "fit" in line.split()]
        return proc, fits

    def test_seed_env_reaches_every_fit(self, tmp_path):
        proc, fits = self._run(tmp_path, seed="99")
        assert proc.returncode == 0, proc.stderr
        assert "[Override] SEED=99" in proc.stdout
        assert len(fits) == 3, fits  # teacher + student + finetune
        for line in fits:
            assert "--seed_everything 99" in line, line

    def test_cli_seed_everything_wins_last(self, tmp_path):
        proc, fits = self._run(tmp_path, seed="99", cli_args=("--seed_everything", "7"))
        assert proc.returncode == 0, proc.stderr
        assert len(fits) == 3, fits
        for line in fits:
            tokens = line.split()
            positions = [i for i, t in enumerate(tokens) if t == "--seed_everything"]
            assert len(positions) >= 2, line
            assert tokens[positions[-1] + 1] == "7", line
            assert tokens[positions[0] + 1] == "99", line

    def test_unset_seed_injects_nothing(self, tmp_path):
        proc, fits = self._run(tmp_path, seed=None)
        assert proc.returncode == 0, proc.stderr
        assert "[Override] SEED" not in proc.stdout
        assert len(fits) == 3, fits
        for line in fits:
            assert "seed_everything" not in line, line

    def test_non_numeric_seed_aborts_before_heavy_work(self, tmp_path):
        proc, fits = self._run(tmp_path, seed="abc")
        assert proc.returncode == 1
        assert "SEED must be a non-negative integer" in proc.stderr
        assert fits == []
