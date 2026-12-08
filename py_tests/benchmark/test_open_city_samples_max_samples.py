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

"""unite 链 USE_SMALL_DATASET 实装单测（WS4 Task 3，把 N 翻译成下游参数，GAP-27）。

单位语义（README 逐字声明）：``N = trip 行数，行序前 N 截断``——``--max-samples N``
把 ``trip_info`` 按行序截断到前 N 行，截断点位于 ``split_trip_ids`` **之前**，
8:1:1 行序切分作用于截断后的 trip_info。

覆盖三层：

1. python 单测（本文件核心）：合成 trip 表过 ``preprocess_unite_dataset``——
   ``max_samples=50`` → 输出 trip 总数 ≤50、三 split 非空且切分边界 = 截断表
   行序 80/10/10；``max_samples=None`` 与 N≥总行数逐表一致（未设即零行为变化）；
   ``main()`` 的 ``--max-samples`` argparse 透传（default None）。
2. shell 接线行为：unite/transfertraj 两家 preprocessing.sh 经 stage_lib
   ``small_dataset_args "--max-samples"`` 翻译——合法值裸展开进 samples.py argv +
   stdout 逐字 ``[Override] USE_SMALL_DATASET=<n>``；未设 → argv 零变化；
   ``abc`` → rc=1、stderr 逐字快速失败且 PATH python stub 零落盘（先于任何 python）。

transfertraj 侧复用同一 ``COMMON_SCRIPTS/samples.py`` 入口（WS2 合流），python 层
不重复测，只测 shell 接线。
"""

import importlib.util
import subprocess
import sys
from pathlib import Path

import numpy as np
import polars as pl
import pyarrow as pa
import pyarrow.parquet as pq
import pytest
from trajdl import Coordinate, RectangleBoundary, UniformDegreeGridSystem
from trajdl.datasets import LocSeqDataset, TrajectoryDataset
from trajdl.datasets.open_source.conf_unite import points_to_trip_rows

REPO_ROOT = Path(__file__).resolve().parents[2]
SAMPLES_PATH = REPO_ROOT / "scripts/benchmark/common/scripts/samples.py"


def _load_samples_module():
    spec = importlib.util.spec_from_file_location("unite_samples", SAMPLES_PATH)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


# ── 合成 trip 表（列结构对齐 UniteChengduDataset 多表缓存实况）──────────────────

BASE_S = 1704067200  # 2024-01-01 00:00:00 UTC
POINTS_PER_TRIP = 10  # 落在 [6, 120] 过滤区间内 → 全部 trip 保留，边界可精确断言


def _ns_timestamps(seconds: np.ndarray) -> pa.Array:
    return pa.array(np.asarray(seconds, dtype=np.int64) * 10**9).cast(
        pa.timestamp("ns")
    )


def _synthetic_frames(n_trips: int) -> tuple[pa.Table, pa.Table]:
    """pyarrow 表（hub ``load(return_as="pa")`` 形态：``trips`` 一行一 trip，
    ``seq`` 为 ``[lng, lat]`` 对列表、``time`` 为 timestamp[ns] 列表；点位经
    产品面 ``points_to_trip_rows`` 成形，与 ``cache()`` 的存储路径同源）。

    注意本 fixture 没有 ``road_prop`` 列：open_city 消费面必须列泛化。
    """
    t = np.repeat(np.arange(n_trips, dtype=np.int64), POINTS_PER_TRIP)
    i = np.tile(np.arange(POINTS_PER_TRIP, dtype=np.int64), n_trips)
    points = pa.table(
        {
            "trip": t,
            "seq_i": i,
            "time": _ns_timestamps(BASE_S + 60 * t + 60 * i),
            "lng": 104.0 + 0.0002 * (t % 50) + 0.00001 * i,
            "lat": 30.6 + 0.0002 * (t % 30) + 0.00001 * i,
            "road": t * 100 + i,
        }
    )
    trips = points_to_trip_rows(points)
    trip_ids = np.arange(n_trips, dtype=np.int64)
    trip_info = pa.table(
        {
            "trip": trip_ids,
            # driver 编码行序（feature_table 回读即可核对行序前 N 截断）
            "driver": 1000 + trip_ids,
            "start": _ns_timestamps(BASE_S + 60 * trip_ids),
            "end": _ns_timestamps(BASE_S + 60 * trip_ids + 60 * (POINTS_PER_TRIP - 1)),
            "length": 1.5 + 0.01 * trip_ids,
        }
    )
    return trips, trip_info


class _FakeUniteDataset:
    """duck-type UniteChengduDataset：只需 dataset_name + load(table=...)。"""

    dataset_name = "unite_chengdu"

    def __init__(self, trips: pa.Table, trip_info: pa.Table):
        self._trips = trips
        self._trip_info = trip_info

    def load(self, return_as="pl", table=None, source=None, original_dataset_path=None):
        assert return_as == "pa"
        if table == "trip_info":
            return self._trip_info
        assert table is None, f"unexpected table {table!r}"
        return self._trips


def _split_trip_counts(out_root: Path) -> dict[str, list[int]]:
    """feature_table.parquet 行 = trip（_emit_split 按 info_sub 行序逐 trip 落一行）。"""
    out = {}
    for tag in ("train", "valid", "test"):
        ft = pq.read_table(out_root / "chengdu" / tag / "feature_table.parquet")
        out[tag] = ft.column("driver").to_pylist()
    return out


@pytest.fixture(scope="module")
def samples_mod():
    return _load_samples_module()


# ── 1. python 层：max_samples 截断语义 ──────────────────────────────────────────


def test_max_samples_truncates_first_n_rows_before_split(samples_mod, tmp_path):
    """--max-samples 50：总 trip ≤50、三 split 非空、边界 = 截断后行序 80/10/10。"""
    trips, trip_info = _synthetic_frames(100)
    ds = _FakeUniteDataset(trips, trip_info)
    out = tmp_path / "out"

    samples_mod.preprocess_unite_dataset(ds, out, max_samples=50)

    counts = _split_trip_counts(out)
    total = sum(len(v) for v in counts.values())
    assert total <= 50, "输出 trip 总数必须 ≤ N"
    assert all(counts[tag] for tag in counts), "三 split 均非空"
    # 截断点在 split_trip_ids 之前 → int(50*0.8)=40 / int(50*0.1)=5 / 余 5，
    # driver=1000+行号 编码行序 → 逐值断言行序前 N 截断 + 8:1:1 行序切分
    assert counts["train"] == list(range(1000, 1040))
    assert counts["valid"] == list(range(1040, 1045))
    assert counts["test"] == list(range(1045, 1050))


def test_max_samples_none_and_oversized_match_legacy_output(samples_mod, tmp_path):
    """未设（None）与 N≥总行数 → 与旧路径逐表一致（未设即零行为变化）。"""
    trips, trip_info = _synthetic_frames(30)

    out_none = tmp_path / "none"
    out_big = tmp_path / "big"
    samples_mod.preprocess_unite_dataset(_FakeUniteDataset(trips, trip_info), out_none)
    samples_mod.preprocess_unite_dataset(
        _FakeUniteDataset(trips, trip_info), out_big, max_samples=10_000
    )

    def _collect(out_root: Path) -> dict[str, object]:
        files = sorted(p for p in out_root.rglob("*.parquet") if p.is_file())
        assert files, "预处理未产出任何 parquet"
        return {str(p.relative_to(out_root)): pq.read_table(p) for p in files}

    a, b = _collect(out_none), _collect(out_big)
    assert a.keys() == b.keys()
    for key in a:
        assert a[key].equals(b[key]), f"{key} 在 max_samples=None 与 N≥总数间不一致"

    # 未设路径的全量语义：30 行 → int(30*.8)=24 / int(30*.1)=3 / 3
    counts = _split_trip_counts(out_none)
    assert counts["train"] == list(range(1000, 1024))
    assert counts["valid"] == list(range(1024, 1027))
    assert counts["test"] == list(range(1027, 1030))


def test_cli_max_samples_argpassing(samples_mod, monkeypatch):
    """unite 子解析器 --max-samples：type=int，default=None，透传到 preprocess。"""
    captured = {}
    fake_ds = _FakeUniteDataset(*_synthetic_frames(5))

    def _spy(dataset, output_folder, **kwargs):
        captured["kwargs"] = kwargs

    monkeypatch.setattr(samples_mod, "UniteChengduDataset", lambda: fake_ds)
    monkeypatch.setattr(samples_mod, "preprocess_unite_dataset", _spy)

    argv = ["samples.py", "unite", "--dataset", "chengdu", "--output-folder", "x"]
    monkeypatch.setattr(sys, "argv", argv)
    samples_mod.main()
    assert (
        captured["kwargs"]["max_samples"] is None
    ), "未传 flag 时必须为 None（零注入）"

    monkeypatch.setattr(sys, "argv", argv + ["--max-samples", "50"])
    samples_mod.main()
    assert captured["kwargs"]["max_samples"] == 50


def test_max_samples_tiny_writes_empty_split(samples_mod, tmp_path):
    """max_samples=5 → int(5*.8)=4 / int(5*.9)=4 → valid 0 行；空 split 的产物齐全可读。"""
    trips, trip_info = _synthetic_frames(20)
    out = tmp_path / "out"
    samples_mod.preprocess_unite_dataset(
        _FakeUniteDataset(trips, trip_info), out, max_samples=5, resample_seconds=60
    )

    counts = _split_trip_counts(out)
    assert counts == {"train": [1000, 1001, 1002, 1003], "valid": [], "test": [1004]}
    for tag in ("valid", "valid_resample60"):
        split_dir = out / "chengdu" / tag
        assert len(TrajectoryDataset.load(str(split_dir / "trajectory.parquet"))) == 0
        assert len(LocSeqDataset.load(str(split_dir / "locseq.parquet"))) == 0
        assert len(LocSeqDataset.load(str(split_dir / "locseq_grid.parquet"))) == 0
        feature = pq.read_table(split_dir / "feature_table.parquet")
        assert feature.num_rows == 0
        assert feature.column_names == samples_mod.FEATURE_COLUMNS


def test_unite_products_and_feature_table(samples_mod, tmp_path):
    """逐 trip 产物：entity_id=driver、ts 取整秒、road 符号、feature_table 各列口径。"""
    trips, trip_info = _synthetic_frames(10)
    out = tmp_path / "out"
    samples_mod.preprocess_unite_dataset(_FakeUniteDataset(trips, trip_info), out)

    split_dir = out / "chengdu" / "train"
    traj = TrajectoryDataset.load(str(split_dir / "trajectory.parquet"))
    road = LocSeqDataset.load(str(split_dir / "locseq.parquet"))
    grid = LocSeqDataset.load(str(split_dir / "locseq_grid.parquet"))
    assert len(traj) == len(road) == len(grid) == 8
    assert traj.entity_id.to_pylist() == [str(1000 + t) for t in range(8)]
    assert traj.start_ts.to_pylist() == [BASE_S + 60 * t for t in range(8)]
    assert road.seq.to_pylist()[3] == [str(300 + i) for i in range(POINTS_PER_TRIP)]
    for ds in (road, grid):
        assert ds.entity_id.equals(traj.entity_id)
        assert ds.start_ts.equals(traj.start_ts)

    feature = pq.read_table(split_dir / "feature_table.parquet")
    assert feature.column_names == samples_mod.FEATURE_COLUMNS
    assert [f.type for f in feature.schema] == [
        pa.int64(),
        pa.float64(),
        pa.int64(),
        pa.float64(),
        pa.float64(),
        pa.float64(),
    ]
    row = {c: feature.column(c)[3].as_py() for c in feature.column_names}
    assert row == {
        "driver": 1003,
        "travel_time_minutes": 60 * (POINTS_PER_TRIP - 1) / 60.0,
        "dest_road": 300 + POINTS_PER_TRIP - 1,
        "dest_lng": 104.0 + 0.0002 * 3 + 0.00001 * (POINTS_PER_TRIP - 1),
        "dest_lat": 30.6 + 0.0002 * 3 + 0.00001 * (POINTS_PER_TRIP - 1),
        "trip_length_km": 1.5 + 0.01 * 3,
    }


# ── Porto：合成 PortoDataset ─────────────────────────────────────────────────────

PORTO_ROWS = 450
PORTO_TAXIS = 442


def _porto_n_points(r: int) -> int:
    return {5: 5, 7: 121, 9: 0}.get(r, 6 + r % 10)


def _porto_frame() -> pl.DataFrame:
    """450 行：r=3 MISSING_DATA；r=5 5 点、r=7 121 点、r=9 空轨迹（均被滤）。"""
    polylines = []
    for r in range(PORTO_ROWS):
        n = _porto_n_points(r)
        k = np.arange(n)
        lng = -8.65 + 0.0007 * ((r * 7 + k * 3) % 97)
        lat = 41.12 + 0.0005 * ((r * 5 + k * 11) % 89)
        polylines.append(np.column_stack([lng, lat]).tolist())
    rows = np.arange(PORTO_ROWS)
    return pl.DataFrame(
        {
            "TRIP_ID": [str(r) for r in rows],
            "TAXI_ID": 20000000 + rows % PORTO_TAXIS,
            "TIMESTAMP": 1372636800 + 1000 * rows,
            "MISSING_DATA": rows == 3,
            "POLYLINE": pl.Series(polylines, dtype=pl.List(pl.Array(pl.Float64, 2))),
        }
    )


class _FakePorto:
    def load(self, return_as="pl", **kwargs):
        assert return_as == "pl"
        return _porto_frame()


def test_preprocess_porto_synthetic(samples_mod, tmp_path, monkeypatch, capsys):
    monkeypatch.setattr(samples_mod, "PortoDataset", _FakePorto)
    samples_mod.preprocess_porto(tmp_path)

    kept = [r for r in range(PORTO_ROWS) if r != 3 and 6 <= _porto_n_points(r) <= 120]
    assert len(kept) == 446
    n = len(kept)
    expected_splits = {
        "train": kept[: int(n * 0.8)],
        "valid": kept[int(n * 0.8) : int(n * 0.9)],
        "test": kept[int(n * 0.9) :],
    }
    printed = capsys.readouterr().out
    assert "porto raw trips: 449" in printed
    assert "porto kept trips (6..120 pts): 446" in printed

    frame = _porto_frame()
    polylines = frame["POLYLINE"].to_list()
    all_pts = np.concatenate([np.asarray(polylines[r]) for r in kept])
    grid = UniformDegreeGridSystem(
        RectangleBoundary(
            Coordinate.Wgs84(float(all_pts[:, 0].min()), float(all_pts[:, 1].min())),
            Coordinate.Wgs84(float(all_pts[:, 0].max()), float(all_pts[:, 1].max())),
        ),
        samples_mod.GRID_DELTA,
    )
    assert f"grid: {grid.num_x_grids}x{grid.num_y_grids} = {len(grid)} cells" in printed

    for tag, rows in expected_splits.items():
        split_dir = tmp_path / "porto" / tag
        assert not (split_dir / "locseq.parquet").exists()
        traj = TrajectoryDataset.load(str(split_dir / "trajectory.parquet"))
        loc = LocSeqDataset.load(str(split_dir / "locseq_grid.parquet"))
        feature = pq.read_table(split_dir / "feature_table.parquet")
        assert len(traj) == len(loc) == feature.num_rows == len(rows)
        assert traj.entity_id.to_pylist() == [
            str(20000000 + r % PORTO_TAXIS) for r in rows
        ]
        assert traj.start_ts.to_pylist() == [1372636800 + 1000 * r for r in rows]
        assert loc.entity_id.equals(traj.entity_id)
        seqs, ts_seqs, symbols = (
            traj.seq.to_pylist(),
            traj.ts_seq.to_pylist(),
            loc.seq.to_pylist(),
        )
        for j, r in enumerate(rows):
            pts = polylines[r]
            assert seqs[j] == pts
            ts = ts_seqs[j]
            assert [t - ts[0] for t in ts] == [15 * i for i in range(len(pts))]
            assert symbols[j] == [
                grid.coord_to_grid_symbol(Coordinate.Wgs84(x, y)) for x, y in pts
            ]
        assert feature.column("driver").to_pylist() == [
            20000000 + r % PORTO_TAXIS for r in rows
        ]
        assert feature.column("travel_time_minutes").to_pylist() == [
            (len(polylines[r]) - 1) * 15 / 60.0 for r in rows
        ]
        assert set(feature.column("dest_road").to_pylist()) <= {-1}
        assert feature.column("dest_lng").to_pylist() == [
            polylines[r][-1][0] for r in rows
        ]
        assert feature.column("dest_lat").to_pylist() == [
            polylines[r][-1][1] for r in rows
        ]
        assert all(np.isnan(feature.column("trip_length_km").to_numpy()))


def test_preprocess_porto_limit_and_taxi_assertion(samples_mod, tmp_path, monkeypatch):
    monkeypatch.setattr(samples_mod, "PortoDataset", _FakePorto)
    samples_mod.preprocess_porto(tmp_path / "lim", limit=100)
    # limit 作用于 MISSING_DATA 过滤之后：前 100 行 = r 0..100 去掉 r=3；再滤 r=5/7/9
    n_kept = 100 - 3
    counts = [
        len(
            TrajectoryDataset.load(
                str(tmp_path / "lim" / "porto" / t / "trajectory.parquet")
            )
        )
        for t in ("train", "valid", "test")
    ]
    assert counts == [
        int(n_kept * 0.8),
        int(n_kept * 0.9) - int(n_kept * 0.8),
        n_kept - int(n_kept * 0.9),
    ]

    class _FewTaxis(_FakePorto):
        def load(self, return_as="pl", **kwargs):
            return super().load(return_as).with_columns(pl.col("TAXI_ID") % 7)

    monkeypatch.setattr(samples_mod, "PortoDataset", _FewTaxis)
    with pytest.raises(AssertionError, match="expected 442 taxis"):
        samples_mod.preprocess_porto(tmp_path / "few")


# ── 2. shell 接线：preprocessing.sh 的 small_dataset_args 翻译 ──────────────────

_PREPROCESSING = {
    "transfertraj": REPO_ROOT / "scripts/benchmark/transfertraj/preprocessing.sh",
}

VERBATIM_FAIL = "USE_SMALL_DATASET must be a positive integer: 'abc'"


def _dry_run_preprocessing(algo: str, tmp_path: Path, env_extra: dict):
    """免数据干跑 preprocessing.sh：PATH stub python 把实收参数逐行落盘。"""
    shim_dir = tmp_path / "shim"
    shim_dir.mkdir(exist_ok=True)
    log = tmp_path / "python_args.txt"
    shim = shim_dir / "python"
    shim.write_text(f'#!/bin/bash\necho "$@" >> "{log}"\nexit 0\n')
    shim.chmod(0o755)

    env = {
        "PATH": f"{shim_dir}:{Path('/usr/bin')}:{Path('/bin')}",
        "HOME": str(tmp_path),
        "RUN_DIR": str(tmp_path / "run"),
    }
    env.update(env_extra)
    proc = subprocess.run(
        ["bash", str(_PREPROCESSING[algo])],
        cwd=_PREPROCESSING[algo].parent,  # run.sh 的 init_run 已 cd 进本目录
        env=env,
        capture_output=True,
        text=True,
        timeout=60,
    )
    calls = log.read_text().splitlines() if log.exists() else []
    return proc, calls


@pytest.mark.parametrize("algo", list(_PREPROCESSING))
@pytest.mark.subprocess
class TestPreprocessingShellWiring:
    def test_valid_value_translates_into_argv(self, algo, tmp_path):
        proc, calls = _dry_run_preprocessing(
            algo, tmp_path, {"USE_SMALL_DATASET": "100"}
        )
        assert proc.returncode == 0, proc.stderr
        assert "[Override] USE_SMALL_DATASET=100\n" in proc.stdout
        samples_calls = [c for c in calls if "samples.py" in c and "unite" in c]
        assert len(samples_calls) == 1
        assert "--max-samples 100" in samples_calls[0]

    def test_unset_leaves_argv_untouched(self, algo, tmp_path):
        proc, calls = _dry_run_preprocessing(algo, tmp_path, {})
        assert proc.returncode == 0, proc.stderr
        assert "[Override] USE_SMALL_DATASET" not in proc.stdout
        samples_calls = [c for c in calls if "samples.py" in c and "unite" in c]
        assert len(samples_calls) == 1
        assert "--max-samples" not in samples_calls[0]

    def test_non_numeric_fails_fast_before_python(self, algo, tmp_path):
        proc, calls = _dry_run_preprocessing(
            algo, tmp_path, {"USE_SMALL_DATASET": "abc"}
        )
        assert proc.returncode == 1
        assert VERBATIM_FAIL in proc.stderr
        assert calls == [], "非法值必须快速失败于任何 python 启动之前"
