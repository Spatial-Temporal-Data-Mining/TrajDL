# Copyright 2026 All authors of TrajDL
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

"""TripColumnarStore 与作者 TrajClipDataset/PretrainPadder/DpPadder 的逐位等价性，
及 trajmamba 包的懒加载边界。
"""

import os
import subprocess
import sys
from datetime import datetime, timezone

import numpy as np
import pandas as pd
import pytest
import torch
from trajdl.algorithms.trajmamba.feature_layout import (
    ACC_COL,
    ANGLE_COL,
    BASE_TIME,
    DT_COL,
    ROAD_COL,
    T_COL,
    TRAJ_ID_COL,
    V_COL,
    X_COL,
    Y_COL,
    get_last_monday,
)
from trajdl.datasets.modules.trajmamba import (
    TripColumnarStore,
    compute_borders,
    trips_df_to_points,
)

FEATURE_COLS = [X_COL, Y_COL, T_COL, DT_COL, ROAD_COL, V_COL, ACC_COL, ANGLE_COL]


def make_trips_df():
    base_ts = get_last_monday(BASE_TIME)
    rng = np.random.default_rng(0)
    rows = []
    for trip_id, length in [(7, 4), (3, 6), (5, 3)]:
        t0 = 1.7e9 + trip_id * 1e5
        for i in range(length):
            rows.append(
                {
                    TRAJ_ID_COL: trip_id,
                    X_COL: 104.0 + float(rng.normal()),
                    Y_COL: 30.5 + float(rng.normal()),
                    T_COL: t0 + i * 13.0,
                    DT_COL: float(i * 13),
                    ROAD_COL: float((trip_id + i) % 10),
                    V_COL: float(i),
                    ACC_COL: 0.5 * i,
                    ANGLE_COL: 90.0 + i,
                }
            )
    return pd.DataFrame(rows), base_ts


def author_pad(df, id_list, base_ts):
    mats, lens = [], []
    for tid in id_list:
        g = df[df[TRAJ_ID_COL] == tid].copy()
        g[T_COL] = g[T_COL] - base_ts
        mats.append(g[FEATURE_COLS].to_numpy())
        lens.append(len(g))
    out = np.zeros((len(id_list), max(lens), 8))
    for i, m in enumerate(mats):
        out[i, : len(m)] = m
    return torch.from_numpy(out).float(), torch.tensor(lens).long()


def author_dp(df, id_list, base_ts, pred_len):
    mats, lens, labels = [], [], []
    for tid in id_list:
        g = df[df[TRAJ_ID_COL] == tid].copy()
        g[T_COL] = g[T_COL] - base_ts
        m = g[FEATURE_COLS].to_numpy()
        mats.append(m[:-pred_len])
        lens.append(len(m) - pred_len)
        labels.append(g.iloc[-1][[ROAD_COL]].to_numpy(dtype=float))
    out = np.zeros((len(id_list), max(lens), 8))
    for i, m in enumerate(mats):
        out[i, : len(m)] = m
    return (
        torch.from_numpy(out).float(),
        torch.tensor(lens).long(),
        torch.from_numpy(np.stack(labels, 0).astype(float)).float(),
    )


@pytest.fixture
def store_and_df():
    df, base_ts = make_trips_df()
    store = TripColumnarStore.from_trips_df(df, base_timestamp=base_ts)
    return store, df, base_ts


def test_pretrain_batch_matches_author_padder(store_and_df):
    store, df, base_ts = store_and_df
    assert len(store) == 3
    assert store.lengths(np.array([0, 1, 2])).tolist() == [4, 6, 3]
    points, valid_lens = store.batch(np.array([0, 1, 2]))
    ref_points, ref_lens = author_pad(df, [7, 3, 5], base_ts)
    assert torch.equal(points, ref_points)
    assert torch.equal(valid_lens, ref_lens)


def test_borders_float64_semantics(store_and_df):
    store, df, base_ts = store_and_df
    pts64 = np.array(df[FEATURE_COLS].to_numpy(dtype=np.float64), copy=True)
    pts64[:, 2] -= base_ts
    ref = compute_borders(pts64)
    assert store.borders["spatial_border"] == ref["spatial_border"]
    assert (
        store.borders["high_order_feature_border"] == ref["high_order_feature_border"]
    )


def test_dp_batch_and_labels_match_author(store_and_df):
    store, df, base_ts = store_and_df
    points, valid_lens = store.batch_dp(np.array([0, 1, 2]), pred_len=2)
    labels = store.dp_labels(np.array([0, 1, 2]), [ROAD_COL])
    ref_points, ref_lens, ref_labels = author_dp(df, [7, 3, 5], base_ts, 2)
    assert torch.equal(points, ref_points)
    assert torch.equal(valid_lens, ref_lens)
    assert torch.equal(labels, ref_labels)


def test_ragged_gather_random_order(store_and_df):
    store, df, base_ts = store_and_df
    idxs = np.array([2, 0, 1, 2])
    points, valid_lens = store.batch(idxs)
    assert valid_lens.tolist() == [3, 4, 6, 3]
    for i, tid in enumerate([5, 7, 3, 5]):
        g = df[df[TRAJ_ID_COL] == tid].copy()
        g[T_COL] = g[T_COL] - base_ts
        m = g[FEATURE_COLS].to_numpy()
        assert np.allclose(points[i, : len(m)].numpy(), m)
        assert np.all(points[i, len(m) :].numpy() == 0)


def test_save_load_roundtrip(store_and_df, tmp_path):
    store, _, _ = store_and_df
    path = tmp_path / "store.arrow"
    store.save(path)
    loaded = TripColumnarStore.load(path)
    assert torch.equal(
        loaded.batch(np.array([0, 1, 2]))[0], store.batch(np.array([0, 1, 2]))[0]
    )
    assert loaded.borders == store.borders


def test_from_l2_matches_from_trips_df(store_and_df, tmp_path):
    """L2 路径（df → 转换器 → L2 落盘/装载 → from_l2）与 pandas 直读逐位等价."""
    import importlib.util
    from pathlib import Path as _Path

    # importlib 以唯一模块名加载，避免与 blue parity 的同名 convert_to_arrow
    # 在 sys.modules 中冲突
    spec = importlib.util.spec_from_file_location(
        "_trajmamba_convert_to_arrow",
        _Path(__file__).resolve().parents[2]
        / "scripts"
        / "benchmark"
        / "trajmamba"
        / "scripts"
        / "convert_to_arrow.py",
    )
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    df_to_l2_dataset = module.df_to_l2_dataset

    store, df, base_ts = store_and_df
    l2_dir = tmp_path / "trips_arrow"
    ds = df_to_l2_dataset(df)
    ds.save(l2_dir)
    l2_store = TripColumnarStore.from_l2(type(ds).load(l2_dir), base_timestamp=base_ts)

    assert len(l2_store) == len(store) == 3
    assert torch.equal(
        l2_store.batch(np.array([0, 1, 2]))[0], store.batch(np.array([0, 1, 2]))[0]
    )
    assert torch.equal(
        l2_store.batch(np.array([0, 1, 2]))[1], store.batch(np.array([0, 1, 2]))[1]
    )
    assert l2_store.borders == store.borders
    # 外源 border 路径（val/test 共用 train border）
    ref = store.borders
    other = TripColumnarStore.from_l2(ds, base_timestamp=base_ts, borders=ref)
    assert other.borders == ref


def test_single_trip_store():
    df, base_ts = make_trips_df()
    single = df[df[TRAJ_ID_COL] == 5]
    store = TripColumnarStore.from_trips_df(single, base_timestamp=base_ts)
    assert len(store) == 1
    points, valid_lens = store.batch(np.array([0]))
    assert valid_lens.tolist() == [3]
    assert points.size(1) == 3


def test_dp_pred_len_exceeds_length_raises(store_and_df):
    store, _, _ = store_and_df
    with pytest.raises(AssertionError):
        store.batch_dp(np.array([2]), pred_len=5)  # trip 5 只有 3 点


def test_polars_trips_df_matches_pandas(store_and_df):
    """[P2-B C6] polars-first 供货面：同一 fixture 以 pl.DataFrame 供货时，
    from_trips_df/trips_df_to_points 与 pandas 供货逐字节一致（docs 页走 polars）。
    """
    import polars as pl

    store, df, base_ts = store_and_df
    pl_df = pl.DataFrame(df)

    pl_store = TripColumnarStore.from_trips_df(pl_df, base_timestamp=base_ts)
    assert pl_store.points.tobytes() == store.points.tobytes()
    assert pl_store.offsets.tobytes() == store.offsets.tobytes()
    assert pl_store.borders == store.borders

    pts_pd, borders_pd = trips_df_to_points(df, base_ts)
    pts_pl, borders_pl = trips_df_to_points(pl_df, base_ts)
    assert pts_pl.tobytes() == pts_pd.tobytes()
    assert borders_pl == borders_pd


def test_lazy_import_boundary():
    """import trajdl 不触发 mamba_ssm；未装 extras 时 getattr 给友好错误。"""
    import importlib.util
    import sys

    # WS5：本测断言的是「未装 mamba extras」时的懒加载边界；装了 extras 的宿主
    # （或同批套内其它测先 import 了 mamba_ssm 造成 sys.modules 污染）下两条断言
    # 均无意义。镜像 py_tests/algorithms/test_trajmamba.py 的 _has_mamba_ssm 先例，
    # 守卫必须置于首断言之前，同时杀掉 polluted-venv(DID-NOT-RAISE) 与
    # suite-contamination(not-in-sys.modules) 两种既有失败形态。
    if importlib.util.find_spec("mamba_ssm") is not None or "mamba_ssm" in sys.modules:
        pytest.skip(
            "mamba extra present/loaded; lazy-boundary assertion only meaningful without it"
        )

    import trajdl.algorithms.trajmamba as tm

    assert "mamba_ssm" not in sys.modules
    with pytest.raises(ImportError, match="trajdl\\[mamba\\]"):
        _ = tm.Trajectory_Mamba
    with pytest.raises(AttributeError, match="no attribute"):
        _ = tm.NotExist


# UTC-pinned calendar golden table: wall-clock strings and the
# epoch seconds get_last_monday must return for them. Values were recorded
# against the pre-migration pandas implementation (TZ=UTC, Asia/Shanghai and
# America/New_York all byte-identical — the ratified UTC pin keeps the naive
# wall-clock-as-UTC reading, the 8h-offset guard); re-verify against the old
# implementation before touching any value here.
CALENDAR_GOLDEN = [
    # BASE_TIME and the surrounding week (2018-09-23 is the Sunday the authors'
    # formula anchors to; a Sunday input resolves to its own midnight)
    ("2018-09-24 00:00:00", 1537660800.0),
    ("2018-09-25 00:00:00", 1537660800.0),
    ("2018-09-26 12:34:56", 1537660800.0),
    ("2018-09-27 23:59:59", 1537660800.0),
    ("2018-09-28 06:00:00", 1537660800.0),
    ("2018-09-29 00:00:00", 1537660800.0),  # BASE_TIME
    ("2018-09-30 18:20:40", 1538265600.0),  # Sunday -> own midnight
    ("2018-10-01 00:00:00", 1538265600.0),
    # DST-boundary-relevant wall clocks (US spring-forward gap / fall-back
    # overlap, EU transitions) — pure UTC calendar arithmetic, no shift
    ("2024-03-10 02:30:00", 1710028800.0),
    ("2024-03-10 03:30:00", 1710028800.0),
    ("2024-11-03 01:30:00", 1730592000.0),
    ("2024-03-31 01:30:00", 1711843200.0),
    ("2024-10-27 02:30:00", 1729987200.0),
    # epoch / pre-epoch / far-future / 32-bit / leap-day boundaries
    ("1970-01-01 00:00:00", -345600.0),
    ("1969-12-31 23:00:00", -345600.0),
    ("1969-12-31 16:00:00", -345600.0),
    ("2100-01-01 00:00:00", 4102012800.0),
    ("2038-01-19 03:14:08", 2147299200.0),
    ("2024-02-29 23:59:59", 1708819200.0),
    ("2020-06-15 13:45:59", 1592092800.0),
    ("2023-01-01 12:00:00", 1672531200.0),
]


@pytest.mark.parametrize("wall_clock,want", CALENDAR_GOLDEN)
def test_feature_layout_calendar_utc_pinned(wall_clock, want):
    """[13] stdlib calendar ops reproduce the pandas goldens under the UTC pin."""
    start = datetime.strptime(wall_clock, "%Y-%m-%d %H:%M:%S").replace(
        tzinfo=timezone.utc
    )
    assert get_last_monday(start) == want


def test_base_time_utc_pinned():
    """BASE_TIME is an explicit-UTC datetime (no naive local-time ambiguity)."""
    assert BASE_TIME.tzinfo is timezone.utc
    assert BASE_TIME == datetime(2018, 9, 29, 0, 0, 0, tzinfo=timezone.utc)
    assert get_last_monday(BASE_TIME) == 1537660800.0


@pytest.mark.subprocess
def test_calendar_ops_machine_timezone_invariant():
    """get_last_monday must ignore TZ entirely (8h-offset guard).

    每个 TZ 面保留一个全新解释器——machine TZ 是进程级环境事实，被审的
    导入链必须在它之下执行（in-process 换 time.tzset() 只能覆盖调用面，
    覆盖不了导入面），所以 spawn 一个都不能省。这里做的是并行合并：
    三个探针同时冷启动共享同一份 page cache，墙钟从三次串行导入压到
    约一次（T1 全套面实测 ~78 s/spawn 串行 235.7 s；本机安静基线合并前
    94.4 s），失败信息按 TZ 逐面点名。
    """
    probe = (
        "from datetime import datetime, timezone\n"
        "from trajdl.algorithms.trajmamba.feature_layout import (\n"
        "    BASE_TIME, get_last_monday)\n"
        "samples = [BASE_TIME] + [\n"
        "    datetime.fromisoformat(s).replace(tzinfo=timezone.utc)\n"
        "    for s in ('2024-03-10 02:30:00', '2024-11-03 01:30:00',\n"
        "              '1969-12-31 16:00:00', '2100-01-01 00:00:00')]\n"
        "print(' '.join(repr(get_last_monday(s)) for s in samples))\n"
    )
    expected = "1537660800.0 1710028800.0 1730592000.0 -345600.0 4102012800.0"
    # Fresh child interpreters page the torch/lightning chain in off NAS;
    # the deadline only has to be far above that cold-import cost.
    child_budget_s = 600
    tzs = ("UTC", "Asia/Shanghai", "America/New_York")
    procs = {
        tz: subprocess.Popen(
            [sys.executable, "-c", probe],
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
            text=True,
            env={**os.environ, "TZ": tz},
        )
        for tz in tzs
    }
    for tz in tzs:
        proc = procs[tz]
        try:
            stdout, stderr = proc.communicate(timeout=child_budget_s)
        except subprocess.TimeoutExpired:
            proc.kill()
            stdout, stderr = proc.communicate()
            pytest.fail(
                f"TZ={tz} probe stalled past {child_budget_s}s "
                f"(stdout:\n{stdout}\nstderr:\n{stderr})"
            )
        assert proc.returncode == 0, f"TZ={tz} probe failed:\n{stderr}"
        assert (
            stdout.strip() == expected
        ), f"TZ={tz} drifted: got {stdout.strip()!r}, want {expected!r}"
