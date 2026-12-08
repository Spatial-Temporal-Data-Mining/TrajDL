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

"""UniTE benchmark 样本加工层的单测（合成数据，不依赖 h5）。

语义口径 = 作者 UniTE ``data.py``：split :99-102，过滤 :168-175，resample :282-289。

输入形制 = 存储契约（unite-reshape 波，owner ruling 2026-12-03）：一行一个 trip，点
负载在 list 列里——``seq`` 是 ``[经度, 纬度]`` 两元 Array 的 list，``time`` /
``road`` / ``road_prop`` 是同名 list 列，list 下标取代已退役的 ``seq_i``。
"""

import importlib.util
from pathlib import Path

import numpy as np
import polars as pl
import pytest

REPO_ROOT = Path(__file__).resolve().parents[2]
SAMPLES_PATH = REPO_ROOT / "scripts" / "benchmark" / "common" / "scripts" / "samples.py"
BASE_NS = 1538352000 * 10**9  # 2018-10-01 00:00:00 UTC
SEC = 10**9

TRIPS_SCHEMA = {
    "trip": pl.Int64,
    "seq": pl.List(pl.Array(pl.Float64, 2)),
    "time": pl.List(pl.Datetime("ns")),
    "road": pl.List(pl.Int64),
    "road_prop": pl.List(pl.Float64),
}


@pytest.fixture(scope="module")
def samples():
    spec = importlib.util.spec_from_file_location("unite_samples", SAMPLES_PATH)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def test_split_trip_ids_row_order(samples):
    """行序 8:1:1（data.py:99-102 语义）：iloc 切片，顺序保持。"""
    trip_info = pl.DataFrame({"trip": np.arange(10)})
    train, valid, test = samples.split_trip_ids(trip_info)
    assert train.tolist() == [0, 1, 2, 3, 4, 5, 6, 7]
    assert valid.tolist() == [8]
    assert test.tolist() == [9]

    # 非整除：n=5 → 4/0/1（int(5*0.8)=4, int(5*0.9)=4）
    trip_info5 = pl.DataFrame({"trip": np.arange(5)})
    train5, valid5, test5 = samples.split_trip_ids(trip_info5)
    assert train5.tolist() == [0, 1, 2, 3]
    assert valid5.tolist() == []
    assert test5.tolist() == [4]

    # 行序而非数值序；n=19 → 作者边界 [:15] / [15:17] / [17:]
    # （int(19*0.8)+int(19*0.1)=16 ≠ int(19*0.9)=17）
    ids19 = np.arange(19)[::-1]
    train19, valid19, test19 = samples.split_trip_ids(pl.DataFrame({"trip": ids19}))
    assert train19.tolist() == ids19[:15].tolist()
    assert valid19.tolist() == [3, 2]
    assert test19.tolist() == [1, 0]


def _default_points(n: int) -> dict:
    """n 个默认点的 trip 负载：6 s 采样，坐标 / road 随点序线性变化。"""
    return {
        "seq": [[104.0 + 1e-6 * i, 30.0 + 1e-6 * i] for i in range(n)],
        "time": [BASE_NS + 6 * SEC * i for i in range(n)],
        "road": [i % 5 for i in range(n)],
        "road_prop": [0.5] * n,
    }


def _trips_frame(per_trip: dict) -> pl.DataFrame:
    """{trip: {"seq","time","road","road_prop"}} → 存储形制的 trip-grain 表。

    点列里允许 None（→ null）与 NaN，用来构造过滤臂的反例；真实语料两者都没有，
    构建期的 null 拒收由产品面 ``points_to_trip_rows`` 自己把关。
    """
    trips = pl.Series("trip", list(per_trip), dtype=pl.Int64)
    seq = pl.Series(
        "seq", [pts["seq"] for pts in per_trip.values()], dtype=TRIPS_SCHEMA["seq"]
    )
    time = pl.Series(
        "time", [pts["time"] for pts in per_trip.values()], dtype=pl.List(pl.Int64)
    ).cast(TRIPS_SCHEMA["time"])
    road = pl.Series(
        "road", [pts["road"] for pts in per_trip.values()], dtype=TRIPS_SCHEMA["road"]
    )
    road_prop = pl.Series(
        "road_prop",
        [pts["road_prop"] for pts in per_trip.values()],
        dtype=TRIPS_SCHEMA["road_prop"],
    )
    return pl.DataFrame(
        {"trip": trips, "seq": seq, "time": time, "road": road, "road_prop": road_prop}
    )


def _make_trips(specs) -> pl.DataFrame:
    """specs: {trip: n_points} → 每 trip 默认 6 s 采样负载的 trip-grain 表。"""
    return _trips_frame({tid: _default_points(n) for tid, n in specs.items()})


def test_filter_valid_trip_ids(samples):
    pts = {
        tid: _default_points(n)
        for tid, n in {1: 10, 2: 3, 3: 200, 4: 10, 5: 6, 6: 120, 7: 5, 8: 121}.items()
    }
    pts[4]["seq"][0][0] = float("nan")  # float NaN（作者 isna 同样命中）
    trips = _trips_frame(pts)
    got = samples.filter_valid_trip_ids(trips, np.array([1, 2, 3, 4, 5, 6, 7, 8]))
    # 1: 10 点保留；2/7: <6 丢（7 恰为 5 点）；3/8: >120 丢；4: 含 NaN 丢；5/6: 边界保留
    assert got.tolist() == [1, 5, 6]
    assert got.dtype == np.int64

    # 结果为 trip id 升序（作者 groupby('trip')），与 trip_ids 的给出顺序无关
    got_rev = samples.filter_valid_trip_ids(trips, np.array([6, 5, 1]))
    assert got_rev.tolist() == [1, 5, 6]

    # 只看给定 id；trips 中不存在的 id（0 点）被丢弃
    assert samples.filter_valid_trip_ids(trips, np.array([99, 5])).tolist() == [5]
    assert (
        samples.filter_valid_trip_ids(trips, np.array([], dtype=np.int64)).tolist()
        == []
    )


def test_filter_drops_five_point_trip(samples):
    """MIN_TRIP_LEN 分支：真实数据无 <6 点 trip，靠合成数据覆盖。"""
    trips = _make_trips({10: 5, 11: 6})
    assert samples.filter_valid_trip_ids(trips, np.array([10, 11])).tolist() == [11]


def test_filter_drops_trip_with_null_in_any_column(samples):
    pts = {tid: _default_points(10) for tid in (1, 2, 3, 4)}
    pts[2]["road_prop"][4] = None  # 非坐标列单点 null → 整 trip 剔除
    pts[3]["road"][9] = None
    pts[4]["time"][0] = None
    trips = _trips_frame(pts)
    got = samples.filter_valid_trip_ids(trips, np.array([1, 2, 3, 4]))
    assert got.tolist() == [1]


def test_filter_keeps_same_second_duplicates(samples):
    """点数按原始行计，不去重：7 点含同秒重复按 7 计；6 点含重复（去重后 5）仍保留。"""
    pts = {tid: _default_points(n) for tid, n in {1: 7, 2: 6}.items()}
    pts[1]["time"][3] = pts[1]["time"][2]  # 同刻重复
    pts[2]["time"][1] = pts[2]["time"][0]
    trips = _trips_frame(pts)
    got = samples.filter_valid_trip_ids(trips, np.array([1, 2]))
    assert got.tolist() == [1, 2]


def test_filter_refuses_point_grain_input(samples):
    """旧点形制输入必须点名报错（tri 形制是存储契约，静默接受旧形制=悄悄算错）。"""
    point_grain = pl.DataFrame(
        {
            "trip": [1, 1],
            "seq_i": [0, 1],
            "time": [BASE_NS, BASE_NS + SEC],
            "lng": [104.0, 104.1],
            "lat": [30.0, 30.1],
            "road": [0, 1],
            "road_prop": [0.5, 0.5],
        }
    )
    with pytest.raises(ValueError, match="no point list columns"):
        samples.filter_valid_trip_ids(point_grain, np.array([1]))


def _rs_frame(spec) -> pl.DataFrame:
    """spec: {trip: [秒偏移或 (秒, 纳秒), ...]}（存储行序）。

    lng 编码原始点下标（104 + idx * 1e-3），用来识别输出点来自哪个原始点；
    road = 下标 + 100 同理随行核对。
    """
    per_trip = {}
    for tid, offs in spec.items():
        lngs, times = [], []
        for i, off in enumerate(offs):
            sec, ns = off if isinstance(off, tuple) else (off, 0)
            lngs.append([104.0 + i * 1e-3, 30.0])
            times.append(BASE_NS + sec * SEC + ns)
        per_trip[tid] = {
            "seq": lngs,
            "time": times,
            "road": [i + 100 for i in range(len(offs))],
            "road_prop": [0.25] * len(offs),
        }
    return _trips_frame(per_trip)


def _per_trip(out: pl.DataFrame):
    """{trip: (原始下标列表, 相对 BASE 的 ns 偏移列表)}，全程 ns 精度不落地。"""
    flat = out.select(
        "trip",
        pl.col("seq").list.eval(pl.element().arr.get(0)).alias("lng"),
        pl.col("time").list.eval(pl.element().dt.epoch("ns")).alias("t_ns"),
    )
    res = {}
    for row in flat.iter_rows(named=True):
        orig = np.rint((np.asarray(row["lng"]) - 104.0) / 1e-3).astype(int).tolist()
        res[row["trip"]] = (orig, (np.asarray(row["t_ns"]) - BASE_NS).tolist())
    return res


def test_resample_author_semantics(samples):
    trips = _rs_frame(
        {
            # A：同刻重复去重保留首行（seq 2，丢 seq 3）；末点 seq 5 未落格 → 追加
            1: [0, 10, 30, 30, 45, 61],
            # B：末点恰落格 → 3 点、无追加
            2: [0, 30, 60],
            # C：ns 精度——t0+30.5 s 不落格（按秒取整会误判）→ {t0, 追加末点}，仅 2 点也保留
            3: [0, (30, 500_000_000), 40],
            # D：t0 = 组内最小时刻（seq 1），不是首行时刻（seq 0 的 +5 s）
            4: [5, 0, 30, 50],
            # E：被去重丢掉的末点仍按存储位置判定后追加 → 输出含两个同刻点
            5: [0, 30, 30],
            # F：时间倒序的末点——保留行按时间排序，追加行排在最后
            6: [0, 30, 60, 45],
            # G：末点已保留但不是时间上最后一个保留点 → 作者照样再追加一次
            7: [0, 60, 30],
        }
    )
    out = samples.resample_trips(trips, 30)
    assert out.columns == trips.columns
    assert out.schema == trips.schema
    got = _per_trip(out)
    s = SEC
    assert got[1] == ([0, 2, 5], [0, 30 * s, 61 * s])
    assert got[2] == ([0, 1, 2], [0, 30 * s, 60 * s])
    assert got[3] == ([0, 2], [0, 40 * s])
    assert got[4] == ([1, 2, 3], [0, 30 * s, 50 * s])
    assert got[5] == ([0, 1, 2], [0, 30 * s, 30 * s])
    assert got[6] == ([0, 1, 2, 3], [0, 30 * s, 60 * s, 45 * s])
    assert got[7] == ([0, 2, 1, 2], [0, 30 * s, 60 * s, 30 * s])
    # trip 分组连续、按输入顺序出行；其余列随行带过
    assert out["trip"].to_list() == sorted(out["trip"].to_list())
    road_check = out.select(
        "trip", pl.col("road").list.eval(pl.element()).alias("road")
    ).iter_rows(named=True)
    for row in road_check:
        assert row["road"] == [v + 100 for v in got[row["trip"]][0]]


def test_resample_empty(samples):
    trips = _rs_frame({1: [0, 30]}).head(0)
    out = samples.resample_trips(trips, 30)
    assert out.height == 0
    assert out.schema == trips.schema
