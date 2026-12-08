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

"""TALE business-layer tests: the author-h5 reproduction pipeline.

The TALE paper rules (P>=5 / U>=10, dropped users, exp9 circles) are
algorithm-level logic and are tested here, not at the hub layer.

真实作者 h5 的 parity 校验（依赖 TALE_FOURSQUARE_H5_DIR 环境变量）已迁出
py_tests（test_strategy C1：py_tests 永不读环境变量），改由 contributor-layer
verification script 承担（该脚本读取此环境变量）。
"""

from pathlib import Path

import polars as pl
import pytest
from trajdl.datasets.open_source.conf import (
    FoursquareISTDataset,
    FoursquareJKTDataset,
    FoursquareNYCDataset,
    FoursquareTKYDataset,
)
from trajdl.datasets.open_source.foursquare import (
    read_tist2015,
    read_tsmc2014_txt,
)
from trajdl.datasets.open_source.tale_reproduction import (
    DROPPED_USERS,
    TIST2015_GEOMETRY,
    reproduce_author_checkins,
    transform_tist2015,
    transform_tsmc2014,
)


def _checkin_line(user: int, poi: str, cat_name: str, ts: str) -> str:
    return f"{user}\t{poi}\t4bf58dd8d48988d1\t{cat_name}\t40.7\t-74.0\t-240\t{ts}"


def _utc(base_day: int, hour: int, minute: int = 0, second: int = 0) -> str:
    return f"Wed Apr {base_day:02d} {hour:02d}:{minute:02d}:{second:02d} +0000 2012"


def _write_txt(path, lines) -> None:
    with open(path, "w", encoding="latin-1") as f:
        f.write("\n".join(lines) + "\n")


def _synthetic_lines() -> list:
    # users 1-6: 10 checkins each, 5 on poiA / 5 on poiB (both POIs have 5 distinct users)
    lines = []
    ts = 0
    for user in range(1, 7):
        for poi in ("poiA", "poiB"):
            for _ in range(5):
                lines.append(
                    _checkin_line(
                        user,
                        poi,
                        "Regular Place",
                        _utc(3, ts // 3600 % 24, ts // 60 % 60, ts % 60),
                    )
                )
                ts += 1
    # user 99: 9 raw checkins at poiA -> dropped by the >=10 user rule
    for _ in range(9):
        lines.append(_checkin_line(99, "poiA", "Regular Place", _utc(4, 1)))
    # poiC: only 4 distinct users -> dropped by the >=5 POI rule
    for user in range(1, 5):
        lines.append(_checkin_line(user, "poiC", "Low Traffic", _utc(4, 2)))
    # NYC-dropped user 13 with 10 kept checkins at poiA
    for _ in range(10):
        lines.append(_checkin_line(13, "poiA", "Regular Place", _utc(4, 3)))
    # latin-1 category name must survive parsing
    lines.append(_checkin_line(1, "poiA", "Café", _utc(4, 4)))
    return lines


def _raw_tsmc2014(tmp_path) -> "object":
    txt = tmp_path / "dataset_TSMC2014_NYC.txt"
    _write_txt(txt, _synthetic_lines())
    return read_tsmc2014_txt(str(txt))


def test_transform_applies_paper_filter_rules(tmp_path):
    df = transform_tsmc2014(_raw_tsmc2014(tmp_path), "NYC")

    # user 99 gone (9 < 10), user 13 gone (NYC dropped set), poiC rows gone
    assert set(df["user_id"]) == set(range(1, 7))
    assert set(df["poi_id"]) == {"poiA", "poiB"}
    assert len(df) == 60 + 1

    # same data for TKY keeps user 13 (only the TKY dropped set is removed)
    df_tky = transform_tsmc2014(_raw_tsmc2014(tmp_path), "TKY")
    assert 13 in set(df_tky["user_id"])
    assert set(DROPPED_USERS["TKY"]) & set(df_tky["user_id"]) == set()


def test_transform_local_time_is_wall_clock(tmp_path):
    df = transform_tsmc2014(_raw_tsmc2014(tmp_path), "NYC")
    row = df.filter(pl.col("category_name") == "Café").row(0, named=True)

    # raw: Wed Apr 04 04:00:00 +0000 2012 with tz -240min -> wall clock 00:00 local
    assert str(row["utc_time"]) == "2012-04-04 04:00:00+00:00"
    assert str(row["local_time"]) == "2012-04-04 00:00:00+00:00"
    assert row["tz_offset_min"] == -240

    assert list(df.columns) == [
        "user_id",
        "poi_id",
        "utc_time",
        "tz_offset_min",
        "local_time",
        "category_id",
        "category_name",
        "lat",
        "lng",
    ]
    assert df["user_id"].dtype == pl.Int64


def test_transform_sorts_by_user_and_local_time(tmp_path):
    df = transform_tsmc2014(_raw_tsmc2014(tmp_path), "NYC")
    sorted_df = df.sort(["user_id", "local_time"], maintain_order=True)
    assert df.equals(sorted_df)


def _tist_poi_lines() -> list:
    lat0 = TIST2015_GEOMETRY["jkt"]["center_lat"]
    lng0 = TIST2015_GEOMETRY["jkt"]["center_lng"]
    return [
        # inside the fitted circle; latin-1 category must survive the POI read
        f"poiA\t{lat0}\t{lng0}\tCafé\tID",
        # ~0.5km away, inside
        f"poiB\t{lat0 + 0.005}\t{lng0}\tBar\tID",
        # inside but too few distinct users
        f"poiC\t{lat0 - 0.005}\t{lng0}\tLow Traffic\tID",
        # far outside the circle (country ID is irrelevant, geometry decides)
        "poiOut\t0.0\t106.92459882559376\tFar Away\tID",
    ]


def _tist_checkin_line(user: int, poi: str, utc: str, tz: int = 420) -> str:
    return f"{user}\t{poi}\t{utc}\t{tz}"


def _tist_synthetic_lines() -> list:
    lines = []
    ts = 0
    # users 1-6: 10 checkins each, 5 on poiA / 5 on poiB
    for user in range(1, 7):
        for poi in ("poiA", "poiB"):
            for _ in range(5):
                lines.append(
                    _tist_checkin_line(
                        user, poi, _utc(3, ts // 3600 % 24, ts // 60 % 60, ts % 60)
                    )
                )
                ts += 1
    # user 7: 10 checkins inside the circle on the raw data (9 poiA + 1 poiC),
    # but only 9 remain after the P>=5 filter -> must be dropped (U>=10 runs
    # on P-filtered rows)
    for _ in range(9):
        lines.append(_tist_checkin_line(7, "poiA", _utc(4, 1)))
    lines.append(_tist_checkin_line(7, "poiC", _utc(4, 2)))
    # poiC: 4 distinct users (1, 2, 3, 7) -> dropped by the >=5 POI rule
    for user in (1, 2, 3):
        lines.append(_tist_checkin_line(user, "poiC", _utc(4, 3)))
    # user 99: 9 checkins -> dropped by the >=10 user rule
    for _ in range(9):
        lines.append(_tist_checkin_line(99, "poiA", _utc(4, 4)))
    # outside the circle -> dropped before any counting
    lines.append(_tist_checkin_line(2, "poiOut", _utc(4, 5)))
    # unparseable utc string -> coerce-dropped
    lines.append(_tist_checkin_line(5, "poiA", "Not a date"))
    return lines


def _raw_tist2015(tmp_path) -> "object":
    pois_txt = tmp_path / "dataset_TIST2015_POIs.txt"
    checkins_txt = tmp_path / "dataset_TIST2015_Checkins.txt"
    _write_txt(pois_txt, _tist_poi_lines())
    _write_txt(checkins_txt, _tist_synthetic_lines())
    return read_tist2015(str(pois_txt), str(checkins_txt))


def test_transform_tist2015_circle_and_filter_rules(tmp_path):
    df = transform_tist2015(_raw_tist2015(tmp_path), "jkt")

    # poiC / poiOut rows gone; user 7 (10 raw-in-circle, 9 after P) and user 99 gone
    assert set(df["user_id"]) == set(range(1, 7))
    assert set(df["poi_id"]) == {"poiA", "poiB"}
    assert len(df) == 60

    # POI attributes joined from the POI table; latin-1 category survives
    poi_a = df.filter(pl.col("poi_id") == "poiA")
    assert set(poi_a["category_name"].to_list()) == {"Café"}
    assert poi_a["lat"][0] == pytest.approx(TIST2015_GEOMETRY["jkt"]["center_lat"])

    # wall clock: 00:00 UTC + 420min (UTC+7) = 07:00 local, stored with a UTC label
    row = df.filter(pl.col("category_name") == "Café").row(0, named=True)
    assert str(row["utc_time"]) == "2012-04-03 00:00:00+00:00"
    assert str(row["local_time"]) == "2012-04-03 07:00:00+00:00"

    assert list(df.columns) == [
        "user_id",
        "poi_id",
        "utc_time",
        "tz_offset_min",
        "local_time",
        "category_name",
        "lat",
        "lng",
    ]
    sorted_df = df.sort(["user_id", "local_time"], maintain_order=True)
    assert df.equals(sorted_df)


def _load_and_reproduce(cls, tmp_path: Path):
    """ds.load (raw cache) -> reproduce_author_checkins, with tmp cache paths."""
    monkeypatched_source = "modelscope"
    ds = cls()
    ds._path = str(tmp_path / ds.dataset_name)
    ds._cache_path = str(tmp_path / f"cache_{ds.dataset_name}.parquet")
    ds._meta_path = str(tmp_path / f"cache_{ds.dataset_name}.meta.json")
    raw = ds.load(return_as="pl", source=monkeypatched_source)
    return ds, reproduce_author_checkins(raw, ds.city)


@pytest.mark.slow
def test_tsmc2014_hub_load_counts_and_cache_hash(tmp_path, monkeypatch):
    """Full pipeline from the hub: download -> raw cache -> reproduce -> pinned stats."""
    monkeypatch.setenv("TRAJDL_DATASET_SOURCE", "modelscope")
    for cls, target in (
        (FoursquareNYCDataset, (1077, 3908, 82091)),
        (FoursquareTKYDataset, (2290, 7057, 389063)),
    ):
        ds, df = _load_and_reproduce(cls, tmp_path)
        stats = (
            df["user_id"].n_unique(),
            df["poi_id"].n_unique(),
            len(df),
        )
        assert stats == target
        assert ds._validate_cache()


@pytest.mark.slow
def test_tist2015_hub_load_counts(tmp_path, monkeypatch):
    """Full pipeline from the hub: download -> raw cache -> fitted circle + filters.

    Counts only match the author h5 within the known statistical deviation
    (the exp9 fitted circle is an estimate of the author's city boundary).
    """
    monkeypatch.setenv("TRAJDL_DATASET_SOURCE", "modelscope")
    for cls, target in (
        (FoursquareJKTDataset, (9193, 13105, 536792)),
        (FoursquareISTDataset, (29028, 21788, 2156523)),
    ):
        ds, df = _load_and_reproduce(cls, tmp_path)
        stats = (
            df["user_id"].n_unique(),
            df["poi_id"].n_unique(),
            len(df),
        )
        assert abs(stats[0] - target[0]) <= 0.05 * target[0]
        assert abs(stats[1] - target[1]) <= 0.025 * target[1]
        assert abs(stats[2] - target[2]) <= 0.025 * target[2]
        assert ds._validate_cache()
