# Copyright 2024 All authors of TrajDL
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.

"""TALE author-h5 reproduction pipeline (formerly scripts/benchmark/tale/scripts/reproduction, packaged to remove the sys.path hack).

Algorithm business layer.

The rules below belong to the TALE paper, not to the hub layer: the P>=5 /
U>=10 filter order, the author's extra dropped users (reverse-engineered
against the authors' released h5 files), and the fitted city circles for
TIST2015. The hub Foursquare datasets distribute the raw public dumps
unfiltered; applying this pipeline to a raw table reproduces the
author-published h5 check-ins (exact for NYC/TKY, statistical for jkt/ist —
the author's city boundary cannot be recovered from the published material).

Reading note on the hardcoded constants: they are reproduction fixtures, not
configuration.  ``DROPPED_USERS`` is an exact enumeration of the set
difference between what the paper rules alone leave and the authors' released
h5 files.  ``TIST2015_GEOMETRY`` holds fitted circles, the only hardcoded
artifact of that reverse-engineering; the center/radius cannot be recovered
uniquely from the published material, so the jkt/ist output differs from the
authors' h5 row by row (~1% of rows for jkt, ~3% for ist).  The test
protection is asymmetric and stated without embellishment: the NYC/TKY side
is pinned end-to-end by exact row-level counts (slow-marked), while a small
perturbation of the six jkt/ist geometry values would not be caught by the
existing tests — the synthetic fixtures are generated from the constants
themselves and the slow-marked tolerance (±2.5%) is larger than the
deviation magnitude.
"""

from math import cos, radians

import numpy as np
import polars as pl

from trajdl.datasets.open_source.foursquare import UTC_FORMAT

MIN_POI_DISTINCT_USERS = 5
MIN_USER_CHECKINS = 10

# The reference ``to_datetime(format=...)`` parser ignores the %a day name's
# consistency with the date (any real weekday name parses to the same instant;
# a chrono-style format would enforce it), but it must still match a known
# weekday token.  Slicing the day name off before parsing keeps every
# reference-accepted string bit-identical; the leniency is one-way — a row
# with a garbage day name (the reference refused it and the errors="coerce"
# arm dropped it) now parses.  Tale's raw dumps carry well-formed day names,
# so no real row differs (pinned counts lock this).
_UTC_PARSE_FORMAT = UTC_FORMAT.replace("%a ", "", 1)
_UTC_DAY_PREFIX_LEN = len("Wed ")

# 作者预处理中额外整删的用户（论文规则之外的第三层清洗，对作者发布的 h5 精确差集枚举）
DROPPED_USERS: dict[str, frozenset[int]] = {
    "NYC": frozenset({13, 584, 643, 689, 739, 874}),
    "TKY": frozenset({343, 486, 2028}),
}

# TIST2015 城市抽取边界（对作者发布的 h5 反向拟合的圆，逆向实验的唯一硬编码产物）。
# 圆心/半径无法从作者材料唯一还原，与作者 h5 存在 ~1%（jkt）/ ~3%（ist）逐行差异。
TIST2015_GEOMETRY: dict[str, dict[str, float]] = {
    "jkt": {
        "center_lat": -6.200448783783784,
        "center_lng": 106.92459882559376,
        "radius_km": 23.0,
    },
    "ist": {
        "center_lat": 40.93086586486486,
        "center_lng": 28.955218634329817,
        "radius_km": 20.0,
    },
}

_TSMC2014_CITIES = frozenset(DROPPED_USERS.keys())


def _haversine_km(lat1: float, lon1: float, lat2, lon2):
    lat1, lon1 = radians(lat1), radians(lon1)
    lat2 = np.radians(np.asarray(lat2, dtype=np.float64))
    lon2 = np.radians(np.asarray(lon2, dtype=np.float64))
    a = (
        np.sin((lat2 - lat1) / 2) ** 2
        + cos(lat1) * np.cos(lat2) * np.sin((lon2 - lon1) / 2) ** 2
    )
    return 2 * 6371.0 * np.arcsin(np.sqrt(a))


def _to_utc_datetime(df: pl.DataFrame, *, strict: bool) -> pl.DataFrame:
    """Parse the raw ``utc_time`` strings into UTC timestamps (in place copy).

    Already-parsed (Datetime) columns pass through untouched.
    """
    dtype = df.schema["utc_time"]
    if isinstance(dtype, pl.Datetime):
        return df
    if dtype != pl.Utf8:
        raise TypeError(f"utc_time must be a string column, got {dtype}")
    return df.with_columns(
        pl.col("utc_time")
        .str.slice(_UTC_DAY_PREFIX_LEN)
        .str.to_datetime(_UTC_PARSE_FORMAT, strict=strict)
    )


def _with_local_time(df: pl.DataFrame) -> pl.DataFrame:
    """Wall-clock time (utc + tz offset) stored with a UTC label."""
    return df.with_columns(
        (pl.col("utc_time") + pl.duration(minutes=pl.col("tz_offset_min"))).alias(
            "local_time"
        )
    )


def _keep_users_by_checkins(df: pl.DataFrame) -> pl.DataFrame:
    kept = (
        df["user_id"]
        .value_counts()
        .filter(pl.col("count") >= MIN_USER_CHECKINS)
        .get_column("user_id")
    )
    return df.filter(pl.col("user_id").is_in(kept))


def _keep_pois_by_distinct_users(df: pl.DataFrame) -> pl.DataFrame:
    kept = (
        df.group_by("poi_id")
        .agg(pl.col("user_id").n_unique().alias("distinct_users"))
        .filter(pl.col("distinct_users") >= MIN_POI_DISTINCT_USERS)
        .get_column("poi_id")
    )
    return df.filter(pl.col("poi_id").is_in(kept))


def transform_tsmc2014(df: pl.DataFrame, city: str) -> pl.DataFrame:
    """Apply the TALE paper filter rules to a raw TSMC2014 city table.

    The input is the hub's raw check-in table (see
    ``trajdl.datasets.open_source.foursquare``). The output ``local_time`` is
    wall-clock time (utc + tz offset) stored with a UTC label, matching the
    ``datetime`` column of the author-published h5.
    """
    df = _to_utc_datetime(df, strict=True)
    df = _with_local_time(df)

    df = _keep_users_by_checkins(df)
    df = _keep_pois_by_distinct_users(df)

    df = df.filter(~pl.col("user_id").is_in(list(DROPPED_USERS[city])))

    df = df.sort(["user_id", "local_time"], maintain_order=True)
    return df.select(
        [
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
    )


def transform_tist2015(df: pl.DataFrame, city: str) -> pl.DataFrame:
    """Apply the fitted city circle + TALE paper rules to a raw TIST2015 table.

    The input is the hub's raw POI-enriched global check-in table (see
    ``trajdl.datasets.open_source.foursquare``). Selects check-ins at POIs
    inside the fitted circle, then applies the paper filter rules (POI >=
    5 distinct users, then users >= 10 remaining check-ins).
    """
    geometry = TIST2015_GEOMETRY[city]
    dist = _haversine_km(
        geometry["center_lat"],
        geometry["center_lng"],
        df["lat"].to_numpy(),
        df["lng"].to_numpy(),
    )
    df = df.filter(pl.Series(dist <= geometry["radius_km"]))

    df = _to_utc_datetime(df, strict=False)
    df = df.filter(pl.col("utc_time").is_not_null())
    df = _with_local_time(df)

    df = _keep_pois_by_distinct_users(df)
    df = _keep_users_by_checkins(df)

    df = df.sort(["user_id", "local_time"], maintain_order=True)
    return df.select(
        [
            "user_id",
            "poi_id",
            "utc_time",
            "tz_offset_min",
            "local_time",
            "category_name",
            "lat",
            "lng",
        ]
    )


def reproduce_author_checkins(df: pl.DataFrame, city: str) -> pl.DataFrame:
    """Reproduce the author-published h5 check-in rows for one city."""
    if city in _TSMC2014_CITIES:
        return transform_tsmc2014(df, city)
    if city in TIST2015_GEOMETRY:
        return transform_tist2015(df, city)
    raise ValueError(f"unknown city: {city}")
