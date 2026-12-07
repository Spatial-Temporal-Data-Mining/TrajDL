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
# Cross-reference: this dir is the UniTE matrix ledger; the TransferTraj
# reproduction ledger (`scripts/benchmark/transfertraj/preprocessing.sh`) calls
# this file directly, so changes here affect both pipelines.
"""UniTE benchmark preprocessing (sample-processing layer).

Layering principle: the hub cache layer
(``UniteChengduDataset`` etc.) performs a faithful h5 -> multi-table dump
(directory-style parquet cache, any table read via ``load(table=...)``);
**splitting/filtering/resampling/tokenizing/feature construction all happen in
this script**. The whole path is columnar (polars / pyarrow / numpy) and goes
through TrajDL's own dataset and grid APIs: ``init_from_points`` builds the
datasets from long point tables, ``fit_boundary`` + ``UniformDegreeGridSystem``
build the grid and ``locate_dataset`` maps every point to its cell symbol.

Artifacts (``output/unite/{city}/``)::

    ├── {train,valid,test}/
    │   ├── trajectory.parquet/    # TrajectoryDataset: GPS (original sampling) + per-point unix ts
    │   ├── locseq.parquet/        # LocSeqDataset: road id sequences (chengdu/xian)
    │   ├── locseq_grid.parquet/   # LocSeqDataset: UniformDegreeGridSystem cell symbols "G_x_y" (grid branch)
    │   └── feature_table.parquet  # driver/travel_time_minutes/dest_road/dest_lng/dest_lat/trip_length_km

Basis (D1, replicating UniTE ``data.py``):

- Trips storage shape: the hub cache stores ``trips`` one row per trip with
  list columns (``seq`` = ``[longitude, latitude]`` pairs, ``time`` / ``road``
  / ``road_prop`` lists); storage order is the contract — trips in
  first-appearance order (measured: ascending trip ids, matching the old
  point-grain storage order), point order = list index (``seq_i`` was dropped
  as a pure order key). The aggregation the old point-grain cache forced here
  (a ``sort(["trip", "seq_i"])``) is gone; the point-grain face this script
  feeds the datasets with is a local ``explode`` of the list columns.
- Points: every raw point is kept, in stored order (no same-second dedup);
  timestamps are floored to epoch seconds
- Split: by ``trip_info`` **row order**, ``[:int(n*0.8)]`` /
  ``[int(n*0.8):int(n*0.9)]`` / ``[int(n*0.9):]`` (data.py:99-102)
- Filtering: per trip, no null/NaN in any column and
  ``6 <= raw point count <= 120`` (data.py ``get_valid_trip_id``); trips are
  emitted in ascending trip id (the reference ``groupby('trip')`` order)
- Grid: bounds are the min/max over every point of the trips table (data.py
  ``project_to_grid`` semantics), delta=0.0015, cell id ``y * num_x + x``;
  the bounds are folded from bounded trip-row chunks (no whole point table is
  materialized just for the fit)
- ``--resample-seconds`` (off by default): the reference ``resample-{N}`` meta
  (data.py:282-289), written to ``*_resample{N}/``: per trip, drop exact
  (ns) duplicate timestamps keeping the first, keep the points on the
  ``t0 + k*N s`` grid (t0 = the trip's earliest timestamp, ns-exact), then
  append the trip's last stored point if the last kept point is a different
  one; the last-stored-point test uses the point's list position, the
  replacement of the dropped ``seq_i`` (identical semantics: the stored
  order keys were strictly ascending)
- Porto: no road network -> grid branch only; classification label = ``TAXI_ID`` (D5, asserts nunique==442)
"""

import argparse
import os
from pathlib import Path

import numpy as np
import polars as pl
import pyarrow as pa
import pyarrow.parquet as pq
from trajdl import CoordinateSystem, UniformDegreeGridSystem
from trajdl.datasets import LocSeqDataset, TrajectoryDataset
from trajdl.datasets.open_source.conf import (
    PortoDataset,
    UniteChengduDataset,
    UniteXianDataset,
)
from trajdl.grid import fit_boundary, locate_dataset

# UniTE data.py 常量（代码口径）
MIN_TRIP_LEN = 6
MAX_TRIP_LEN = 120
GRID_DELTA = 0.0015
PORTO_SAMPLE_SECONDS = 15  # Porto 固定 15s 采样

SPLITS = ("train", "valid", "test")

FEATURE_COLUMNS = [
    "driver",
    "travel_time_minutes",
    "dest_road",
    "dest_lng",
    "dest_lat",
    "trip_length_km",
]

FEATURE_SCHEMA = {
    "driver": pl.Int64,
    "travel_time_minutes": pl.Float64,
    "dest_road": pl.Int64,
    "dest_lng": pl.Float64,
    "dest_lat": pl.Float64,
    "trip_length_km": pl.Float64,
}


def _write_parquet(table: pa.Table, path: Path) -> None:
    """Serialize in memory + direct byte write + fsync (on FUSE-type network mounts, pandas' write stream truncates files to 0 bytes)."""
    sink = pa.BufferOutputStream()
    pq.write_table(table, sink)
    with open(path, "wb") as f:
        f.write(sink.getvalue().to_pybytes())
        f.flush()
        os.fsync(f.fileno())


def split_trip_ids(
    trip_info: pl.DataFrame,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """trip_info row-order 8:1:1 with the reference boundaries (UniTE data.py:99-102)."""
    ids = trip_info["trip"].to_numpy()
    n = len(ids)
    n_train, n_train_valid = int(n * 0.8), int(n * 0.9)
    return ids[:n_train], ids[n_train:n_train_valid], ids[n_train_valid:]


def _select_trips(frame: pl.DataFrame, trip_ids: np.ndarray) -> pl.DataFrame:
    """Rows of ``frame`` whose ``trip`` is in ``trip_ids``, in stored order.

    Works on both trip-keyed faces (the trip-grain ``trips`` table and the
    one-row-per-trip ``trip_info`` table): a numpy membership mask keeps row
    order and sidesteps the version-dependent semantics of ``Expr.is_in`` on
    same-dtype collections.
    """
    return frame.filter(pl.Series(np.isin(frame["trip"].to_numpy(), trip_ids)))


#: trip-grain pair column and the scalar point columns it explodes into
#: (longitude first, house ruling F6; names as in the retired point-grain table)
_PAIR_COLUMN = "seq"
_PAIR_SCALARS = ("lng", "lat")

#: trip rows per bounded chunk when a point-grain working face must be
#: exploded (grid bounds fold, resample): bounds the transient memory of the
#: long view independently of the corpus size
_POINT_CHUNK_TRIPS = 20_000


def _point_list_columns(trips: pl.DataFrame) -> list[str]:
    """Names of the trip-grain list columns (point payloads), schema order."""
    return [
        name
        for name, dtype in trips.schema.items()
        if name != "trip" and isinstance(dtype, pl.List)
    ]


def _explode_points(trips: pl.DataFrame) -> pl.DataFrame:
    """Trip-grain table -> point-grain long working face (local, transient).

    Explodes every list column together (equal lengths by the storage
    contract) and splits the ``seq`` pair column into the scalar ``lng`` /
    ``lat`` columns the dataset constructors take — the exact names of the
    retired point-grain cache columns, so the emit code below reads unchanged.
    """
    list_cols = _point_list_columns(trips)
    if _PAIR_COLUMN not in list_cols:
        raise ValueError(
            f"trips table has no {_PAIR_COLUMN!r} list column; found {list_cols}"
        )
    return trips.explode(list_cols).with_columns(
        pl.col(_PAIR_COLUMN).arr.get(0).alias(_PAIR_SCALARS[0]),
        pl.col(_PAIR_COLUMN).arr.get(1).alias(_PAIR_SCALARS[1]),
    )


def _list_missing(name: str, dtype: pl.List) -> list[pl.Expr]:
    """Per-trip "missing" flag expressions for one list column: any point
    element null, or NaN when the element type is float (pandas ``isna``).
    """
    exprs = [pl.col(name).list.eval(pl.element().is_null()).list.any()]
    if dtype.inner.is_float():
        exprs.append(pl.col(name).list.eval(pl.element().is_nan()).list.any())
    return exprs


def filter_valid_trip_ids(trips: pl.DataFrame, trip_ids: np.ndarray) -> np.ndarray:
    """Valid trips among ``trip_ids`` (UniTE data.py:168-175), as ascending trip ids.

    ``trips`` is the trip-grain table (one row per trip, points in list
    order). A trip is kept iff no element of any of its point list columns
    is null / NaN and its **raw** point count (no dedup) is within
    ``[MIN_TRIP_LEN, MAX_TRIP_LEN]``. Ids without any row in ``trips`` are
    dropped.
    """
    selected = _select_trips(trips, trip_ids)
    point_cols = _point_list_columns(selected)
    if not point_cols:
        raise ValueError(f"trips table has no point list columns: {selected.columns}")
    # Pair columns are checked through their scalar point views (element nulls
    # and NaNs inside a stored Array are only addressable per coordinate).
    checked_cols: list[str] = []
    for name in point_cols:
        if isinstance(selected.schema[name].inner, pl.Array):
            for idx, scalar in enumerate(_PAIR_SCALARS):
                selected = selected.with_columns(
                    pl.col(name).list.eval(pl.element().arr.get(idx)).alias(scalar)
                )
            selected = selected.drop(name)
            checked_cols.extend(_PAIR_SCALARS)
        else:
            checked_cols.append(name)
    any_missing = pl.any_horizontal(
        [
            expr
            for name in checked_cols
            for expr in _list_missing(name, selected.schema[name])
        ]
    )
    stats = selected.select(
        "trip",
        pl.col(checked_cols[0]).list.len().alias("_n"),
        any_missing.alias("_missing"),
    ).filter(~pl.col("_missing") & pl.col("_n").is_between(MIN_TRIP_LEN, MAX_TRIP_LEN))
    return stats.sort("trip")["trip"].to_numpy()


def resample_trips(trips: pl.DataFrame, seconds: int) -> pl.DataFrame:
    """Reference ``resample-{seconds}`` semantics (UniTE data.py:282-289), vectorized.

    ``trips`` is the trip-grain table (storage order is the contract: trips
    contiguous by construction, point order = list index). Per trip, at ns
    precision:

    1. drop points whose ``time`` equals an earlier point's (keep the first
       in stored order);
    2. ``t0`` = the trip's minimum ``time``;
    3. keep the points with ``(t - t0) % seconds == 0``, ordered by time;
    4. append the trip's last stored point iff its list position differs
       from the position of the last kept point (the appended point may
       repeat a kept timestamp, or even a kept point);
    5. the kept points become the output trip's list in output order — the
       list index replaces the retired ``seq_i`` renumbering step.

    The exploded working set is bounded to ``_POINT_CHUNK_TRIPS`` trip rows
    per chunk. The output has the input's schema, trips in input order.
    Short trips are kept as they are (there is no filtering after resampling).
    """
    if trips.is_empty():
        return trips
    step = int(seconds) * 1_000_000_000
    list_cols = _point_list_columns(trips)
    scalar_point_cols = [c for c in list_cols if c != _PAIR_COLUMN]
    chunks = []
    for offset in range(0, trips.height, _POINT_CHUNK_TRIPS):
        long = _explode_points(trips.slice(offset, _POINT_CHUNK_TRIPS))
        df = long.with_row_index("_row").with_columns(
            pl.col("time").cast(pl.Datetime("ns")).dt.epoch("ns").alias("_t"),
            pl.int_range(0, pl.len(), dtype=pl.Int64)
            .over("trip")
            .cast(pl.Int64)
            .alias("_pos"),
        )
        kept = df.filter(
            (pl.col("_row") == pl.col("_row").min().over("trip", "_t"))
            & ((pl.col("_t") - pl.col("_t").min().over("trip")) % step == 0)
        )
        last_kept = kept.group_by("trip").agg(
            pl.col("_pos").sort_by("_t").last().alias("_last_kept_pos")
        )
        appended = (
            df.filter(pl.col("_row") == pl.col("_row").max().over("trip"))
            .join(last_kept, on="trip", how="inner")
            .filter(pl.col("_pos") != pl.col("_last_kept_pos"))
        )
        order_cols = ["trip", *_PAIR_SCALARS, *scalar_point_cols, "_t"]
        out = pl.concat(
            [
                kept.select(order_cols).with_columns(
                    pl.lit(0, pl.Int8).alias("_appended")
                ),
                appended.select(order_cols).with_columns(
                    pl.lit(1, pl.Int8).alias("_appended")
                ),
            ]
        ).sort(["trip", "_appended", "_t"], maintain_order=True)
        reagg = (
            out.with_columns(
                pl.concat_list(_PAIR_SCALARS)
                .cast(pl.Array(pl.Float64, len(_PAIR_SCALARS)))
                .alias(_PAIR_COLUMN)
            )
            .drop(*_PAIR_SCALARS)
            .group_by("trip", maintain_order=True)
            .agg(*list_cols)
            .select(trips.columns)
        )
        chunks.append(reagg)
    return pl.concat(chunks)


def _grid_from_bounds(
    min_lng: float, max_lng: float, min_lat: float, max_lat: float
) -> UniformDegreeGridSystem:
    """Build the grid from its extreme coordinates.

    ``fit_boundary`` is the exact min/max of the point coordinates, so
    rebuilding it over the two corner points reproduces the identical
    boundary (float-exact) without materializing the point table.
    """
    corners = pl.DataFrame(
        {"trip": [0, 1], "lng": [min_lng, max_lng], "lat": [min_lat, max_lat]}
    )
    ds = TrajectoryDataset.init_from_points(
        corners.to_arrow(),
        seq_key="trip",
        x="lng",
        y="lat",
        coord_system=CoordinateSystem.Wgs84,
    )
    grid = UniformDegreeGridSystem(fit_boundary(ds), GRID_DELTA)
    print(f"grid: {grid.num_x_grids}x{grid.num_y_grids} = {len(grid)} cells")
    return grid


def _fit_grid(points: pl.DataFrame) -> UniformDegreeGridSystem:
    """Grid over every point row whose coordinates are all finite.

    Rows with any non-finite coordinate (NaN or +/-inf in ``lng`` or ``lat``)
    are excluded before fitting the boundary.
    """
    finite = points.select("lng", "lat").filter(
        pl.col("lng").is_finite() & pl.col("lat").is_finite()
    )
    if finite.is_empty():
        raise ValueError(
            "_fit_grid: no point with finite lng/lat coordinates; a boundary is undefined"
        )
    return _grid_from_bounds(
        float(finite["lng"].min()),
        float(finite["lng"].max()),
        float(finite["lat"].min()),
        float(finite["lat"].max()),
    )


def _fit_grid_from_trip_rows(trips: pl.DataFrame) -> UniformDegreeGridSystem:
    """Grid over every finite point of the trip-grain trips table.

    The boundary is folded from per-chunk finite-coordinate min/max over
    bounded explodes of the ``seq`` column (chunks of ``_POINT_CHUNK_TRIPS``
    trips; min/max folding is float-exact and order-independent), so the grid
    equals the one fitted over the whole point table without materializing it.
    """
    bounds: list[float] | None = None
    for offset in range(0, trips.height, _POINT_CHUNK_TRIPS):
        points = (
            trips.select(_PAIR_COLUMN)
            .slice(offset, _POINT_CHUNK_TRIPS)
            .explode(_PAIR_COLUMN)
            .with_columns(
                pl.col(_PAIR_COLUMN).arr.get(0).alias(_PAIR_SCALARS[0]),
                pl.col(_PAIR_COLUMN).arr.get(1).alias(_PAIR_SCALARS[1]),
            )
            .filter(
                pl.col(_PAIR_SCALARS[0]).is_finite()
                & pl.col(_PAIR_SCALARS[1]).is_finite()
            )
        )
        if points.is_empty():
            continue
        chunk_bounds = [
            float(points[_PAIR_SCALARS[0]].min()),
            float(points[_PAIR_SCALARS[0]].max()),
            float(points[_PAIR_SCALARS[1]].min()),
            float(points[_PAIR_SCALARS[1]].max()),
        ]
        if bounds is None:
            bounds = chunk_bounds
        else:
            bounds = [
                min(bounds[0], chunk_bounds[0]),
                max(bounds[1], chunk_bounds[1]),
                min(bounds[2], chunk_bounds[2]),
                max(bounds[3], chunk_bounds[3]),
            ]
    if bounds is None:
        raise ValueError(
            "trips table has no point with finite lng/lat coordinates; a boundary is undefined"
        )
    return _grid_from_bounds(*bounds)


def _emit_split(
    split_dir: Path,
    points: pl.DataFrame,
    features: pl.DataFrame,
    grid: UniformDegreeGridSystem,
    ts: str,
    has_road: bool,
) -> None:
    """Persist one split: trajectory / road / grid datasets + feature_table.

    ``points`` is a long table grouped contiguously by ``trip`` (point order
    inside each group) with columns ``trip, lng, lat, driver, <ts>`` and
    ``road`` when ``has_road``; ``features`` has one row per trip in the same
    order. The location-sequence products carry the trajectory's
    ``entity_id`` (driver) / ``start_ts`` / ``ts_seq``.
    """
    split_dir.mkdir(parents=True, exist_ok=True)
    table = points.to_arrow()

    traj = TrajectoryDataset.init_from_points(
        table,
        seq_key="trip",
        x="lng",
        y="lat",
        coord_system=CoordinateSystem.Wgs84,
        ts=ts,
        entity_id="driver",
    )
    traj.save(str(split_dir / "trajectory.parquet"))

    if has_road:
        LocSeqDataset.init_from_points(
            table, seq_key="trip", loc="road", ts=ts, entity_id="driver"
        ).save(str(split_dir / "locseq.parquet"))

    locate_dataset(grid, traj).save(str(split_dir / "locseq_grid.parquet"))

    feature_table = features.select(
        [pl.col(name).cast(dtype) for name, dtype in FEATURE_SCHEMA.items()]
    ).to_arrow()
    _write_parquet(feature_table, split_dir / "feature_table.parquet")
    print(f"{split_dir.name}: trips={len(traj)}")


def _emit_unite_split(
    split_dir: Path,
    trips: pl.DataFrame,
    info: pl.DataFrame,
    grid: UniformDegreeGridSystem,
) -> None:
    """One UniTE split / variant: ``trips`` one row per trip (storage order), ``info`` one row per trip."""
    points = _explode_points(trips).with_columns(
        pl.col("trip").replace_strict(info["trip"], info["driver"]).alias("driver")
    )
    dest = points.group_by("trip", maintain_order=True).agg(
        pl.col("road").last().alias("dest_road"),
        pl.col("lng").last().alias("dest_lng"),
        pl.col("lat").last().alias("dest_lat"),
    )
    features = (
        dest.join(info, on="trip", how="inner")
        .sort("trip")
        .with_columns(
            # pandas ``(end - start).total_seconds() / 60``: ns / 1e9 / 60 in float64
            (
                (pl.col("end") - pl.col("start"))
                .dt.total_nanoseconds()
                .cast(pl.Float64)
                / 1e9
                / 60.0
            ).alias("travel_time_minutes"),
            pl.col("length").alias("trip_length_km"),
        )
    )
    _emit_split(split_dir, points, features, grid, ts="time", has_road=True)


def preprocess_unite_dataset(
    dataset,
    output_folder: Path,
    resample_seconds: int | None = None,
    source: str | None = None,
    original_dataset_path: str | None = None,
    max_samples: int | None = None,
) -> None:
    """UniTE dataset class (multi-table cache) -> dual-carrier datasets (chengdu/xian, road + grid layers)."""
    city = dataset.dataset_name.removeprefix("unite_")
    print(f"loading {dataset.dataset_name} from hub cache ...")
    trips = pl.from_arrow(
        dataset.load(
            return_as="pa", source=source, original_dataset_path=original_dataset_path
        )
    )
    trip_info = pl.from_arrow(
        dataset.load(
            return_as="pa",
            table="trip_info",
            source=source,
            original_dataset_path=original_dataset_path,
        )
    )
    # trips is trip-grain (one row per trip, list columns): storage order IS
    # the contract (trip-major, first-appearance order; points by list index),
    # so no sort/group pass is needed — the retired sort(["trip", "seq_i"])
    # was already a no-op on the shipped storage order.

    output_folder = output_folder / city
    output_folder.mkdir(parents=True, exist_ok=True)

    # 网格 bounds 取全量 trips（UniTE project_to_grid 在全量上算 min/max）
    grid = _fit_grid_from_trip_rows(trips)

    # USE_SMALL_DATASET 冒烟语义（unit = trip 行数，行序前 N 截断）：
    # 截断点在 split_trip_ids 之前 → 8:1:1 行序切分作用于截断后的 trip_info；
    # 逐点 trips 表与网格 bounds 仍取全量（过滤按保留 trip id 收敛，产物只含
    # 保留 trip）。未设（None）不进入本分支，正式路径零行为变化。
    if max_samples is not None:
        trip_info = trip_info.head(max_samples)
        print(f"max-samples mode: trip_info truncated to first {trip_info.height} rows")

    for split_tag, trip_ids in zip(SPLITS, split_trip_ids(trip_info)):
        valid_ids = filter_valid_trip_ids(trips, trip_ids)
        info_sub = _select_trips(trip_info, valid_ids).sort("trip")
        trips_sub = _select_trips(trips, valid_ids)
        _emit_unite_split(output_folder / split_tag, trips_sub, info_sub, grid)

        if resample_seconds:
            _emit_unite_split(
                output_folder / f"{split_tag}_resample{resample_seconds}",
                resample_trips(trips_sub, resample_seconds),
                info_sub,
                grid,
            )


def preprocess_porto(output_folder: Path, limit: int | None = None) -> None:
    """Porto (Kaggle public) -> GPS + grid layers; classification label TAXI_ID (D5)."""
    df = PortoDataset().load(return_as="pl")
    df = df.filter(~pl.col("MISSING_DATA"))
    if limit is not None:
        df = df.head(limit)
        print(f"limit mode: first {limit} rows (TAXI_ID assertion skipped)")
    else:
        n_taxi = df["TAXI_ID"].drop_nulls().n_unique()
        assert n_taxi == 442, f"expected 442 taxis (D5), got {n_taxi}"
    print(f"porto raw trips: {df.height}")

    kept = (
        df.select("TAXI_ID", "TIMESTAMP", "POLYLINE")
        .with_row_index("trip")
        .filter(pl.col("POLYLINE").list.len().is_between(MIN_TRIP_LEN, MAX_TRIP_LEN))
        .with_row_index("_k")
    )
    n = kept.height
    print(f"porto kept trips (6..120 pts): {n}")

    points = (
        kept.explode("POLYLINE")
        .with_columns(
            pl.col("POLYLINE").arr.get(0).alias("lng"),
            pl.col("POLYLINE").arr.get(1).alias("lat"),
            (
                pl.col("TIMESTAMP")
                + PORTO_SAMPLE_SECONDS
                * pl.int_range(0, pl.len(), dtype=pl.Int64).over("trip")
            ).alias("ts"),
            pl.col("TAXI_ID").alias("driver"),
        )
        .select("_k", "trip", "lng", "lat", "ts", "driver")
    )

    city_dir = output_folder / "porto"
    city_dir.mkdir(parents=True, exist_ok=True)

    # grid bounds 取全量 kept 数据（UniTE project_to_grid 语义）
    grid = _fit_grid(points)

    bounds = (0, int(n * 0.8), int(n * 0.9), n)
    for split_tag, lo, hi in zip(SPLITS, bounds[:-1], bounds[1:]):
        split_points = points.filter(
            pl.col("_k").is_between(lo, hi, closed="left")
        ).drop("_k")
        features = split_points.group_by("trip", maintain_order=True).agg(
            pl.col("driver").first(),
            ((pl.len() - 1) * PORTO_SAMPLE_SECONDS / 60.0).alias("travel_time_minutes"),
            pl.lit(-1, pl.Int64).alias("dest_road"),
            pl.col("lng").last().alias("dest_lng"),
            pl.col("lat").last().alias("dest_lat"),
            pl.lit(float("nan"), pl.Float64).alias("trip_length_km"),
        )
        _emit_split(
            city_dir / split_tag, split_points, features, grid, ts="ts", has_road=False
        )


def main() -> None:
    parser = argparse.ArgumentParser(description="UniTE benchmark preprocessing")
    sub = parser.add_subparsers(dest="cmd", required=True)

    unite_p = sub.add_parser(
        "unite",
        help="UniTE chengdu/xian (hub multi-table cache) -> dual-carrier datasets",
    )
    unite_p.add_argument("--dataset", required=True, choices=("chengdu", "xian"))
    unite_p.add_argument("--output-folder", required=True)
    unite_p.add_argument("--resample-seconds", type=int, default=None)
    unite_p.add_argument(
        "--source",
        default=None,
        choices=("modelscope", "huggingface"),
        help="hub download source when the cache is missing (defaults to the TRAJDL_DATASET_SOURCE env, then huggingface)",
    )
    unite_p.add_argument(
        "--original-dataset-path",
        default=None,
        help="offline mode: path to the local raw h5 files (converted directly after sha256 verification)",
    )
    unite_p.add_argument(
        "--max-samples",
        type=int,
        default=None,
        help=(
            "USE_SMALL_DATASET smoke knob: truncate trip_info to its first N rows in row order "
            "(unit = trip rows); the truncation point is before the 8:1:1 split; unset = full data (default)"
        ),
    )

    porto_p = sub.add_parser("porto", help="Porto (Kaggle via PortoDataset) → GPS+grid")
    porto_p.add_argument("--output-folder", required=True)
    porto_p.add_argument("--limit", type=int, default=None)

    args = parser.parse_args()
    if args.cmd == "unite":
        cls = UniteChengduDataset if args.dataset == "chengdu" else UniteXianDataset
        preprocess_unite_dataset(
            cls(),
            Path(args.output_folder),
            resample_seconds=args.resample_seconds,
            source=args.source,
            original_dataset_path=args.original_dataset_path,
            max_samples=args.max_samples,
        )
    else:
        preprocess_porto(Path(args.output_folder), limit=args.limit)


if __name__ == "__main__":
    main()
