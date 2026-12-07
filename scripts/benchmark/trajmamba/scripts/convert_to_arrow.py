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

"""TrajMamba authors' trips table (h5) -> L2 TrajectoryDataset (Arrow core+feature dual tables).

The authors' processed h5 (key=``trips``) is a point-level table: one GPS
point per row, the ``trip`` column marks the trajectory, and rows are already
grouped contiguously by trip (same convention as
``TripColumnarStore.from_trips_df``). The h5 decode itself is delegated to the
product layer (``trajdl.datasets.open_source.h5_frame``); the script never
opens h5 files directly. L2 conventions (consumed by
``TripColumnarStore.from_l2``):

- seq = [lng, lat] (TRAJ_ARROW_SCHEMA convention, bit-for-bit float64 fidelity);
- ts_seq = int64 floor projection of the authors' timestamp (L2 standard field
  only; the authors' timestamp contains non-integral-second values, **the
  authoritative time = the T_COL float64 column of the feature table**; the
  Monday base-point reset is left to the consumer side, consistent with the
  authors' TrajClipDataset read-time reset);
- entity_id = trip id; start_ts = first point's timestamp (floor);
- point-level list columns of the feature table: timestamp / delta_t / speed /
  acc / courseAngle (float64), road (int64).

Usage: uv run --no-sync python scripts/benchmark/trajmamba/scripts/convert_to_arrow.py \
        <in.h5> <out_dir> [<in2.h5> <out2_dir> ...]
"""

import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pyarrow as pa
from trajdl import CoordinateSystem, trajdl_rust
from trajdl.algorithms.trajmamba.feature_layout import (
    ACC_COL,
    ANGLE_COL,
    DT_COL,
    ROAD_COL,
    T_COL,
    TRAJ_ID_COL,
    V_COL,
    X_COL,
    Y_COL,
)
from trajdl.datasets import TrajectoryDataset
from trajdl.datasets.open_source.h5_frame import read_fixed_frame_store

FEATURE_LIST_COLS = (T_COL, DT_COL, ROAD_COL, V_COL, ACC_COL, ANGLE_COL)


def df_to_l2_dataset(df: pd.DataFrame) -> TrajectoryDataset:
    """Point-level trips table -> L2 TrajectoryDataset (not persisted to disk; grouping convention same as from_trips_df)."""
    trip_ids = df[TRAJ_ID_COL].to_numpy()
    change_at = np.flatnonzero(trip_ids[1:] != trip_ids[:-1]) + 1
    bounds = np.concatenate([[0], change_at, [len(df)]]).astype(np.int64)

    ts_all = df[T_COL].to_numpy(dtype=np.float64)

    trajs = []
    for k in range(len(bounds) - 1):
        s, e = bounds[k], bounds[k + 1]
        seg = df.iloc[s:e]
        pts = np.stack([seg[X_COL].to_numpy(), seg[Y_COL].to_numpy()], axis=1)
        # Hot path: the trajectory is built straight
        # from the numpy point array and the numpy timestamps stay numpy
        # (the pyo3 setters accept int64 arrays / scalars) — no per-trip
        # Python list materialization.
        ts = ts_all[s:e].astype(np.int64)
        t = trajdl_rust.Trajectory.from_numpy(
            pts,
            coord_system=CoordinateSystem.Wgs84,
            entity_id=str(seg[TRAJ_ID_COL].iloc[0]),
        )
        t.ts_seq = ts
        t.start_ts = ts[0]
        trajs.append(t)

    ds = TrajectoryDataset.init_from_seqs(trajs)

    def per_trip_lists(col: str) -> pa.Array:
        # Hot path: the list column is assembled
        # from the flat numpy buffer with pa.ListArray.from_arrays — the
        # per-trip .tolist() slices are gone. The dtype normalization keeps
        # the schema fixed (list(int64) for road, list(float64) otherwise).
        vals = df[col].to_numpy()
        vals = vals.astype(np.int64 if col == ROAD_COL else np.float64, copy=False)
        return pa.ListArray.from_arrays(pa.array(bounds), pa.array(vals))

    ds = ds.with_feature_table(
        pa.table({c: per_trip_lists(c) for c in FEATURE_LIST_COLS})
    )
    return ds


def convert_h5(h5_path: str | Path, out_dir: str | Path) -> TrajectoryDataset:
    """One authors' processed h5 (key=trips) -> persisted to an L2 directory.

    The frame is decoded by the product-layer fixed-frame HDFStore reader
    :func:`trajdl.datasets.open_source.h5_frame.read_fixed_frame_store`
    (the same PyTables reader the UniTE hub loaders' ``cache()`` uses; it
    reproduces the retired ``pd.read_hdf`` contract — columns, row order,
    dtypes, values — locked by
    ``py_tests/benchmark/test_trajmamba_loader_routing.py``). The authors'
    traj_meta tables carry the authors' derived feature columns and are not
    hub-distributed, so they cannot be served by the hub loaders.
    """
    df = read_fixed_frame_store(h5_path)["trips"].to_pandas()
    ds = df_to_l2_dataset(df)
    ds.save(out_dir)
    return ds


def main() -> None:
    args = sys.argv[1:]
    if len(args) != 2 or len(args) % 2 != 0:
        raise SystemExit(__doc__)
    for h5_path, out_dir in zip(args[::2], args[1::2]):
        ds = convert_h5(h5_path, Path(out_dir))
        print(f"converted {h5_path} -> {out_dir} ({len(ds)} trips)", flush=True)


if __name__ == "__main__":
    main()
