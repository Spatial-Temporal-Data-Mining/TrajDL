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

"""UniTraj authors' pickle -> L2 TrajectoryDataset (Arrow persisted to disk).

Authors' data format: DataFrame (time column = second-level naive Timestamp,
trajectory column = np.array [lat, lon]). Conversion conventions (bit-aligned
with the old implementation's TrajectoryDataset reads):

- time -> ts_seq = epoch seconds (astype int64 semantics, machine-timezone
  independent; the corpus is second-level naive Timestamps, lossless);
- trajectory (lat, lon) -> seq [lon, lat] (TRAJ_ARROW_SCHEMA convention);
- entity_id = row-number string; start_ts = first point's timestamp.

Usage: uv run --no-sync python scripts/benchmark/unitraj/scripts/convert_to_arrow.py \
        <in.pkl> <out_dir> --allow-third-party-pickle

The authors' pickle is a third-party file and unpickling it executes
arbitrary code from it, so every read of it sits behind an explicit trust
opt-in (:func:`load_pickle_frame`); without it the conversion refuses.

Internal module, not exported from ``trajdl.datasets``: productized home of
the unitraj benchmark conversion (moved verbatim from
scripts/benchmark/unitraj/scripts/convert_to_arrow.py); that
benchmark CLI is now a thin argparse shell over ``convert`` /
``convert_worldtrace_pickle``. The legacy serialized pickle frame is adapted
to polars at this deserialize boundary by :func:`frame_to_polars`;
``rows_to_trajs`` itself is polars-only (the product face is pandas-free).
"""

import pickle
import warnings
from pathlib import Path
from typing import Any

import numpy as np
import polars as pl

from trajdl import CoordinateSystem, trajdl_rust
from trajdl.datasets import TrajectoryDataset


def frame_to_polars(frame) -> pl.DataFrame:
    """Adapt a deserialized authors' frame to a typed polars DataFrame.

    Boundary-only: the authors' pickle carries object-dtype cells --
    ``time`` holds per-row naive second-level timestamp sequences,
    ``trajectory`` per-row [lat, lon] arrays. Cells are unwrapped to python
    natives (timestamps -> numpy datetime64 -> python datetimes, coordinate
    arrays -> nested lists) and the frame is built against an explicit
    schema, so no dtype inference runs on object columns. polars frames
    pass through unchanged.
    """
    # Named boundary arm (author-format ingestion, the reproduction-ingestion
    # keep pattern recorded in the C2 fast-path registry): the deserialized
    # authors' pickle is a dict-of-object-cells frame, not a contract table
    # shape, and this function is the ONLY place allowed to read it; polars
    # frames (the contract table form) pass through untouched and the
    # output is always a schema-pinned polars DataFrame.
    if isinstance(frame, pl.DataFrame):
        return frame
    times = [
        np.asarray(
            cell.to_numpy() if hasattr(cell, "to_numpy") else cell,
            dtype="datetime64[ns]",
        ).tolist()
        for cell in frame["time"]
    ]
    trajectories = [
        cell.tolist() if hasattr(cell, "tolist") else [list(p) for p in cell]
        for cell in frame["trajectory"]
    ]
    return pl.DataFrame(
        {
            "time": times,
            "trajectory": trajectories,
        },
        schema={
            "time": pl.List(pl.Datetime("ns")),
            "trajectory": pl.List(pl.List(pl.Float64)),
        },
    )


def rows_to_trajs(data: pl.DataFrame) -> list:
    """polars rows -> list of Trajectory objects (ts_seq/seq conventions: see the module docstring)."""
    # C6-prescribed polars cast: naive datetimes -> epoch ns (Int64) -> floor
    # division to epoch seconds (identical to the pre-migration
    # ``astype("int64") // 10**9`` on the whole-second corpus).
    ts_lists = (
        data.select(
            (
                pl.col("time").cast(pl.List(pl.Datetime("ns"))).cast(pl.List(pl.Int64))
                // 10**9
            ).alias("ts")
        )
        .get_column("ts")
        .to_list()
    )
    trajs = []
    for i, (ts, cells) in enumerate(
        zip(ts_lists, data.get_column("trajectory").to_list())
    ):
        pts = [[p[1], p[0]] for p in cells]  # (lat, lon) -> [lon, lat]
        t = trajdl_rust.Trajectory.from_list(
            pts, coord_system=CoordinateSystem.Wgs84, entity_id=str(i)
        )
        t.ts_seq = ts
        t.start_ts = ts[0]
        trajs.append(t)
    return trajs


def load_pickle_frame(
    pickle_path: str | Path, *, allow_third_party_pickle: bool = False
) -> Any:
    """Load the authors' serialized frame from a third-party pickle.

    Trust gate: unpickling executes arbitrary code from the file it reads,
    so a pickle this library did not write is refused unless the caller
    opts in via ``allow_third_party_pickle=True`` (CLI flag
    ``--allow-third-party-pickle``).  When granted, emits a
    :class:`RuntimeWarning`.
    """
    origin = str(pickle_path)
    if not allow_third_party_pickle:
        raise ValueError(
            f"{origin}: pickle loading executes arbitrary code from the "
            "file and this library does not trust third-party pickles by "
            "default; pass allow_third_party_pickle=True "
            "(CLI: --allow-third-party-pickle) only for a pickle whose "
            "source you trust"
        )
    warnings.warn(
        f"loading {origin} via pickle executes arbitrary code from the "
        "file; allow_third_party_pickle=True was set, so only proceed for "
        "a pickle whose source you trust",
        RuntimeWarning,
        stacklevel=2,
    )
    with open(pickle_path, "rb") as f:
        return pickle.load(f)


def convert(
    pickle_path: str | Path,
    out_dir: str | Path,
    max_rows: int | None = None,
    *,
    allow_third_party_pickle: bool = False,
) -> TrajectoryDataset:
    data = load_pickle_frame(
        pickle_path, allow_third_party_pickle=allow_third_party_pickle
    )
    rows = rows_to_trajs(frame_to_polars(data))
    if max_rows is not None:
        rows = rows[:max_rows]
    ds = TrajectoryDataset.init_from_seqs(rows)
    ds.save(out_dir)
    return ds


def convert_worldtrace_pickle(
    src_dir: str | Path,
    dst_dir: str | Path,
    max_rows: int | None = None,
    *,
    allow_third_party_pickle: bool = False,
) -> None:
    """Product entry point: convert a worldtrace pickle to a persisted L2 dataset.

    ``src_dir`` is the authors' pickle path, ``dst_dir`` the output folder
    (same arguments the benchmark CLI passes through).  The pickle read is
    gated by :func:`load_pickle_frame` (trust opt-in required; see there).
    Thin delegation to :func:`convert` so the conversion logic stays in
    exactly one place.
    """
    convert(
        src_dir,
        dst_dir,
        max_rows=max_rows,
        allow_third_party_pickle=allow_third_party_pickle,
    )
