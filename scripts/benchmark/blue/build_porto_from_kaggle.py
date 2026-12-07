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

"""BLUE Porto traj.parquet regeneration: reconstruct the authors' artifacts from the raw Kaggle train.csv.

Processing chain (authors' config/porto.yaml rules + filtering-probe evidence):
    1. drop MISSING_DATA=True / empty POLYLINE (probe: missing rate 0 among attributed rows)
    2. gps = round(POLYLINE, 5)
    3. hard MBR filter: a trajectory whose first point is outside is dropped whole;
       for later points, the first exit truncates the trajectory
       (MBR = -8.69/41.13/-8.55/41.19, the authors' config/porto.yaml)
    4. deduplicate consecutive repeated points
    5. filter: point count >= 10 after dedup and path length
       (pyproj WGS84 per-segment sum) >= 1000 m
       (probe: 0 attributed rows with path<1000m, 27 attributed rows with
        straight<1000m but path>=1km -> the authors use path length rather
        than straight-line displacement; the min of 1032m matches the 1000m threshold)
    6. truncate to 256 points
    7. time_seq = TIMESTAMP + 28800 + 15*i (UTC+8, 15s sampling)
    8. call_type A/B/C -> 0/1/2 (probe confirmed single values 4201/9771/4730)
    9. user_id = factorize(TAXI_ID) (probe: 0 conflicts; the model does not consume this column)
   10. traj_id renumbered densely 1..N; split 0.6/0.2/0.2 (fixed seed, replacing
       the authors' unseeded np.random.permutation -- the authors' index.npy is
       unusable because the Kaggle snapshot differs by ~5% of the rows; G2/G4
       uniformly use this script's fixed-seed re-split)

Output (same schema as the authors' artifacts):
    traj.parquet / train_index.npy / eval_index.npy / test_index.npy
    build_report.json (per-filtering-stage counts + comparison against the authors' 1,133,593)
"""

import argparse
import json
import os
from collections import OrderedDict

import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq
from pyproj import Geod

MBR = (-8.69, 41.13, -8.55, 41.19)
MIN_PTS = 10
MIN_PATH_M = 1000.0
MAX_PTS = 256
TIME_OFFSET = 28800
SAMPLE_STEP = 15
CALL_MAP = OrderedDict([("A", 0), ("B", 1), ("C", 2)])
SPLIT_SEED = 2026
geod = Geod(ellps="WGS84")


def transform(p: np.ndarray):
    """round5 -> MBR truncation -> consecutive dedup; a None return means the first point is outside the boundary."""
    g = np.round(p, 5)
    inb = (
        (g[:, 0] >= MBR[0])
        & (g[:, 0] <= MBR[2])
        & (g[:, 1] >= MBR[1])
        & (g[:, 1] <= MBR[3])
    )
    if not inb[0]:
        return None
    out_idx = np.where(~inb)[0]
    if len(out_idx):
        g = g[: out_idx[0]]
    if len(g) > 1:
        keep = np.concatenate([[True], np.any(g[1:] != g[:-1], axis=1)])
        g = g[keep]
    return g


def path_len_m(p: np.ndarray) -> float:
    if len(p) < 2:
        return 0.0
    lon, lat = p[:, 0], p[:, 1]
    _, _, seg = geod.inv(lon[:-1], lat[:-1], lon[1:], lat[1:])
    return float(seg.sum())


def load_raw(path: str):
    if path.endswith(".parquet"):
        t = pq.ParquetFile(path).read(
            columns=["CALL_TYPE", "TAXI_ID", "TIMESTAMP", "MISSING_DATA", "POLYLINE"]
        )
        call = t.column("CALL_TYPE").to_numpy(zero_copy_only=False)
        taxi = t.column("TAXI_ID").to_numpy(zero_copy_only=False)
        ts = t.column("TIMESTAMP").to_numpy(zero_copy_only=False)
        missing = t.column("MISSING_DATA").to_numpy(zero_copy_only=False)
        poly = t.column("POLYLINE")
        n = len(ts)
        for i in range(n):
            yield call[i], int(taxi[i]), int(ts[i]), bool(missing[i]), np.asarray(
                poly[i].as_py(), dtype=np.float64
            )
    elif path.endswith(".csv"):
        import pandas as pd

        df = pd.read_csv(
            path,
            usecols=["CALL_TYPE", "TAXI_ID", "TIMESTAMP", "MISSING_DATA", "POLYLINE"],
        )
        for call, taxi, ts, missing, pl in df.itertuples(index=False):
            pts = (
                np.fromstring(pl.strip("[]"), sep=";").reshape(-1, 2)
                if pl
                else np.zeros((0, 2))
            )
            yield call, int(taxi), int(ts), bool(missing), pts
    else:
        raise ValueError(f"unsupported raw format: {path}")


def build_arrow_table(rows):
    n = len(rows)
    point_counts = np.array([len(r["gps"]) for r in rows], dtype=np.int64)
    outer_off = pa.array(
        np.concatenate([[0], np.cumsum(point_counts)]), type=pa.int32()
    )
    flat_gps = np.concatenate([r["gps"] for r in rows], axis=0).ravel()
    flat_ts = np.concatenate([r["time"] for r in rows])
    inner_off = pa.array(
        np.arange(2 * int(point_counts.sum()) + 1, step=2), type=pa.int32()
    )
    inner = pa.ListArray.from_arrays(inner_off, pa.array(flat_gps, type=pa.float64()))
    gps_seq = pa.ListArray.from_arrays(outer_off, inner)
    time_seq = pa.ListArray.from_arrays(outer_off, pa.array(flat_ts, type=pa.int64()))
    schema = pa.schema(
        [
            ("traj_id", pa.int64()),
            ("user_id", pa.int64()),
            ("call_type", pa.int64()),
            ("gps_seq", pa.list_(pa.list_(pa.float64()))),
            ("time_seq", pa.list_(pa.int64())),
            ("traj_len", pa.int64()),
        ]
    )
    return pa.Table.from_arrays(
        [
            pa.array(np.arange(1, n + 1, dtype=np.int64)),
            pa.array(np.array([r["user_id"] for r in rows], dtype=np.int64)),
            pa.array(np.array([r["call_type"] for r in rows], dtype=np.int64)),
            gps_seq,
            time_seq,
            pa.array(point_counts),
        ],
        schema=schema,
    )


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument(
        "--raw",
        required=True,
        help="Kaggle Porto raw data (train.csv or the TrajDL-cached trips.parquet)",
    )
    ap.add_argument(
        "--out",
        required=True,
        help="output directory (traj.parquet + index.npy + report)",
    )
    ap.add_argument(
        "--seed", type=int, default=SPLIT_SEED, help="seed for the re-split"
    )
    args = ap.parse_args()
    os.makedirs(args.out, exist_ok=True)

    cnt = dict(input=0, missing=0, empty=0, mbr_start=0, short=0, dist=0, kept=0)
    rows = []
    for call, taxi, ts, missing, p in load_raw(args.raw):
        cnt["input"] += 1
        if missing:
            cnt["missing"] += 1
            continue
        if len(p) == 0:
            cnt["empty"] += 1
            continue
        g = transform(p)
        if g is None:
            cnt["mbr_start"] += 1
            continue
        if len(g) < MIN_PTS:
            cnt["short"] += 1
            continue
        if path_len_m(g) < MIN_PATH_M:
            cnt["dist"] += 1
            continue
        g = g[:MAX_PTS]
        rows.append(
            {
                "gps": g,
                "time": ts
                + TIME_OFFSET
                + SAMPLE_STEP * np.arange(len(g), dtype=np.int64),
                "call_type": CALL_MAP[call],
                "taxi": taxi,
            }
        )
        cnt["kept"] += 1

    taxi_seen, user_ids = {}, []
    for r in rows:
        t = r.pop("taxi")
        if t not in taxi_seen:
            taxi_seen[t] = len(taxi_seen)
        user_ids.append(taxi_seen[t])
    for r, uid in zip(rows, user_ids):
        r["user_id"] = uid

    table = build_arrow_table(rows)
    pq.write_table(table, os.path.join(args.out, "traj.parquet"))

    n = len(rows)
    perm = np.random.RandomState(args.seed).permutation(n)
    n_train, n_eval = int(0.6 * n), int(0.8 * n)
    splits = {
        "train": perm[:n_train],
        "eval": perm[n_train:n_eval],
        "test": perm[n_eval:],
    }
    for name, idx in splits.items():
        np.save(os.path.join(args.out, f"{name}_index.npy"), idx)

    report = dict(
        raw=args.raw,
        out=args.out,
        split_seed=args.seed,
        stages=cnt,
        author_total=1133593,
        kept=cnt["kept"],
        ratio_vs_author=round(cnt["kept"] / 1133593, 4),
        distinct_user=len(taxi_seen),
        split_sizes={k: int(len(v)) for k, v in splits.items()},
    )
    with open(os.path.join(args.out, "build_report.json"), "w") as f:
        json.dump(report, f, indent=2, ensure_ascii=False)
    print(json.dumps(report, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
