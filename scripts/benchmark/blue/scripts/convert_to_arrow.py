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

"""BLUE authors' traj.parquet -> L2 TrajectoryDataset (Arrow core+feature dual tables).

Column conventions are bit-for-bit aligned with the authors' artifacts:
gps_seq [lon, lat] -> seq; time_seq epoch seconds -> ts_seq; user_id ->
entity_id; traj_id / call_type -> feature_table columns (the retrieval trio
has no call_type; the label side fills -1 via BlueFeatureStore).

Streaming conversion (iter_batches -> init_from_seqs generator) keeps peak
memory bounded on the 1.58M-row regen corpus (G4 lesson: to_pylist over the
whole table OOMs).

Usage: uv run --no-sync python scripts/benchmark/blue/scripts/convert_to_arrow.py \
        <data_dir>
"""

from pathlib import Path

import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq
from trajdl import CoordinateSystem, trajdl_rust
from trajdl.datasets import TrajectoryDataset

BASE_PARQUET = "traj.parquet"
SIM_PARQUETS = ("database_traj.parquet", "query_sim_traj.parquet", "query_traj.parquet")


def convert_parquet(
    parquet_path: str | Path,
    out_dir: str | Path,
    with_labels: bool = True,
    max_rows: int | None = None,
) -> TrajectoryDataset:
    """Convert a single parquet to an L2 TrajectoryDataset and persist it to disk (idempotence is the caller's responsibility).

    max_rows is the smoke knob (USE_SMALL_DATASET): only the first max_rows
    trajectories are converted.
    """
    parquet_path, out_dir = Path(parquet_path), Path(out_dir)
    pf = pq.ParquetFile(parquet_path)
    names = pf.schema_arrow.names
    columns = ["user_id", "gps_seq", "time_seq"]
    if "traj_id" in names:
        columns.append("traj_id")
    if with_labels and "call_type" in names:
        columns.append("call_type")

    traj_ids: list = []
    call_types: list = []

    def gen():
        for batch in pf.iter_batches(batch_size=4096, columns=columns):
            if max_rows is not None and len(traj_ids) >= max_rows:
                break
            gps_rows = batch.column("gps_seq").to_pylist()
            ts_rows = batch.column("time_seq").to_pylist()
            uid_rows = batch.column("user_id").to_pylist()
            tid_rows = (
                batch.column("traj_id").to_pylist()
                if "traj_id" in columns
                else [None] * len(gps_rows)
            )
            ct_rows = (
                batch.column("call_type").to_pylist()
                if "call_type" in columns
                else [None] * len(gps_rows)
            )
            for uid, gps, ts, tid, ct in zip(
                uid_rows, gps_rows, ts_rows, tid_rows, ct_rows
            ):
                if max_rows is not None and len(traj_ids) >= max_rows:
                    break
                traj_ids.append(tid if tid is not None else len(traj_ids))
                call_types.append(-1 if ct is None else ct)
                t = trajdl_rust.Trajectory.from_list(
                    gps, coord_system=CoordinateSystem.Wgs84, entity_id=str(uid)
                )
                t.ts_seq = list(ts)
                t.start_ts = ts[0]
                yield t

    ds = TrajectoryDataset.init_from_seqs(gen())

    feature_cols = {}
    if traj_ids and traj_ids[0] is not None:
        feature_cols["traj_id"] = np.asarray(traj_ids, dtype=np.int64)
    if call_types and call_types[0] != -1:
        feature_cols["call_type"] = np.asarray(call_types, dtype=np.int64)
    if feature_cols:
        ds = ds.with_feature_table(pa.table(feature_cols))

    ds.save(out_dir)
    return ds


def convert_data_dir(data_dir: str | Path, max_rows: int | None = None) -> None:
    """traj.parquet + the retrieval trio under data_dir -> <stem>_arrow/ L2 directories (idempotent)."""
    data_dir = Path(data_dir)
    jobs = [(data_dir / BASE_PARQUET, data_dir / "traj_arrow", True)]
    jobs += [
        (data_dir / p, data_dir / (Path(p).stem + "_arrow"), False)
        for p in SIM_PARQUETS
    ]
    for src, dst, with_labels in jobs:
        if dst.exists():
            print(f"=== [blue] skip existing {dst.name} ===", flush=True)
            continue
        print(f"=== [blue] converting {src.name} -> {dst.name} ===", flush=True)
        ds = convert_parquet(src, dst, with_labels=with_labels, max_rows=max_rows)
        print(f"    {len(ds)} trajectories", flush=True)


def main() -> None:
    import argparse

    parser = argparse.ArgumentParser(description="BLUE parquet -> L2 converter")
    parser.add_argument("data_dir")
    parser.add_argument(
        "--max-rows",
        type=int,
        default=None,
        help="cap number of trajectories (USE_SMALL_DATASET smoke)",
    )
    args = parser.parse_args()
    # 直连 CLI 边界的 fail-fast：stage_lib small_dataset_args 包装件
    # 正整数守卫只挡 run.sh 链路，绕过该包装件直连本 CLI 时负数经 argparse int 后在生成器
    # 比较（len >= -N 恒 False）中静默变成全量、0 产出空数据集——本 knob 只定义正
    # 整数，CLI 边界与包装件同判据收口。超长正整数（>int64）不做长度预检：原样放行给
    # python 消费方（既有契约，py_tests/benchmark/test_stage_lib.py 钉死）。
    if args.max_rows is not None and args.max_rows < 1:
        parser.error(
            f"--max-rows must be a positive integer, got {args.max_rows} "
            "(negative silently converts the full corpus, 0 yields an empty dataset)"
        )
    convert_data_dir(args.data_dir, max_rows=args.max_rows)


if __name__ == "__main__":
    main()
