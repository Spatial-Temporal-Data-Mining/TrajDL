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

"""Shared open-city split writers for the evaluation task tests.

House convention:
helpers used by more than one test module live in a plain-named shared
module — cross-module underscore imports of another test module's helpers
are a violation.  Used by ``test_open_city_downstream`` and
``test_open_city_evaluate``.
"""

from pathlib import Path

import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq
from trajdl import CoordinateSystem, LocSeq, Trajectory
from trajdl.datasets import LocSeqDataset, TrajectoryDataset


def write_feature_table(split_dir: Path, drivers, minutes):
    rows = [
        {
            "driver": int(d),
            "travel_time_minutes": float(m),
            "dest_road": -1,
            "dest_lng": 0.0,
            "dest_lat": 0.0,
            "trip_length_km": float("nan"),
        }
        for d, m in zip(drivers, minutes)
    ]
    pq.write_table(pa.Table.from_pylist(rows), split_dir / "feature_table.parquet")


def write_token_split(split_dir: Path, token_seqs):
    locseqs = [
        LocSeq.from_list(seq=list(tokens), ts_seq=list(range(len(tokens))))
        for tokens in token_seqs
    ]
    LocSeqDataset.init_from_seqs(locseqs).save(str(split_dir / "locseq.parquet"))


def write_traj_split(split_dir: Path, coord_lists):
    trajs = []
    for i, pts in enumerate(coord_lists):
        arr = np.asarray(pts, dtype=np.float64)
        traj = Trajectory.from_numpy(arr, CoordinateSystem.Wgs84, entity_id=str(i))
        traj.start_ts = 0
        traj.ts_seq = list(range(len(arr)))
        trajs.append(traj)
    TrajectoryDataset.init_from_seqs(trajs).save(str(split_dir / "trajectory.parquet"))
