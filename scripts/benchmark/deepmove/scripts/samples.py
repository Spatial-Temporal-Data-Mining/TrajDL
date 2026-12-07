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

"""DeepMove benchmark preprocessing.

Protocol = the authors' `sparse_traces.py` (WWW'18 DeepMove) basis, with
parameters taken from the ``parameters`` recorded in the authors' released
``foursquare.pk`` ( ground truth, stricter than the class defaults):

- Filtering: user has > 10 raw trajectories; POI global visits > 10 **or**
  this user's visits > 1; user keeps >= 5 valid sessions
- Sessions: after sorting check-ins by time, a gap > 72h or a current session
  > 10 records starts a new session; check-ins with a gap <= 10min are
  **dropped** (the authors' else: pass semantics); sessions >= 5 records are kept
- Split: **per-user session-order prefix 80/20** (no val; the authors pick the
  best epoch by test acc)
- Time features: tim48 = weekday hour / weekend hour+24 (48-dim), derived
  from local time

Data branches:

- ``foursquare_nyc`` (hub): raw TSMC2014 NYC -> the protocol above.
  local_time = utc_time + tz_offset_min (the hub layer stores the raw string;
  interpreting it is algorithm-layer semantics). The paper's evaluation data =
  TSMC2014 NYC, the same source as this branch.

The L3 author-released-data branch (the authors' released ``foursquare.pk``,
886 users / 10,497 locs, sessions/splits taken as is) is NOT a branch of this
script: it is a one-shot conversion boundary in ``convert.py`` (sha256-pinned
release + explicit trust flag) emitting the same open artifacts as here, so
this pipeline reads zero pickle.

Artifacts: ``train_ds`` / ``test_ds`` (LocSeqDataset, ``ts_seq`` encodes the
tim48 index) + one ``*_meta.parquet`` per split (row-aligned ``user_id``
column -- DeepMove's long-history semantics needs per-user session
membership, which LocSeqDataset itself does not carry).

``ts_seq`` encoding: ``position * 100 + tim48`` (``LocSeq`` requires
monotonically increasing values, while tim48 wraps around across days); the
DataModule side recovers ``tim48 = ts % 100``. The DeepMove model only
consumes tim48 (a 48-dim time-vocabulary id) and needs no real timestamps.
"""

import argparse
import os
from pathlib import Path

import numpy as np
import pandas as pd
import polars as pl
import pyarrow as pa
import pyarrow.parquet as pq
from trajdl import LocSeq
from trajdl.datasets import LocSeqDataset
from trajdl.datasets.open_source.conf import FoursquareNYCDataset
from trajdl.datasets.open_source.foursquare import UTC_FORMAT
from trajdl.tokenizers.locseq import LocSeqTokenizer

# 作者 released foursquare.pk 的 parameters（协议 ground truth）
TRACE_MIN = 10
GLOBAL_VISIT = 10
HOUR_GAP = 72
MIN_GAP = 10
SESSION_MAX = 10
SESSION_MIN = 5
SESSIONS_MIN = 5
TRAIN_SPLIT = 0.8


def tim48(local_time: pd.Timestamp) -> int:
    # 作者 tid_list_48：工作日（Mon-Fri）= hour，周末 = hour + 24
    return int(local_time.hour + (24 if local_time.weekday() >= 5 else 0))


def build_user_sessions(rows: pd.DataFrame, global_popular: set) -> list:
    """The session chain of the authors' filter_users_by_length (single user, time-ascending input).

    Returns a list of [(loc_id, tim48), ...] lists; returns [] when the
    minimum session count is not met.
    """
    counts = rows["poi_id"].value_counts()
    topk1 = set(counts[counts > 1].index)

    sessions = []
    current = []
    last_tid = None
    for poi, tmd in zip(rows["poi_id"], rows["local_time"]):
        tid = tmd.timestamp()
        if poi not in global_popular and poi not in topk1:
            continue
        if last_tid is None:
            current = [(poi, tim48(tmd))]
        elif (tid - last_tid) / 3600 > HOUR_GAP or len(current) > SESSION_MAX:
            sessions.append(current)
            current = [(poi, tim48(tmd))]
        elif (tid - last_tid) / 60 > MIN_GAP:
            current.append((poi, tim48(tmd)))
        else:
            pass  # ≤10min：丢弃（作者 else: pass）
        last_tid = tid
    if current:
        sessions.append(current)

    sessions = [s for s in sessions if len(s) >= SESSION_MIN]
    return sessions if len(sessions) >= SESSIONS_MIN else []


def emit_locseqdataset(sessions_by_split: dict, output_folder: Path) -> None:
    """Persist a LocSeqDataset per split plus the row-aligned user_id meta.

    ``ts_seq`` encodes the tim48 index (``position * 100 + tim48``; see the
    module docstring).

    The meta is written as "serialize in memory + direct plain-file write +
    fsync" rather than ``DataFrame.to_parquet``: on FUSE-type network mounts pandas'
    write stream truncates files to 0 bytes (observed in an early cloud smoke run);
    the direct byte write follows the same pattern as meta.json and is reliable.
    """
    for name, records in sessions_by_split.items():
        seqs = [
            LocSeq.from_list(
                seq=[str(p[0]) for p in session],
                ts_seq=[i * 100 + int(p[1]) for i, p in enumerate(session)],
            )
            for session in records["sessions"]
        ]
        LocSeqDataset.init_from_seqs(seqs).save(str(output_folder / name))
        print(f"{name}: {len(seqs)}")
        meta_table = pa.table({"user_id": list(records["user_ids"])})
        sink = pa.BufferOutputStream()
        pq.write_table(meta_table, sink)
        meta_path = output_folder / f"{name}_meta.parquet"
        with open(meta_path, "wb") as f:
            f.write(sink.getvalue().to_pybytes())
            f.flush()
            os.fsync(f.fileno())


def fit_tokenizer(train_recs: list, test_recs: list, output_folder: Path) -> None:
    # 作者 vid_list 覆盖 train+test 全部地点（min_count=0 同义）
    tokenizer = LocSeqTokenizer.fit(
        splits=[
            [[str(p[0]) for p in session] for session in recs["sessions"]]
            for recs in (train_recs, test_recs)
        ],
        min_count=0,
    )
    print(f"tokenizer vocab size: {len(tokenizer)}")
    tokenizer.save_pretrained(str(output_folder / "tokenizer.json"))


def split_user_sessions(
    sessions: list,
) -> tuple:
    """Per-user session-order prefix 80/20 (the authors' prepare_neural_data)."""
    split_id = int(np.floor(TRAIN_SPLIT * len(sessions)))
    return sessions[:split_id], sessions[split_id:]


def preprocess_foursquare_nyc(output_folder: Path) -> None:
    raw = FoursquareNYCDataset().load(return_as="pl")
    print(f"raw records: {raw.height}")

    df = raw.with_columns(
        (
            pl.col("utc_time").str.to_datetime(format=UTC_FORMAT, strict=False)
            + pl.duration(minutes=pl.col("tz_offset_min"))
        ).alias("local_time")
    ).drop_nulls("local_time")

    small_n = os.environ.get("USE_SMALL_DATASET")
    if small_n:
        users = df["user_id"].unique().sort()[: int(small_n)]
        df = df.filter(pl.col("user_id").is_in(list(users)))
        print(f"USE_SMALL_DATASET={small_n}: {len(users)} users")

    # 作者输入文件按用户内时间有序；hub 层显式排序等价化
    df = df.sort(["user_id", "local_time"])

    global_popular = set(
        df["poi_id"].value_counts().filter(pl.col("count") > GLOBAL_VISIT)["poi_id"]
    )

    train_records = {"sessions": [], "user_ids": []}
    test_records = {"sessions": [], "user_ids": []}
    for user_id, g in df.group_by("user_id", maintain_order=True):
        # polars 单键 group_by 迭代 yield 1-元组 (key,)；meta parquet 需标量
        user_id = user_id[0]
        rows = g.to_pandas()
        if len(rows) <= TRACE_MIN:
            continue
        sessions = build_user_sessions(rows, global_popular)
        if not sessions:
            continue
        train_sessions, test_sessions = split_user_sessions(sessions)
        if train_sessions and test_sessions:
            train_records["sessions"].extend(train_sessions)
            train_records["user_ids"].extend([user_id] * len(train_sessions))
            test_records["sessions"].extend(test_sessions)
            test_records["user_ids"].extend([user_id] * len(test_sessions))

    print(
        f"users kept: {len(set(train_records['user_ids']))}, "
        f"train sessions: {len(train_records['sessions'])}, "
        f"test sessions: {len(test_records['sessions'])}"
    )
    emit_locseqdataset(
        {"train_ds": train_records, "test_ds": test_records}, output_folder
    )
    fit_tokenizer(train_records, test_records, output_folder)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--dataset",
        choices=["foursquare_nyc"],
        default=os.environ.get("DATASET", "foursquare_nyc"),
    )
    parser.add_argument("--output_folder", type=Path, default=Path("output/deepmove"))
    args = parser.parse_args()

    os.makedirs(args.output_folder, exist_ok=True)
    preprocess_foursquare_nyc(args.output_folder)


if __name__ == "__main__":
    main()
