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

import argparse
import math
import os
from pathlib import Path

import polars as pl
import pyarrow as pa
from tqdm import tqdm
from trajdl import LocSeq
from trajdl.datasets import LocSeqDataset
from trajdl.datasets.open_source import GowallaDataset
from trajdl.tokenizers import LocSeqTokenizer
from trajdl.tokenizers.bucketizers import Bucketizer


def build_detail_df(checkins: pl.DataFrame) -> pl.DataFrame:
    """Order one user's check-ins in time and add per-day delta features.

    ``checkins`` is the raw Gowalla check-in table (user_id, check_in_time,
    lat, lng, loc_id). Returns the same rows plus the ``ds`` day column and
    the ``ts_delta`` / ``dis_delta`` columns; row order of the result is fully
    determined by the data, not by the order rows arrived in.
    """
    return (
        checkins
        # Sort order must be fully specified: a user can check in twice within
        # the same second, and sorting by (user_id, check_in_time) alone leaves
        # those rows in an order the sort engine makes no promise about (it
        # was observed to flip with the thread-count setting). Breaking those
        # ties with loc_id makes the sort key unique, so the row order is the
        # same on every run.
        .sort(["user_id", "check_in_time", "loc_id"])
        .with_columns(ds=pl.col("check_in_time").dt.strftime("%Y%m%d"))
        # Number each day's check-ins in exactly the order just pinned,
        # instead of trusting whichever order the grouping step visits rows.
        .with_columns(
            tmp_id=pl.int_range(pl.len()).over(
                "user_id", "ds", order_by=["check_in_time", "loc_id"]
            )
        )
        .with_columns(
            ts_delta=(
                pl.col("check_in_time") - pl.col("check_in_time").shift(1)
            ).dt.total_seconds()
        )
        .with_columns(
            ts_delta=pl.when(pl.col("tmp_id") == 0)
            .then(pl.lit(0))
            .otherwise(pl.col("ts_delta"))
        )
        .with_columns(
            lat1=pl.col("lat") * math.pi / 180, lng1=pl.col("lng") * math.pi / 180
        )
        .with_columns(lat2=pl.col("lat1").shift(1), lng2=pl.col("lng1").shift(1))
        .with_columns(
            dlat=(pl.col("lat2") - pl.col("lat1")),
            dlng=(pl.col("lng2") - pl.col("lng1")),
        )
        .with_columns(
            a=((pl.col("dlat") / 2).sin() ** 2)
            + pl.col("lat1").cos()
            * pl.col("lat2").cos()
            * ((pl.col("dlng") / 2).sin() ** 2)
        )
        .with_columns(dis_delta=2 * (pl.col("a") ** 0.5).arcsin() * 6371)
        .with_columns(
            dis_delta=pl.when(pl.col("tmp_id") == 0)
            .then(pl.lit(0))
            .otherwise(pl.col("dis_delta"))
        )
        .drop("lat1", "lat2", "lng1", "lng2", "dlat", "dlng", "a", "tmp_id")
    )


def build_sessions(detail_df: pl.DataFrame) -> pl.DataFrame:
    """Cut per-day check-in rows into sessions (sequences) of length 4-10.

    Returns one row per (user, day) with the location sequence, the aligned
    delta sequences and the session start timestamp.
    """
    return (
        detail_df.group_by("user_id", "ds")
        .agg(
            pl.len().alias("seq_len"),
            # The three sequences below are ordered independently, so their
            # ordering key must pin every row: with same-second check-ins,
            # sorting only by check_in_time leaves ties that the engine may
            # break differently for each column, which would misalign the
            # sequences against each other. Adding loc_id makes the ordering
            # key unique and identical across all three columns.
            pl.col("loc_id").sort_by(["check_in_time", "loc_id"]).alias("loc_seq"),
            pl.col("ts_delta").sort_by(["check_in_time", "loc_id"]).alias("ts_delta"),
            pl.col("dis_delta").sort_by(["check_in_time", "loc_id"]).alias("dis_delta"),
            (pl.col("check_in_time").min().dt.timestamp() / 1e6).alias("start_ts"),
        )
        .filter(pl.col("seq_len") > 3)
        .filter(pl.col("seq_len") <= 10)
        .select("user_id", "loc_seq", "ts_delta", "dis_delta", "start_ts")
    )


def split_sessions(
    sessions: pl.DataFrame,
) -> tuple[pl.DataFrame, pl.DataFrame, pl.DataFrame]:
    """Split each user's sessions 6:2:2 into train, validation and test sets.

    Splits on start_ts chronologically per user and returns the three frames.
    Their row order is fully determined by the data, so re-running this
    preparation writes byte-identical data files every time.
    """
    # 统计每个用户的session数
    num_sessions = (
        sessions.group_by("user_id").agg(pl.len().alias("num_sessions"))
        # .filter(pl.col("num_sessions") <= 10)
    )

    # A join's output row order is not something polars guarantees, so say
    # explicitly that the left side's order is the one to keep.
    tmp_df = sessions.join(
        num_sessions,
        on=["user_id"],
        how="inner",
        maintain_order="left",
    )

    # 对每个用户，按start_ts切分，训练集、验证集、测试集6:2:2
    # Note: (user_id, start_ts) is unique by construction — a session covers
    # one calendar day, so two sessions of the same user cannot share a start
    # time — hence this sort has no ties and its output order is fully
    # determined without any extra ordering parameter.
    tmp_df = (
        tmp_df.sort(["user_id", "start_ts"]).with_columns(
            tmp_id=pl.int_range(pl.len()).over("user_id", order_by="start_ts")
        )
        # The row order leaving here is the row order written to the output
        # files, and this join is the last step that could reshuffle it:
        # pin it to the left side's (sorted) order explicitly.
        .join(
            tmp_df.group_by("user_id").agg(pl.len().alias("num_sessions")),
            how="left",
            on=["user_id"],
            maintain_order="left",
        )
    )

    train_df = tmp_df.filter(pl.col("tmp_id") <= pl.col("num_sessions") * 0.6).select(
        "user_id", "loc_seq", "ts_delta", "dis_delta", "start_ts"
    )
    val_df = tmp_df.filter(
        (pl.col("tmp_id") > pl.col("num_sessions") * 0.6)
        & (pl.col("tmp_id") <= pl.col("num_sessions") * 0.8)
    ).select("user_id", "loc_seq", "ts_delta", "dis_delta", "start_ts")
    test_df = tmp_df.filter(pl.col("tmp_id") > pl.col("num_sessions") * 0.8).select(
        "user_id", "loc_seq", "ts_delta", "dis_delta", "start_ts"
    )
    return train_df, val_df, test_df


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--output_folder",
        type=Path,
        default=Path("output") / "gowalla",
        help="storage directory",
    )
    args = parser.parse_args()

    output_folder = args.output_folder
    os.makedirs(output_folder, exist_ok=True)

    # 读取gowalla数据集，按日期切分
    # 计算任意两点之间的时间差和位移差，每日第一个点的时间差和位移差设定为0
    detail_df = build_detail_df(GowallaDataset().load(return_as="pl"))

    # 按日进行序列切分，并且只保留序列长度大于3小于等于10的序列，这些序列称为session
    sessions = build_sessions(detail_df)

    train_df, val_df, test_df = split_sessions(sessions)

    tsd_stats = train_df.select(ts_delta=pl.col("ts_delta").explode()).select(
        ts_delta_max=pl.col("ts_delta").max(), ts_delta_min=pl.col("ts_delta").min()
    )
    disd_stats = train_df.select(dis_delta=pl.col("dis_delta").explode()).select(
        dis_delta_max=pl.col("dis_delta").max(), dis_delta_min=pl.col("dis_delta").min()
    )
    ts_delta_lower, ts_delta_upper = math.floor(
        tsd_stats["ts_delta_min"][0]
    ), math.ceil(tsd_stats["ts_delta_max"][0])
    dis_delta_lower, dis_delta_upper = math.floor(
        disd_stats["dis_delta_min"][0]
    ), math.ceil(disd_stats["dis_delta_max"][0])

    def generate_locseqs_and_features(df: pl.DataFrame):
        locseqs = []
        ts_deltas = []
        dis_deltas = []
        for user_id, loc_seq, ts_delta, dis_delta, start_ts in tqdm(
            df.iter_rows(), total=df.height
        ):
            # Skip if loc_seq is None or empty
            if loc_seq is None or len(loc_seq) == 0:
                continue
            # Filter out None values in loc_seq
            loc_seq = [x for x in loc_seq if x is not None]
            if len(loc_seq) == 0:
                continue
            locseqs.append(
                LocSeq.from_list(
                    seq=loc_seq,
                    entity_id=user_id,
                )
            )
            ts_deltas.append(ts_delta)
            dis_deltas.append(dis_delta)
        return locseqs, pa.table(
            {
                "ts_delta": ts_deltas,
                "dis_delta": dis_deltas,
            }
        )

    train_locseqs, train_features = generate_locseqs_and_features(train_df)
    val_locseqs, val_features = generate_locseqs_and_features(val_df)
    test_locseqs, test_features = generate_locseqs_and_features(test_df)

    # USE_SMALL_DATASET: 限制数据集规模用于本地快速测试
    small_n_str = os.environ.get("USE_SMALL_DATASET")
    if small_n_str is not None:
        small_n = int(small_n_str)
        train_locseqs = train_locseqs[:small_n]
        train_features = train_features.slice(0, small_n)
        val_locseqs = val_locseqs[:small_n]
        val_features = val_features.slice(0, small_n)
        test_locseqs = test_locseqs[:small_n]
        test_features = test_features.slice(0, small_n)

    train_ds = LocSeqDataset.init_from_seqs(train_locseqs)
    train_ds.set_feature_table(train_features)
    train_ds.save(output_folder / "train_ds")

    val_ds = LocSeqDataset.init_from_seqs(val_locseqs)
    val_ds.set_feature_table(val_features)
    val_ds.save(output_folder / "val_ds")

    test_ds = LocSeqDataset.init_from_seqs(test_locseqs)
    test_ds.set_feature_table(test_features)
    test_ds.save(output_folder / "test_ds")

    LocSeqTokenizer.fit(splits=[train_locseqs]).save_pretrained(
        output_folder / "tokenizer.json"
    )
    Bucketizer(
        lower_bound=ts_delta_lower, upper_bound=ts_delta_upper, num_buckets=10
    ).save(output_folder / "ts_bucketizer.json")
    Bucketizer(
        lower_bound=dis_delta_lower, upper_bound=dis_delta_upper, num_buckets=10
    ).save(output_folder / "loc_bucketizer.json")
