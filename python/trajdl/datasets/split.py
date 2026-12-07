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

"""Check-in dataframe -> day-level LocSeq splitting tool (formerly scripts/benchmark/_common/locseq_split, packaged to remove the py_tests/scripts sys.path hack)."""

import logging
from typing import Iterable, List, Optional, Sequence, Tuple

import polars as pl

logger = logging.getLogger(__name__)


def split_locseq_by_day(
    df: pl.DataFrame,
    val_ratio: float = 0.1,
    test_ratio: float = 0.1,
    min_locs_per_day: int = 3,
    min_days_per_user: int = 100,
) -> Tuple[pl.DataFrame, pl.DataFrame, pl.DataFrame]:
    """
    Split check-in records into day-level location sequences and partition
    them temporally per user into train / val / test.

    Parameters
    ----------
    df : pl.DataFrame
        Check-in records with columns ``user_id`` (str), ``check_in_time``
        (Datetime) and ``loc_id`` (str).
    val_ratio : float, optional
    test_ratio : float, optional
    min_locs_per_day : int, optional
        Days with fewer locations than this are dropped.
    min_days_per_user : int, optional
        Users with fewer valid days than this are dropped.

    Returns
    -------
    Tuple[pl.DataFrame, pl.DataFrame, pl.DataFrame]
        Train / val / test frames, each with ``loc_seq`` and ``ts_seq``
        list columns (``ts_seq`` in seconds).
    """
    train_ratio = 1 - val_ratio - test_ratio
    train_val_ratio = 1 - test_ratio

    # 按天切分，每个用户在一天的轨迹至少覆盖 min_locs_per_day 个位置
    result_df = (
        df.with_columns(pl.col("check_in_time").dt.strftime("%Y%m%d").alias("ds"))
        .with_columns((pl.col("check_in_time").dt.timestamp() // 1000000).alias("ts"))
        .group_by("user_id", "ds")
        .agg(
            pl.col("loc_id").sort_by(pl.col("check_in_time")),
            pl.col("ts").sort_by(pl.col("check_in_time")),
        )
        .filter(pl.col("loc_id").list.len() >= min_locs_per_day)
        # 将每个用户的日期从小到大排序，前中后分别作为训练、验证、测试集
        .with_columns(pl.col("ds").count().over("user_id").alias("num_trajs"))
        .filter(pl.col("num_trajs") >= min_days_per_user)
        .with_columns(pl.col("ds").rank().over("user_id").alias("rank"))
        .with_columns(
            pl.when(pl.col("rank") <= (pl.col("num_trajs") * train_ratio).ceil())
            .then(pl.lit(0))
            .when(pl.col("rank") <= (pl.col("num_trajs") * train_val_ratio).ceil())
            .then(pl.lit(1))
            .otherwise(pl.lit(2))
            .alias("type")
        )
        .select(
            pl.col("loc_id").alias("loc_seq"),
            pl.col("ts").alias("ts_seq"),
            pl.col("type"),
        )
    )

    avg_length = (
        result_df.with_columns(pl.col("loc_seq").list.len().alias("seq_len"))
        .select("seq_len")
        .mean()
        .item()
    )
    logger.info(f"avg length: {avg_length}")

    train_df = result_df.filter(pl.col("type") == 0).select("loc_seq", "ts_seq")
    val_df = result_df.filter(pl.col("type") == 1).select("loc_seq", "ts_seq")
    test_df = result_df.filter(pl.col("type") == 2).select("loc_seq", "ts_seq")
    return train_df, val_df, test_df


def split_checkins_by_global_day(
    df: pl.DataFrame,
    train_ratio: float = 0.6,
    val_ratio: float = 0.2,
) -> Tuple[pl.DataFrame, pl.DataFrame, pl.DataFrame]:
    """
    Split check-in rows by the global day-index protocol of the TALE authors
    (``set_splits = [[0, 0.6], [0.6, 0.8], [0.8, 1.0]]`` over the whole date
    range): all users share the same train/val/test boundary days, unlike the
    per-user split in :func:`split_locseq_by_day`.

    Parameters
    ----------
    df : pl.DataFrame
        Check-in records with columns ``user_id``, ``check_in_time``
        (Datetime) and ``loc_id`` (str).
    train_ratio / val_ratio : float, optional
        Test ratio is the remainder.

    Returns
    -------
    Tuple[pl.DataFrame, pl.DataFrame, pl.DataFrame]
        Train / val / test frames of check-in rows (columns ``user_id``,
        ``loc_id``, ``ts`` in seconds), each sorted by user then time.
    """
    df = df.with_columns(
        (pl.col("check_in_time").dt.timestamp() // 1_000_000).alias("ts")
    )
    day_min = int(df["ts"].min()) // 86400
    day_max = int(df["ts"].max()) // 86400
    num_days = day_max - day_min + 1
    val_start = day_min + int(train_ratio * num_days)
    test_start = day_min + int((train_ratio + val_ratio) * num_days)

    df = df.with_columns(
        pl.when((pl.col("ts") // 86400) < val_start)
        .then(pl.lit(0))
        .when((pl.col("ts") // 86400) < test_start)
        .then(pl.lit(1))
        .otherwise(pl.lit(2))
        .alias("type")
    )
    df = df.sort("user_id", "ts")
    train_df = df.filter(pl.col("type") == 0).select("user_id", "loc_id", "ts")
    val_df = df.filter(pl.col("type") == 1).select("user_id", "loc_id", "ts")
    test_df = df.filter(pl.col("type") == 2).select("user_id", "loc_id", "ts")
    logger.info(
        f"global day split: {num_days} days -> train {train_df.height}, "
        f"val {val_df.height}, test {test_df.height} checkins"
    )
    return train_df, val_df, test_df


def to_user_sequences(df: pl.DataFrame) -> pl.DataFrame:
    """
    Collapse check-in rows into one location sequence per user (the TALE
    author's ``gen_full_sequence``), the corpus granularity for pre-training.
    """
    return (
        df.group_by("user_id", maintain_order=True)
        .agg(pl.col("loc_id"), pl.col("ts"))
        .select(
            pl.col("loc_id").alias("loc_seq"),
            pl.col("ts").alias("ts_seq"),
        )
    )


def to_sessions(
    df: pl.DataFrame,
    *,
    user_key: str = "user_id",
    loc_key: str = "loc_id",
    ts_key: str = "check_in_time",
    gap_hours: float = 72.0,
    max_session_len: Optional[int] = None,
    min_gap_minutes: float = 0.0,
    min_session_len: int = 1,
    min_sessions_per_user: int = 1,
    keep_locs: Optional[Iterable[str]] = None,
) -> pl.DataFrame:
    """
    Split check-in rows into per-user sessions with configurable keys and
    filtering (the generalized form of the TALE session split).

    Parameters
    ----------
    df : pl.DataFrame
        Check-in records with user / location / timestamp columns named by
        ``user_key`` / ``loc_key`` / ``ts_key``. The timestamp column may be
        a Datetime (converted to epoch seconds) or numeric epoch seconds.
    gap_hours : float, optional
        A consecutive gap strictly greater than this starts a new session.
    max_session_len : int, optional
        If set, a new session is started once the current session's length
        exceeds this value (checked before appending, so sessions may reach
        ``max_session_len + 1`` points).
    min_gap_minutes : float, optional
        Points whose gap from the previous point is at most this value are
        dropped ("drop check-ins <= min_gap_minutes apart", the DeepMove
        sparse_traces convention), but their timestamp still advances the
        gap reference. ``0.0`` (default) disables the filter entirely:
        same-second check-ins are kept, matching the TALE author's
        ``gen_split_session``. Same-second dedup is opt-in via a positive
        value (e.g. the smallest representable gap).
    min_session_len : int, optional
        Sessions shorter than this are dropped.
    min_sessions_per_user : int, optional
        Users with fewer remaining sessions than this are dropped.
    keep_locs : iterable of str, optional
        If given, only these locations are kept; other points are skipped
        entirely (they do not advance the gap reference).

    Returns
    -------
    pl.DataFrame
        Columns ``user_id`` (str), ``session_id`` (int, per-user 0-based),
        ``loc_seq`` (list[str]) and ``ts_seq`` (list[int], epoch seconds).
    """
    ts_dtype = df.schema[ts_key]
    if isinstance(ts_dtype, (pl.Datetime, pl.Date)):
        ts_expr = pl.col(ts_key).cast(pl.Datetime("us")).dt.timestamp() // 1_000_000
    else:
        ts_expr = pl.col(ts_key)
    work = df.select(
        pl.col(user_key).alias("user_id"),
        pl.col(loc_key).alias("loc_id"),
        ts_expr.alias("ts"),
    ).sort("user_id", "ts")

    gap_seconds = gap_hours * 3600
    min_gap_seconds = min_gap_minutes * 60
    keep = set(keep_locs) if keep_locs is not None else None

    records: List[Tuple[str, int, List[str], List[int]]] = []
    cur_user = None
    session_id = 0
    session_locs: List[str] = []
    session_tss: List[int] = []
    last_ts = None

    def _close_session() -> None:
        if session_locs:
            records.append(
                (str(cur_user), session_id, list(session_locs), list(session_tss))
            )

    for user, loc, ts in work.iter_rows():
        if user != cur_user:
            _close_session()
            cur_user = user
            session_id = 0
            session_locs, session_tss = [], []
            last_ts = None
        if keep is not None and loc not in keep:
            continue
        ts = int(ts)
        if last_ts is not None:
            gap = ts - last_ts
            if min_gap_seconds > 0 and gap <= min_gap_seconds:
                # too close to the previous point: drop, but advance last_ts
                last_ts = ts
                continue
            if gap > gap_seconds or (
                max_session_len is not None and len(session_locs) > max_session_len
            ):
                _close_session()
                session_id += 1
                session_locs, session_tss = [], []
        session_locs.append(str(loc))
        session_tss.append(ts)
        last_ts = ts
    _close_session()

    sessions = pl.DataFrame(
        records,
        schema={
            "user_id": pl.Utf8,
            "session_id": pl.Int64,
            "loc_seq": pl.List(pl.Utf8),
            "ts_seq": pl.List(pl.Int64),
        },
        orient="row",
    )
    sessions = sessions.filter(pl.col("loc_seq").list.len() >= min_session_len)
    sessions = sessions.filter(
        pl.col("session_id").count().over("user_id") >= min_sessions_per_user
    )
    logger.info(f"sessions: {sessions.height} rows")
    return sessions


def split_sessions_by_user(
    sessions: pl.DataFrame,
    ratios: Sequence[float] = (0.8, 0.2),
    sort_key: str = "session_id",
) -> List[pl.DataFrame]:
    """
    Per-user temporal split by session order.

    For each user, their sessions are sorted by ``sort_key`` (default
    ``"session_id"``) and chunked by ``ratios`` (default ``(0.8, 0.2)``):
    the first ``ratios[0]`` fraction of that user's sessions goes to split
    0, the next to split 1, etc. Split boundaries use floor truncation on
    the per-user session count and the last split takes the remainder.
    Every user contributes to every split (when they have enough sessions);
    returned frames keep the input columns, sorted by user then sort_key.
    """
    labeled = sessions.sort("user_id", sort_key).with_columns(
        pl.int_range(pl.len()).over("user_id").alias("_pos"),
        pl.len().over("user_id").alias("_n"),
    )
    # split index = number of cumulative-ratio boundaries at or below _pos
    split_expr = pl.lit(0)
    cum = 0.0
    for ratio in ratios[:-1]:
        cum += ratio
        boundary = (pl.col("_n") * cum).floor().cast(pl.Int64)
        split_expr = split_expr + (pl.col("_pos") >= boundary).cast(pl.Int64)
    labeled = labeled.with_columns(split_expr.alias("_split"))
    return [
        labeled.filter(pl.col("_split") == i).drop("_pos", "_n", "_split")
        for i in range(len(ratios))
    ]


def to_session_prefixes(df: pl.DataFrame, gap_hours: float = 12.0) -> pl.DataFrame:
    """
    Build the TALE author's next-location samples (``gen_split_session`` with
    ``history_length=0``): split each user's check-ins into sessions at
    consecutive gaps strictly greater than ``gap_hours``, then emit every
    session prefix of length >= 2 as one row; with ``pre_len=1`` each row's
    target is exactly the next check-in after the prefix.

    Thin wrapper over :func:`to_sessions`; accepts either an integer ``ts``
    column (epoch seconds, the TALE convention) or a ``check_in_time``
    Datetime column.
    """
    ts_key = "ts" if "ts" in df.columns else "check_in_time"
    sessions = to_sessions(
        df,
        user_key="user_id",
        loc_key="loc_id",
        ts_key=ts_key,
        gap_hours=gap_hours,
        min_session_len=1,
        min_sessions_per_user=1,
    )
    prefixes = (
        sessions.with_columns(pl.int_ranges(pl.col("loc_seq").list.len()).alias("j"))
        .explode("j")
        .filter(pl.col("j") >= 1)
        .select(
            pl.col("loc_seq").list.slice(0, pl.col("j") + 1),
            pl.col("ts_seq").list.slice(0, pl.col("j") + 1),
        )
    )
    logger.info(f"session prefixes: {prefixes.height} rows")
    return prefixes
