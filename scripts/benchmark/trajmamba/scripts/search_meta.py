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

"""Regenerate the TrajMamba search meta (qrytgt / neg_indices) from open tables.

The author search-meta npz (``qrytgt_negidx_2025May-…npz``) was a pickle-bearing
artifact: its ``qrytgt`` member is an object array of per-trip point arrays, so
reading it needed ``np.load(..., allow_pickle=True)``. This module re-implements
the author generator (``construct_STS_meta`` of the TrajMamba reference
implementation, ``data.py``) so the asset is instead REGENERATED at the data
stage from the tables the pipeline already consumes — every input is read
through ``trajdl.datasets.open_source.h5_frame`` (no pickle on this face) and
the output carries PLAIN ndarrays only, which the library reader loads with
``allow_pickle=False``.

Protocol port discipline (bit-exactness of the sampling):

* the trip sampling replays the author's two stdlib ``random.seed(10)`` +
  ``random.sample`` calls in the same order (the seed is hardcoded in the
  author generator, so ``sampled_trip_indices`` / ``qrytgt`` / ``qry_idx`` /
  ``tgt_idx`` are bit-reproducible from the same input tables);
* the per-query negative pools are drawn with ``np.random.choice`` exactly as
  the author loop does, but the author never seeded numpy's global RNG, so
  those draws were not reproducible even for the author. This port seeds
  numpy at the same protocol-relative position with the explicit, overridable
  ``neg_seed`` (default 10, matching the author's stdlib seed) — the asset is
  deterministic from the inputs alone.

Output layout (``schema_version`` = ``SEARCH_META_SCHEMA_VERSION``):

* equal-length trip encodings (the common case: every query and target slice
  has the same point count) → one stacked ``(2*num_target, L, F)`` float64
  member ``qrytgt``;
* ragged encodings → concatenated ``(sum(L), F)`` float64 member
  ``qrytgt_flat`` plus a ``(2*num_target + 1,)`` int64 ``qrytgt_offsets``
  member (prefix offsets, ``np.diff`` gives the per-row lengths);
* ``neg_indices``: ``(num_target, num_negative)`` int64, same semantics as the
  author member (indexes the negative-pool trip order = full test corpus).

The per-trip point encodings follow the author's ``[X, Y, T, DT, ROAD, V,
ACC, ANGLE]`` column selection (see ``feature_layout``); the point arrays are
float64, so the ragged flat member is float64 rather than an integer matrix.
"""

import os
import random
from pathlib import Path

import numpy as np
import pandas as pd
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

#: Schema marker written into every regenerated asset (``_schema_version``).
SEARCH_META_SCHEMA_VERSION = 1

#: The 8 author point columns, in the model-facing order.
POINT_COLS = [X_COL, Y_COL, T_COL, DT_COL, ROAD_COL, V_COL, ACC_COL, ANGLE_COL]

# SimTrips table columns (author Testset_SimTraj_Label output, key="trips")
QUERY_TRIP_ID_COL = "query_trip_id"
TARGET_TRIP_ID_COL = "target_trip_id"
TARGET_TRIP_INDEX_COL = "target_trip_index"
NON_NEG_INDICES_COL = "non_neg_indices"


# ── author protocol: higher-order features + keep-0 compression ──────────────
# Verbatim ports of the reference implementation's per-trip helpers
# (cal_high_order_features / gen_compressed_traj / find_intermediate_stay_point
# / find_steady_pace_point plus the two geo formulas from the author utils),
# restricted to the columns the ported search-meta path actually reads. They
# run only on the self-similar branch (a query/target pair carved from the same
# trip); not-similar pairs are plain slices of the compressed corpus.


def cal_geo_distance(a_coor: np.ndarray, b_coor: np.ndarray) -> np.ndarray:
    """Haversine distance in metres (author ``utils.cal_geo_distance`` port)."""
    a_coor, b_coor = np.radians(a_coor), np.radians(b_coor)
    a_x, a_y = a_coor[..., 0], a_coor[..., 1]
    b_x, b_y = b_coor[..., 0], b_coor[..., 1]
    d_x = a_x - b_x  # lng
    d_y = a_y - b_y  # lat
    a = np.sin(d_y / 2) ** 2 + np.cos(a_y) * np.cos(b_y) * np.sin(d_x / 2) ** 2
    return 2 * np.arcsin(np.sqrt(a)) * 6371 * 1000


def cal_course_angle(a_coor: np.ndarray, b_coor: np.ndarray) -> np.ndarray:
    """Initial bearing in degrees (author ``utils.cal_courseAngle`` port)."""
    a_coor, b_coor = np.radians(a_coor), np.radians(b_coor)
    a_x, a_y = a_coor[..., 0], a_coor[..., 1]
    b_x, b_y = b_coor[..., 0], b_coor[..., 1]
    d_x = b_x - a_x
    y = np.sin(d_x) * np.cos(b_y)
    x = np.cos(a_y) * np.sin(b_y) - np.sin(a_y) * np.cos(b_y) * np.cos(d_x)
    bearing = np.arctan2(y, x)
    bearing = 180 * bearing / np.pi
    return np.where(bearing < 0, bearing + 360, bearing)


def cal_high_order_features(group: pd.DataFrame) -> pd.DataFrame:
    """Recompute ``delta_t``/distance/speed/acc/courseAngle (author port)."""
    group[DT_COL] = group[T_COL] - group[T_COL].iloc[0]

    ST_features = group[[X_COL, Y_COL, T_COL]].to_numpy()

    time_diff = ST_features[1:, -1] - ST_features[:-1, -1]
    time_diff = np.where(time_diff != 0, time_diff, 1)  # 除数不能为0

    dist = cal_geo_distance(ST_features[:-1, :-1], ST_features[1:, :-1])
    group["distance"] = np.insert(dist, 0, values=-1)  # 与前一个点的距离

    speed = dist / time_diff
    group[V_COL] = speed = np.append(speed, values=0)  # 终点速度置零 -> 停止

    acc = (speed[1:] - speed[:-1]) / time_diff
    group[ACC_COL] = np.append(acc, values=0)

    courseAngle = cal_course_angle(ST_features[:-1, :-1], ST_features[1:, :-1])
    group[ANGLE_COL] = np.append(courseAngle, values=0)

    return group


def _find_intermediate_stay_point(group: pd.DataFrame, pred_len: int) -> list:
    """Author ``find_intermediate_stay_point`` port (drop redundant stay points)."""
    last_index_for_compress = (
        group.index[-pred_len - 1] if pred_len else group.index[-1]
    )

    drop_index = []
    new_stay = True
    for index in group[group["distance"] == 0].index:
        if new_stay:  # 进入新的停滞区间
            start = index - 1
            if start >= last_index_for_compress:
                break
            new_stay = False

        if group.loc[index, V_COL]:  # 有速度了，停滞区间结束
            if last_index_for_compress < index - 1:
                break
            new_stay = True
            if start + 1 != index:  # 起始停止点的加速度需要更新
                group.loc[start, ACC_COL] = (
                    group.loc[index, V_COL] - group.loc[start, V_COL]
                ) / (group.loc[index, DT_COL] - group.loc[start, DT_COL])
        elif index <= last_index_for_compress:
            drop_index.append(index)

    return drop_index


def _find_steady_pace_point(group: pd.DataFrame, pred_len: int) -> list:
    """Author ``find_steady_pace_point`` port (drop steady-pace points per road)."""
    group["road_diff"] = group[ROAD_COL].diff(1)

    if not pred_len:
        last_index_for_compress = group.index[-2]
    else:
        last_index_for_compress = group.index[-pred_len - 1]

    drop_index = []
    index_for_update = []
    new_road = True
    for index in group[group.road_diff == 0].index:
        if index > last_index_for_compress:  # 已超过轨迹可压缩部分的末尾
            break

        if new_road:  # 进入新的路段
            pre_index = index - 1
            index_for_update.append(pre_index)
            new_road = False

        if (
            abs(group.loc[index, V_COL] - group.loc[pre_index, V_COL]) < 1.5
            and abs(group.loc[index, ACC_COL] - group.loc[pre_index, ACC_COL]) < 0.3
        ):
            drop_index.append(index)  # 当前点需删除
        else:  # 当前点需保留，并作为后续轨迹点的比较目标
            index_for_update.append(index)
            if index != last_index_for_compress:
                pre_index = index

        if group.loc[index + 1, "road_diff"]:  # index是当前路段上最后一个轨迹点
            new_road = True

    group.drop(columns=["road_diff"], inplace=True)

    return drop_index


def gen_compressed_traj(group: pd.DataFrame, pred_len: int = 0) -> pd.DataFrame:
    """Author ``gen_compressed_traj`` port (keep-``pred_len`` KD compression)."""
    drop_index = _find_intermediate_stay_point(group, pred_len)

    # 检查剩余点个数——存在一些位置全程不变的轨迹！
    if len(group) - len(drop_index) == pred_len + 1:  # 除保留点外只剩下轨迹起始点
        if len(drop_index):
            drop_index.pop()
        group.drop(drop_index, inplace=True)
        return group.reset_index(drop=True)

    group.drop(drop_index, inplace=True)
    group = group.reset_index(drop=True)

    drop_index = _find_steady_pace_point(group, pred_len)
    group.drop(drop_index, inplace=True)
    group = group.reset_index(drop=True)

    return cal_high_order_features(group)


def trip_frame(points: np.ndarray) -> pd.DataFrame:
    """(L, 8) float64 point matrix -> the minimal named frame the port expects."""
    return pd.DataFrame(points, columns=POINT_COLS)


# ── author protocol: gathering all_meta (queries / targets / not-self rows) ──


def gather_similar_trips(
    similar_trips: pd.DataFrame,
    test_trips: pd.DataFrame,
    compressed_test_trips: pd.DataFrame,
    base_timestamp: float,
) -> tuple[list[np.ndarray], list[np.ndarray], list[int]]:
    """Port of the author "Gathering similar trips" loop of ``construct_STS_meta``.

    Parameters mirror the author inputs: ``similar_trips`` is the SimTrips table
    (row order = test-corpus trip order), ``test_trips`` the preprocessed
    (uncompressed) test corpus, ``compressed_test_trips`` the keep-0 compressed
    test corpus — both point-level trip tables with the 8 model columns. The
    Monday base reset is applied here (the author applies it right after the
    table load), so the emitted point arrays carry base-rebased timestamps.

    Returns ``(all_queries, all_targets, similar_trip_not_self_indices)``:
    per-trip ``(L, 8)`` float64 arrays in similar-trips row order; the
    not-self indices are the rows whose similar target is another trip.
    """
    test_trips = test_trips.copy()
    test_trips[T_COL] = test_trips[T_COL] - base_timestamp
    compressed_test_trips = compressed_test_trips.copy()
    compressed_test_trips[T_COL] = compressed_test_trips[T_COL] - base_timestamp

    # 测试集和相似轨迹id匹配文件中的trip_id顺序一致
    trip_groups = list(test_trips.groupby(TRAJ_ID_COL))
    corpus_trip_ids = np.asarray([trip_id for trip_id, _ in trip_groups])
    simtrips_trip_ids = np.asarray(similar_trips[QUERY_TRIP_ID_COL])
    assert np.array_equal(
        corpus_trip_ids, simtrips_trip_ids
    ), "test corpus trip order must match the SimTrips table row order"

    all_queries: list[np.ndarray] = []
    all_targets: list[np.ndarray] = []
    similar_trip_not_self_indices: list[int] = []
    for index, (trip_id, group) in enumerate(trip_groups):
        similar_trip_id = similar_trips.loc[index, TARGET_TRIP_ID_COL]
        if similar_trip_id == trip_id:
            group = group.reset_index(drop=True)
            query, target = (
                group[::2].reset_index(drop=True),
                group[1::2].reset_index(drop=True),
            )
            query = trip_frame(query[POINT_COLS].to_numpy())
            target = trip_frame(target[POINT_COLS].to_numpy())
            query = cal_high_order_features(query)
            target = cal_high_order_features(target)
            query = gen_compressed_traj(query, 0)  # 重新压缩
            target = gen_compressed_traj(target, 0)
            all_queries.append(query[POINT_COLS].to_numpy())
            all_targets.append(target[POINT_COLS].to_numpy())
        else:
            similar_trip_not_self_indices.append(index)
            traj = compressed_test_trips[compressed_test_trips[TRAJ_ID_COL] == trip_id]
            tgt_traj = compressed_test_trips[
                compressed_test_trips[TRAJ_ID_COL] == similar_trip_id
            ]
            all_queries.append(traj[POINT_COLS].to_numpy())
            all_targets.append(tgt_traj[POINT_COLS].to_numpy())
    return all_queries, all_targets, similar_trip_not_self_indices


# ── author protocol: sampling + plain-array serialization ────────────────────


def generate_search_meta(
    out_dir,
    city: str,
    all_queries: list[np.ndarray],
    all_targets: list[np.ndarray],
    similar_trip_not_self_indices: list[int],
    similar_trips: pd.DataFrame,
    num_target: int = 1000,
    num_negative: int = 5000,
    same_od_thres: int = 50,
    neg_seed: int = 10,
) -> dict:
    """Port of the author ``construct_STS_meta`` sampling + serialization step.

    Writes two plain-array npz assets under ``out_dir``:

    - ``qrytgt_negidx_2025May-{num_target}-{num_negative}-{same_od_thres}.npz``
      (``qrytgt``/``qrytgt_flat`` + ``qrytgt_offsets`` + ``neg_indices`` +
      ``_schema_version``) — the file the library search reader consumes;
    - ``{city}_test_sim_indices_2025May-{...}.npz`` (``qry_idx`` / ``tgt_idx``
      / ``neg_idx``), the author's companion index asset, also plain.

    ``neg_seed`` is the house determinism fix for the negative draws (the
    author left numpy's global RNG unseeded); the stdlib sampling keeps the
    author's hardcoded ``random.seed(10)``. Returns the written paths.
    """
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    # --- author protocol (construct_STS_meta): clamps + the two seeded samples
    # (the author contract is that the config num_target/num_negative stay
    # below the corpus clamps; when a clamp bites, the written file name uses
    # the CLAMPED values, so the eval side must be invoked with them too)
    clamped_target = min(len(similar_trips) - 1, num_target)
    clamped_negative = min(len(similar_trips) - clamped_target, num_negative)
    if (clamped_target, clamped_negative) != (num_target, num_negative):
        print(
            f"WARNING: search meta clamped num_target {num_target}->"
            f"{clamped_target}, num_negative {num_negative}->"
            f"{clamped_negative} (corpus = {len(similar_trips)} trips); pass "
            "the same values to eval.py --num-target/--num-negative"
        )
    num_target = clamped_target
    num_negative = clamped_negative
    # 按3:1的比例选择相似轨迹为自身/不为自身的轨迹
    sampled_trip_indices = []
    random.seed(10)
    sampled_trip_indices += (
        random.sample(similar_trip_not_self_indices, num_target // 4)
        if len(similar_trip_not_self_indices) >= num_target // 4
        else list(similar_trip_not_self_indices)
    )
    remain_trip_indices = list(
        np.delete(np.arange(len(similar_trips)), similar_trip_not_self_indices)
    )
    random.seed(10)
    sampled_trip_indices += random.sample(
        remain_trip_indices, num_target - len(sampled_trip_indices)
    )

    qry_rows = [all_queries[i] for i in sampled_trip_indices]
    tgt_rows = [all_targets[i] for i in sampled_trip_indices]

    # --- negative pools (author np.random.choice loop, house-seeded)
    np.random.seed(neg_seed)
    neg_indices_list = []
    for sampled_trip_index in sampled_trip_indices:
        non_neg_indices = similar_trips.loc[sampled_trip_index, NON_NEG_INDICES_COL]
        neg_indices = np.delete(np.arange(len(similar_trips)), non_neg_indices)
        neg_indices = np.random.choice(neg_indices, num_negative, replace=False)
        neg_indices_list.append(neg_indices)
    neg_indices_list = np.array(neg_indices_list)

    written = {}

    # --- companion index asset (author naming, plain int64 members)
    sim_path = out_dir / (
        f"{city}_test_sim_indices_2025May-{num_target}-{num_negative}-{same_od_thres}.npz"
    )
    np.savez(
        sim_path,
        _schema_version=np.int64(SEARCH_META_SCHEMA_VERSION),
        qry_idx=np.array(sampled_trip_indices),
        tgt_idx=np.array(
            similar_trips.loc[sampled_trip_indices, TARGET_TRIP_INDEX_COL]
        ),
        neg_idx=neg_indices_list,
    )
    written["sim_indices"] = str(sim_path)

    # --- the search-meta asset itself: PLAIN ndarray layout (see module doc)
    rows = qry_rows + tgt_rows
    lengths = {row.shape[0] for row in rows}
    payload = {
        "_schema_version": np.int64(SEARCH_META_SCHEMA_VERSION),
        "neg_indices": neg_indices_list.astype(np.int64),
    }
    if len(lengths) == 1:
        payload["qrytgt"] = np.stack(rows).astype(np.float64)
    else:
        payload["qrytgt_flat"] = np.concatenate(rows).astype(np.float64)
        payload["qrytgt_offsets"] = np.concatenate(
            [[0], np.cumsum([row.shape[0] for row in rows])]
        ).astype(np.int64)
    meta_path = out_dir / (
        f"qrytgt_negidx_2025May-{num_target}-{num_negative}-{same_od_thres}.npz"
    )
    np.savez(meta_path, **payload)
    written["qrytgt_negidx"] = str(meta_path)
    return written


def regenerate_search_meta(
    author_processed_dir,
    traj_meta_dir,
    out_dir,
    city: str,
    base_timestamp: float,
    num_target: int = 1000,
    num_negative: int = 5000,
    same_od_thres: int = 50,
    neg_seed: int = 10,
) -> dict | None:
    """Data-stage entry point: regenerate the search meta from the handback tables.

    Reads the three author-protocol tables through the open_source
    ``read_fixed_frame_store`` face (no pickle), gathers the per-trip
    query/target encodings and writes the plain-array assets. Returns the
    written paths, or ``None`` (with a printed warning) when the SimTrips
    table is absent — the search stage then fails at read time with the
    reader's own "run preprocessing" error.
    """
    from trajdl.datasets.open_source.h5_frame import read_fixed_frame_store

    simtrips_path = os.path.join(
        str(author_processed_dir),
        "search_meta",
        f"{city}_test_SimTrips_2025May-{same_od_thres}.h5",
    )
    if not os.path.isfile(simtrips_path):
        print(
            f"WARNING: SimTrips table {simtrips_path} not found; search meta is NOT "
            "regenerated (the search stage needs it — rerun preprocessing with the "
            "author processed_data handback that includes search_meta/"
            f"{os.path.basename(simtrips_path)})"
        )
        return None

    def _trips(path):
        return read_fixed_frame_store(path)["trips"].to_pandas()

    similar_trips = _trips(simtrips_path)
    test_trips = _trips(os.path.join(str(traj_meta_dir), f"{city}_test.h5"))
    compressed = _trips(
        os.path.join(str(traj_meta_dir), f"{city}_test_compressed_keep-0.h5")
    )

    all_queries, all_targets, not_self = gather_similar_trips(
        similar_trips, test_trips, compressed, base_timestamp
    )
    written = generate_search_meta(
        out_dir,
        city,
        all_queries,
        all_targets,
        not_self,
        similar_trips,
        num_target=num_target,
        num_negative=num_negative,
        same_od_thres=same_od_thres,
        neg_seed=neg_seed,
    )
    print(
        f"search meta regenerated from open tables -> "
        f"{written['qrytgt_negidx']} (+ sim indices)"
    )
    return written
