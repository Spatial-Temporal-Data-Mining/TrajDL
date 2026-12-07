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

"""CTLE benchmark preprocessing.

Dataset branches:

- ``pek`` (authors' protocol): Mobile-PEK signaling data, acquired through
  the hub dataset ``PekDataset`` (the authors' ``pek.h5`` is distributed as
  ``Davidham3/ctle-pek`` and cached under ``cache_ctle_pek/``; the hub
  endpoint is switched with ``TRAJDL_DATASET_SOURCE``). Global
  day-level 60/20/20 split (PEK 5 days -> 3/1/1, i.e. the paper's
  train/val/test); within each split, check-ins are **aggregated into
  (user, day) sequences** (baseline ``gen_sequence`` semantics, sequences
  never cross day boundaries). Pre-training corpus = all (user, day)
  sequences of the train days (min_len=0); finetune train/val/test filter
  ``len >= pre_len + 1``. The tokenizer is fit on the full split (the
  baseline's ``dataset.num_loc`` covers all locations of train+val+test).
- ``foursquare_nyc / foursquare_tky / foursquare_jkt`` (exploration protocol):
  hub Foursquare raw data -> ``reproduce_author_checkins`` reproduces the
  authors' row set (NYC/TKY exactly ≡ the TALE release h5; jkt is the
  TIST2015 fitted circle, statistically aligned); everything else follows the
  same protocol as the pek branch ((user, day) sequences + global day-level
  60/20/20). The purpose is validating hub data availability on public
  check-in data; the results are not on the paper's basis (none of
  these are CTLE-paper evaluation datasets). IST is skipped (TIST2015 is too
  large; owner decision 2026-09-13).
- ``gowalla`` (exploration protocol): per-(user, day) session splitting, users
  need >= 100 days, split 60/20/20 in day order (variant C, for cross-comparison
  with the TULER/STLSTM benchmark).
"""

import argparse
import os
from pathlib import Path

import pandas as pd
import polars as pl
from trajdl import LocSeq
from trajdl.datasets import LocSeqDataset
from trajdl.datasets.open_source.conf import (
    FoursquareJKTDataset,
    FoursquareNYCDataset,
    FoursquareTKYDataset,
    GowallaDataset,
)
from trajdl.datasets.open_source.pek import PekDataset
from trajdl.datasets.open_source.tale_reproduction import reproduce_author_checkins
from trajdl.tokenizers.locseq import LocSeqTokenizer

# dataset 名 → (reproduce_author_checkins 的 city, hub loader)
FOURSQUARE_CITY_DATASETS = {
    "foursquare_nyc": ("NYC", FoursquareNYCDataset),
    "foursquare_tky": ("TKY", FoursquareTKYDataset),
    "foursquare_jkt": ("jkt", FoursquareJKTDataset),
}


def _save_split(seqs: list, output_folder: Path, name: str) -> None:
    LocSeqDataset.init_from_seqs(seqs).save(str(output_folder / name))
    print(f"{name}: {len(seqs)}")


def _build_tokenizer(split_seqs: list, output_folder: Path, min_count: int) -> None:
    """split_seqs: one iterable loc_seq per split (elements are token lists)."""
    tokenizer = LocSeqTokenizer.fit(splits=split_seqs, min_count=min_count)
    print(f"tokenizer vocab size: {len(tokenizer)}")
    tokenizer.save_pretrained(str(output_folder / "tokenizer.json"))


def _to_user_day_seqs(df: pd.DataFrame) -> pd.DataFrame:
    """Group one split's check-ins into per-(user, day) sequences.

    Baseline ``gen_sequence`` semantics: sequences never cross day
    boundaries (groupby(['user_index', 'day'])); the finetune target is the
    last pre_len records within a day.
    """
    if len(df) == 0:
        return pd.DataFrame({"loc_seq": [], "ts_seq": []})
    rows = []
    for _, g in df.groupby(["user_id", "day_idx"], sort=True):
        g = g.sort_values("datetime")
        rows.append(
            {
                # Hot path: iterate the Series
                # directly — element access already yields the Python objects;
                # .tolist() copied the whole column first.
                "loc_seq": [str(x) for x in g["poi_id"]],
                "ts_seq": [int(t.timestamp()) for t in g["datetime"]],
            }
        )
    return pd.DataFrame(rows)


def _split_and_save(
    raw: pd.DataFrame, output_folder: Path, pre_len: int, min_count: int
) -> None:
    """Persist the (user, day) protocol shared by pek / foursquare_nyc: global day-level 60/20/20 (datetime unit-agnostic), pretrain corpus = all (user, day) sequences of the train/val days (min_len=0), finetune filter ``len >= pre_len + 1``, tokenizer covering all locations of train+val+test."""
    small_n = os.environ.get("USE_SMALL_DATASET")
    if small_n:
        users = sorted(raw["user_id"].unique())[: int(small_n)]
        raw = raw[raw["user_id"].isin(set(users))]
        print(f"USE_SMALL_DATASET={small_n}: {len(users)} users")

    # h5 回读的 datetime 可能是 [ns] 或 [us]（随 pandas/PyTables 版本漂移），
    # 禁止 astype("int64") 直接做按天整数——这里用单位无关的 .dt.normalize()
    # 落到 0 点，pd.factorize(sort=True) 把天序映射成整数索引再切分
    day_idx, all_days = pd.factorize(raw["datetime"].dt.normalize(), sort=True)
    raw = raw.assign(day_idx=day_idx)
    n_days = len(all_days)
    n_train, n_val = int(n_days * 0.6), int(n_days * 0.8)
    print(
        f"day split: train {n_train} / val {n_val - n_train} / "
        f"test {n_days - n_val} days"
    )

    raw = raw.sort_values(["user_id", "datetime"])
    train_users = _to_user_day_seqs(raw[raw["day_idx"] < n_train])
    val_users = _to_user_day_seqs(
        raw[(raw["day_idx"] >= n_train) & (raw["day_idx"] < n_val)]
    )
    test_users = _to_user_day_seqs(raw[raw["day_idx"] >= n_val])

    # 预训练语料：train 天全部 (user, day) 序列（baseline min_len=0，含单点
    # 序列）；val 天序列作 pretrain 的 val 监控；finetune 过滤 len >= pre_len + 1
    finetune_min = pre_len + 1
    splits = {
        "pretrain_train_ds": train_users,
        "pretrain_val_ds": val_users,
        "train_ds": train_users[train_users["loc_seq"].map(len) >= finetune_min],
        "val_ds": val_users[val_users["loc_seq"].map(len) >= finetune_min],
        "test_ds": test_users[test_users["loc_seq"].map(len) >= finetune_min],
    }

    for name, df in splits.items():
        seqs = [
            LocSeq.from_list(seq=locs, ts_seq=tss)
            for locs, tss in zip(df["loc_seq"].to_list(), df["ts_seq"].to_list())
        ]
        _save_split(seqs, output_folder, name)

    # baseline 的 num_loc 覆盖全量 split 的地点（val/test 可含 train 未见的 loc）
    _build_tokenizer(
        [
            splits[name]["loc_seq"]
            for name in ("pretrain_train_ds", "pretrain_val_ds", "test_ds")
        ],
        output_folder,
        min_count=min_count,
    )


def preprocess_pek(output_folder: Path, pre_len: int) -> None:
    raw = PekDataset().load(return_as="pa").to_pandas()
    print(f"raw records: {len(raw)}, users: {raw['user_id'].nunique()}")
    _split_and_save(raw, output_folder, pre_len, min_count=1)


def preprocess_foursquare(dataset: str, output_folder: Path, pre_len: int) -> None:
    # hub 原始表 → 作者行集合（NYC/TKY 精确复现 TALE release h5；jkt 为
    # TIST2015 拟合圆，统计对齐）；local_time 为 naive 当地钟面时间，
    # 天界/小时语义与 baseline 一致
    city, dataset_cls = FOURSQUARE_CITY_DATASETS[dataset]
    raw = reproduce_author_checkins(
        dataset_cls().load(return_as="pl"), city
    ).to_pandas()
    print(f"raw records: {len(raw)}, users: {raw['user_id'].nunique()}")
    _split_and_save(
        raw[["user_id", "poi_id", "local_time"]].rename(
            columns={"local_time": "datetime"}
        ),
        output_folder,
        pre_len,
        min_count=1,
    )


def preprocess_gowalla(output_folder: Path, pre_len: int) -> None:
    df = GowallaDataset().load(return_as="pl")

    # 按天切分，每个用户在一天的轨迹至少覆盖 3 个位置
    # （hub gowalla 列为 check_in_time，loader 已解析成 Datetime）
    r = (
        df.with_columns(pl.col("check_in_time").dt.strftime("%Y%m%d").alias("ds"))
        .with_columns((pl.col("check_in_time").dt.timestamp() // 1_000_000).alias("ts"))
        .group_by("user_id", "ds")
        .agg(
            pl.col("loc_id").sort_by(pl.col("check_in_time")),
            pl.col("ts").sort_by(pl.col("check_in_time")),
        )
        .filter(pl.col("loc_id").list.len() >= 3)
    )

    val_ratio = test_ratio = 0.1
    train_ratio = 1 - val_ratio - test_ratio
    train_val_ratio = 1 - test_ratio

    result_df = (
        r.with_columns(pl.col("ds").count().over("user_id").alias("num_trajs"))
        .filter(pl.col("num_trajs") >= 100)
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
            pl.col("user_id"),
            pl.col("loc_id").alias("loc_seq"),
            pl.col("ts").alias("ts_seq"),
            pl.col("type"),
        )
    )

    small_n = os.environ.get("USE_SMALL_DATASET")
    if small_n:
        users = result_df["user_id"].unique().sort()[: int(small_n)]
        result_df = result_df.filter(pl.col("user_id").is_in(list(users)))
        print(f"USE_SMALL_DATASET={small_n}: {len(users)} users")

    result_df = result_df.drop("user_id")

    avg_length = (
        result_df.with_columns(pl.col("loc_seq").list.len().alias("seq_len"))
        .select("seq_len")
        .mean()
        .item()
    )
    print(f"avg length: {avg_length}")

    splits = {}
    # finetune 样本 = history(≥1) + target(pre_len)，会话必须 ≥ pre_len + 1，
    # 否则 ERPP 的 pack_padded_sequence 会收到 0 长度样本（pretrain 语料保持 ≥3）
    finetune_min = pre_len + 1
    for name, type_id in [
        ("pretrain_train_ds", 0),
        ("pretrain_val_ds", 1),
        ("train_ds", 0),
        ("val_ds", 1),
        ("test_ds", 2),
    ]:
        sub = result_df.filter(pl.col("type") == type_id).select("loc_seq", "ts_seq")
        if name in ("train_ds", "val_ds", "test_ds"):
            sub = sub.filter(pl.col("loc_seq").list.len() >= finetune_min)
        seqs = [
            LocSeq.from_list(seq=locs, ts_seq=tss)
            for locs, tss in zip(sub["loc_seq"].to_list(), sub["ts_seq"].to_list())
        ]
        _save_split(seqs, output_folder, name)
        splits[name] = sub

    _build_tokenizer(
        [
            splits[name]["loc_seq"].to_list()
            for name in ("pretrain_train_ds", "pretrain_val_ds", "test_ds")
        ],
        output_folder,
        min_count=15,
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--dataset",
        choices=[
            "foursquare_jkt",
            "foursquare_nyc",
            "foursquare_tky",
            "gowalla",
            "pek",
        ],
        default=os.environ.get("DATASET", "pek"),
        help="foursquare_*/gowalla: hub exploration protocol; pek: author protocol (hub ctle-pek dataset)",
    )
    parser.add_argument("--output_folder", type=Path, default=Path("output/ctle"))
    parser.add_argument("--pre_len", type=int, default=3)
    args = parser.parse_args()

    os.makedirs(args.output_folder, exist_ok=True)
    if args.dataset == "pek":
        preprocess_pek(args.output_folder, args.pre_len)
    elif args.dataset == "gowalla":
        preprocess_gowalla(args.output_folder, args.pre_len)
    else:
        preprocess_foursquare(args.dataset, args.output_folder, args.pre_len)
