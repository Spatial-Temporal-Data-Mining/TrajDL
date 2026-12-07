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
import os
from pathlib import Path

import polars as pl
from trajdl import LocSeq
from trajdl.datasets import LocSeqDataset
from trajdl.datasets.open_source.conf import (
    FoursquareISTDataset,
    FoursquareJKTDataset,
    FoursquareNYCDataset,
    FoursquareTKYDataset,
)
from trajdl.datasets.open_source.tale_reproduction import reproduce_author_checkins
from trajdl.datasets.split import (
    split_checkins_by_global_day,
    to_session_prefixes,
    to_user_sequences,
)
from trajdl.tokenizers.locseq import LocSeqTokenizer

CITY_BY_DATASET = {
    "foursquare_nyc": "NYC",
    "foursquare_tky": "TKY",
    "foursquare_jkt": "jkt",
    "foursquare_ist": "ist",
}

if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--dataset",
        choices=[
            "foursquare_nyc",
            "foursquare_tky",
            "foursquare_jkt",
            "foursquare_ist",
        ],
        default="foursquare_nyc",
        help="benchmark dataset (TALE author protocol: global per-day 60/20/20 split)",
    )
    parser.add_argument(
        "--output_folder",
        type=Path,
        required=False,
        default=Path("output") / "foursquare_nyc",
        help="directory for managing the data",
    )
    args = parser.parse_args()

    output_folder = args.output_folder
    os.makedirs(output_folder, exist_ok=True)

    small_n_str = os.environ.get("USE_SMALL_DATASET")
    small_n = int(small_n_str) if small_n_str is not None else None

    # TALE 作者协议：
    # - hub 提供原始 Foursquare 数据（无过滤），TALE 的论文预处理规则属于算法业务层，
    #   在 reproduction.py 中复现作者 h5 的行集合（NYC/TKY 精确，jkt/ist 统计对齐）
    # - 全局按天 60/20/20 切分（作者 dataset.py 的 set_splits，全部用户共享边界日）
    # - 预训练语料 = train/val 天内每用户一条完整序列（gen_full_sequence）
    # - 下游 next-loc 样本 = 12h 会话内增长前缀（gen_split_session, history_length=0），
    #   配 pre_len=1 即"预测下一条签到"
    # - 词表 = 全量 POI（作者 num_loc 口径），故 min_count=0 且三个 split 全部参与 fit
    foursquare_datasets = {
        "foursquare_nyc": FoursquareNYCDataset,
        "foursquare_tky": FoursquareTKYDataset,
        "foursquare_jkt": FoursquareJKTDataset,
        "foursquare_ist": FoursquareISTDataset,
    }
    raw = foursquare_datasets[args.dataset]().load(return_as="pl")
    df = reproduce_author_checkins(raw, CITY_BY_DATASET[args.dataset])
    df = df.select(
        pl.col("user_id"),
        pl.col("local_time").alias("check_in_time"),
        pl.col("poi_id").alias("loc_id"),
    )
    if small_n is not None:
        users = df["user_id"].unique().sort()[:small_n]
        df = df.filter(pl.col("user_id").is_in(list(users)))
        print(f"USE_SMALL_DATASET={small_n}: {len(users)} users")

    train_df, val_df, test_df = split_checkins_by_global_day(df)
    splits = {
        "pretrain_train_ds": to_user_sequences(train_df),
        "pretrain_val_ds": to_user_sequences(val_df),
        "train_ds": to_session_prefixes(train_df),
        "val_ds": to_session_prefixes(val_df),
        "test_ds": to_session_prefixes(test_df),
    }
    for name, split_df in splits.items():
        seqs = [
            LocSeq.from_list(seq=locs, ts_seq=tss)
            for locs, tss in zip(
                split_df["loc_seq"].to_list(), split_df["ts_seq"].to_list()
            )
        ]
        LocSeqDataset.init_from_seqs(seqs).save(str(output_folder / name))
        print(f"{name}: {len(seqs)}")

    all_seqs = [
        LocSeq.from_list(seq=locs, ts_seq=tss)
        for split_df in splits.values()
        for locs, tss in zip(
            split_df["loc_seq"].to_list(), split_df["ts_seq"].to_list()
        )
    ]
    tokenizer = LocSeqTokenizer.fit(splits=[all_seqs], min_count=0)
    print(f"tokenizer vocab size: {len(tokenizer)}")
    tokenizer.save_pretrained(str(output_folder / "tokenizer.pkl"))
