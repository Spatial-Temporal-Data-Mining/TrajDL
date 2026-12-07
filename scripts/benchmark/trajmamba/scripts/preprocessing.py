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

"""TrajMamba benchmark preprocessing: authors' processed corpus -> TrajDL columnar store + model inputs.

Two input paths:
1. the authors' processed-artifact directory (the ``processed_data`` handback
   of the TrajMamba reference pipeline's run.sh Step1 (maintained in the contributor layer), containing the
   keep-0/keep-5 compressed corpus h5 and the preprocessed (uncompressed)
   split h5 tables) — the compressed corpus's stay-point/steady-pace
   heuristics (per-trip pandas loops) are not re-implemented on this side;
   they are reused directly to guarantee a bit-for-bit identical corpus with
   the reference implementation. The handback's PROCESSED ASSETS (road_meta
   npz, search_meta npz) are NOT accepted: both are rebuilt deterministically
   from open tables (see below);
2. the TrajDL hub cache (``unite_{city}`` and ``unite_{city}_embedding``
   parquet), providing the pois table (poi_coors), the road_info table
   (road_neighbors construction), and the road/poi text embeddings.

Data protocol: the authors' trips h5 first lands as
an L2 TrajectoryDataset via convert_to_arrow.py
(``out_dir/l2/<split>_arrow``, idempotent); the columnar store is built by
``TripColumnarStore.from_l2`` (bit-for-bit equivalent to the old
from_trips_df, locked by test_trajmamba_module.py).

Outputs (out_dir):
- ``l2/<split>_arrow``: L2 corpus directories
- ``{split}.arrow``: TripColumnarStore Arrow IPC storage (train_keep0 additionally carries the border statistics)
- ``road_neighbors.npz`` (always rebuilt from road_info + the train corpus —
  the author road_meta npz copyfile shortcut is gone; the builder is the
  vectorized equivalent of the author ``construct_road_neighbor_sets`` and the
  writer emits plain padded int64/float64 arrays only)
- ``search_meta/qrytgt_negidx_*.npz`` + ``search_meta/*_sim_indices_*.npz``
  (regenerated via ``search_meta.regenerate_search_meta`` from the SimTrips
  table + the test corpus tables; plain ndarrays, author sampling protocol
  with the hardcoded ``random.seed(10)``)
- ``poi_coors.npy`` / ``road_embed.npy`` / ``poi_embed.npy``
"""

import argparse
import os
from pathlib import Path

import numpy as np
import pandas as pd
import pyarrow.compute as pc
from convert_to_arrow import convert_h5
from search_meta import regenerate_search_meta
from trajdl.algorithms.trajmamba.feature_layout import BASE_TIME, get_last_monday
from trajdl.datasets import TrajectoryDataset
from trajdl.datasets.modules.trajmamba import TripColumnarStore

# 作者 processed_data 内的 h5 命名（TrajMamba data.py compress_traj 命名规则）
AUTHOR_H5 = {
    "train_keep0": "{city}_train_compressed_keep-0.h5",
    "train_keep5": "{city}_train_compressed_keep-5.h5",
    "valid_keep5": "{city}_valid_compressed_keep-5.h5",
    "test_keep5": "{city}_test_compressed_keep-5.h5",
    "test_keep0": "{city}_test_compressed_keep-0.h5",
}
BORDER_SOURCE = "train_keep0"  # 作者 border 只来自 train_traj_df（keep-0 压缩语料）


def unite_city_dataset(city: str):
    """CITY token -> the frozen product loader for that city's hub tables.

    Routing selection for every pois/road_info read; the small_chengdu smoke
    corpus rides the full chengdu tables (its trip road ids are a subset of
    the full chengdu road network, 4315 roads).
    """
    from trajdl.datasets.open_source.conf import UniteChengduDataset, UniteXianDataset

    return {
        "chengdu": UniteChengduDataset,
        "small_chengdu": UniteChengduDataset,
        "xian": UniteXianDataset,
    }[city]()


def load_unite_tables(city: str) -> dict:
    """Read unite_{city} (pois/road_info) and the embedding tables through the TrajDL hub dataset classes,
    automatically downloading from modelscope when the cache is missing.
    """
    from trajdl.datasets.open_source.conf import (
        UniteChengduEmbeddingDataset,
        UniteXianEmbeddingDataset,
    )

    city_ds = unite_city_dataset(city)
    embed_ds = {
        "chengdu": UniteChengduEmbeddingDataset,
        "xian": UniteXianEmbeddingDataset,
    }[city]()

    tables = {
        "pois": city_ds.load(table="pois", return_as="pa").to_pandas(),
        "road_info": city_ds.load(table="road_info", return_as="pa").to_pandas(),
    }
    for name in ("road_embed", "poi_embed"):
        # Fixed-size vector column: flatten the (n, 64) Array face
        # into the 2-D block the pipeline consumes
        tbl = embed_ds.load(table=name, return_as="pa").sort_by("id")
        flat = pc.list_flatten(tbl.column("embed").combine_chunks())
        tables[name] = flat.to_numpy(zero_copy_only=False).reshape(tbl.num_rows, -1)
    return tables


def load_small_sample_tables(samples_dir: str, city: str) -> dict:
    """local_test smoke: the poi/road embedding npy in the samples directory (the authors' samples/small_*.h5 layout).

    pois/road_info come from the product loader frames, not from the sample
    h5: the authors' samples h5 carries the **full-city** pois/road_info
    tables, frame-equal to the hub loader output (locked by
    ``py_tests/benchmark/test_trajmamba_loader_routing.py``), while the
    embedding npy stay the local smoke inputs.
    """
    city_ds = unite_city_dataset(city)
    tables = {
        "pois": city_ds.load(table="pois", return_as="pa").to_pandas(),
        "road_info": city_ds.load(table="road_info", return_as="pa").to_pandas(),
        "road_embed": np.load(os.path.join(samples_dir, f"{city}_road_embed.npy")),
        "poi_embed": np.load(os.path.join(samples_dir, f"{city}_poi_embed.npy")),
    }
    return tables


def build_road_neighbors(
    road_info: pd.DataFrame, train_store: TripColumnarStore
) -> dict:
    """Vectorized equivalent of the authors' ``construct_road_neighbor_sets``.

    Neighbor set = road segments sharing an o/d endpoint with the segment
    itself (road_df row order); weights are [length normalization, train-corpus
    transition probability]; the last transition-probability column is
    self-to-self.
    """
    road = road_info["road"].to_numpy()
    o = road_info["o"].to_numpy()
    d = road_info["d"].to_numpy()
    length = road_info["length"].to_numpy(dtype=np.float64)
    num_road = int(road.max() + 1)
    assert np.array_equal(
        np.sort(road), np.arange(num_road)
    ), "the road column of road_info must cover 0..N-1"

    endpoint_mask = (
        (o[None, :] == o[:, None])
        | (o[None, :] == d[:, None])
        | (d[None, :] == o[:, None])
        | (d[None, :] == d[:, None])
    )
    self_mask = road[None, :] == road[:, None]
    neighbor_mask = (
        endpoint_mask & ~self_mask
    )  # (num_road, num_rows) 行序 = road_df 行序

    counts = neighbor_mask.sum(axis=1)
    max_n = int(counts.max())
    pos = np.argsort(~neighbor_mask, axis=1, kind="stable")[:, :max_n]  # 候选按行序排前
    valid = np.take_along_axis(neighbor_mask, pos, axis=1)
    sets = np.where(valid, road[pos], 0).astype(np.int64)
    lengths = np.where(valid, length[pos], 0.0)
    len_sum = lengths.sum(axis=1, keepdims=True)
    len_sum[len_sum == 0] = 1.0
    len_w = lengths / len_sum

    trans_p = np.zeros((num_road, max_n + 1), dtype=np.float64)
    road_seq = train_store.points[:, 4].astype(np.int64)
    offsets = train_store.offsets
    for i in range(len(train_store)):
        seq = road_seq[offsets[i] : offsets[i + 1]]
        if len(seq) < 2:
            continue
        start_points, end_points = seq[:-1], seq[1:]
        same = start_points == end_points
        np.add.at(trans_p, (start_points[same], max_n), 1)
        diff = ~same
        if diff.any():
            slots = np.argmax(
                sets[start_points[diff]] == end_points[diff, None], axis=1
            )
            np.add.at(trans_p, (start_points[diff], slots), 1)
    trans_sum = trans_p.sum(axis=-1, keepdims=True)
    trans_sum[trans_sum == 0] = 1.0
    trans_p /= trans_sum

    return {
        "road_neighbors_sets": sets,
        "road_neighbors_num": counts.astype(np.int64),
        "road_neighbors_weight": np.stack([len_w, trans_p[:, :-1]], axis=-1),
    }


def stage_model_inputs(
    tables: dict,
    out_dir: Path,
    train_store: TripColumnarStore,
    traj_meta_dir: str | None = None,
    city: str = "",
    base_timestamp: float = 0.0,
) -> None:
    """Persist poi_coors / road_embed / poi_embed / road_neighbors to disk.

    The road-neighbour asset is ALWAYS (re)built here from the hub road_info
    table + the train corpus; the author road_meta npz is no longer an input
    (its object-dtype variants could only be read with numpy pickle, and even
    the plain author layout is rebuilt instead so every shipped asset has an
    in-repo writer).
    """
    pois = tables["pois"]
    np.save(out_dir / "poi_coors.npy", pois[["lng", "lat"]].to_numpy())
    np.save(out_dir / "road_embed.npy", np.asarray(tables["road_embed"]))
    np.save(out_dir / "poi_embed.npy", np.asarray(tables["poi_embed"]))

    # 转移概率语料 = 作者语义：uncompressed train h5（construct_road_neighbor_sets
    # 在 compress_traj 之前跑）；无 uncompressed 语料时退回 keep-0 并警告
    trans_store = train_store
    uncompressed = traj_meta_dir and os.path.isfile(
        os.path.join(traj_meta_dir, f"{city}_train.h5")
    )
    if uncompressed:
        l2_dir = out_dir / "l2" / "train_uncompressed_arrow"
        if not l2_dir.exists():
            convert_h5(os.path.join(traj_meta_dir, f"{city}_train.h5"), l2_dir)
        trans_store = TripColumnarStore.from_l2(
            TrajectoryDataset.load(l2_dir),
            base_timestamp=base_timestamp,
            borders=train_store.borders,
        )
    elif traj_meta_dir:
        print(
            f"WARNING: {city}_train.h5 not found; trans_p falls back to keep-0 corpus"
        )
    neighbor = build_road_neighbors(tables["road_info"], trans_store)
    np.savez(out_dir / "road_neighbors.npz", **neighbor)
    print(
        f"road_neighbors built from road_info + "
        f"{'uncompressed' if uncompressed else 'keep-0'} train corpus ({len(trans_store)} trips)"
    )


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--city", required=True, choices=["chengdu", "xian", "small_chengdu"]
    )
    parser.add_argument(
        "--author-processed-dir",
        default=None,
        help="authors' processed_data directory (contains traj_meta/*.h5 and the "
        "search_meta/ SimTrips table); "
        "when unset, only non-corpus inputs are built from the hub cache; the corpus h5 "
        "must be provided via --traj-meta-dir",
    )
    parser.add_argument(
        "--traj-meta-dir",
        default=None,
        help="directory holding the authors' traj_meta h5 files (alternative entry point when --author-processed-dir is not given)",
    )
    parser.add_argument(
        "--small-samples-dir",
        default=None,
        help="local_test smoke: authors' samples directory (poi/road *_embed.npy; "
        "pois/road_info come from the hub product loaders)",
    )
    parser.add_argument("--out-dir", required=True)
    parser.add_argument(
        "--skip-search-corpus",
        action="store_true",
        help="do not materialize test_keep0 (the search corpus; skippable when there is no search meta)",
    )
    parser.add_argument(
        "--num-target",
        type=int,
        default=1000,
        help="search meta: number of query/target pairs (author search_data_params.num_target)",
    )
    parser.add_argument(
        "--num-negative",
        type=int,
        default=5000,
        help="search meta: negative pool size per query (author search_data_params.num_negative)",
    )
    parser.add_argument(
        "--same-OD-thres",
        type=int,
        default=50,
        help="search meta: same-OD threshold in metres selecting the SimTrips table (author search_data_params.same_OD_thres)",
    )
    args = parser.parse_args()

    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    base_timestamp = get_last_monday(BASE_TIME)

    traj_meta_dir = args.traj_meta_dir
    if args.author_processed_dir:
        traj_meta_dir = traj_meta_dir or os.path.join(
            args.author_processed_dir, "traj_meta"
        )

    print(
        f"=== [trajmamba-preprocess] {args.city}: loading author compressed corpora from {traj_meta_dir}"
    )
    stores, borders = {}, None
    for split, pattern in AUTHOR_H5.items():
        if split == "test_keep0" and args.skip_search_corpus:
            continue
        h5_path = os.path.join(traj_meta_dir, pattern.format(city=args.city))
        l2_dir = out_dir / "l2" / f"{split}_arrow"
        if not l2_dir.exists():
            convert_h5(h5_path, l2_dir)
        ds = TrajectoryDataset.load(l2_dir)
        if split == BORDER_SOURCE:
            store = TripColumnarStore.from_l2(ds, base_timestamp=base_timestamp)
            borders = store.borders
        else:
            store = TripColumnarStore.from_l2(
                ds, base_timestamp=base_timestamp, borders=borders
            )
        stores[split] = store
        store.save(out_dir / f"{split}.arrow")
        n_points = int(store.lengths(np.arange(len(store))).sum())
        print(
            f"  {split}: {n_points} points -> {len(store)} trips, "
            f"max_len={int(store.lengths(np.arange(len(store))).max())}"
        )

    print(f"=== [trajmamba-preprocess] loading poi/road tables for {args.city}")
    if args.small_samples_dir:
        tables = load_small_sample_tables(args.small_samples_dir, args.city)
    elif args.city == "small_chengdu":
        # 冒烟：小语料 trip 的 road id ⊂ chengdu 全量路网（4315），embedding 与
        # poi_coors 与作者 samples npy 逐位一致，直接用全量表
        tables = load_unite_tables("chengdu")
    else:
        tables = load_unite_tables(args.city)
    stage_model_inputs(
        tables,
        out_dir,
        stores[BORDER_SOURCE],
        traj_meta_dir=traj_meta_dir,
        city=args.city,
        base_timestamp=base_timestamp,
    )

    # search meta：从开放表确定性再生（作者 search-meta npz 不再接受）
    if args.author_processed_dir and not args.skip_search_corpus:
        regenerate_search_meta(
            author_processed_dir=args.author_processed_dir,
            traj_meta_dir=traj_meta_dir,
            out_dir=out_dir / "search_meta",
            city=args.city,
            base_timestamp=base_timestamp,
            num_target=args.num_target,
            num_negative=args.num_negative,
            same_od_thres=args.same_OD_thres,
        )

    print(f"=== [trajmamba-preprocess] done -> {out_dir}")


if __name__ == "__main__":
    main()
