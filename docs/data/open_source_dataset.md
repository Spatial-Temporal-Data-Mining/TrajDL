---
jupytext:
  text_representation:
    extension: .md
    format_name: myst
    format_version: 0.13
    jupytext_version: 1.16.6
kernelspec:
  display_name: Python 3 (ipykernel)
  language: python
  name: python3
---

# Open Source Datasets

```{attention}

Before the 1.0.0 release, the content of this document may change.

```

TrajDL provides a public dataset interface that helps users manage public datasets such as Gowalla and Porto. Users can quickly download the raw datasets through these interfaces, and `TrajDL` builds caches to speed up subsequent dataset loading.

Below we introduce these public datasets and how to use them.

The documentation build executes the code cells on this page with `n_rows`-truncated loads so the build fits memory-capped environments; the scale figures quoted in the prose describe the full demo tables, while the executed cell outputs show the truncated prefix.

+++

## Gowalla dataset

[Gowalla](https://snap.stanford.edu/data/loc-gowalla.html) is a location-based social network where users share their locations by checking in. Each check-in records the time of the check-in (Timestamp), the place (Location), and the GPS position (Point), where every location has a unique location id. In this way, one user's check-in places over a period of time form a location sequence. The raw Gowalla data can be loaded as follows:

```{code-cell} ipython3
from trajdl.datasets.open_source.conf import GowallaDataset

# Load the Gowalla dataset's metadata and print it
gowalla = GowallaDataset()
print(gowalla)

# Load the data as a polars DataFrame
df_gowalla = gowalla.load(return_as="pl", n_rows=200_000)
df_gowalla.head()
```

Running the command above shows the information TrajDL defines for the public dataset, including the dataset name, the data size, the SHA-256 hash, and the repository locations on the two hubs (HuggingFace / ModelScope-CN).

The `return_as` parameter controls the data type returned by the `load` method: `polars.DataFrame` (the default, suited to high-performance data processing) or `pyarrow.Table` (suited to efficient data storage, reading, and transfer). These two forms are the whole TrajDL table surface, and they convert into one another with a single zero-copy call — `df.to_arrow()` from polars, `pl.from_arrow(table)` the other way — so users can pick the return type that fits their needs.

+++

## Porto dataset

The [Porto](https://huggingface.co/datasets/Davidham3/Porto_Taxi_Trajectory) dataset collects the full-year trajectories (2013-7-1 to 2014-6-30) of 442 taxis running in the city of Porto, Portugal. The original Kaggle dataset link is now dead (404); `TrajDL` serves the same data hub-only from the HuggingFace / ModelScope dual hubs (repo `Davidham3/Porto_Taxi_Trajectory`; see below for switching the download source). The raw Porto dataset can be loaded as follows:

```{code-cell} ipython3
from trajdl.datasets.open_source.conf import PortoDataset

# Load the Porto dataset's metadata and print it
porto = PortoDataset()
print(porto)

# Return as a polars.DataFrame and show the first two rows
df_porto = porto.load(return_as="pl", n_rows=200_000)
df_porto.head(2)
```

The meaning of each field of the raw data is as follows:
|Column|Type|Description|
|-------|------|-----|
|TRIP_ID|String|Unique identifier of each trip|
|CALL_TYPE|Char|Identifies how this service was called, one of three values:<br> &nbsp; 1. "A": the trip was called from the central dispatcher<br> &nbsp; 2. "B": the trip requested a taxi at a specific stand<br> &nbsp; 3. "C": "other"|
|ORIGIN_CALL|Integer|Unique identifier of a phone number that requested the service at least once. If CALL_TYPE='A', it identifies the customer of the trip|
|ORIGIN_STAND|Integer|Unique identifier of a taxi stand. If CALL_TYPE="B", it identifies the starting point of the trip|
|TAXI_ID|Integer|Unique identifier of the taxi driver of each trip|
|TIMESTAMP|Integer|Unix timestamp in seconds indicating the start time of the trip|
|DAY_TYPE|Char|Type of day at the start of the trip, one of three values: <br> &nbsp; 1. "B": the trip starts on a holiday or other special day<br> &nbsp; 2. "C": the trip starts on the day before a type-B day<br> &nbsp; 3. "C": other (normal day, weekday, weekend)
|MISSING_DATA|Boolean|The value is FALSE when the GPS data stream collected for the trip is complete; otherwise it is TRUE|
|POLYLINE|String|String representation of the list of GPS coordinates (WGS84 coordinate system), with the string delimited by "[" and "]" at the beginning and the end|

+++

## Foursquare NYC / TKY datasets

The TSMC2014 dataset from Foursquare contains user check-in records for two cities, New York (NYC) and Tokyo (TKY), and is the common benchmark data for next-location-prediction algorithms such as TALE and CTLE. `TrajDL` provides one dataset class per city; the two share the same raw zip file:

```{code-cell} ipython3
from trajdl.datasets.open_source import FoursquareNYCDataset, FoursquareTKYDataset

ds = FoursquareNYCDataset()
df_nyc = ds.load(return_as="pl", n_rows=200_000)
df_nyc.head()
```

`TrajDL` returns a **faithful transformation of the raw public data**: only dtype normalization is applied, with no filtering or interpretation at all (the hub layer follows the "raw data distribution" principle, with the same semantics as Gowalla / Porto). The TALE paper's preprocessing rules (a POI must be visited by at least 5 distinct users, a user must have at least 10 check-ins, plus 9 users additionally removed by the authors) are algorithm-level preprocessing and are applied by the TALE benchmark reproduction pipeline `python/trajdl/datasets/open_source/tale_reproduction.py` on top of the raw cache — the results match the authors' published `nyc.h5` / `tky.h5` row by row (NYC: 1,077 users / 3,908 POIs / 82,091 check-ins; TKY: 2,290 users / 7,057 POIs / 389,063 check-ins).

The raw data has 227,428 rows (NYC) / 573,703 rows (TKY); the meaning of each field is as follows:
|Column|Type|Description|
|-------|------|-----|
|user_id|Int64|user id|
|poi_id|String|hex id of the Foursquare venue|
|category_id|String|hex id of the venue category|
|category_name|String|venue category name|
|lat / lng|Float64|latitude / longitude of the venue|
|tz_offset_min|Int32|time-zone offset of the check-in location (minutes)|
|utc_time|String|check-in time (UTC, raw text preserved, not parsed)|

`FoursquareTKYDataset` is used in exactly the same way and returns the TKY city data.

+++

## Foursquare JKT / IST datasets

The TIST2015 global dataset from Foursquare (2012-04 to 2014-01, 4,838,473 raw check-ins / 3,680,126 venues in total) covers the two cities of Jakarta (JKT) and Istanbul (IST) and is also benchmark data from the TALE paper. `TrajDL` provides one dataset class per city; the two share the same raw zip file:

```{code-cell} ipython3
from trajdl.datasets.open_source import FoursquareISTDataset, FoursquareJKTDataset

ds = FoursquareJKTDataset()
df_jkt = ds.load(return_as="pl", n_rows=200_000)
df_jkt.head()
```

`TrajDL` returns a **faithful transformation of the raw public data**: the TIST2015 check-in file is global (the two cities share the same raw cache); the global check-in table is kept row by row (including rows whose timestamps cannot be parsed), and coordinate/category attributes are filled in by joining the authors' published POI table on poi_id (the check-in file itself carries no coordinates). The TALE paper's city extraction (the circle reverse-fitted against the authors' published h5 files) and filtering rules are algorithm-level preprocessing and are applied by `python/trajdl/datasets/open_source/tale_reproduction.py`: consistency with the authors' published `jkt.h5` / `ist.h5` is only statistical rather than row by row (row-count deviation +0.22% / +1.90%, POI-set Jaccard 0.9865 / 0.9468; JKT: 8,798 users / 13,200 POIs / 537,982 check-ins, IST: 29,539 users / 22,037 POIs / 2,197,543 check-ins). To reproduce the authors' published data exactly, use the authors' h5 files.

The raw data has 33,263,633 rows; the meaning of each field is as follows:
|Column|Type|Description|
|-------|------|-----|
|user_id|Int64|user id|
|poi_id|String|hex id of the Foursquare venue|
|utc_time|String|check-in time (UTC, raw text preserved, not parsed)|
|tz_offset_min|Int64|time-zone offset of the check-in location (minutes)|
|lat / lng|Float64|latitude / longitude of the venue (filled in by joining the POI table)|
|category_name|String|venue category name (the TIST2015 raw data has no per-entry category id)|
|country|String|country code where the venue is located|

`FoursquareISTDataset` is used in exactly the same way and returns the IST city data.

+++

## UniTE Chengdu / Xian road-network datasets

[UniTE](https://arxiv.org/abs/2407.12550) (TKDE'25) provides **road-network-matched** trajectory data for the two cities of Chengdu and Xian (processed by the authors in cooperation with Didi; not raw GPS). `TrajDL` stores it as **multi-table h5**, one dataset class per city, and the caching-layer principle is **as raw as possible**: every h5 table is faithfully dumped to parquet (column sets, row order, and dtypes untouched), with no splitting/filtering/resampling; sample construction is always done at the benchmark layer (`scripts/benchmark/common/scripts/samples.py`). The one structural normalization is the `trips` table's storage shape: the h5 stores it point-grain (one row per GPS point), but its explicit `trip` + `seq_i` keys declare the trip as the record, so the cache stores **one row per trip** with list columns — `seq` (a list of `[longitude, latitude]` pairs), `time` (`timestamp[ns]`), `road` (`int64`) and `road_prop` (`double`), every field non-nullable (both cities measured null-free). `seq_i` is a pure within-trip order key and is replaced by the list index; the stored point order is the contract. Reading `table="trips"` therefore returns one row per trip (chengdu: 140,000 rows).

```{code-cell} ipython3
from trajdl.datasets.open_source.conf import UniteChengduDataset, UniteXianDataset

ds = UniteChengduDataset()
# Multi-table dataset: select the table to load with the table= parameter
df_trips = ds.load(return_as="pl", table="trips", n_rows=200_000)
df_trips.head()
```

The table set of each city is as follows (secondary tables are read with `load(table="trip_info")` etc.):

| City | Tables | Scale |
|-------|------|-----|
| chengdu | `trips` / `trip_info` / `road_info` / `network_info` / `pois` | 140,000 trips / 18,832,411 points / 4,315 roads / 8,276+ drivers (2018-09-29 ~ 10-10) |
| xian | `trips` / `trip_info` / `road_info` / `pois` | 110,000 trips / 9,514,287 points (the release version has no `network_info` table) |

The **POI/road embedding tables** of both cities are also provided (shared by the TransferTraj / TrajMamba pre-training, containing the two tables `road_embed` and `poi_embed`):

```{code-cell} ipython3
from trajdl.datasets.open_source.conf import UniteChengduEmbeddingDataset, UniteXianEmbeddingDataset

emb = UniteChengduEmbeddingDataset()
df_road_embed = emb.load(return_as="pl", table="road_embed")
```

`UniteXianDataset` / `UniteXianEmbeddingDataset` are used in exactly the same way. These two cities are the benchmark data for TrajDL's evaluation framework (the UniTE downstream 4 tasks) and for the road-network-branch algorithms (TrajMamba, TransferTraj).

In the UniTE benchmark, the location vocabularies of both branches (grid cells and roads) are fitted over the location sets of the train + valid + test splits (transductive; labels are never read), the same semantics as the authors building embedding rows for the whole location space; the only difference is that the embedding rows the authors build for cells/roads that never appear in any trip are not built by TrajDL.

## WorldTrace dataset

[UniTraj](https://arxiv.org/abs/2502.13587) (NeurIPS 25) releases **WorldTrace**: 2.45 M map-matched trajectories (~880 M processed points, 70 countries) built from GPS-Trace and ports. The authors publish it on both hubs as `OpenTrace/WorldTrace`, and `TrajDL` ships a dataset class for exactly that hub face: two release archives, per-file size + SHA-256 pins (cross-checked identical between HuggingFace and ModelScope), and a Parquet cache that parses the archive payloads without filtering or feature engineering.

| Table | Raw file | Layout | Scale |
|-------|----------|--------|-------|
| `trajectory` (primary) | `Trajectory.zip` | one CSV per trajectory: `time`, raw/matched coordinates, `osm_way_id`, `matched_distance`, `matched_type` | 2,451,299 files / ~880 M points (cached **one row per trajectory** — the corpus's semantic unit — with the point sequence in list columns: `seq`/`matched_seq` as longitude-first `[longitude, latitude]` pair lists, `time`/`altitude`/`osm_way_id`/`matched_distance`/`matched_type` as lists, joined to `meta` by `file`; exploding points is the cheap load-time step) |
| `meta` | `Meta.zip` | one GPS-Trace metadata JSON per trajectory | 2,451,299 files (cached verbatim as `file` / `json` text — the export's field schema varies per file, reading fields stays the consumer's `json.loads`) |

The two tables join on the `file` column (the numeric corpus file stem). Because the materialized tables run to tens of GB, `cache()` builds each archive through a segmented parallel pipeline — the zip central directory is planned into contiguous member-range tasks, worker processes parse them with `pyarrow.csv` into frozen-schema Arrow batches, and one background ParquetWriter per table consumes the results in strict archive order (row order == zip member order by construction; two builds are byte-identical). The whole-corpus content pins were harvested on a corpus-sized machine against this artifact and live in `WorldTraceDataset.mmh3_tables`.

```python
# Sizes below are why this section is not an executing code-cell: the first
# load() downloads ~35 GB of archives.
from trajdl.datasets.open_source import WorldTraceDataset

ds = WorldTraceDataset()
ds.download()  # TRAJDL_DATASET_SOURCE=huggingface|modelscope picks the hub
df = ds.load(n_rows=1_000)  # trajectory table, one row per trajectory
meta = ds.load(table="meta", n_rows=10)
```

The published `trajectory_sample.csv` at the hub repo root is a window onto the corpus — byte-identical to the entry `data/yuanshao/OpenTrace/Trajectory/7635833.csv` inside the digest-pinned `Trajectory.zip` — which is what the unitraj benchmark's conversion-calibration tests bridge against (see `scripts/benchmark/unitraj/README.md`).

+++

## Download source selection (HuggingFace / ModelScope-CN)

`TrajDL`'s public datasets are downloaded only from the two hubs [HuggingFace](https://huggingface.co) and [ModelScope](https://modelscope.cn) (**hub-only distribution**; direct raw-URL links have been deprecated). The files in the two hubs' repositories are byte-identical, and integrity is guaranteed by SHA-256 verification. The library deliberately does no automatic multi-source fallback, so the data provenance of an experiment stays fixed and reproducible.

### Method 1: switch the download source via an environment variable

The download source defaults to `huggingface`. If your network environment cannot reach HuggingFace directly (e.g. behind a network firewall), you can switch to ModelScope, which is reachable from domestic networks:

```bash
export TRAJDL_DATASET_SOURCE=modelscope
```

If you prefer a HuggingFace mirror site, you can also configure it:

```bash
export HF_ENDPOINT=https://hf-mirror.com
```

Then run your `TrajDL` code as usual, for example

```python
from trajdl.datasets.open_source.conf import GowallaDataset

ds = GowallaDataset()
ds.load(return_as="pl", n_rows=200_000).head()
```

### Method 2: specify the download source explicitly in code

```python
from trajdl.datasets.open_source.conf import GowallaDataset

ds = GowallaDataset()
ds.load(return_as="pl", source="modelscope", n_rows=200_000).head()
```

The `source` parameter has higher priority than the `TRAJDL_DATASET_SOURCE` environment variable and supports only the two values `huggingface` and `modelscope`.

### Method 3: offline loading after downloading the dataset yourself

First download the dataset to any directory, e.g. `datasets/loc-gowalla_totalCheckins.txt.gz`, and then you can load the data with the code below.

```python
from trajdl.datasets.open_source.conf import GowallaDataset

original_dataset_path = "datasets/loc-gowalla_totalCheckins.txt.gz"

ds = GowallaDataset()
ds.load(return_as="pl", original_dataset_path=original_dataset_path, n_rows=200_000).head()
```

```{note}

1. Datasets are cached under `~/.cache/trajdl/dataset/`, and the hub SDKs' download caches are redirected to `~/.cache/trajdl/hub/`, so no double storage is produced.
2. After a download completes, the file size and SHA-256 are verified; if verification fails, the corrupted file is deleted and an error is raised whose message includes the expected/actual hash values and recovery suggestions.
3. Behind a network firewall, `export TRAJDL_DATASET_SOURCE=modelscope` is recommended (the ModelScope-CN mirror is reachable from domestic networks).
```

+++

## Converting public datasets to LocSeq or Trajectory

The base data structures of `TrajDL` are `LocSeq` and `Trajectory`. After loading a public dataset, users usually run some data processing of their own; once the data has been fully processed, it can be converted into `LocSeq` or `Trajectory` for downstream use.

+++

### Converting Gowalla to LocSeq and LocSeqDataset

```{code-cell} ipython3
# We will use the Polars API for data processing
import polars as pl

from trajdl import LocSeq
from trajdl.datasets.open_source.conf import GowallaDataset

df = GowallaDataset().load(n_rows=200_000)
df.head()
```

```{code-cell} ipython3
# Split the check-in times by day: 1 user's locations within 1 day form 1 location sequence
df_locseqs = (
    df
    .with_columns(pl.col("check_in_time").dt.strftime("%Y%m%d").alias("ds"))
    .group_by("user_id", "ds")
    .agg(pl.col("loc_id").sort_by(pl.col("check_in_time")).alias("loc_seq"))
    .select("user_id", "ds", "loc_seq")
)
df_locseqs.head()
```

```{code-cell} ipython3
# Take the first 10 sequences and construct List[LocSeq] and LocSeqDataset

from trajdl import LocSeq
from trajdl.datasets import LocSeqDataset

# Iterate over the first 10 rows of the dataframe, convert each into a LocSeq, and set entity_id to the user id
locseqs = []
for user_id, _, loc_seq in df_locseqs.head(10).iter_rows():
    locseqs.append(LocSeq.from_list(seq=loc_seq, entity_id=user_id))
locseqs
```

Then convert it into a LocSeqDataset

```{code-cell} ipython3
ds = LocSeqDataset.init_from_seqs(locseqs)
ds
```

```{code-cell} ipython3
ds.schema()
```

```{code-cell} ipython3
ds.seq
```

### Converting Porto to Trajectory and TrajectoryDataset

`TrajectoryDataset` is built with the same approach; we use the `Porto` dataset as an example.

```{code-cell} ipython3
from trajdl.datasets.open_source.conf import PortoDataset

df = PortoDataset().load(n_rows=200_000)
df.head(2)
```

```{code-cell} ipython3
from trajdl import CoordinateSystem, Trajectory
from trajdl.datasets import TrajectoryDataset
```

```{code-cell} ipython3
trajs = []
for polyline in df.head(10)["POLYLINE"]:
    trajs.append(Trajectory.from_numpy(polyline.to_numpy(), CoordinateSystem.Wgs84))
trajs[:2]
```

```{code-cell} ipython3
ds = TrajectoryDataset.init_from_seqs(trajs)
ds
```

```{code-cell} ipython3
ds.schema()
```

```{tip}

This section covered the public datasets managed by `TrajDL` and how to convert a public dataset into `BaseSeq` and `BaseArrowDataset`. When working with your own data, you can likewise build a `BaseArrowDataset` with ease through `BaseSeq`.

```
