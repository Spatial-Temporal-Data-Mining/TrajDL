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

"""UniTE dataset configurations (road-network h5 dumps + POI/road embeddings).

The full UniTE family — the multi-table Chengdu/Xian h5 datasets and the
Chengdu/Xian POI/road embedding datasets — kept in one module so the family
can be handled as a unit. Split from ``conf.py`` (release pre-rule: one
module per dataset family); ``conf.py`` re-exports the four public classes
for import compatibility.
"""

import logging
import os
import warnings
from dataclasses import dataclass, replace
from typing import ClassVar, Final

import numpy as np
import pyarrow as pa
import pyarrow.compute as pc

from .conf_base import OpenSourceDataset, pin_zero_null_flags
from .h5_frame import read_fixed_frame_store
from .hasher import Hasher
from .hub import (
    HUGGINGFACE,
    HubFile,
    build_download_error_message,
    download_hub_file,
    resolve_source,
)
from .names import (
    UNITE_CHENGDU,
    UNITE_CHENGDU_EMBEDDING,
    UNITE_XIAN,
    UNITE_XIAN_EMBEDDING,
)
from .utils import remove_path

logger = logging.getLogger(__name__)

# ---------------------------------------------------------------------------
# trips table storage contract: ONE ROW PER TRIP (semantic-unit law, owner
# ruling 2026-12-03)
#
# The authors' h5 stores ``trips`` point-grain (one row per GPS point). The
# data itself declares the record: an explicit ``trip`` key plus a within-trip
# ``seq_i`` order key — trip is the record, so the cache stores one row per
# trip with list columns, matching the Porto house shape (coordinates merged
# into ``[longitude, latitude]`` pairs, longitude first, house ruling F6).
# ---------------------------------------------------------------------------

#: point-grain key column: the trip id (row order = order of first appearance)
TRIP_KEY: Final[str] = "trip"
#: point-grain order column, consumed by the reshape (see ``points_to_trip_rows``)
POINT_ORDER_KEY: Final[str] = "seq_i"
#: longitude column of the point-grain stream
POINT_LNG: Final[str] = "lng"
#: latitude column of the point-grain stream
POINT_LAT: Final[str] = "lat"
#: trip-grain coordinate column: list of two-element [longitude, latitude]
#: pairs (longitude first, the same F6 convention pinned for Porto)
SEQ_COLUMN: Final[str] = "seq"

#: Reference Arrow schema of the trip-grain ``trips`` table (both cities carry
#: exactly this shape; measured fact: every column of the point-grain stream
#: of both cities has zero nulls and zero NaNs, so every field — list columns
#: and their elements included — is pinned non-nullable, and
#: :func:`points_to_trip_rows` refuses a stream that violates this).
#: ``time`` keeps the raw h5 dtype ``timestamp[ns]``; ``road`` is ``int64``
#: and ``road_prop`` ``double``, both verbatim from the h5 layout.
TRIPS_TABLE_SCHEMA: Final[pa.Schema] = pa.schema(
    [
        pa.field(TRIP_KEY, pa.int64(), nullable=False),
        pa.field(
            SEQ_COLUMN,
            pa.large_list(
                pa.field(
                    "element",
                    pa.list_(pa.field("element", pa.float64(), nullable=False), 2),
                    nullable=False,
                )
            ),
            nullable=False,
        ),
        pa.field(
            "time",
            pa.large_list(pa.field("element", pa.timestamp("ns"), nullable=False)),
            nullable=False,
        ),
        pa.field(
            "road",
            pa.large_list(pa.field("element", pa.int64(), nullable=False)),
            nullable=False,
        ),
        pa.field(
            "road_prop",
            pa.large_list(pa.field("element", pa.float64(), nullable=False)),
            nullable=False,
        ),
    ]
)


def _pair_list_type(inner_nullable: bool = False) -> pa.LargeListType:
    return pa.large_list(
        pa.field(
            "element",
            pa.list_(pa.field("element", pa.float64(), nullable=inner_nullable), 2),
            nullable=inner_nullable,
        )
    )


def _trip_grain_schema(points: pa.Table) -> pa.Schema:
    """Schema of the trip-grain output for one point-grain stream.

    Identical to :data:`TRIPS_TABLE_SCHEMA` for the shipped UniTE corpus;
    derived column-wise (non-nullable everywhere) so that a stream without the
    optional columns still gets the same flag discipline.
    """
    fields = [
        pa.field(TRIP_KEY, points.schema.field(TRIP_KEY).type, nullable=False),
        pa.field(SEQ_COLUMN, _pair_list_type(), nullable=False),
    ]
    for name in points.column_names:
        if name in (TRIP_KEY, POINT_ORDER_KEY, POINT_LNG, POINT_LAT):
            continue
        fields.append(
            pa.field(
                name,
                pa.large_list(
                    pa.field("element", points.schema.field(name).type, nullable=False)
                ),
                nullable=False,
            )
        )
    return pa.schema(fields)


def points_to_trip_rows(points: pa.Table) -> pa.Table:
    """Reshape the point-grain trips stream into one row per trip.

    Input: the ``trips`` frame of the authors' h5 — one row per point, with
    the explicit record key ``trip``, the within-trip order key ``seq_i``,
    the coordinates ``lng`` / ``lat`` (merged here into two-element
    ``[longitude, latitude]`` pairs under :data:`SEQ_COLUMN`, longitude first),
    and any number of further point columns (``time``, ``road``,
    ``road_prop`` in the shipped corpus), which pass through unchanged as
    list columns of the same name and element type.

    Output: one row per trip. The list index replaces ``seq_i``: it is dropped
    from storage because it is a pure order key and the stored point order is
    the contract (measured: chengdu ``seq_i`` is exactly the in-run
    ``0..n-1``; the xian release export carries a gapped original index that
    is strictly ascending within a trip — the order it encodes survives as
    the list position, the gap values themselves are dropped). Trip rows keep
    the first-appearance order of the input; grouping is positional run
    detection — no dict or set iteration is involved, so the row order is
    deterministic by construction.

    Machine-enforced preconditions (all raise :class:`ValueError`):

    - ``trip``, ``seq_i``, ``lng`` and ``lat`` columns exist and contain no
      nulls; no other column contains nulls either — the shipped schema pins
      every field non-nullable (measured zero nulls in both cities), so an
      unexpected null dies here instead of landing in the cache;
    - ``seq_i`` is a signed integer column strictly ascending within a trip
      (this is what licenses dropping it as an order key);
    - every trip id forms exactly one contiguous run (trip-major storage
      order); non-contiguous storage would silently reorder points;
    - ``lng`` / ``lat`` are floating point (stored as ``double``; NaN passes
      through as NaN, it is not a null and the measured corpus has neither).

    Parameters
    ----------
    points : pa.Table
        Point-grain trips stream, in storage order.

    Returns
    -------
    pa.Table
        Trip-grain table (columns: ``trip``, :data:`SEQ_COLUMN`, then the
        remaining input columns in their original order).
    """
    names = points.column_names
    missing = [
        c for c in (TRIP_KEY, POINT_ORDER_KEY, POINT_LNG, POINT_LAT) if c not in names
    ]
    if missing:
        raise ValueError(
            f"point-grain trips stream is missing required column(s) {missing}; "
            f"columns found: {names}"
        )
    n = points.num_rows
    if n == 0:
        raise ValueError("point-grain trips stream is empty; nothing to group")
    nulls = {
        name: points.column(name).null_count
        for name in names
        if points.column(name).null_count > 0
    }
    if nulls:
        raise ValueError(
            f"point-grain trips stream carries nulls {nulls}, but the trip-grain "
            "trips schema pins every field non-nullable (measured zero nulls in "
            "the shipped corpus); refusing to write a cache that violates its "
            "own schema contract"
        )
    for coord in (POINT_LNG, POINT_LAT):
        if not pa.types.is_floating(points.schema.field(coord).type):
            raise ValueError(
                f"{coord} must be a floating point column, got "
                f"{points.schema.field(coord).type}"
            )
    order = points.column(POINT_ORDER_KEY)
    if not pa.types.is_signed_integer(order.type):
        raise ValueError(
            f"{POINT_ORDER_KEY} must be a signed integer order key, got {order.type}"
        )

    trip_arr = points.column(TRIP_KEY).combine_chunks()
    trip_np = trip_arr.to_numpy(zero_copy_only=False)
    order_np = order.combine_chunks().to_numpy(zero_copy_only=False)
    starts = np.flatnonzero(np.concatenate(([True], trip_np[1:] != trip_np[:-1])))
    if np.unique(trip_np).size != starts.size:
        raise ValueError(
            "point-grain trips stream is not trip-contiguous: a trip id appears "
            "in more than one run, which the one-row-per-trip storage contract "
            "cannot represent without reordering points"
        )
    within_run = np.ones(n - 1, dtype=bool)
    within_run[starts[1:] - 1] = False
    if not np.all(order_np[1:][within_run] > order_np[:-1][within_run]):
        raise ValueError(
            f"{POINT_ORDER_KEY} is not strictly ascending within every trip; the "
            "list index cannot replace a non-monotonic order key"
        )

    offsets = np.append(starts, n)
    key = pc.take(trip_arr, pa.array(starts, type=pa.int64()))
    arrays = {TRIP_KEY: key}

    pairs = np.empty(2 * n, dtype=np.float64)
    pairs[0::2] = points.column(POINT_LNG).to_numpy(zero_copy_only=False)
    pairs[1::2] = points.column(POINT_LAT).to_numpy(zero_copy_only=False)
    pair_values = pa.FixedSizeListArray.from_arrays(
        pa.array(pairs, type=pa.float64()), 2
    )
    arrays[SEQ_COLUMN] = pa.LargeListArray.from_arrays(
        pa.array(offsets, type=pa.int64()), pair_values
    )
    for name in names:
        if name in (TRIP_KEY, POINT_ORDER_KEY, POINT_LNG, POINT_LAT):
            continue
        arrays[name] = pa.LargeListArray.from_arrays(
            pa.array(offsets, type=pa.int64()), points.column(name).combine_chunks()
        )
    return pa.table(arrays).cast(_trip_grain_schema(points))


def trip_rows_to_points(trips: pa.Table) -> pa.Table:
    """Inverse of :func:`points_to_trip_rows`: explode to one row per point.

    Emits the point-grain stream in storage order — ``trip`` repeated per
    point, then the list columns expanded, the :data:`SEQ_COLUMN` pair column
    splitting back into ``lng`` / ``lat``. ``seq_i`` is not re-emitted: the
    list index is its replacement (the raw xian gap values are not
    reconstructible; see the class docstring). Requires the non-null list
    columns the trip-grain schema pins, and equal lengths across the list
    columns of every row.

    Parameters
    ----------
    trips : pa.Table
        Trip-grain trips table (one row per trip).

    Returns
    -------
    pa.Table
        Point-grain table (columns: ``trip``, ``lng``, ``lat`` — the split
        :data:`SEQ_COLUMN` — then one column per stored list column in
        storage order).
    """
    names = [field.name for field in trips.schema]
    if TRIP_KEY not in names or SEQ_COLUMN not in names:
        raise ValueError(
            f"trip-grain trips table must carry {TRIP_KEY!r} and {SEQ_COLUMN!r} "
            f"columns; found {names}"
        )
    list_cols = [
        name
        for name in names
        if name != TRIP_KEY and pa.types.is_nested(trips.schema.field(name).type)
    ]
    if not list_cols:
        raise ValueError("trip-grain trips table has no list columns to explode")
    lengths = None
    for name in list_cols:
        column = trips.column(name)
        if column.null_count > 0:
            raise ValueError(
                f"column {name} has {column.null_count} null rows; the trip-grain "
                "trips schema pins every list column non-nullable"
            )
        row_lengths = pc.list_value_length(column).to_numpy(zero_copy_only=False)
        if lengths is None:
            lengths = row_lengths
        elif not np.array_equal(lengths, row_lengths):
            raise ValueError(
                f"list columns {list_cols} disagree on per-trip point counts "
                "(first divergence at trip row "
                f"{int(np.flatnonzero(lengths != row_lengths)[0])})"
            )
    for name in names:
        if name not in list_cols and name != TRIP_KEY:
            raise ValueError(
                f"column {name} is neither the trip key nor a list column; the "
                "trip-grain trips schema allows only list columns besides the key"
            )

    trip_np = trips.column(TRIP_KEY).combine_chunks().to_numpy(zero_copy_only=False)
    arrays = {TRIP_KEY: pa.array(np.repeat(trip_np, lengths))}
    for name in names:
        if name == TRIP_KEY:
            continue
        flat = pc.list_flatten(trips.column(name).combine_chunks())
        if name == SEQ_COLUMN:
            pairs = pc.list_flatten(flat).to_numpy(zero_copy_only=True)
            arrays[POINT_LNG] = pa.array(pairs[0::2])
            arrays[POINT_LAT] = pa.array(pairs[1::2])
        else:
            arrays[name] = flat
    return pa.table(arrays)


@dataclass
class _UniteHDataset(OpenSourceDataset):
    """Base class for the multi-table UniTE h5 datasets.

    Cache-layer principle: **as raw as possible** — every h5 table is
    faithfully dumped into parquet with column sets and dtypes unchanged
    (``time`` keeps ``datetime64``), with no splitting/filtering/resampling/
    feature engineering; sample construction always happens in the benchmark
    layer (``scripts/benchmark/common/scripts/samples.py``).

    The one structural normalization is the ``trips`` table's storage shape
    (owner ruling 2026-12-03, semantic-unit law): the authors' h5 stores it
    point-grain, but its explicit ``trip`` + ``seq_i`` keys declare the trip
    as the record, so the cache stores **one row per trip** with list columns
    — ``seq`` (list of two-element ``[longitude, latitude]`` pairs, longitude
    first, the F6 convention also pinned for Porto), ``time``
    (``timestamp[ns]``, the raw h5 unit), ``road`` (``int64``) and
    ``road_prop`` (``double``). ``seq_i`` is dropped from storage: it is a
    pure within-trip order key replaced by the list index. Measured facts
    behind that claim: chengdu ``seq_i`` is exactly the in-run ``0..n-1``;
    the xian release export carries a gapped original index (0, 1, 3, 5, ...)
    that is strictly ascending within every trip — the order survives as the
    list position, the gap values do not. Row order is contracted: trip rows
    follow the first-appearance order of the h5 stream (measured: strictly
    ascending trip ids in both cities), points inside a trip follow storage
    order; :func:`points_to_trip_rows` enforces trip-contiguity and the
    ascending ``seq_i`` at build time, and :func:`trip_rows_to_points` is the
    documented flatten face back to point grain. Every column of both cities'
    point-grain streams was measured null-free and NaN-free, so every field
    of :data:`TRIPS_TABLE_SCHEMA` is pinned non-nullable — a future corpus
    carrying nulls dies in ``cache()`` instead of drifting the schema.

    The h5 is an HDFStore fixed-format dump from the upstream tooling, read
    directly with PyTables (:func:`~trajdl.datasets.open_source.h5_frame.read_fixed_frame_store`).
    The one dtype normalization: ``road_info.level`` mixes
    ``str`` and ``list[str]`` in the raw dump, so the column is stored as
    ``large_list<large_string>`` and scalar strings are promoted to
    one-element lists (measured: 21 mixed rows in chengdu, 11 in xian). The
    retired cache comma-joined the lists into one string — lossy, since a
    level string containing commas was then indistinguishable from a joined
    list; the list storage keeps the raw structure exactly. Verified no
    production consumer reads ``road_info.level``.

    Every column of every table of both cities was measured null-free over the
    shipped hub corpus, so ``cache()`` runs the whole frame set
    through :func:`pin_zero_null_flags` (ruling D2): the non-nullable schema
    is writer-enforced, and a future corpus growing a null dies at the build
    instead of drifting the cache.

    TABLES is declared per city: chengdu includes network_info, the xian release h5 has no such
    table. Auxiliary tables are read via ``load(table="trip_info")`` etc. (a directory-style
    cache, one parquet per table).
    """

    def cache(self) -> None:
        tables = read_fixed_frame_store(self.path)
        tables["trips"] = points_to_trip_rows(tables["trips"])
        tables = {
            name: pin_zero_null_flags(
                table,
                table.column_names,
                where=f"{self.dataset_name} {name}",
            )
            for name, table in tables.items()
        }
        self._write_cache(tables)


@dataclass
class UniteChengduDataset(_UniteHDataset):
    """UniTE Chengdu road-network matched trajectories (processed data from the Didi collaboration, not raw GPS; 2018-09-29 ~ 10-10).

    Data facts: 140,000 trips / 18,832,411 points / 4,315 roads / 8,276+ drivers; it cannot be
    strictly reconciled with the 121,394 / 3.03M in the paper's Table I. The
    splitting/filtering basis follows the UniTE data.py code.
    """

    TABLES: ClassVar[tuple[str, ...]] = (
        "trips",
        "trip_info",
        "road_info",
        "network_info",
        "pois",
    )
    mmh3_tables: ClassVar[dict[str, str]] = {
        "trips": "c989a2d7ae632bd4498f6fa42af7d7ad",
        "trip_info": "e81c0e5b1fe9c84b1fab657db5526f2a",
        "road_info": "146a63964c48f58775b65d561438d658",
        "network_info": "5a01421281d271433a8c4fa8bd7c9b72",
        "pois": "421be3c05488578bd62b27b9d5743913",
    }
    dataset_name: str = UNITE_CHENGDU
    size: int = 1221409120
    sha256_original: str = (
        "591b27e3a480a5b9346c7bfe0a3240d9ac944bdf1909ce520bb69e15fcfa219e"
    )
    hf: HubFile = HubFile(
        repo_id="Davidham3/UniTE-chengdu",
        filename="chengdu.h5",
        revision="5d3f46934e88b4d3a67659a0b3dad131d18be910",
    )
    ms: HubFile = HubFile(
        repo_id="Davidham3/UniTE-chengdu",
        filename="chengdu.h5",
        revision="e7c0a4329ade9d7d3b495d66d950d5749899595b",
    )


@dataclass
class UniteXianDataset(_UniteHDataset):
    """UniTE Xian road-network matched trajectories (release version: 110,000 trips / 9,514,287 points).

    Note (D2): this file is the release export, a different source from the internal version used in
    the paper experiments (210K trips / 18.27M points); experiment numbers based on this file are not
    comparable with the paper's xian numbers and also disagree with Table I (202,849 / 18,267,443),
    which must be declared in the dataset card.
    """

    TABLES: ClassVar[tuple[str, ...]] = ("trips", "trip_info", "road_info", "pois")
    mmh3_tables: ClassVar[dict[str, str]] = {
        "trips": "89c45f7ee0c5f95b0669a161299c7579",
        "trip_info": "a83c020b3fdea0e36240a25a2b6fb9b7",
        "road_info": "ba08f24c2d884e54bc5c86ab3f9c627e",
        "pois": "fa2286164bc1b57d2d35375d5ed71e1d",
    }
    dataset_name: str = UNITE_XIAN
    size: int = 618023088
    sha256_original: str = (
        "9ec29c1adde8659a9610042afb5ea88b4d086ca32dfbd0c785794ac0da9a876a"
    )
    hf: HubFile = HubFile(
        repo_id="Davidham3/UniTE-xian",
        filename="xian.h5",
        revision="9a3576f306c67c6ba3377f3bff9cc650c53005b7",
    )
    ms: HubFile = HubFile(
        repo_id="Davidham3/UniTE-xian",
        filename="xian.h5",
        revision="1198cac4634bbfde4d59e4dfe2c0e0b47ab07849",
    )


class _UniteEmbeddingDataset(OpenSourceDataset):
    """Embedding dataset base class shared by the two algorithms TransferTraj / TrajMamba (two npy per city).

    Data facts: POI/road text-structure embedding matrices (n, 64) float64, produced by the
    TransferTraj / TrajMamba authors' TrajCLIP pre-training pipeline; the npy files of the two
    releases are bit-for-bit identical (verified by md5), so this dataset is shared by both
    algorithms. Row numbers align one-to-one with the ``pois`` / ``road_info`` table ids of the UniTE
    city h5: chengdu poi 12439 / road 4315, xian poi 3900 / road 3392.

    Unlike the single-raw-file assumption of the ``OpenSourceDataset`` base class, the raw artifact
    of this dataset is **two npy files** (the release names carry a ``small_`` prefix, but the content
    covers the full-city POI/road sets and has nothing to do with "small"), therefore:

    - ``self.path`` is a directory (with symlinks to the npy files), not a single file
    - ``check_original_dataset`` / ``download`` validate file by file per table (size +
      sha256, pinned in ``raw_sizes`` / ``raw_sha256``)
    - ``original_dataset_path`` points to the directory containing the two npy files (e.g. the
      ``samples/`` directory of the TransferTraj release)

    The only cache-layer normalization: npy → parquet (the ``id`` column = row number, the
    ``embed`` column = one fixed-size ``Array(float64, 64)`` vector per row —
    the vector-column ruling replaced the retired 64 wide ``embed_0..embed_63``
    columns with the vector column the source array actually is; raw npy
    dtype is float64 and is stored as float64, bit-for-bit), with no other
    processing.
    """

    # vector width of the shipped embedding matrices (measured shape (n, 64))
    EMBED_DIM: ClassVar[int] = 64

    # table name -> hub 上原始 npy 文件名（release 命名）
    raw_files: ClassVar[dict[str, str]] = {}
    raw_sizes: ClassVar[dict[str, int]] = {}
    raw_sha256: ClassVar[dict[str, str]] = {}

    # Arrow type of the vector column: float64 exactly like the npy, element
    # and list field pinned non-nullable (measured: npy carries no nulls/NaN).
    @classmethod
    def _embed_column_type(cls) -> pa.DataType:
        return pa.list_(
            pa.field("element", pa.float64(), nullable=False), cls.EMBED_DIM
        )

    @staticmethod
    def _npy_to_embed_table(arr: np.ndarray) -> pa.Table:
        if arr.ndim != 2 or arr.dtype != np.float64:
            raise ValueError(
                f"expected (n, 64) float64 embedding, got {arr.shape} {arr.dtype}"
            )
        n, d = arr.shape
        values = pa.array(arr.reshape(-1), type=pa.float64())
        return pa.table(
            {
                "id": pa.array(range(n), type=pa.int64()),
                "embed": pa.FixedSizeListArray.from_arrays(values, d),
            }
        )

    def _raw_file_path(self, table: str) -> str:
        return os.path.join(self.path, self.raw_files[table])

    def _check_raw_file(self, table: str, path: str) -> bool:
        hasher = Hasher(hasher_type="sha256")
        if not os.path.isfile(path):
            return False
        if os.path.getsize(path) != self.raw_sizes[table]:
            warnings.warn(
                f"[Validating datasets] Size of {self.raw_files[table]} is invalid."
            )
            return False
        if hasher.digest_file(path) != self.raw_sha256[table]:
            warnings.warn(
                f"[Validating datasets] SHA-256 check failed on {self.raw_files[table]}."
            )
            return False
        return True

    def check_original_dataset(self, path: str) -> bool:
        return all(
            self._check_raw_file(name, os.path.join(path, self.raw_files[name]))
            for name in self.TABLES
        )

    def download(self, source: str | None = None) -> str:
        if self.check_original_dataset(self.path):
            return self.path

        resolved = resolve_source(source)
        hub_file = self.hf if resolved == HUGGINGFACE else self.ms
        os.makedirs(self.path, exist_ok=True)
        for name in self.TABLES:
            target = self._raw_file_path(name)
            file_hub = replace(hub_file, filename=self.raw_files[name])
            try:
                download_hub_file(file_hub, resolved, target)
            except Exception as e:
                remove_path(self.path)
                raise RuntimeError(
                    build_download_error_message(
                        resolved, file_hub, self.raw_sha256[name], error=e
                    )
                ) from e
            if not self._check_raw_file(name, target):
                remove_path(self.path)
                raise RuntimeError(
                    build_download_error_message(
                        resolved, file_hub, self.raw_sha256[name]
                    )
                )
        logger.info(f"Dataset has been downloaded as {self.path}")
        return self.path

    def cache(self) -> None:
        tables = {
            name: self._npy_to_embed_table(np.load(self._raw_file_path(name)))
            for name in self.TABLES
        }
        tables = {
            name: pin_zero_null_flags(
                table.cast(
                    pa.schema(
                        [
                            pa.field("id", pa.int64(), nullable=False),
                            pa.field(
                                "embed",
                                self._embed_column_type(),
                                nullable=False,
                            ),
                        ]
                    )
                ),
                table.column_names,
                where=f"{self.dataset_name} {name}",
            )
            for name, table in tables.items()
        }
        self._write_cache(tables)


@dataclass
class UniteChengduEmbeddingDataset(_UniteEmbeddingDataset):
    """UniTE Chengdu POI/road embedding (shared by TransferTraj / TrajMamba).

    Tables: ``road_embed`` (4315×64, primary table) / ``poi_embed`` (12439×64);
    row numbers align with the ``road_info`` / ``pois`` table ids of ``UniteChengduDataset``.
    The ``small_`` file-name prefix is the release package's naming convention, not a statement
    about data scale.
    """

    TABLES: ClassVar[tuple[str, ...]] = ("road_embed", "poi_embed")
    mmh3_tables: ClassVar[dict[str, str]] = {
        "road_embed": "dd339cc454f64726b4439d816df64aac",
        "poi_embed": "c40073639fea6b3cf426e62a0d7f86cc",
    }
    raw_files: ClassVar[dict[str, str]] = {
        "road_embed": "small_chengdu_road_embed.npy",
        "poi_embed": "small_chengdu_poi_embed.npy",
    }
    raw_sizes: ClassVar[dict[str, int]] = {
        "road_embed": 2209408,
        "poi_embed": 6368896,
    }
    raw_sha256: ClassVar[dict[str, str]] = {
        "road_embed": "f6d95c3d9910c22836c20d429372110fe765a71fd9c26b9f512446437e5b970b",
        "poi_embed": "229647f5d52010894519210d742c6fec4d11347f1e6e666ad867d630c1213979",
    }
    dataset_name: str = UNITE_CHENGDU_EMBEDDING
    # 基类字段在多文件数据集下仅作展示用途：size = 两 npy 字节数之和
    size: int = 8578304
    sha256_original: str = (
        "229647f5d52010894519210d742c6fec4d11347f1e6e666ad867d630c1213979"
    )
    hf: HubFile = HubFile(
        repo_id="Davidham3/UniTE_chengdu_embedding",
        filename="small_chengdu_road_embed.npy",
        revision="0c5ca07f4d63f43e9264e75f217d1e2f00797d4e",
    )
    ms: HubFile = HubFile(
        repo_id="Davidham3/UniTE_chengdu_embedding",
        filename="small_chengdu_road_embed.npy",
        revision="4203d4a9afb3e2ca15ccd9540b2e018d4a559e23",
    )


@dataclass
class UniteXianEmbeddingDataset(_UniteEmbeddingDataset):
    """UniTE Xian POI/road embedding (shared by TransferTraj / TrajMamba).

    Tables: ``road_embed`` (3392×64, primary table) / ``poi_embed`` (3900×64);
    row numbers align with the ``road_info`` / ``pois`` table ids of ``UniteXianDataset``.
    """

    TABLES: ClassVar[tuple[str, ...]] = ("road_embed", "poi_embed")
    mmh3_tables: ClassVar[dict[str, str]] = {
        "road_embed": "07217930ca21c8812dd8d230edf7895d",
        "poi_embed": "8ed624fe373f1b33da63077d675a7859",
    }
    raw_files: ClassVar[dict[str, str]] = {
        "road_embed": "small_xian_road_embed.npy",
        "poi_embed": "small_xian_poi_embed.npy",
    }
    raw_sizes: ClassVar[dict[str, int]] = {
        "road_embed": 1736832,
        "poi_embed": 1996928,
    }
    raw_sha256: ClassVar[dict[str, str]] = {
        "road_embed": "538eb8e47cc26abc3700c0ef9f642e0d07b6776ccc8183d813405721aee3fa45",
        "poi_embed": "96f549c83a74f038c9355acd1e1ad7b12171e252c2a20ebdec6fa7f086a2f400",
    }
    dataset_name: str = UNITE_XIAN_EMBEDDING
    size: int = 3733760
    sha256_original: str = (
        "96f549c83a74f038c9355acd1e1ad7b12171e252c2a20ebdec6fa7f086a2f400"
    )
    hf: HubFile = HubFile(
        repo_id="Davidham3/UniTE_xian_embedding",
        filename="small_xian_road_embed.npy",
        revision="ccb22c09b93ba711faa8814fede62abc0924eef5",
    )
    ms: HubFile = HubFile(
        repo_id="Davidham3/UniTE_xian_embedding",
        filename="small_xian_road_embed.npy",
        revision="fa76cae2b094a18203d8843344a0385f12af0bfc",
    )
