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

"""Porto taxi trajectory dataset configuration.

Split from ``conf.py`` (release pre-rule: one module per dataset family);
``conf.py`` re-exports :class:`PortoDataset` for import compatibility.
"""

import logging
import os
import tempfile
from dataclasses import dataclass
from typing import ClassVar

import polars as pl
from tqdm import tqdm

from .conf_base import OpenSourceDataset, pin_zero_null_flags
from .hub import HubFile
from .names import PORTO
from .utils import unzip_file

logger = logging.getLogger(__name__)


def read_porto_trips(csv_path: str, *, chunk_size: int = 100_000) -> pl.DataFrame:
    """Read the raw Porto ``train.csv`` into the cached ``trips`` table shape.

    Streams ``csv_path`` through polars' batched scan API ``chunk_size`` rows
    at a time and concatenates the batches in file order, so the row order is
    exactly the raw CSV row order.  All nine column dtypes are pinned via
    ``schema_overrides``, and the ``POLYLINE`` JSON string is decoded to
    ``pl.List(pl.Array(pl.Float64, 2))``: every stored polyline is a list of
    two-element coordinate pairs, and every pair is ``[longitude, latitude]``
    — the element order of the published raw JSON arrays (longitude first),
    carried through verbatim.
    """
    scan = pl.scan_csv(
        csv_path,
        schema_overrides={
            "TRIP_ID": pl.String,
            "CALL_TYPE": pl.String,
            "ORIGIN_CALL": pl.Int64,
            "ORIGIN_STAND": pl.Int64,
            "TAXI_ID": pl.Int64,
            "TIMESTAMP": pl.Int64,
            "DAY_TYPE": pl.String,
            "MISSING_DATA": pl.Boolean,
            "POLYLINE": pl.String,
        },
    )
    # The bar carries no total: one would need an extra full line-count pass
    # over the ~1.9 GB CSV purely for the percentage (row throughput is
    # displayed instead).
    progress_bar = tqdm(unit="rows")
    frames = []
    for batch in scan.collect_batches(chunk_size=chunk_size):
        frames.append(
            batch.with_columns(
                pl.col("POLYLINE")
                .str.json_decode(dtype=pl.List(pl.List(pl.Float64)))
                # The published polylines are [longitude, latitude] pairs
                # (longitude first); this decode + cast carries that element
                # order through verbatim: element 0 of a stored pair is the
                # longitude, element 1 the latitude.
                .cast(pl.List(pl.Array(pl.Float64, 2)))
                .alias("POLYLINE")
            )
        )
        progress_bar.update(batch.height)
    progress_bar.close()
    trips = pl.concat(frames)
    logger.info(f"num records: {trips.height}")
    return trips


@dataclass
class PortoDataset(OpenSourceDataset):
    """Porto Dataset class extending OpenSourceDataset with specific parameters.

    The cached ``trips`` table holds one row per trip; its ``POLYLINE`` column
    stores the route as a list of two-element ``[longitude, latitude]``
    coordinate pairs (longitude first — the element order of the published raw
    JSON polylines, preserved verbatim).

    Nullability contract (ruling D2, measured on the full cached
    table of the shipped hub corpus): ``ORIGIN_CALL`` carries 1,345,900 nulls
    (78.7 %), ``ORIGIN_STAND`` 904,091 (52.8 %) — these two stay nullable;
    every one of the other seven columns measures zero nulls at every nesting
    level and is pinned non-nullable by :func:`pin_zero_null_flags`.  In
    particular ``POLYLINE`` is fully null-free at all three levels (top list,
    coordinate pair, leaf double — 83,409,386 pairs, all length 2): the
    5,901 "POLYLINE nulls" an earlier review read off the old file's Parquet
    *footer statistics* were a stats artifact of the writer, not data — an
    exhaustive scan of the live artifact and a fresh full-corpus decode of
    ``train.csv`` both measure zero.  The hub copy of the challenge file has
    10 ``MISSING_DATA=True`` rows, and all of them still carry a polyline.
    """

    TABLES: ClassVar[tuple[str, ...]] = ("trips",)
    mmh3_tables: ClassVar[dict[str, str]] = {
        "trips": "9b40f7c159d03019c40529db5eef255c",
    }
    dataset_name: str = PORTO
    size: int = 534065916
    sha256_original: str = (
        "a33e2a5e145607ae2bad0db5d21b7548c88b7e0f9db1ce15839f24c4c61f8c76"
    )
    hf: HubFile = HubFile(
        repo_id="Davidham3/Porto_Taxi_Trajectory",
        filename="taxi+service+trajectory+prediction+challenge+ecml+pkdd+2015.zip",
        revision="ae7c9db6e6ead1c458b724f5c88018e03060599f",
    )
    ms: HubFile = HubFile(
        repo_id="Davidham3/Porto_Taxi_Trajectory",
        filename="taxi+service+trajectory+prediction+challenge+ecml+pkdd+2015.zip",
        revision="e56a3d627bfba4c6d41206a2f33ea1f56a7f0c4c",
    )

    def cache(self) -> None:
        """Cache the Porto dataset by decompressing and storing it as Parquet."""
        with tempfile.TemporaryDirectory() as tmp_folder:
            logger.info("Decompressing files...")
            unzip_file(self.path, tmp_folder)
            train_csv_zip_path = os.path.join(tmp_folder, "train.csv.zip")
            unzip_file(train_csv_zip_path, tmp_folder)
            csv_path = os.path.join(tmp_folder, "train.csv")
            trips = read_porto_trips(csv_path).to_arrow()
            # D2 zero-null flags (class docstring carries the measured counts;
            # ORIGIN_CALL / ORIGIN_STAND are the corpus's only nullable columns).
            trips = pin_zero_null_flags(
                trips,
                [
                    "TRIP_ID",
                    "CALL_TYPE",
                    "TAXI_ID",
                    "TIMESTAMP",
                    "DAY_TYPE",
                    "MISSING_DATA",
                    "POLYLINE",
                ],
                where="porto trips",
            )
            self._write_cache({"trips": trips})
