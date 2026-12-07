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

"""Gowalla check-in dataset configuration.

Split from ``conf.py`` (release pre-rule: one module per dataset family);
``conf.py`` re-exports :class:`GowallaDataset` for import compatibility.
"""

import logging
import tempfile
from dataclasses import dataclass
from typing import ClassVar

import polars as pl

from .conf_base import OpenSourceDataset, pin_zero_null_flags
from .hub import HubFile
from .names import GOWALLA
from .utils import decompress_gz

logger = logging.getLogger(__name__)


@dataclass
class GowallaDataset(OpenSourceDataset):
    """Gowalla Dataset class extending OpenSourceDataset with specific parameters.

    Nullability contract (ruling D2, measured on the full cached
    table of the shipped hub corpus): all five columns — ``user_id``,
    ``check_in_time``, ``lat``, ``lng``, ``loc_id`` — measure zero nulls over
    the 6,442,892 check-ins and are pinned non-nullable by
    :func:`pin_zero_null_flags`.  ``check_in_time`` is a polars-parsed
    ``datetime`` which lands in Arrow as ``timestamp[us]`` (microsecond unit —
    polars' default resolution for this corpus's ISO timestamps).
    """

    TABLES: ClassVar[tuple[str, ...]] = ("checkins",)
    mmh3_tables: ClassVar[dict[str, str]] = {
        "checkins": "b83d199fda17510606a3392cb0be749a",
    }
    dataset_name: str = GOWALLA
    size: int = 105470044
    sha256_original: str = (
        "c1c3e19effba649b6c89aeab3c1f9459fad88cfdc2b460fc70fd54e295d83ea0"
    )
    hf: HubFile = HubFile(
        repo_id="Davidham3/loc-gowalla_totalCheckins",
        filename="loc-gowalla_totalCheckins.txt.gz",
        revision="b150c4e69677f408b732c2412b7ce96f866e49b8",
    )
    ms: HubFile = HubFile(
        repo_id="Davidham3/loc-gowalla_totalCheckins",
        filename="loc-gowalla_totalCheckins.txt.gz",
        revision="e706922d99d9b47760058a1b3939eb29f609b598",
    )

    def cache(self) -> None:
        """Cache the Gowalla dataset by decompressing and storing it as Parquet."""
        with tempfile.NamedTemporaryFile(delete=True) as tmp_file:
            tmp_file_path = tmp_file.name
            logger.info("Decompressing files...")
            decompress_gz(self.path, tmp_file_path)
            df = pl.read_csv(
                tmp_file_path,
                has_header=False,
                new_columns=["user_id", "check_in_time", "lat", "lng", "loc_id"],
                separator="\t",
                try_parse_dates=True,
                schema_overrides={
                    "user_id": pl.String,
                    "check_in_time": pl.Datetime,
                    "lng": pl.Float64,
                    "lat": pl.Float64,
                    "loc_id": pl.String,
                },
            )
            checkins = pin_zero_null_flags(
                df.to_arrow(),
                ["user_id", "check_in_time", "lat", "lng", "loc_id"],
                where="gowalla checkins",
            )
            self._write_cache({"checkins": checkins})
