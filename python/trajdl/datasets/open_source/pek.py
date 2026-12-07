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

"""CTLE Mobile-PEK author dataset (hub-distributed ``pek.h5``).

The authors of CTLE released their Mobile-PEK check-in corpus as an HDF5
fixed-format frame dump (keys ``data``/``poi``); it is distributed on both
hubs as ``Davidham3/ctle-pek`` (``datasets/pek.h5``, the authors' bytes
unmodified). ``PekDataset`` ingests that file into the base-class Parquet
cache convention: a single ``checkins`` table, converted faithfully
(columns, row order and dtypes preserved; only the frame-store index labels
are dropped, mirroring
:func:`trajdl.datasets.open_source.h5_frame.read_fixed_frame_store` — the
protocol layer never consumes them). The authors' ``poi`` key (poi_id ->
lat/lng coordinates) is not part of the table: CTLE consumes locations as
opaque tokens. The (user, day) protocol lives in the benchmark script, not
here.

This is the author-artifact loader relocated from
``scripts/benchmark/ctle/scripts/samples.py``.
"""

import logging
from dataclasses import dataclass
from typing import ClassVar

import pyarrow as pa

from .conf import OpenSourceDataset
from .conf_base import pin_zero_null_flags
from .h5_frame import read_fixed_frame_store
from .hub import HubFile
from .names import CTLE_PEK

logger = logging.getLogger(__name__)


@dataclass
class PekDataset(OpenSourceDataset):
    """CTLE Mobile-PEK author dataset (hub file ``datasets/pek.h5``).

    Single-table dataset: the cached ``checkins`` table is the author frame
    read via :func:`~trajdl.datasets.open_source.h5_frame.read_fixed_frame_store`
    and column-normalized (user_id / poi_id / datetime, 944,763 check-ins over
    8,319 users) — as raw as possible, no synthetic id column (the UniTE
    precedent), no filtering by default. The authors' ``poi_id`` column keeps
    its true name: the historical ``latlng`` alias was
    misleading — the column carries no coordinates; the authors' ``poi`` key
    (their poi_id -> lat/lng mapping) is deliberately not part of the cached
    table (see the module docstring). CTLE consumes the ids as opaque location
    tokens.
    """

    TABLES: ClassVar[tuple[str, ...]] = ("checkins",)
    # mmh3 content digest pinned from canonical build (full author table,
    # 944,763 rows), reproduced byte-stably across two independent fresh
    # cache builds 2026-11-18. Pinned in code, never in the sidecar; a
    # mismatch only triggers a wholesale re-cache, never corrupt reads.
    mmh3_tables: ClassVar[dict[str, str]] = {
        "checkins": "ed4d1c140f0d655f7b2fdb034d164882",
    }
    dataset_name: str = CTLE_PEK
    size: int = 30448600
    sha256_original: str = (
        "7b09236f4dfbb0d5f52891b1cd49270296dde79fb66e0300496c556954de7b47"
    )
    hf: HubFile = HubFile(
        repo_id="Davidham3/ctle-pek",
        filename="datasets/pek.h5",
        # "Add CTLE pek dataset" (repo head, verified via the hf-mirror API
        # 2026-11-18; the initial commit does not carry datasets/pek.h5)
        revision="5136fd6dfef98605166c9e4f57fe32d553c9180e",
    )
    ms: HubFile = HubFile(
        repo_id="Davidham3/ctle-pek",
        filename="datasets/pek.h5",
        # "Add CTLE pek dataset (batch 1/1)" (repo tree API, 2026-11-18)
        revision="27136b9e7f3cc92b7ee73ac1ebd7e0ecae9e2908",
    )

    def cache(self) -> None:
        """Cache the author check-in table as Parquet (raw-faithful).

        :func:`read_fixed_frame_store` decodes the fixed layout with PyTables
        only; the one normalization the retired in-memory reader applied is
        reversed here: the fixed layout stores the
        author ``poi_id`` column under the historical ``latlng`` alias, and
        the cached table restores the true name (values unchanged).
        ``datetime`` is guaranteed to be a timestamp (files that store it as
        raw int64 nanoseconds land on ``timestamp[ns]``, mirroring the retired
        ``to_datetime`` coercion). CTLE consumes no coordinates, so the
        ``/poi`` table is ignored — a deliberate raw-field drop, documented
        here and in the module docstring.
        """
        raw = read_fixed_frame_store(self.path)["data"]
        stored_labels = "poi_id" if "poi_id" in raw.column_names else "latlng"
        datetime_col = raw.column("datetime")
        if not pa.types.is_timestamp(datetime_col.type):
            datetime_col = datetime_col.cast(pa.timestamp("ns"))
        checkins = pa.table(
            [raw.column("user_id"), raw.column(stored_labels), datetime_col],
            names=["user_id", "poi_id", "datetime"],
        )
        checkins = pin_zero_null_flags(
            checkins, ["user_id", "poi_id", "datetime"], where="ctle_pek checkins"
        )
        self._write_cache({"checkins": checkins})
