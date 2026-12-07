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


import pyarrow as pa

from ... import CoordinateSystem
from ...common.enum import ArrowColName, SeqType
from .abstract import BaseArrowDataset, check_columns_exist, points_column
from .schema import LOC_SEQ_ARROW_SCHEMA

# Type ids of Arrow string types accepted as the inner type of `seq`
# (the canonical schema uses LargeList<LargeUtf8>; List<Utf8> is accepted too).
_STRING_TYPE_IDS = {pa.string().id, pa.large_string().id}


class LocSeqDataset(BaseArrowDataset):
    """
    Dataset for location sequences.
    """

    @classmethod
    def _check_coord_system(cls, coord_system: CoordinateSystem | None) -> None:
        """Require ``None``: location sequences have no coordinate semantics.

        Location sequences store discrete location ids, not coordinates, so
        the coordinate system is always ``None`` by design — this is the
        stated policy of the family, not a silent fallthrough default and not
        a retreat path for trajectory data (coordinate data belongs in a
        ``TrajectoryDataset``, which requires an explicit coordinate system).

        Raises
        ------
        ValueError
            If ``coord_system`` is not ``None``.
        """
        if coord_system is not None:
            raise ValueError(
                "LocSeqDataset has no coordinate semantics: coord_system "
                f"must be None, got {coord_system!r}. Location sequences "
                "store location ids, not coordinates; coordinate data "
                "belongs in a TrajectoryDataset."
            )
        return None

    def check_table(self, table: pa.Table) -> None:
        """
        Validate the input Arrow table.

        Enforces the table contract: the 4 core columns must exist and the
        ``seq`` column must be a list of strings.

        Parameters
        ----------
        table : pa.Table
            The Arrow table to validate.

        Raises
        ------
        ValueError
            If a required column is missing or the ``seq`` column is not a
            ``list<string>``-shaped column; the message names the offending
            column(s).
        """
        check_columns_exist(table, [col.value for col in ArrowColName])
        seq_type = table.schema.field(ArrowColName.SEQ.value).type
        if not pa.types.is_list(seq_type) and not pa.types.is_large_list(seq_type):
            raise ValueError(
                f"Column '{ArrowColName.SEQ.value}' should be a list of strings, "
                f"got {seq_type}."
            )
        if seq_type.value_type.id not in _STRING_TYPE_IDS:
            raise ValueError(
                f"Column '{ArrowColName.SEQ.value}' should be a list of strings, "
                f"got {seq_type}."
            )

    @classmethod
    def init_from_points(
        cls,
        points: pa.Table,
        *,
        seq_key: str,
        loc: str,
        ts: str | None = None,
        entity_id: str | None = None,
    ) -> "LocSeqDataset":
        """
        Build a dataset from a long points table, one location sequence per group.

        ``points`` holds one row per point and must already be grouped
        contiguously by ``seq_key``, with the row order inside each group
        being the point order. Fully vectorized (no per-point / per-group
        Python loops).

        Parameters
        ----------
        points : pa.Table
            Long points table.
        seq_key : str
            Column identifying the sequence each point belongs to.
        loc : str
            Location column, cast to string (e.g. int64 ``7`` -> ``"7"``).
        ts : str, optional
            Point timestamp column: integer epoch seconds (kept as-is) or a
            ``timestamp`` column of any unit (floored to whole seconds).
            ``None`` leaves ``ts_seq`` / ``start_ts`` null.
        entity_id : str, optional
            Column whose first value in each group, cast to string, becomes
            the row's ``entity_id``. ``None`` leaves it null.

        Returns
        -------
        LocSeqDataset
            Rows in first-appearance order of ``seq_key``; ``start_ts`` is
            the first timestamp of each group. The schema is always
            ``LOC_SEQ_ARROW_SCHEMA``.

        Raises
        ------
        ValueError
            If a named column is missing; if ``seq_key`` / ``loc`` / ``ts``
            contain nulls; if ``ts`` is neither integer nor timestamp; or if
            ``points`` is not grouped contiguously by ``seq_key``.
        """
        check_columns_exist(
            points, [c for c in (seq_key, loc, ts, entity_id) if c is not None]
        )
        locs = points_column(points, loc).cast(pa.large_string())
        return cls._init_from_grouped_points(
            points,
            seq_key=seq_key,
            point_values=locs,
            ts=ts,
            entity_id=entity_id,
            coord_system=None,
        )

    @classmethod
    def schema(cls) -> pa.lib.Schema:
        """
        Get the Arrow schema for the location sequence dataset.

        Returns
        -------
        pa.lib.Schema
            The schema definition for the dataset, defined in LOC_SEQ_ARROW_SCHEMA.
        """
        return LOC_SEQ_ARROW_SCHEMA

    @classmethod
    def seq_type(cls) -> SeqType:
        return SeqType.LOC_SEQ

    def __repr__(self) -> str:
        """
        Return a string representation of the LocSeqDataset.

        Returns
        -------
        str
            A string indicating the size of the dataset.
        """
        return f"LocSeqDataset(size={len(self)})"  # pragma: no cover
