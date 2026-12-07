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


import numpy as np
import pyarrow as pa

from ... import CoordinateSystem
from ...common.enum import ArrowColName, SeqType
from .abstract import BaseArrowDataset, check_columns_exist, points_column
from .schema import TRAJ_ARROW_SCHEMA

# Type ids of Arrow floating-point types accepted as coordinate values
# (the canonical schema uses LargeList<FixedSizeList<Float64, 2>>).
_COORD_TYPE_IDS = {pa.float32().id, pa.float64().id}


class TrajectoryDataset(BaseArrowDataset):
    """
    Dataset for trajectories.
    """

    def __init__(self, *args, **kwargs):
        """
        Initialize the TrajectoryDataset.

        Parameters
        ----------
        *args : tuple
            Variable length argument list for the superclass initializer.
        **kwargs : dict
            Arbitrary keyword arguments for the superclass initializer.
            ``coord_system`` is mandatory (see ``_check_coord_system``):
            coordinate values carry no coordinate-system information, so
            a missing or ``None`` value raises instead of defaulting.
        """
        super().__init__(*args, **kwargs)

    @classmethod
    def _check_coord_system(
        cls, coord_system: CoordinateSystem | None
    ) -> CoordinateSystem:
        """Require an explicit coordinate system at construction (C4).

        ``None`` means "not declared", and a raw coordinate table carries no
        coordinate-system information, so silently defaulting would mislabel
        the data. The accepted values are ``CoordinateSystem.Wgs84`` and
        ``CoordinateSystem.WebMercator``.

        Raises
        ------
        ValueError
            If ``coord_system`` is ``None``.
        """
        if coord_system is None:
            raise ValueError(
                "TrajectoryDataset requires an explicit coord_system: "
                "coordinate values carry no coordinate-system information "
                "and a missing value would silently mislabel the dataset. "
                "Pass coord_system=CoordinateSystem.Wgs84 (or "
                "CoordinateSystem.WebMercator) here, or construct from "
                "Trajectory objects via init_from_seqs, which carry their "
                "own coordinate system."
            )
        return coord_system

    def check_table(self, table: pa.Table) -> None:
        """
        Validate the input Arrow table.

        Enforces the table contract: the 4 core columns must exist and the
        geometry column (the ``seq`` column holding lists
        of ``(x, y)`` coordinate pairs) must be present with a coordinate
        layout. Which coordinate system the values are expressed in
        (WGS84 / Web Mercator) is carried by the dataset's ``coord_system``
        attribute, not by the Arrow type, so it is not checkable here.

        Parameters
        ----------
        table : pa.Table
            The Arrow table to validate.

        Raises
        ------
        ValueError
            If a required column is missing or the geometry column is absent
            (i.e. ``seq`` does not carry a list of 2D float coordinate
            pairs); the message names the offending column(s).
        """
        check_columns_exist(table, [col.value for col in ArrowColName])
        seq_type = table.schema.field(ArrowColName.SEQ.value).type
        has_geometry = (
            pa.types.is_list(seq_type) or pa.types.is_large_list(seq_type)
        ) and pa.types.is_fixed_size_list(seq_type.value_type)
        if has_geometry:
            coord_type = seq_type.value_type
            has_geometry = (
                coord_type.list_size == 2
                and coord_type.value_type.id in _COORD_TYPE_IDS
            )
        if not has_geometry:
            raise ValueError(
                f"Column '{ArrowColName.SEQ.value}' should be the geometry "
                "column: a list of 2D coordinate pairs "
                f"(FixedSizeList<float, 2>), got {seq_type}."
            )

    @classmethod
    def init_from_points(
        cls,
        points: pa.Table,
        *,
        seq_key: str,
        x: str,
        y: str,
        coord_system: CoordinateSystem,
        ts: str | None = None,
        entity_id: str | None = None,
    ) -> "TrajectoryDataset":
        """
        Build a dataset from a long points table, one trajectory per group.

        ``points`` holds one row per point and must already be grouped
        contiguously by ``seq_key``, with the row order inside each group
        being the point order. Fully vectorized (no per-point / per-group
        Python loops).

        Parameters
        ----------
        points : pa.Table
            Long points table.
        seq_key : str
            Column identifying the trajectory each point belongs to.
        x, y : str
            Coordinate columns, cast to float64.
        coord_system : CoordinateSystem
            Coordinate system the ``x`` / ``y`` values are expressed in;
            values are stored as-is, never reprojected.
        ts : str, optional
            Point timestamp column: integer epoch seconds (kept as-is) or a
            ``timestamp`` column of any unit (floored to whole seconds).
            ``None`` leaves ``ts_seq`` / ``start_ts`` null.
        entity_id : str, optional
            Column whose first value in each group, cast to string, becomes
            the row's ``entity_id``. ``None`` leaves it null.

        Returns
        -------
        TrajectoryDataset
            Rows in first-appearance order of ``seq_key``; ``start_ts`` is
            the first timestamp of each group. The schema is always
            ``TRAJ_ARROW_SCHEMA``.

        Raises
        ------
        ValueError
            If a named column is missing; if ``seq_key`` / ``x`` / ``y`` /
            ``ts`` contain nulls; if ``ts`` is neither integer nor
            timestamp; or if ``points`` is not grouped contiguously by
            ``seq_key``.
        """
        check_columns_exist(
            points, [c for c in (seq_key, x, y, ts, entity_id) if c is not None]
        )
        xs = points_column(points, x).cast(pa.float64())
        ys = points_column(points, y).cast(pa.float64())
        # Interleave into the flat (x0, y0, x1, y1, ...) coordinate buffer.
        flat = np.column_stack(
            [xs.to_numpy(zero_copy_only=False), ys.to_numpy(zero_copy_only=False)]
        ).reshape(-1)
        coords = pa.FixedSizeListArray.from_arrays(pa.array(flat, pa.float64()), 2)
        return cls._init_from_grouped_points(
            points,
            seq_key=seq_key,
            point_values=coords,
            ts=ts,
            entity_id=entity_id,
            coord_system=coord_system,
        )

    @classmethod
    def schema(cls) -> pa.lib.Schema:
        """
        Get the Arrow schema for the trajectory dataset.

        Returns
        -------
        pa.lib.Schema
            The schema definition for the dataset, defined in TRAJ_ARROW_SCHEMA.
        """
        return TRAJ_ARROW_SCHEMA

    @classmethod
    def seq_type(cls) -> SeqType:
        return SeqType.TRAJECTORY

    def __repr__(self) -> str:
        """
        Return a string representation of the TrajectoryDataset.

        Returns
        -------
        str
            A string indicating the size of the dataset.
        """
        return f"TrajectoryDataset(size={self.__len__()})"  # pragma: no cover

    def get_int_entitiy_id(self, idx: int) -> int:
        """
        Get a int entity id by row index.

        Parameters
        ----------
        idx: int
            Row idx

        Returns
        ----------
        int
            entity id

        """
        return int(self.entity_id[idx].as_py())

    def to_web_mercator(self) -> "TrajectoryDataset":
        """
        Convert all trajectories to Web Mercator coordinate system.

        Returns
        -------
        TrajectoryDataset
            A new TrajectoryDataset with all trajectories converted to Web Mercator.

        Notes
        -----
        This operation creates a copy of the entire core_table, which can be
        expensive for large datasets. If the dataset is already in Web Mercator
        coordinate system, a new dataset with the same data is returned.

        Warnings
        --------
        This method does NOT convert feature_table. If the feature_table contains
        coordinate-dependent features, they may become inconsistent after conversion.
        """
        # Known limitation: when the data is not yet in Web Mercator, the
        # conversion below is a full rebuild: one coordinate transform per
        # trajectory plus a fresh core table via init_from_seqs -- O(total
        # points) time and a second full copy of the point data in memory.
        # Accepted because CRS conversion is a one-shot preprocessing step;
        # data already in the target system short-circuits below without any
        # point-data copy.
        if self._coord_system == CoordinateSystem.WebMercator:
            return TrajectoryDataset(
                table=self.core_table,
                unsafe=True,
                coord_system=CoordinateSystem.WebMercator,
            )

        converted_trajs = (view.to_web_mercator() for view in self.iter_as_seqs())
        return TrajectoryDataset.init_from_seqs(converted_trajs)

    def to_wgs84(self) -> "TrajectoryDataset":
        """
        Convert all trajectories to WGS84 coordinate system.

        Returns
        -------
        TrajectoryDataset
            A new TrajectoryDataset with all trajectories converted to WGS84.

        Notes
        -----
        This operation creates a copy of the entire core_table, which can be
        expensive for large datasets. If the dataset is already in WGS84
        coordinate system, a new dataset with the same data is returned.

        Warnings
        --------
        This method does NOT convert feature_table. If the feature_table contains
        coordinate-dependent features, they may become inconsistent after conversion.
        """
        # Known limitation: when the data is not yet in WGS84, the
        # conversion below is a full rebuild: one coordinate transform per
        # trajectory plus a fresh core table via init_from_seqs -- O(total
        # points) time and a second full copy of the point data in memory.
        # Accepted because CRS conversion is a one-shot preprocessing step;
        # data already in the target system short-circuits below without any
        # point-data copy.
        if self._coord_system == CoordinateSystem.Wgs84:
            return TrajectoryDataset(
                table=self.core_table,
                unsafe=True,
                coord_system=CoordinateSystem.Wgs84,
            )

        converted_trajs = (view.to_wgs84() for view in self.iter_as_seqs())
        return TrajectoryDataset.init_from_seqs(converted_trajs)
