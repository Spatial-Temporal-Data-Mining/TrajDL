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

"""Dataset-level grid functions.

``fit_boundary`` and ``locate_dataset`` operate on a whole
:class:`~trajdl.datasets.TrajectoryDataset` at once. Both read the flattened
coordinate buffer of the ``seq`` column as an ``(N, 2)`` numpy view, so the
per-point work is vectorized end to end, with no Python loop over points or rows.
"""

from typing import Tuple

import numpy as np
import pyarrow as pa
import pyarrow.compute as pc

from .. import Coordinate, CoordinateSystem, RectangleBoundary, UniformDegreeGridSystem
from ..common.enum import ArrowColName
from ..datasets.arrow.convert import list_child, primitive_to_numpy
from ..datasets.arrow.locseq import LocSeqDataset
from ..datasets.arrow.schema import LOC_SEQ_ARROW_SCHEMA
from ..datasets.arrow.traj import TrajectoryDataset

__all__ = ["fit_boundary", "locate_dataset"]

_COORD_CONSTRUCTORS = {
    CoordinateSystem.Wgs84: Coordinate.Wgs84,
    CoordinateSystem.WebMercator: Coordinate.WebMercator,
}


def _seq_coords_offsets(ds: TrajectoryDataset) -> Tuple[np.ndarray, pa.Array]:
    """Read the ``seq`` column as ``(coords, offsets)``.

    ``coords`` is an ``(N, 2)`` float64 view of every referenced point, and
    it is zero-copy for a single-chunk column without nulls. ``offsets`` is
    an int64 Arrow array of length ``len(ds) + 1`` that starts at 0 and
    indexes into ``coords``. The column's own offsets buffer is reused when
    it already starts at 0. A sliced column, whose offsets start at a
    non-zero base, is rebased in a single vectorized subtraction.
    """
    seq = ds.seq
    if seq.num_chunks == 0:
        return np.empty((0, 2), dtype=np.float64), pa.array([0], pa.int64())
    arr = seq.combine_chunks() if seq.num_chunks > 1 else seq.chunk(0)
    if arr.null_count:
        raise ValueError(f"Column '{ArrowColName.SEQ.value}' contains null rows.")
    # Only the span referenced by this (possibly sliced) list array.
    points = list_child(arr)
    values = points.flatten()
    if points.null_count or values.null_count:
        raise ValueError(
            f"Column '{ArrowColName.SEQ.value}' contains null coordinates."
        )
    coords = primitive_to_numpy(values).reshape(-1, 2)

    offsets = arr.offsets
    offsets_np = primitive_to_numpy(offsets)
    base = offsets_np[0]
    if len(coords) != int(offsets_np[-1] - base):
        raise ValueError(  # pragma: no cover - defensive, Arrow invariant
            f"Column '{ArrowColName.SEQ.value}' is inconsistent: "
            f"{len(coords)} points but offsets cover "
            f"[{offsets_np[0]}, {offsets_np[-1]})."
        )
    if base != 0:
        offsets = pa.array(offsets_np - base, type=pa.int64())
    return coords, offsets


def fit_boundary(ds: TrajectoryDataset) -> RectangleBoundary:
    """
    Compute the bounding rectangle of all points in a trajectory dataset.

    The boundary is the exact min/max of the x and y values over every point
    of every trajectory, so each point lies inside it (``in_boundary`` is a
    closed interval). Rows with no points do not contribute. The corners are
    built in ``ds.coord_system`` and are not reprojected.

    Parameters
    ----------
    ds : TrajectoryDataset
        Input trajectories. It may be sliced or have several chunks.

    Returns
    -------
    RectangleBoundary
        ``RectangleBoundary(min_point=(min_x, min_y), max_point=(max_x, max_y))``,
        with both corners in ``ds.coord_system``.

    Raises
    ------
    ValueError
        If ``ds.coord_system`` is neither WGS84 nor Web Mercator; if ``ds``
        has no points (0 rows, or only empty trajectories); if ``seq``
        contains nulls; or if a coordinate is not finite.

    Examples
    --------
    >>> boundary = fit_boundary(train_ds)
    >>> grid = UniformDegreeGridSystem(boundary, 0.0015)
    """
    make_coord = _COORD_CONSTRUCTORS.get(ds.coord_system)
    if make_coord is None:
        raise ValueError(
            "fit_boundary requires ds.coord_system to be CoordinateSystem.Wgs84 "
            f"or CoordinateSystem.WebMercator, got {ds.coord_system!r}."
        )
    coords, _ = _seq_coords_offsets(ds)
    if len(coords) == 0:
        raise ValueError(
            f"fit_boundary: the dataset has no points ({len(ds)} rows, 0 points); "
            "a boundary is undefined."
        )
    min_x, min_y = coords.min(axis=0)
    max_x, max_y = coords.max(axis=0)
    if not np.isfinite([min_x, min_y, max_x, max_y]).all():
        raise ValueError("fit_boundary: the dataset contains non-finite coordinates.")
    return RectangleBoundary(
        make_coord(float(min_x), float(min_y)),
        make_coord(float(max_x), float(max_y)),
    )


def _symbol_lookup(grid: UniformDegreeGridSystem) -> pa.Array:
    """Build a ``large_string`` array in which element ``i`` is the symbol of cell ``i``.

    The loop runs over grid cells, not points: one Python iteration per
    cell, once per call.
    """
    names = [""] * len(grid)
    for symbol, cell_id in grid.enumerate_grid_symbols():
        names[cell_id] = symbol
    return pa.array(names, type=pa.large_string())


def locate_dataset(
    grid: UniformDegreeGridSystem, ds: TrajectoryDataset
) -> LocSeqDataset:
    """
    Map every trajectory point to its grid symbol, producing location sequences.

    Row ``i`` of the result is the sequence of ``G_{grid_x}_{grid_y}``
    symbols for the points of row ``i`` of ``ds``, in the same order.
    For each point the symbol equals
    ``grid.coord_to_grid_symbol(Coordinate.Wgs84(x, y))``. Points outside
    the grid boundary are clipped to the edge cells. A trajectory with no
    points becomes an empty sequence. ``entity_id``, ``start_ts`` and
    ``ts_seq`` are carried over unchanged. The feature table is not.

    The computation is fully vectorized. It reads the ``(N, 2)`` coordinate
    view, calls :meth:`UniformDegreeGridSystem.locate_in_grid_batch`, takes
    symbols by cell id from a lookup array built once from
    :meth:`UniformDegreeGridSystem.enumerate_grid_symbols`, and regroups
    them with the offsets of ``ds``.

    Parameters
    ----------
    grid : UniformDegreeGridSystem
        Grid used to locate the points.
    ds : TrajectoryDataset
        Input trajectories in WGS84. It may be sliced or have several chunks.

    Returns
    -------
    LocSeqDataset
        ``len(ds)`` rows. The schema equals ``LOC_SEQ_ARROW_SCHEMA``.

    Raises
    ------
    ValueError
        If ``ds.coord_system`` is not ``CoordinateSystem.Wgs84``, or if
        ``seq`` contains nulls.

    Examples
    --------
    >>> grid = UniformDegreeGridSystem(fit_boundary(train_ds), 0.0015)
    >>> loc_ds = locate_dataset(grid, train_ds)
    """
    if ds.coord_system != CoordinateSystem.Wgs84:
        raise ValueError(
            "locate_dataset requires a WGS84 TrajectoryDataset "
            f"(ds.coord_system == CoordinateSystem.Wgs84), got {ds.coord_system!r}."
        )
    coords, offsets = _seq_coords_offsets(ds)
    cell_ids = grid.locate_in_grid_batch(coords)
    symbols = pc.take(_symbol_lookup(grid), pa.array(cell_ids, type=pa.int64()))

    seq_type = LOC_SEQ_ARROW_SCHEMA.field(ArrowColName.SEQ.value).type
    seq = pa.LargeListArray.from_arrays(offsets, symbols, type=seq_type)
    columns = {
        ArrowColName.SEQ.value: pa.chunked_array([seq], type=seq_type),
        ArrowColName.ENTITY_ID.value: ds.entity_id,
        ArrowColName.START_TS.value: ds.start_ts,
        ArrowColName.TS_SEQ.value: ds.ts_seq,
    }
    table = pa.Table.from_arrays(
        [columns[field.name] for field in LOC_SEQ_ARROW_SCHEMA],
        schema=LOC_SEQ_ARROW_SCHEMA,
    )
    return LocSeqDataset(table=table)
