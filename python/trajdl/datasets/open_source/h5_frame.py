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

"""Read pandas-HDFStore ``fixed`` frames straight into Arrow via PyTables.

The UniTE hub h5 files were written by ``DataFrame.to_hdf(format="fixed")``.
This module decodes that on-disk layout without pandas:

- every frame is a group with ``pandas_type='frame'``; ``axis0`` holds the
  column names, ``axis1`` the row index (dropped, like
  ``from_pandas(preserve_index=False)``), and ``nblocks`` pairs of
  ``blockN_items`` (column names of the block) / ``blockN_values``;
- numeric blocks are ``Array`` nodes stored ``transposed`` as
  ``(n_rows, k)``; a ``value_type`` of ``datetime64`` / ``datetime64[unit]``
  marks int64 epoch values (``datetime64`` alone means ns);
- object blocks are a one-element ``VLArray`` (``ObjectAtom``) holding the
  pickled ``(n_rows, k)`` object array.

The Arrow conversion reproduces ``pa.Table.from_pandas`` on numeric /
datetime / all-string columns (NaN / NaT become nulls, all-string object
columns become ``large_string`` — pandas' ``str`` dtype). Object columns
that hold ``list`` values take the deterministic pinned mapping of
:func:`_object_column_to_arrow`: ``list[str]`` columns
land on ``large_list<large_string>`` and scalar strings in a mixed column
are promoted to one-element lists (the documented normalization that lets
``road_info.level`` — which mixes ``str`` and ``list[str]`` — keep its
list structure instead of the retired comma join).
"""

from pathlib import Path

import numpy as np
import pyarrow as pa
import tables

__all__ = ["read_fixed_frame_store"]


def _is_missing(v: object) -> bool:
    """None or float NaN — the object-block spellings of a missing value."""
    return v is None or (isinstance(v, float) and v != v)


def read_fixed_frame_store(path: str | Path) -> dict[str, pa.Table]:
    """Read every fixed-format frame of a pandas HDFStore file.

    Parameters
    ----------
    path : str or Path
        The h5 file written by ``DataFrame.to_hdf(..., format="fixed")``.

    Returns
    -------
    dict[str, pa.Table]
        Table name (the store key without its leading ``/``) -> Arrow
        table whose column order follows ``axis0``.

    Raises
    ------
    ValueError
        If a stored object is not a fixed-format frame or uses a layout this
        reader does not decode (multi-index axes, tz-aware or timedelta
        blocks, extension-dtype object blocks).
    """
    out: dict[str, pa.Table] = {}
    with tables.open_file(str(path), mode="r") as h5:
        for group in h5.walk_groups():
            if "pandas_type" in group._v_attrs:
                out[group._v_pathname.lstrip("/")] = _read_frame(group)
    return out


def _read_frame(group: tables.Group) -> pa.Table:
    attrs = group._v_attrs
    where = group._v_pathname
    if attrs.pandas_type != "frame":
        raise ValueError(
            f"{where}: expected a fixed-format frame (pandas_type='frame'), "
            f"got pandas_type={attrs.pandas_type!r}"
        )
    encoding = str(getattr(attrs, "encoding", "UTF-8"))
    errors = str(getattr(attrs, "errors", "strict"))

    columns = _read_names(group, "axis0", encoding, errors)
    n_rows = len(_read_node(group, "axis1"))
    arrays: dict[str, pa.Array] = {}
    for i in range(int(attrs.nblocks)):
        items = _read_names(group, f"block{i}_items", encoding, errors)
        values = _read_block(group, f"block{i}_values")
        if values.shape != (n_rows, len(items)):
            raise ValueError(
                f"{where}/block{i}_values: shape {values.shape} does not match "
                f"({n_rows}, {len(items)})"
            )
        for j, name in enumerate(items):
            arrays[name] = _to_arrow(values[:, j])
    if set(arrays) != set(columns):
        raise ValueError(f"{where}: block items {sorted(arrays)} != axis0 {columns}")
    return pa.table([arrays[c] for c in columns], names=columns)


def _read_names(group: tables.Group, key: str, encoding: str, errors: str) -> list[str]:
    variety = getattr(group._v_attrs, f"{key}_variety", "regular")
    if variety != "regular":
        raise ValueError(f"{group._v_pathname}/{key}: unsupported {variety!r} axis")
    node = group._f_get_child(key)
    values = _read_node(group, key)
    if node._v_attrs.kind == "string":
        return [v.decode(encoding, errors) for v in values]
    return [str(v) for v in values]


def _read_node(group: tables.Group, key: str) -> np.ndarray:
    node = group._f_get_child(key)
    attrs = node._v_attrs
    if "shape" in attrs:
        # pandas writes a 1-element sentinel for zero-length arrays
        return np.empty(attrs.shape, dtype=attrs.value_type)
    return node.read()


def _read_block(group: tables.Group, key: str) -> np.ndarray:
    """Return one block as ``(n_rows, k)``; datetime blocks as ``datetime64``."""
    node = group._f_get_child(key)
    attrs = node._v_attrs
    value_type = getattr(attrs, "value_type", None)
    where = f"{group._v_pathname}/{key}"
    if isinstance(node, tables.VLArray):
        # value_type 'str': a 1-D pandas ``str``-dtype column (pandas >= 3 writers)
        if value_type is not None and value_type != "str":
            raise ValueError(
                f"{where}: unsupported extension-dtype object block {value_type!r}"
            )
        values = node[0]
        if values.ndim == 1:
            return values.reshape(-1, 1)
    else:
        values = _read_node(group, key)
        if value_type is not None:
            value_type = str(value_type)
            if not value_type.startswith("datetime64"):
                raise ValueError(
                    f"{where}: unsupported block value_type {value_type!r}"
                )
            if "tz" in attrs:
                raise ValueError(f"{where}: tz-aware datetime blocks are not supported")
            unit = (
                "ns"
                if value_type == "datetime64"
                else value_type[len("datetime64[") : -1]
            )
            values = values.view(f"datetime64[{unit}]")
    if not getattr(attrs, "transposed", False):
        values = values.T
    return values


def _to_arrow(column: np.ndarray) -> pa.Array:
    if column.dtype != object:
        # from_pandas semantics: NaN -> null for floats, NaT -> null for timestamps
        return pa.array(np.ascontiguousarray(column), from_pandas=True)
    return _object_column_to_arrow(column)


def _object_column_to_arrow(column: np.ndarray) -> pa.Array:
    """Map one object-dtype column to Arrow with a deterministic dtype rule.

    The cache zero-debt rebuild wave replaced the retired
    ``pa.array(from_pandas=True)`` type *inference* (plus the comma-join
    of lists, which destroyed the ``road_info.level`` structure) with a
    pinned mapping over the values actually observed in the column:

    - all values string-like (or missing)      -> ``large_string`` (pandas
      reads all-string object columns as its ``str`` dtype);
    - values are ``list``/``tuple`` of strings, possibly mixed with scalar
      strings                             -> ``large_list<large_string>``,
      scalars promoted to one-element lists (the documented normalization);
    - anything else                         -> ``ValueError`` — the reader
      fails loudly instead of shipping an inferred dtype nobody chose.
    """
    has_list = False
    for i, v in enumerate(column):
        if _is_missing(v):
            continue
        if isinstance(v, str):
            pass
        elif isinstance(v, (list, tuple, np.ndarray)) and all(
            isinstance(e, str) for e in v
        ):
            has_list = True
        else:
            raise ValueError(
                f"object column value {v!r} (row {i}) is neither a string "
                f"nor a list/tuple of strings; h5_frame pins these two value "
                f"kinds and refuses to infer a dtype for anything else"
            )
    if has_list:
        values = [
            None if _is_missing(v) else [v] if isinstance(v, str) else list(v)
            for v in column
        ]
        # child field named "element" to mirror the Parquet LIST wire names,
        # so an in-memory table and its cache round-trip digest identically
        return pa.array(
            values, type=pa.large_list(pa.field("element", pa.large_string()))
        )
    return pa.array(
        [None if _is_missing(v) else v for v in column], type=pa.large_string()
    )
