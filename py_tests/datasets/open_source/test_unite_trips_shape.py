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

"""Trips-shape teeth: the UniTE cache stores ONE ROW PER TRIP (ruling #11).

The shipped ``trips`` cache tables of both cities hold one row per trip with
list columns (``seq`` = ``[longitude, latitude]`` pairs, longitude first — the
F6 convention; ``time`` / ``road`` / ``road_prop`` lists), every field pinned
non-nullable because both cities' point-grain streams were measured
null-free. These teeth hold that shape without touching any shared cache:

* the shape pin — a literal schema (asserted equal to the shipped
  :data:`TRIPS_TABLE_SCHEMA`, so drift in the product constant turns red)
  covering the list columns and every non-nullable flag;
* the order contract — trip rows follow the first-appearance order of the
  point stream, and the ``[longitude, latitude]`` direction is checked on the
  UniTE face;
* the roundtrip through the real cache face — a synthetic fixed-format h5 goes
  through ``UniteChengduDataset().cache()`` (cache root redirected to a temp
  directory, the shared ``~/.cache/trajdl`` is never written) and
  :func:`trip_rows_to_points` must reproduce the input point stream exactly,
  row order included;
* trip boundaries — a single-point trip and a trip with tied timestamps keep
  their stored point order;
* the machine-enforced guards of :func:`points_to_trip_rows` — a null, a
  non-contiguous trip run, or a non-ascending ``seq_i`` all refuse the build
  instead of drifting the schema or the row order.
"""

import pyarrow as pa
import pyarrow.compute as pc
import pyarrow.parquet as pq
import pytest
from trajdl.datasets.open_source import conf_base
from trajdl.datasets.open_source.conf import UniteChengduDataset
from trajdl.datasets.open_source.conf_unite import (
    TRIPS_TABLE_SCHEMA,
    points_to_trip_rows,
    trip_rows_to_points,
)

BASE_S = 1_700_000_000  # a plain epoch-second origin

# Trips deliberately NOT in ascending id order and appearing in the storage
# order 11, 7, 9: the reshape must preserve FIRST-APPEARANCE order (positional
# run detection, no dict/set iteration anywhere).
_POINTS = pa.table(
    {
        "trip": pa.array([11, 11, 11, 7, 7, 7, 7, 9, 9], type=pa.int64()),
        "seq_i": pa.array([0, 1, 2, 0, 1, 2, 3, 5, 9], type=pa.int64()),
        # trip 11 is the single-point-boundary trip (3 points), trip 7 has two
        # points on an EXACTLY tied timestamp (positions 1 and 2): the stored
        # order must survive untouched (no time-based reordering), and trip 9
        # is the two-point trip whose seq_i is gapped xian-style (5, 9).
        "time": pa.array(
            # seconds offsets: trip 7's 2nd and 3rd points (positions 40, 40)
            # carry an EXACTLY tied timestamp
            [BASE_S + s for s in (10, 20, 30, 40, 50, 50, 60, 70, 80)],
            type=pa.timestamp("ns"),
        ),
        "lng": pa.array([104.0 + i for i in range(9)], type=pa.float64()),
        "lat": pa.array([30.5 + 2 * i for i in range(9)], type=pa.float64()),
        "road": pa.array([100 + i for i in range(9)], type=pa.int64()),
        "road_prop": pa.array([0.5 * i for i in range(9)], type=pa.float64()),
    }
)


def _trip_grain_schema_literal() -> pa.Schema:
    """The shipped trip-grain shape, spelled out independently of the product."""
    return pa.schema(
        [
            pa.field("trip", pa.int64(), nullable=False),
            pa.field(
                "seq",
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


def test_trips_schema_shape_and_flags_pinned():
    """Literal pin on the list columns and every non-nullable flag."""
    literal = _trip_grain_schema_literal()
    assert TRIPS_TABLE_SCHEMA.equals(literal), (
        "TRIPS_TABLE_SCHEMA drifted from the pinned shape:\n"
        f"{TRIPS_TABLE_SCHEMA}\nvs\n{literal}"
    )
    for field in TRIPS_TABLE_SCHEMA:
        assert not field.nullable, field
        if pa.types.is_nested(field.type):
            child = field.type.value_field
            assert not child.nullable, (field.name, child)
            if pa.types.is_fixed_size_list(child.type):
                assert child.type.list_size == 2, field.name
                assert not child.type.value_field.nullable, field.name


def test_reshape_keeps_first_appearance_order_and_pair_direction():
    trips = points_to_trip_rows(_POINTS)
    assert trips.schema.equals(TRIPS_TABLE_SCHEMA)
    # first-appearance trip order is preserved verbatim (11, 7, 9)
    assert trips.column("trip").to_pylist() == [11, 7, 9]
    assert trips.column("seq").to_pylist() == [
        [[104.0, 30.5], [105.0, 32.5], [106.0, 34.5]],
        [[107.0, 36.5], [108.0, 38.5], [109.0, 40.5], [110.0, 42.5]],
        [[111.0, 44.5], [112.0, 46.5]],
    ]
    # F6 direction on the UniTE face: element 0 is the longitude
    first_pair = trips.column("seq")[0][0]
    assert first_pair[0].as_py() == _POINTS.column("lng")[0].as_py()
    assert first_pair[1].as_py() == _POINTS.column("lat")[0].as_py()
    # seq_i is dropped: the list index replaced it (the gapped xian-style
    # seq_i of trip 9, 5 / 9, keeps only its order)
    assert "seq_i" not in trips.column_names


def test_reshape_guards_refuse_contract_violations():
    # a null anywhere refuses the build (the schema pins every field non-nullable)
    with_lat_null = _POINTS.set_column(
        _POINTS.schema.get_field_index("lat"),
        "lat",
        pa.array([30.5, None] + [30.5 + 2 * i for i in range(2, 9)]),
    )
    with pytest.raises(ValueError, match="pins every field non-nullable"):
        points_to_trip_rows(with_lat_null)
    # a trip id split into two runs refuses (would silently reorder points)
    split = _POINTS.set_column(
        _POINTS.schema.get_field_index("trip"),
        "trip",
        pa.array([11, 11, 11, 7, 7, 7, 7, 9, 11], type=pa.int64()),
    )
    with pytest.raises(ValueError, match="not trip-contiguous"):
        points_to_trip_rows(split)
    # a non-ascending seq_i refuses (the list index cannot replace it)
    unsorted = _POINTS.set_column(
        _POINTS.schema.get_field_index("seq_i"),
        "seq_i",
        pa.array([0, 1, 2, 0, 5, 3, 4, 5, 9], type=pa.int64()),
    )
    with pytest.raises(ValueError, match="not strictly ascending"):
        points_to_trip_rows(unsorted)


def _write_synthetic_h5(path, trips: pa.Table) -> None:
    """One synthetic multi-table UniTE h5 (fixed format, like the hub dumps)."""
    pd = pytest.importorskip("pandas")
    df = trips.to_pandas()
    df.to_hdf(path, key="trips", format="fixed")
    pd.DataFrame(
        {
            "trip": df["trip"].drop_duplicates().to_numpy(),
            "start": pd.to_datetime([BASE_S] * 3, unit="s"),
            "end": pd.to_datetime([BASE_S + 10] * 3, unit="s"),
            "length": [1.0, 2.0, 3.0],
            "driver": [7, 11, 9],
        }
    ).to_hdf(path, key="trip_info", format="fixed")
    pd.DataFrame(
        {
            "road": [100, 101],
            "o": [1, 2],
            "d": [3, 4],
            "length": [0.5, 1.5],
            "level": pd.Series(["1", "2"], dtype=object),
            "road_lng": [104.0, 104.1],
            "road_lat": [30.5, 30.6],
            "road_name": pd.Series(["a", "b"], dtype=object),
        }
    ).to_hdf(path, key="road_info", format="fixed")
    pd.DataFrame(
        {
            "node": [1, 2],
            "lng": [104.0, 104.1],
            "lat": [30.5, 30.6],
            "street_count": [2, 3],
        }
    ).to_hdf(path, key="network_info", format="fixed")
    pd.DataFrame(
        {
            "name": pd.Series(["poi"], dtype=object),
            "type": pd.Series(["t"], dtype=object),
            "address": pd.Series(["addr"], dtype=object),
            "lng": [104.05],
            "lat": [30.55],
        }
    ).to_hdf(path, key="pois", format="fixed")


def test_cache_face_roundtrip_real_h5(tmp_path, monkeypatch):
    """cache() on a synthetic h5 -> flatten == input points, order included.

    The cache root is redirected to ``tmp_path`` before the dataset is
    constructed, so the shared ``~/.cache/trajdl`` is never written.
    """
    monkeypatch.setattr(conf_base, "CACHE_DATASET_DIR", str(tmp_path))
    h5 = tmp_path / "synthetic_chengdu.h5"
    _write_synthetic_h5(str(h5), _POINTS)

    ds = UniteChengduDataset()
    assert ds.cache_dir.startswith(str(tmp_path)), ds.cache_dir
    ds.set_path(str(h5))
    ds.cache()

    artifact = pq.read_table(ds.table_path("trips"))
    assert artifact.schema.equals(TRIPS_TABLE_SCHEMA)
    # one row per trip, storage order = first-appearance order
    assert artifact.column("trip").to_pylist() == [11, 7, 9]
    # the flatten face reproduces the point-grain input EXACTLY: same values
    # for the retained columns, same row order (seq_i is dropped by contract)
    flat = trip_rows_to_points(artifact)
    kept = [name for name in _POINTS.column_names if name != "seq_i"]
    assert sorted(flat.column_names) == sorted(kept)
    assert flat.select(kept).equals(_POINTS.select(kept))
    # trip boundaries survived the roundtrip: the tied-timestamp points of
    # trip 7 keep their stored positions, the two-point trip 9 stays two points
    trip7 = flat.filter(pc.field("trip") == 7)
    assert len(trip7) == 4
    times7 = trip7["time"].to_pylist()
    assert times7[1] == times7[2], "tied timestamps must stay tied and adjacent"
    assert trip7["road"].to_pylist() == [103, 104, 105, 106]
    trip9 = flat.filter(pc.field("trip") == 9)
    assert trip9["road"].to_pylist() == [107, 108]
    # the auxiliary tables landed in the same isolated directory
    assert pq.read_table(ds.table_path("trip_info")).num_rows == 3
    assert pq.read_table(ds.table_path("network_info")).num_rows == 2


def test_flatten_distinguishes_row_order():
    """Reverse tooth: a reordered cache must NOT flatten to the original order,
    so the exact ``equals`` compare above cannot pass by luck.
    """
    trips = points_to_trip_rows(_POINTS)
    shuffled = pa.concat_tables([trips.slice(1, 2), trips.slice(0, 1)])
    flat = trip_rows_to_points(shuffled)
    kept = [name for name in _POINTS.column_names if name != "seq_i"]
    assert not flat.select(kept).equals(_POINTS.select(kept))
    assert flat.column("trip").to_pylist()[:3] == [7, 7, 7]
