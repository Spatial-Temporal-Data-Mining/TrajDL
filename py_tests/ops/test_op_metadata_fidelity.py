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

"""Contract C3 (Rust op metadata fidelity) and G7 (``ts_seq`` length invariant).

Every Rust op that returns a ``Trajectory`` must carry ``entity_id`` /
``start_ts`` / ``ts_seq`` through; length-changing ops must filter ``ts_seq``
by the SAME retained-index set they used for the coordinates, and
``start_ts`` must be re-anchored to ``ts_seq[0]``. These tests are also the
acceptance proof for the deleted Python-side compensation in
``trajdl/utils/traj.py`` (the ``result_seq.entity_id = traj.entity_id`` lines).
"""

from typing import Callable, List

import numpy as np
import pytest
from trajdl import (
    Coordinate,
    CoordinateSystem,
    LocSeq,
    RectangleBoundary,
    SimpleGridSystem,
    Trajectory,
    TrajectoryView,
    convert_traj_to_locseq_with_coords,
    distort,
    truncated_gaussian_distort,
)
from trajdl.datasets import TrajectoryDataset
from trajdl.ops import (
    downsampling,
    mask_trajectory,
    random_subsample,
    rdp,
    seed_augmentation_rng,
    split_trajectory_by_parity,
    subset_trajectory,
)
from trajdl.utils.traj import trajectory_distortion, trajectory_downsampling

N_POINTS = 12
ENTITY_ID = "vehicle-42"


def _coords() -> List[List[float]]:
    return [[113.544 + 0.001 * i, 22.184 + 0.001 * i] for i in range(N_POINTS)]


def _ts_seq() -> List[int]:
    return [1_700_000_000 + 30 * i for i in range(N_POINTS)]


def _meta_traj() -> Trajectory:
    traj = Trajectory.from_list(_coords(), CoordinateSystem.Wgs84, entity_id=ENTITY_ID)
    traj.ts_seq = _ts_seq()
    traj.start_ts = _ts_seq()[0]
    return traj


# Length-changing ops (seeded, fixed hyper-parameters) and one length-preserving
# op, plus the parity split (returns two trajectories).
LENGTH_CHANGING_OPS: dict[str, Callable[[Trajectory], Trajectory]] = {
    "downsampling": lambda t: downsampling(t, 0.3, True, False, 0),
    "random_subsample": lambda t: random_subsample(t, 0.25),
    "subset_trajectory": lambda t: subset_trajectory(t, 0.6),
    "mask_trajectory": lambda t: mask_trajectory(t, 0.3, 2),
    "rdp": lambda t: rdp(t, 1.0),
}
PRESERVING_OPS: dict[str, Callable[[Trajectory], Trajectory]] = {
    "distort": lambda t: distort(t, 0.5, 50.0),
    "truncated_gaussian_distort": lambda t: truncated_gaussian_distort(
        t, 0.0, 0.5, 100.0, 100.0, 1.0
    ),
}


def _assert_c3(
    out: Trajectory,
    coords: np.ndarray,
    ts_seq: List[int],
    retained: List[int] | None = None,
) -> None:
    """The C3 invariants plus coordinate fidelity against the input arrays.

    `retained` lets length-preserving ops (whose points may all have moved)
    pass their index set explicitly; otherwise it's recomputed from the
    coordinate equality.
    """
    assert out.entity_id == ENTITY_ID, "op lost entity_id"
    out_ts = out.ts_seq
    assert out_ts is not None, "op dropped ts_seq"
    assert len(out_ts) == len(out), "len(ts_seq) != len(seq)"
    assert out.start_ts == out_ts[0], "start_ts != ts_seq[0]"
    out_coords, _ = out.to_numpy()
    if retained is None:
        retained = [
            int(np.flatnonzero((coords[:, 0] == p[0]) & (coords[:, 1] == p[1]))[0])
            for p in out_coords
        ]
    assert out_ts == [
        ts_seq[i] for i in retained
    ], "ts_seq not filtered by the same indices that produced the coordinates"


@pytest.fixture()
def seeded():
    """Deterministic augmentation RNG for the ops below."""
    seed_augmentation_rng(20261122)


@pytest.mark.parametrize("op_name", sorted(LENGTH_CHANGING_OPS))
def test_length_changing_ops_filter_ts_seq(seeded, op_name):
    traj = _meta_traj()
    coords, _ = traj.to_numpy()
    out = LENGTH_CHANGING_OPS[op_name](traj)
    assert len(out) < N_POINTS, f"{op_name} did not change the length; fix the test"
    _assert_c3(out, coords, _ts_seq())


@pytest.mark.parametrize("op_name", sorted(PRESERVING_OPS))
def test_length_preserving_ops_carry_meta(seeded, op_name):
    traj = _meta_traj()
    coords, _ = traj.to_numpy()
    out = PRESERVING_OPS[op_name](traj)
    assert len(out) == N_POINTS
    _assert_c3(out, coords, _ts_seq(), retained=list(range(N_POINTS)))


def test_parity_split_filters_ts_seq_per_half():
    traj = _meta_traj()
    ts_seq = _ts_seq()
    even, odd = split_trajectory_by_parity(traj)
    for out, indices in ((even, range(0, N_POINTS, 2)), (odd, range(1, N_POINTS, 2))):
        indices = list(indices)
        assert out.entity_id == ENTITY_ID
        assert out.ts_seq == [ts_seq[i] for i in indices]
        assert out.start_ts == out.ts_seq[0]
        assert len(out.ts_seq) == len(out)


def test_downsampling_empty_result_keeps_aligned_metadata(seeded):
    """The documented None-passage: an empty filtered ts_seq is kept empty
    (length invariant intact), start_ts is kept because there is no first
    point to re-anchor to.
    """
    traj = _meta_traj()
    out = downsampling(traj, 1.0, False, True, 0)
    assert len(out) == 0
    assert out.ts_seq is None, "empty ts_seq is normalized to None by the getter"
    assert out.start_ts == _ts_seq()[0]
    assert out.entity_id == ENTITY_ID


def test_missing_ts_seq_stays_missing_and_start_ts_preserved(seeded):
    traj = Trajectory.from_list(_coords(), CoordinateSystem.Wgs84, entity_id=ENTITY_ID)
    traj.start_ts = 1234
    for op in list(LENGTH_CHANGING_OPS.values()) + list(PRESERVING_OPS.values()):
        out = op(traj)
        assert out.ts_seq is None, "ts_seq must stay absent when the input has none"
        assert out.start_ts == 1234, "start_ts must be kept when ts_seq is absent"
        assert out.entity_id == ENTITY_ID


# ---------------------------------------------------------------------------
# G7: len(ts_seq) == len(seq) enters type validation (ValueError, assert policy)
# ---------------------------------------------------------------------------


def test_trajectory_ts_seq_setter_rejects_length_mismatch():
    traj = Trajectory.from_list(_coords(), CoordinateSystem.Wgs84)
    with pytest.raises(ValueError):
        traj.ts_seq = [1, 2, 3]
    # A valid assignment still works and the object round-trips.
    traj.ts_seq = _ts_seq()
    assert traj.ts_seq == _ts_seq()


def test_loc_seq_ts_seq_setter_rejects_length_mismatch():
    seq = LocSeq.from_list(["a", "b", "c"])
    with pytest.raises(ValueError):
        seq.ts_seq = [1, 2]
    seq.ts_seq = [1, 2, 3]
    assert seq.ts_seq == [1, 2, 3]


def test_loc_seq_seq_setter_rejects_length_mismatch():
    """G7 covers the OTHER mutation direction too: replacing the location
    sequence of a LocSeq whose ts_seq is set must keep the lengths aligned,
    and a rejected assignment must leave the container unchanged.
    """
    seq = LocSeq.from_list(["a", "b", "c"])
    seq.ts_seq = [1, 2, 3]
    with pytest.raises(ValueError):
        seq.seq = ["a", "b"]
    assert seq.seq == ["a", "b", "c"]
    assert seq.ts_seq == [1, 2, 3]
    # A consistent replacement still works.
    seq.seq = ["x", "y", "z"]
    assert seq.seq == ["x", "y", "z"] and seq.ts_seq == [1, 2, 3]


def test_pickle_roundtrip_preserves_metadata():
    import pickle

    traj = _meta_traj()
    data = pickle.loads(pickle.dumps(traj))
    assert data.entity_id == ENTITY_ID and data.ts_seq == _ts_seq()
    assert data.start_ts == _ts_seq()[0] and len(data) == N_POINTS


# ---------------------------------------------------------------------------
# View (Arrow row) inputs
# ---------------------------------------------------------------------------


def _misaligned_batch(coords: List[List[float]], ts_seq: List[int]):
    """One Arrow row with mismatched point/timestamp counts (malformed dataset row)."""
    import pyarrow as pa

    seq_type = pa.large_list(pa.list_(pa.float64(), 2))
    return pa.RecordBatch.from_pydict(
        {
            "seq": [coords],
            "entity_id": ["x"],
            "start_ts": [1],
            "ts_seq": [ts_seq],
        },
        schema=pa.schema(
            [
                pa.field("seq", seq_type),
                pa.field("entity_id", pa.large_string()),
                pa.field("start_ts", pa.int64()),
                pa.field("ts_seq", pa.large_list(pa.int64())),
            ]
        ),
    )


# Reviewer probes: 6 points with 9 timestamps, and 6 points with 3 timestamps.
_MISALIGNED_ROWS = {
    "more_ts_than_points": (
        [[i * 0.01, i * 0.01] for i in range(6)],
        list(range(1, 10)),
    ),
    "fewer_ts_than_points": (
        [[i * 0.01, i * 0.01] for i in range(6)],
        [1, 2, 3],
    ),
}


@pytest.mark.parametrize("row_name", sorted(_MISALIGNED_ROWS))
def test_misaligned_arrow_row_rejected_at_construction_routes(row_name):
    """G7 covers the view construction route as well: a malformed row must
    fail loudly (ValueError) on every funnel op AND on the view conversion
    route — never skew op metadata downstream.
    """
    coords, ts_seq = _MISALIGNED_ROWS[row_name]
    view = TrajectoryView(
        _misaligned_batch(coords, ts_seq), 0, coord_system=CoordinateSystem.Wgs84
    )
    with pytest.raises(ValueError):
        downsampling(view, 0.3, True, False, 0)
    with pytest.raises(ValueError):
        rdp(view, 1.0)
    with pytest.raises(ValueError):
        subset_trajectory(view, 0.6)
    with pytest.raises(ValueError):
        view.to_web_mercator()


def test_ops_preserve_metadata_from_arrow_view():
    trajs = [_meta_traj()]
    ds = TrajectoryDataset.init_from_seqs(trajs)
    view = ds.get_view(0)
    coords = np.asarray(view.seq, dtype=np.float64)
    ts_seq = list(view.ts_seq)

    seed_augmentation_rng(7)
    out = downsampling(view, 0.3, True, False, 0)
    _assert_c3(out, coords, ts_seq)

    seed_augmentation_rng(7)
    out = distort(view, 0.5, 50.0)
    assert out.entity_id == ENTITY_ID
    assert out.ts_seq is not None and len(out.ts_seq) == len(view)


# ---------------------------------------------------------------------------
# Regression pin: utils/traj.py no longer compensates metadata by hand
# ---------------------------------------------------------------------------


def test_utils_traj_ops_pass_metadata_without_compensation(seeded):
    traj = _meta_traj()
    coords, _ = traj.to_numpy()
    ts_seq = _ts_seq()

    out = trajectory_downsampling(traj, 0.3)
    assert isinstance(out, Trajectory)
    _assert_c3(out, coords, ts_seq)

    out = trajectory_distortion(traj, 0.5, 50.0)
    assert isinstance(out, Trajectory)
    _assert_c3(out, coords, ts_seq, retained=list(range(N_POINTS)))

    # The return_as="np" semantics (numpy array + coordinate-system tuple) are intact.
    arr, cs = trajectory_downsampling(traj, 0.3, return_as="np")
    assert isinstance(arr, np.ndarray) and cs == CoordinateSystem.Wgs84
    arr, cs = trajectory_distortion(traj, 0.5, 50.0, return_as="np")
    assert isinstance(arr, np.ndarray) and cs == CoordinateSystem.Wgs84

    with pytest.raises(ValueError):
        trajectory_downsampling(traj, 0.3, return_as="bogus")


# ---------------------------------------------------------------------------
# The trajcl converter binding (returns a deduplicated Trajectory)
# ---------------------------------------------------------------------------


def test_trajcl_converter_filters_ts_seq():
    """``convert_traj_to_locseq_with_coords`` dedups consecutive identical grid
    cells; per C3 the returned Trajectory carries ``entity_id``, a ``ts_seq``
    filtered with the same retained-point indices, and ``start_ts == ts_seq[0]``.
    """
    # 6 unique points 0.005 deg apart (>> the 500 m grid step, so each lands in
    # a distinct cell), each duplicated to force consecutive-symbol dedup.
    coords = []
    for i in range(6):
        point = [113.544 + 0.005 * i, 22.184 + 0.005 * i]
        coords.append(point)
        coords.append(list(point))
    traj = Trajectory.from_list(coords, CoordinateSystem.Wgs84, entity_id=ENTITY_ID)
    ts_seq = [1_700_000_000 + 30 * i for i in range(len(coords))]
    traj.ts_seq = ts_seq
    traj.start_ts = ts_seq[0]

    web_grid = SimpleGridSystem(
        boundary=RectangleBoundary(
            min_point=Coordinate.Wgs84(113.50, 22.14),
            max_point=Coordinate.Wgs84(113.62, 22.26),
        ).to_web_mercator(),
        step_x=500.0,
        step_y=500.0,
    )
    symbols, out = convert_traj_to_locseq_with_coords(traj, web_grid, "[UNK]")

    retained = list(range(0, len(coords), 2))
    assert len(symbols) == len(out) == len(retained)
    assert out.entity_id == ENTITY_ID
    assert out.ts_seq == [ts_seq[i] for i in retained]
    assert out.start_ts == out.ts_seq[0]
    assert len(out.ts_seq) == len(out)
