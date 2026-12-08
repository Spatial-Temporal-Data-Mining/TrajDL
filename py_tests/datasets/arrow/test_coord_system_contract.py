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

"""Coordinate-system construction contract (C4) regression tests.

The coordinate system is decided at dataset construction time and never
inferred at runtime:

- every ``TrajectoryDataset`` construction path requires an explicit
  ``coord_system``; a missing / ``None`` value raises ``ValueError`` (no
  compatibility default, no warning);
- ``TrajectoryView`` (the Rust view) requires the ``coord_system`` argument;
  missing it, or passing ``None``, raises ``TypeError``;
- ``LocSeqDataset`` has no coordinate semantics: ``coord_system`` is always
  ``None`` there (by design, not a retreat path), and passing a real
  coordinate system raises ``ValueError``.
"""

import orjson
import pyarrow.parquet as pq
import pytest
from trajdl import CoordinateSystem, LocSeq, Trajectory, TrajectoryView
from trajdl.datasets.arrow.abstract import CORE_TABLE_FILENAME, META_FILENAME
from trajdl.datasets.arrow.locseq import LocSeqDataset
from trajdl.datasets.arrow.traj import TrajectoryDataset

_ALL_COORDS = (CoordinateSystem.Wgs84, CoordinateSystem.WebMercator)


def _traj_table():
    """A valid 2-row trajectory table (values pass as WGS84 numbers)."""
    trajs = [
        Trajectory.from_list(
            [[116.0 + i * 0.1, 39.0 + i * 0.1]], CoordinateSystem.Wgs84
        )
        for i in range(2)
    ]
    return TrajectoryDataset.init_from_seqs(trajs).core_table


def _locseq_table():
    """A valid 2-row location-sequence table."""
    seqs = [
        LocSeq.from_list([f"loc_{i}_{j}" for j in range(3)], entity_id=str(i))
        for i in range(2)
    ]
    return LocSeqDataset.init_from_seqs(seqs).core_table


class TestTrajectoryDatasetRequiresCoordSystem:
    """TrajectoryDataset construction paths raise when coord_system is missing."""

    def test_direct_construction_missing_coord_raises(self):
        with pytest.raises(ValueError, match="coord_system"):
            TrajectoryDataset(table=_traj_table())

    def test_direct_construction_explicit_none_raises(self):
        with pytest.raises(ValueError, match="coord_system"):
            TrajectoryDataset(table=_traj_table(), coord_system=None)

    def test_message_names_accepted_coordinate_systems(self):
        with pytest.raises(ValueError) as excinfo:
            TrajectoryDataset(table=_traj_table())
        message = str(excinfo.value)
        assert "CoordinateSystem.Wgs84" in message
        assert "CoordinateSystem.WebMercator" in message

    def test_init_from_arrow_none_coord_raises(self):
        with pytest.raises(ValueError, match="coord_system"):
            TrajectoryDataset.init_from_arrow(_traj_table(), coord_system=None)

    def test_init_from_table_none_coord_raises(self):
        with pytest.raises(ValueError, match="coord_system"):
            TrajectoryDataset.init_from_table(_traj_table(), coord_system=None)

    def test_load_sidecar_null_coord_raises(self, tmp_path):
        """A meta.json sidecar with a null coord_system cannot mint a
        trajectory dataset: the persisted form must declare one.
        """
        path = tmp_path / "ds"
        path.mkdir()
        pq.write_table(_traj_table(), path / CORE_TABLE_FILENAME)
        with open(path / META_FILENAME, "wb") as f:
            f.write(orjson.dumps({"version": "0.0.0", "coord_system": None}))
        with pytest.raises(ValueError, match="Regenerate the cache"):
            TrajectoryDataset.load(path)

    @pytest.mark.parametrize("coord", _ALL_COORDS)
    def test_explicit_coord_accepted(self, coord):
        ds = TrajectoryDataset(table=_traj_table(), coord_system=coord)
        assert ds.coord_system == coord

    def test_get_view_never_sees_missing_coord(self):
        """get_view hands the dataset's declared system to the view, which
        now requires it: every construction route yields working views.
        """
        ds = TrajectoryDataset(table=_traj_table(), coord_system=CoordinateSystem.Wgs84)
        assert ds.get_view(0).coord_system == CoordinateSystem.Wgs84
        assert ds[0].get_view(0).coord_system == CoordinateSystem.Wgs84


class TestTrajectoryViewRequiresCoordSystem:
    """The Rust view face raises TypeError when coord_system is missing."""

    def test_view_missing_coord_raises_typeerror(self):
        with pytest.raises(TypeError):
            TrajectoryView(_traj_table(), 0)

    def test_view_none_coord_raises_typeerror(self):
        with pytest.raises(TypeError):
            TrajectoryView(_traj_table(), 0, None)

    @pytest.mark.parametrize("coord", _ALL_COORDS)
    def test_view_explicit_coord_accepted(self, coord):
        view = TrajectoryView(_traj_table(), 0, coord)
        assert view.coord_system == coord


class TestLocSeqCoordNoneByDesign:
    """LocSeqDataset legitimately carries coord_system None; a real system is rejected."""

    def test_direct_construction_without_coord_ok(self):
        ds = LocSeqDataset(table=_locseq_table())
        assert ds.coord_system is None

    def test_direct_construction_explicit_none_ok(self):
        ds = LocSeqDataset(table=_locseq_table(), coord_system=None)
        assert ds.coord_system is None

    @pytest.mark.parametrize("coord", _ALL_COORDS)
    def test_real_coord_rejected(self, coord):
        with pytest.raises(ValueError, match="no coordinate semantics"):
            LocSeqDataset(table=_locseq_table(), coord_system=coord)

    def test_init_from_seqs_stays_coordless(self):
        ds = LocSeqDataset.init_from_seqs([LocSeq.from_list(["a", "b"], entity_id="0")])
        assert ds.coord_system is None
        assert ds.get_view(0).seq == ["a", "b"]
