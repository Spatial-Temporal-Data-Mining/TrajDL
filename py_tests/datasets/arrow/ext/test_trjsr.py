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

"""Tests for TrjSRDataset."""

from typing import List

import pyarrow as pa
import pytest
from trajdl import CoordinateSystem, Trajectory, TrajectoryView
from trajdl.datasets.arrow.ext.trjsr import TrjSRDataset
from trajdl.datasets.arrow.traj import TrajectoryDataset


@pytest.fixture
def hr_dataset() -> TrajectoryDataset:
    """HR dataset with 10 trajectories."""
    trajs = [
        Trajectory.from_list(
            [[i + j * 0.01, 40.0 + j * 0.01] for j in range(20)],
            CoordinateSystem.Wgs84,
        )
        for i in range(10)
    ]
    return TrajectoryDataset.init_from_seqs(trajs)


@pytest.fixture
def lr_dataset(hr_dataset: TrajectoryDataset) -> TrajectoryDataset:
    """LR dataset: 2 degraded versions per HR traj (20 total), with traj_idx feature."""
    lr_trajs: List[Trajectory] = []
    traj_idx_list: List[int] = []

    for hr_idx in range(len(hr_dataset)):
        view = hr_dataset.get_view(hr_idx)
        coords = view.seq  # List[List[float]]

        for offset in [0.001, 0.002]:
            degraded_coords = [[c[0] + offset, c[1] + offset] for c in coords[:10]]
            lr_trajs.append(
                Trajectory.from_list(degraded_coords, CoordinateSystem.Wgs84)
            )
            traj_idx_list.append(hr_idx)

    lr_ds = TrajectoryDataset.init_from_seqs(lr_trajs)
    feature_table = pa.table({"traj_idx": pa.array(traj_idx_list, type=pa.int64())})
    lr_ds.set_feature_table(feature_table)
    return lr_ds


class TestTrjSRDataset:
    def test_init_valid(
        self, lr_dataset: TrajectoryDataset, hr_dataset: TrajectoryDataset
    ):
        dataset = TrjSRDataset(lr_dataset, hr_dataset)
        assert len(dataset) == 20

    def test_init_no_feature_table(self, hr_dataset: TrajectoryDataset):
        """Should raise ValueError if lr_dataset has no feature table."""
        with pytest.raises(ValueError):
            TrjSRDataset(hr_dataset, hr_dataset)

    def test_init_missing_traj_idx_column(self, hr_dataset: TrajectoryDataset):
        """Should raise ValueError if feature table lacks traj_idx column."""
        lr_ds = TrajectoryDataset.init_from_seqs(
            [
                Trajectory.from_list([[0.0, 0.0], [1.0, 1.0]], CoordinateSystem.Wgs84)
                for _ in range(len(hr_dataset))
            ]
        )
        lr_ds.set_feature_table(
            pa.table(
                {"wrong_col": pa.array(list(range(len(hr_dataset))), type=pa.int64())}
            )
        )
        with pytest.raises(ValueError):
            TrjSRDataset(lr_ds, hr_dataset)

    def test_getitem_returns_trajectory_views(
        self, lr_dataset: TrajectoryDataset, hr_dataset: TrajectoryDataset
    ):
        dataset = TrjSRDataset(lr_dataset, hr_dataset)
        lr_view, hr_view = dataset[0]
        assert isinstance(lr_view, TrajectoryView)
        assert isinstance(hr_view, TrajectoryView)

    def test_getitem_correct_hr_mapping(
        self, lr_dataset: TrajectoryDataset, hr_dataset: TrajectoryDataset
    ):
        """Each LR record should map to the correct HR trajectory."""
        dataset = TrjSRDataset(lr_dataset, hr_dataset)

        for lr_idx in range(len(dataset)):
            lr_view, hr_view = dataset[lr_idx]
            expected_hr_idx = lr_dataset.get_feature(lr_idx, "traj_idx")
            expected_hr_view = hr_dataset.get_view(expected_hr_idx)

            assert len(hr_view) == len(expected_hr_view)
            assert hr_view.seq == expected_hr_view.seq

    def test_getitems_batch(
        self, lr_dataset: TrajectoryDataset, hr_dataset: TrajectoryDataset
    ):
        dataset = TrjSRDataset(lr_dataset, hr_dataset)
        results = dataset.__getitems__([0, 5, 10])
        assert len(results) == 3
        for lr_view, hr_view in results:
            assert isinstance(lr_view, TrajectoryView)
            assert isinstance(hr_view, TrajectoryView)

    def test_lr_view_length_matches(
        self, lr_dataset: TrajectoryDataset, hr_dataset: TrajectoryDataset
    ):
        """LR views should have the expected degraded length (10 points)."""
        dataset = TrjSRDataset(lr_dataset, hr_dataset)
        lr_view, _ = dataset[0]
        assert len(lr_view) == 10

    def test_hr_view_length_matches(
        self, lr_dataset: TrajectoryDataset, hr_dataset: TrajectoryDataset
    ):
        """HR views should have the original full length (20 points)."""
        dataset = TrjSRDataset(lr_dataset, hr_dataset)
        _, hr_view = dataset[0]
        assert len(hr_view) == 20
