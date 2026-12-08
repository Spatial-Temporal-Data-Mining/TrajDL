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

from math import sqrt
from typing import List

import numpy as np
import pytest
from trajdl import Trajectory
from trajdl.datasets.arrow.traj import TrajectoryDataset
from trajdl.ops import rdp

rng = np.random.default_rng(seed=42)


def distance(a: List[float], b: List[float]) -> float:
    return sqrt((a[0] - b[0]) ** 2 + (a[1] - b[1]) ** 2)


def point_line_distance(
    point: List[float], start: List[float], end: List[float]
) -> float:
    if start == end:
        return distance(point, start)
    else:
        n = abs(
            (end[0] - start[0]) * (start[1] - point[1])
            - (start[0] - point[0]) * (end[1] - start[1])
        )
        d = sqrt((end[0] - start[0]) ** 2 + (end[1] - start[1]) ** 2)
        return n / d


def rdp_func(points: List[List[float]], epsilon: float) -> List[List[float]]:
    if len(points) <= 2:
        return points

    dmax = 0.0
    index = 0
    for i in range(1, len(points) - 1):
        d = point_line_distance(points[i], points[0], points[-1])
        if d > dmax:
            index = i
            dmax = d

    if dmax > epsilon:
        results = rdp_func(points[: index + 1], epsilon)[:-1] + rdp_func(
            points[index:], epsilon
        )
    else:
        results = [points[0], points[-1]]

    return results


class TestSimplify:
    @pytest.mark.parametrize("epsilon", [100, 10, 1, 0, 0.1, 0.01, 0.001, 0.0001])
    def test_rdp_with_view(
        self, epsilon: float, test_trajectory_dataset: TrajectoryDataset
    ):
        """测试rdp对于视图数据是否正常

        Parameters
        ----------
        epsilon : float
            epsilon参数
        test_trajectory_dataset : TrajectoryDataset
            轨迹数据集
        """
        random_indices = rng.choice(
            len(test_trajectory_dataset),
            min(len(test_trajectory_dataset), 100),
            replace=False,
        )
        for i in random_indices:
            py_result = np.array(
                rdp_func(test_trajectory_dataset.get_view(i).seq, epsilon)
            ).reshape(-1, 2)
            rust_result, _ = rdp(
                test_trajectory_dataset.get_view(i), epsilon
            ).to_numpy()
            assert np.allclose(py_result, rust_result)

    @pytest.mark.parametrize("epsilon", [100, 10, 1, 0, 0.1, 0.01, 0.001, 0.0001])
    def test_rdp_with_owned(self, epsilon: float, traj_samples: List[Trajectory]):
        """测试rdp对于容器类型是否正常

        Parameters
        ----------
        epsilon : float
            epsilon参数
        traj_samples : List[Trajectory]
            轨迹数据集
        """
        random_indices = rng.choice(
            len(traj_samples), min(len(traj_samples), 100), replace=False
        )
        for i in random_indices:
            py_result = np.array(
                rdp_func(traj_samples[i].to_numpy()[0].tolist(), epsilon)
            ).reshape(-1, 2)
            rust_result, _ = rdp(traj_samples[i], epsilon).to_numpy()
            assert np.allclose(py_result, rust_result)
