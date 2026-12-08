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
from traj_dist_rs import dtw


def test_dtw(traj_samples):
    traj1 = traj_samples[0]
    traj2 = traj_samples[1]

    assert np.allclose(
        dtw(traj1.to_numpy()[0], traj2.to_numpy()[0], "euclidean").distance,
        0.7197415517087679,
    )
    assert np.allclose(
        dtw(traj1.to_numpy()[0], traj2.to_numpy()[0], "spherical").distance,
        65467.544078111,
    )
