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
from traj_dist_rs import erp_standard


def test_erp(traj_samples):
    rng = np.random.default_rng(42)
    g = [rng.uniform(-179, 179), rng.uniform(-89, 89)]
    erp_standard(
        traj_samples[0].to_numpy()[0], traj_samples[1].to_numpy()[0], "euclidean", g
    )
    erp_standard(
        traj_samples[0].to_numpy()[0], traj_samples[1].to_numpy()[0], "spherical", g
    )
