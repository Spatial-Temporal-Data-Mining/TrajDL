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

"""TrjSR Dataset: pairs degraded LR trajectories with original HR trajectories.

Both LR and HR trajectories are stored as ``TrajectoryDataset`` (Arrow-backed).
The LR dataset carries a feature table with a ``traj_idx`` column that maps
each degraded trajectory back to its original HR trajectory.

Usage::

    from trajdl.datasets import TrajectoryDataset
    from trajdl.datasets.arrow.ext.trjsr import TrjSRDataset

    hr_dataset = TrajectoryDataset.load("output/train_trajs")
    lr_dataset = TrajectoryDataset.load("output/lr_train_trajs")
    dataset = TrjSRDataset(lr_dataset, hr_dataset)

    lr_view, hr_view = dataset[0]
    # lr_view: TrajectoryView  — degraded trajectory (zero-copy view)
    # hr_view: TrajectoryView  — original HR trajectory (zero-copy view)
"""

from typing import List, Tuple, Union

import numpy as np
from torch.utils.data import Dataset

from .... import TrajectoryView
from ..traj import TrajectoryDataset


class TrjSRDataset(Dataset):
    """PyTorch Dataset that pairs LR (degraded) and HR (original) trajectories.

    Returns ``TrajectoryView`` objects (zero-copy Arrow views) which can be
    passed directly to Rust functions like ``traj_to_image``.

    Parameters
    ----------
    lr_dataset : TrajectoryDataset
        LR (degraded) trajectory dataset. Must have a feature table with
        a ``traj_idx`` column (int64) mapping each LR record to an HR index.
    hr_dataset : TrajectoryDataset
        The original HR trajectory dataset.
    """

    FEATURE_COL_TRAJ_IDX = "traj_idx"

    def __init__(self, lr_dataset: TrajectoryDataset, hr_dataset: TrajectoryDataset):
        super().__init__()
        # Validate by trying to access the feature column via public API;
        # get_feature raises ValueError if feature_table is None or column missing.
        lr_dataset.get_feature(0, self.FEATURE_COL_TRAJ_IDX)

        self.lr_dataset = lr_dataset
        self.hr_dataset = hr_dataset

    def __len__(self) -> int:
        return len(self.lr_dataset)

    def __getitem__(self, idx: int) -> Tuple[TrajectoryView, TrajectoryView]:
        """Return a (lr_view, hr_view) pair as TrajectoryView objects.

        Parameters
        ----------
        idx : int
            Index into the LR dataset.

        Returns
        -------
        Tuple[TrajectoryView, TrajectoryView]
            (lr_trajectory_view, hr_trajectory_view)
        """
        hr_idx = self.lr_dataset.get_feature(idx, self.FEATURE_COL_TRAJ_IDX)
        return self.lr_dataset.get_view(idx), self.hr_dataset.get_view(hr_idx)

    def __getitems__(
        self, indices: Union[np.ndarray, List[int]]
    ) -> List[Tuple[TrajectoryView, TrajectoryView]]:
        """Batch retrieval for DataLoader with batched indexing."""
        return [self[i] for i in indices]
