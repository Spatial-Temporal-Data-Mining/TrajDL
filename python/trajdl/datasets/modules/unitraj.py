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

"""UniTraj data module: setup loads the L2 Arrow dataset once, sample assembly happens in the L3 adapter.

Data protocol: source data = a TrajectoryDataset
directory persisted to disk (the authors' pickle converted by
scripts/benchmark/unitraj/scripts/convert_to_arrow.py); for the
bit-for-bit-aligned implementation of resampling/masking/normalization see
``trajdl.datasets.arrow.ext.unitraj.UnitrajSampleDataset``.
"""

from typing import ClassVar

from lightning import LightningDataModule
from torch.utils.data import DataLoader, default_collate

from ...common.samples import UniTrajSample
from ..arrow import TrajectoryDataset
from ..arrow.ext.unitraj import Normalize, UnitrajSampleDataset


class UnitrajDataModule(LightningDataModule):
    """UniTraj pre-training data module (train/val share source and protocol, aligned with the source main.py).

    ``data_path`` points to the L2 TrajectoryDataset directory; setup() loads it
    once and builds the L3 sample adapter, shared by the train/val dataloaders
    (the dataset is no longer rebuilt every epoch).

    The sample path is pure numpy/torch (polars-free runtime, ruling 13): the
    per-sample resampling in ``arrow.ext.unitraj`` runs identically in the
    parent and in ``fork()``-ed DataLoader workers — no dataframe-engine
    executor is materialized in the parent, so the retired polars fork-safety
    contract no longer applies and nothing must be reintroduced that would
    revive it (see the compliance gate ``test_polars_free_runtime.py``).

    ``norm_mean``/``norm_std`` are the coordinate statistics of the corpus the
    model trains on: corpus properties, not algorithm defaults, they are
    forwarded to ``Normalize`` and must come from the benchmark config.
    """

    path_params: ClassVar[tuple[str, ...]] = ("data_path",)

    def __init__(
        self,
        data_path: str | None = None,
        batch_size: int = 1024,
        max_len: int = 200,
        mask_ratio: float = 0.5,
        num_workers: int = 8,
        norm_mean: list[float] | None = None,
        norm_std: list[float] | None = None,
    ):
        super().__init__()
        self.data_path = data_path
        self.batch_size = batch_size
        self.max_len = max_len
        self.mask_ratio = mask_ratio
        self.num_workers = num_workers
        self.norm_mean = norm_mean
        self.norm_std = norm_std
        self._sample_ds: UnitrajSampleDataset | None = None

    def setup(self, stage: str | None = None) -> None:
        self._sample_dataset()

    def _sample_dataset(self) -> UnitrajSampleDataset:
        if self._sample_ds is None:
            self._sample_ds = UnitrajSampleDataset(
                TrajectoryDataset.load(self.data_path),
                max_len=self.max_len,
                transform=Normalize(mean=self.norm_mean, std=self.norm_std),
                mask_ratio=self.mask_ratio,
            )
        return self._sample_ds

    def train_dataloader(self) -> DataLoader:
        return DataLoader(
            self._sample_dataset(),
            batch_size=self.batch_size,
            shuffle=True,
            num_workers=self.num_workers,
            pin_memory=True,
            collate_fn=self._collate,
        )

    def val_dataloader(self) -> DataLoader:
        return DataLoader(
            self._sample_dataset(),
            batch_size=self.batch_size,
            shuffle=False,
            num_workers=self.num_workers,
            collate_fn=self._collate,
        )

    @staticmethod
    def _collate(batch_list) -> UniTrajSample:
        # default_collate 的堆叠结果与旧 dict 批逐位一致，仅改以 Sample 结构化返回
        return UniTrajSample(**default_collate(batch_list))
