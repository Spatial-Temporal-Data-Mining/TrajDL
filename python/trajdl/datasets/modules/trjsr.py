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

"""TrjSR DataModule for trajectory super-resolution training.

Loads LR and HR ``TrajectoryDataset`` instances, converts trajectory
coordinates to grayscale images on-the-fly using Rust-accelerated
``traj_to_image``, and provides DataLoaders for Lightning training.

Strictly aligned with the official TrjSR ``MyDataset`` (dataset.py L24-46
in the official repo): ``__getitem__`` returns ``(lr_image, hr_image)``,
each as a single-channel float32 tensor in ``[0, 1]``.
"""

from dataclasses import dataclass, field
from typing import ClassVar, List, Optional, Tuple, Union

import numpy as np
import torch
from torch.utils.data import DataLoader, Subset

from ... import RectangleBoundary, TrajectoryView, traj_to_image, wgs84
from ...common.samples import TrjSRSample
from ...utils import get_num_cpus, load_tokenizer
from ..arrow.ext.trjsr import TrjSRDataset
from .abstract import BaseTrajectoryDataModule


@dataclass
class TrjSRDataModule(BaseTrajectoryDataModule):
    """Lightning DataModule for TrjSR training.

    Loads LR and HR ``TrajectoryDataset`` directories and converts
    trajectory coordinates to grayscale images on-the-fly using
    Rust-accelerated rendering.

    Parameters
    ----------
    tokenizer : Union[str, AbstractTokenizer, None]
        Inherited from :class:`BaseTrajectoryDataModule` (dataset_contract
        section 5.3: the DataModule and the model share one tokenizer
        instance).  TrjSR renders coordinates to images and the shipped
        ``TrjSRLightning`` carries no tokenizer, so this stays ``None``
        in practice; a serialized-tokenizer path is still accepted and
        resolved once in :meth:`setup`.
    train_hr_path : str
        Path to the training HR TrajectoryDataset directory.
    train_lr_path : str
        Path to the training LR TrajectoryDataset directory (with feature table).
    val_hr_path : str
        Path to the validation HR TrajectoryDataset directory.
    val_lr_path : str
        Path to the validation LR TrajectoryDataset directory (with feature table).
    boundary : RectangleBoundary or list of float
        Region bounding box in WGS84 coordinate system. Either a
        :class:`RectangleBoundary` or a 4-element list
        ``[min_lon, min_lat, max_lon, max_lat]`` (the yaml/CLI-friendly form,
        converted to a RectangleBoundary at construction time).
        Will be converted to Web Mercator internally for image rendering.
    batch_size : int
        Batch size for training and validation. Default: 32 (matches official
        ``DataLoader(batch_size=32)``).
    num_workers : int
        Number of DataLoader workers. Default: ``-1``, auto-resolved via
        ``get_num_cpus()`` (min of CPU affinity and cgroup quota), aligned
        with the other TrajDL DataModules. The official TrjSR repo
        hard-codes ``num_workers=8``.
    hr_width : int
        HR image width in pixels. Default: 324.
    hr_height : int
        HR image height in pixels. Default: 256.
    lr_width : int
        LR image width in pixels. Default: 162.
    lr_height : int
        LR image height in pixels. Default: 128.
    pixel_per_cell : int
        Pixels per cell side. Default: 2.
    max_train_samples : Optional[int]
        Cap on the number of training samples. The official ``MyDataset``
        slices ``hr_image_filenames[0:1280000]`` for training. Default:
        ``1_280_000``. Pass ``None`` to disable the cap (use the full
        dataset).
    max_val_samples : Optional[int]
        Cap on the number of validation samples. The official ``MyDataset``
        slices ``hr_image_filenames[0:320000]`` for validation. Default:
        ``320_000``. Pass ``None`` to disable the cap.
    pin_memory : bool
        Whether to use ``pin_memory`` in the DataLoaders. Default: ``False``,
        matching the official repo (which does not enable pin_memory).
    """

    train_hr_path: str = ""
    train_lr_path: str = ""
    val_hr_path: str = ""
    val_lr_path: str = ""
    path_params: ClassVar[tuple[str, ...]] = (
        "train_hr_path",
        "train_lr_path",
        "val_hr_path",
        "val_lr_path",
    )
    boundary: Optional[Union[RectangleBoundary, List[float]]] = None
    batch_size: int = 32
    num_workers: int = -1
    hr_width: int = 324
    hr_height: int = 256
    lr_width: int = 162
    lr_height: int = 128
    pixel_per_cell: int = 2
    max_train_samples: Optional[int] = 1_280_000
    max_val_samples: Optional[int] = 320_000
    pin_memory: bool = False

    # Loaded datasets in the base-class vocabulary (BaseSeqDataModule.setup
    # fills train_ds / val_ds / test_ds from the three-way paths; here
    # setup() fills the same names from the four LR/HR paths).
    train_ds: Optional[torch.utils.data.Dataset] = field(
        default=None, init=False, repr=False
    )
    val_ds: Optional[torch.utils.data.Dataset] = field(
        default=None, init=False, repr=False
    )
    test_ds: Optional[torch.utils.data.Dataset] = field(
        default=None, init=False, repr=False
    )
    _web_mercator_boundary: Optional[RectangleBoundary] = field(
        default=None, init=False, repr=False
    )

    def __post_init__(self) -> None:
        super().__post_init__()
        if self.boundary is None:
            raise ValueError("boundary must be provided (RectangleBoundary in WGS84).")
        if not isinstance(self.boundary, RectangleBoundary):
            min_lon, min_lat, max_lon, max_lat = self.boundary
            self.boundary = RectangleBoundary(
                min_point=wgs84(min_lon, min_lat), max_point=wgs84(max_lon, max_lat)
            )
        self.num_workers = (
            get_num_cpus() if self.num_workers == -1 else self.num_workers
        )

    @staticmethod
    def _maybe_subset(
        dataset: TrjSRDataset, max_samples: Optional[int]
    ) -> torch.utils.data.Dataset:
        """Return ``Subset(dataset, range(max_samples))`` if a cap applies."""
        if max_samples is None:
            return dataset
        n = min(max_samples, len(dataset))
        if n == len(dataset):
            return dataset
        return Subset(dataset, list(range(n)))

    def setup(self, stage: Optional[str] = None) -> None:
        # Tokenizer path-or-instance dispatch at this boundary mirrors
        # ``BaseSeqDataModule.setup`` (the str-tokenizer lazy arm of the
        # fast-path registry; ``load_tokenizer`` is the repo-wide face for
        # it).  TrjSR renders coordinates to images and the shipped
        # ``TrjSRLightning`` carries no tokenizer, so the inherited field
        # stays None in practice.
        if self.tokenizer is not None:
            self.tokenizer = load_tokenizer(self.tokenizer)

        if self._web_mercator_boundary is None:
            assert (
                self.boundary is not None
            ), "boundary must be set in __post_init__ before setup(), got None"
            self._web_mercator_boundary = self.boundary.to_web_mercator()

        if stage in ("fit", None):
            if self.train_ds is None:
                # ``_load_dataset`` is the base-class load hook — for
                # BaseTrajectoryDataModule it is literally
                # ``TrajectoryDataset.load(path)``.
                train_hr = self._load_dataset(self.train_hr_path)
                train_lr = self._load_dataset(self.train_lr_path)
                full = TrjSRDataset(train_lr, train_hr)
                self.train_ds = self._maybe_subset(full, self.max_train_samples)

            if self.val_ds is None:
                val_hr = self._load_dataset(self.val_hr_path)
                val_lr = self._load_dataset(self.val_lr_path)
                full = TrjSRDataset(val_lr, val_hr)
                self.val_ds = self._maybe_subset(full, self.max_val_samples)

    def collate_function(
        self, batch: List[Tuple[TrajectoryView, TrajectoryView]]
    ) -> TrjSRSample:
        """Convert TrajectoryView pairs to a :class:`TrjSRSample`.

        Each TrajectoryView is converted to Web Mercator and rendered to
        a grayscale image via Rust ``traj_to_image``. Output matches the
        official ``MyDataset`` contract: ``(lr_image, hr_image)``, both
        single-channel float32 tensors in ``[0, 1]``.

        Returns
        -------
        TrjSRSample
            Batch of LR and HR images, each of shape ``(B, 1, H, W)``
            with dtype ``float32`` and values in ``[0, 1]``.
        """
        boundary = self._web_mercator_boundary
        lr_images = []
        hr_images = []

        for lr_view, hr_view in batch:
            lr_traj = lr_view.to_web_mercator()
            hr_traj = hr_view.to_web_mercator()

            lr_img = traj_to_image(
                lr_traj,
                boundary,
                self.lr_width,
                self.lr_height,
                self.pixel_per_cell,
            )
            hr_img = traj_to_image(
                hr_traj,
                boundary,
                self.hr_width,
                self.hr_height,
                self.pixel_per_cell,
            )

            # Match torchvision.transforms.ToTensor: H×W uint8 → 1×H×W float32 in [0, 1]
            lr_images.append(
                torch.from_numpy(lr_img.astype(np.float32) / 255.0).unsqueeze(0)
            )
            hr_images.append(
                torch.from_numpy(hr_img.astype(np.float32) / 255.0).unsqueeze(0)
            )

        return TrjSRSample(
            lr_images=torch.stack(lr_images),
            hr_images=torch.stack(hr_images),
        )

    def train_dataloader(self) -> DataLoader:
        return DataLoader(
            self.train_ds,
            batch_size=self.batch_size,
            shuffle=True,
            num_workers=self.num_workers,
            collate_fn=self.collate_function,
            pin_memory=self.pin_memory,
        )

    def val_dataloader(self) -> DataLoader:
        return DataLoader(
            self.val_ds,
            batch_size=self.batch_size,
            shuffle=False,
            num_workers=self.num_workers,
            collate_fn=self.collate_function,
            pin_memory=self.pin_memory,
        )
