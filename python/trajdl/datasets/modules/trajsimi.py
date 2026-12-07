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

import math
from pathlib import Path
from typing import List, Optional, Sequence, Tuple, Union

import numpy as np
import torch
from torch.nn.utils.rnn import pad_sequence
from torch.utils.data import DataLoader, Dataset, RandomSampler

from ... import Trajectory, generate_spatial_features
from ...common.samples import TrajSimiSample
from ...tokenizers.trajcl import TrajCLTokenizer
from ..arrow import TrajectoryDataset
from .abstract import BaseTrajectoryDataModule

#: Content tag of the open similarity-dictionary container written by
#: :func:`save_simi_dict` (a ``np.savez`` zip of plain float64 arrays;
#: readable by any numpy install, never executes object code).
SIMI_DICT_FORMAT = "trajdl_simi_dict"

#: Schema version string carried by that container.
SIMI_DICT_SCHEMA_VERSION = "1"

#: Frozen dtype/ndim manifest of the three distance-matrix members.
SIMI_DICT_MATRIX_MEMBERS: Tuple[str, ...] = ("trains_simi", "evals_simi", "tests_simi")

#: First bytes of a zip container — np.savez output sniffed
#: extension-agnostically by :func:`load_simi_dict`.
_ZIP_MAGIC = b"PK\x03\x04"


def save_simi_dict(
    path: Union[str, Path],
    trains_simi: np.ndarray,
    evals_simi: np.ndarray,
    tests_simi: np.ndarray,
    max_distance: float,
) -> None:
    """Persist the trajsimi distance matrices as an open npz container.

    The container holds the three pairwise distance matrices as ``float64``
    2-D arrays (members ``trains_simi`` / ``evals_simi`` / ``tests_simi``),
    the shared normalization constant as a 0-d ``float64`` (member
    ``max_distance``) and two string members (``format`` =
    ``"trajdl_simi_dict"``, ``schema_version``).  Replaces the legacy
    ``pickle`` of ``(list-of-lists, list-of-lists, list-of-lists, float)``;
    the file is readable by :func:`numpy.load` with ``allow_pickle=False``.
    """
    max_distance = float(max_distance)
    if not math.isfinite(max_distance) or max_distance <= 0:
        raise ValueError(
            f"max_distance must be a positive finite float, got {max_distance!r}"
        )
    members = {
        "format": np.array(SIMI_DICT_FORMAT),
        "schema_version": np.array(SIMI_DICT_SCHEMA_VERSION),
        "max_distance": np.float64(max_distance),
    }
    for name, mat in zip(
        SIMI_DICT_MATRIX_MEMBERS, (trains_simi, evals_simi, tests_simi)
    ):
        arr = np.ascontiguousarray(mat, dtype=np.float64)
        if arr.ndim != 2 or arr.shape[0] != arr.shape[1]:
            raise ValueError(
                f"{name} must be a square 2-D distance matrix, got shape {arr.shape}"
            )
        members[name] = arr
    # Write through a file handle so np.savez cannot append its own
    # ".npz" to the caller-chosen path.
    with open(path, "wb") as f:
        np.savez(f, **members)


def load_simi_dict(
    path: Union[str, Path],
) -> Tuple[np.ndarray, np.ndarray, np.ndarray, float]:
    """Load a similarity dictionary persisted by :func:`save_simi_dict`.

    The open npz container is the only serving face: the leading bytes must
    be the zip magic (``PK\\x03\\x04``, i.e. the npz written by
    :func:`save_simi_dict`), and every member is validated against the
    frozen manifest with ``allow_pickle=False``.  The legacy pickle
    dictionary is retired and never read under any flag: unpickling
    executes arbitrary code embedded in the file, and the npz container
    fully replaces it.
    """
    origin = str(path)
    with open(path, "rb") as f:
        head = f.read(4)
    if head[:4] != _ZIP_MAGIC:
        raise ValueError(
            f"{origin}: not a trajdl similarity-dictionary container. "
            "Legacy pickle similarity dictionaries (.pkl) are retired and "
            "are never read: unpickling executes arbitrary code embedded in "
            "the file (remote code execution risk). Re-generate the distance "
            "matrices and persist the open npz container with "
            "trajdl.datasets.modules.trajsimi.save_simi_dict() (a plain zip "
            "of float64 arrays, readable by numpy with allow_pickle=False)"
        )
    return _load_simi_dict_npz(path, origin)


def _load_simi_dict_npz(
    path: Union[str, Path], origin: str
) -> Tuple[np.ndarray, np.ndarray, np.ndarray, float]:
    """Read and manifest-validate one npz container written by :func:`save_simi_dict`."""
    expected = {"format", "schema_version", "max_distance", *SIMI_DICT_MATRIX_MEMBERS}
    with np.load(path, allow_pickle=False) as archive:
        present = set(archive.files)
        missing = sorted(expected - present)
        extra = sorted(present - expected)
        if missing or extra:
            raise ValueError(
                f"{origin}: similarity-dictionary container members deviate "
                f"from the manifest (missing={missing}, unexpected={extra})"
            )
        fmt = str(archive["format"][()])
        if fmt != SIMI_DICT_FORMAT:
            raise ValueError(
                f"{origin}: not a trajdl similarity-dictionary container "
                f"(format tag {fmt!r}, expected {SIMI_DICT_FORMAT!r})"
            )
        version = str(archive["schema_version"][()])
        if version != SIMI_DICT_SCHEMA_VERSION:
            raise ValueError(
                f"{origin}: unsupported similarity-dictionary schema version "
                f"{version!r}, this trajdl version reads "
                f"{SIMI_DICT_SCHEMA_VERSION!r}; upgrade trajdl"
            )
        dist = archive["max_distance"]
        if dist.ndim != 0 or dist.dtype != np.float64:
            raise ValueError(
                f"{origin}: similarity-dictionary max_distance must be a 0-d "
                f"float64 value (got ndim={dist.ndim}, dtype={dist.dtype})"
            )
        max_distance = float(dist)
        if not math.isfinite(max_distance) or max_distance <= 0:
            raise ValueError(
                f"{origin}: similarity-dictionary max_distance must be a "
                f"positive finite float (got {max_distance!r})"
            )
        matrices = []
        for name in SIMI_DICT_MATRIX_MEMBERS:
            arr = archive[name]
            if arr.dtype != np.float64 or arr.ndim != 2:
                raise ValueError(
                    f"{origin}: similarity-dictionary matrix {name!r} must be "
                    f"float64 with ndim=2 (got dtype={arr.dtype}, ndim={arr.ndim})"
                )
            matrices.append(arr)
    return *matrices, max_distance


class TrajSimiSplitDataset(Dataset):
    """Simple map-style dataset for TrajSimi splits."""

    def __init__(self, trajs: Sequence[Trajectory]):
        self.trajs = trajs

    def __len__(self) -> int:
        return len(self.trajs)

    def __getitem__(self, idx: int) -> Tuple[int, Trajectory]:
        return idx, self.trajs[idx]  # type: ignore


class TrajSimiDataModule(BaseTrajectoryDataModule):
    """
    DataModule for TrajSimi downstream task.

    Loads the `val_trajs` dataset and the corresponding distance matrix
    from `traj_simi_dict_{metric}.npz` (open container written by
    :func:`save_simi_dict`; the npz is the only serving face).
    Splits the data into train, eval, and test exactly as in the baseline.

    The legacy distance dict ``.pkl`` was a third-party authors' artifact
    (no writer exists in this repo) read through pickle — which executes
    arbitrary code from the file.  The pickle arm is retired: :meth:`setup`
    serves the open npz container only, and a ``.pkl`` sitting in
    ``data_dir`` is refused loudly with a pointer to :func:`save_simi_dict`.
    """

    def __init__(
        self,
        data_dir: str,
        metric: str,
        tokenizer: Union[str, TrajCLTokenizer],
        train_batch_size: int = 256,
        val_batch_size: int = 256,
        num_cpus: int = 4,
    ):
        super().__init__(
            train_batch_size=train_batch_size,
            val_batch_size=val_batch_size,
            num_cpus=num_cpus,
        )
        self.data_dir = Path(data_dir)
        self.metric = metric

        if isinstance(tokenizer, str):
            # Path-or-instance dispatch is legal at this boundary (register
            # [36] str-tokenizer lazy arm): a str is a serialized-tokenizer
            # path resolved at construction, so the attribute is a tokenizer
            # instance for the rest of the run; non-str values are taken to
            # be instances already.
            self.tokenizer = TrajCLTokenizer.load_pretrained(tokenizer)
        else:
            self.tokenizer = tokenizer

        # These will be populated in setup()
        self.train_trajs: Sequence[Trajectory] = []
        self.val_trajs: Sequence[Trajectory] = []
        self.test_trajs: Sequence[Trajectory] = []

        self.train_simi_matrix: Optional[torch.FloatTensor] = None
        self.val_simi_matrix: Optional[torch.FloatTensor] = None
        self.test_simi_matrix: Optional[torch.FloatTensor] = None

    def setup(self, stage: Optional[str] = None):
        """Load data and split."""
        # 1. Load trajectories
        ds = TrajectoryDataset.load(self.data_dir / "val_trajs")

        all_trajs = list(ds.iter_as_seqs())
        total = len(all_trajs)

        # Proportional split (70%/10%/20%) for both full and small datasets
        n_train = int(total * 0.7)
        n_eval = int(total * 0.1)
        self.train_trajs = all_trajs[:n_train]
        self.val_trajs = all_trajs[n_train : n_train + n_eval]
        self.test_trajs = all_trajs[n_train + n_eval :]

        # 2. Load distance matrices (open npz is the only serving face;
        # a legacy .pkl in data_dir is refused loudly, never silently ignored)
        npz_path = self.data_dir / f"traj_simi_dict_{self.metric}.npz"
        pkl_path = self.data_dir / f"traj_simi_dict_{self.metric}.pkl"
        if npz_path.exists():
            simi_path: Path = npz_path
        elif pkl_path.exists():
            raise ValueError(
                f"{pkl_path}: legacy pickle similarity dictionary found but "
                "it cannot be served — the pickle arm is retired (unpickling "
                "executes arbitrary code embedded in the file). Re-generate "
                "the distance matrices and persist the open npz container "
                "with trajdl.datasets.modules.trajsimi.save_simi_dict() as "
                f"{npz_path}"
            )
        else:
            raise FileNotFoundError(
                f"{self.data_dir}: no traj_simi_dict_{self.metric}.npz "
                "(open format, write it with save_simi_dict) found"
            )
        trains_simi, evals_simi, tests_simi, max_distance = load_simi_dict(simi_path)

        # Normalize matrices
        def normalize(mat_list):
            mat = torch.tensor(mat_list, dtype=torch.float32)
            # Original TrajCL does: (simi + simi.T) / max_distance
            mat = (mat + mat.T) / max_distance
            return mat

        self.train_simi_matrix = normalize(trains_simi)
        self.val_simi_matrix = normalize(evals_simi)
        self.test_simi_matrix = normalize(tests_simi)

        # Setup Datasets
        self.train_ds = TrajSimiSplitDataset(self.train_trajs)
        self.val_ds = TrajSimiSplitDataset(self.val_trajs)
        self.test_ds = TrajSimiSplitDataset(self.test_trajs)

    def train_dataloader(self) -> DataLoader:
        # 完美对齐原始 TrajCL 的 (N/B)^2 批次采样逻辑
        n_samples = len(self.train_ds)
        counts = math.ceil((n_samples / self.train_batch_size) ** 2)
        total_samples = counts * self.train_batch_size

        sampler = RandomSampler(
            self.train_ds, replacement=True, num_samples=total_samples
        )

        return DataLoader(
            self.train_ds,
            batch_size=self.train_batch_size,
            sampler=sampler,
            collate_fn=self._train_collate_fn,
            num_workers=self.num_cpus,
            pin_memory=True,
            drop_last=False,
        )

    def val_dataloader(self) -> DataLoader:
        return DataLoader(
            self.val_ds,
            batch_size=self.val_batch_size,
            shuffle=False,
            collate_fn=self._eval_collate_fn,
            num_workers=self.num_cpus,
            pin_memory=True,
            drop_last=False,
        )

    def test_dataloader(self) -> DataLoader:
        return DataLoader(
            self.test_ds,
            batch_size=self.val_batch_size,
            shuffle=False,
            collate_fn=self._eval_collate_fn,
            num_workers=self.num_cpus,
            pin_memory=True,
            drop_last=False,
        )

    def collate_function(self, ds) -> TrajSimiSample:
        """
        Abstract method implementation - not used by TrajSimiDataModule.

        TrajSimiDataModule uses custom _train_collate_fn and _eval_collate_fn
        directly in train_dataloader/val_dataloader/test_dataloader.
        This method is required to satisfy the abstract base class.
        """
        raise NotImplementedError(
            "TrajSimiDataModule does not use collate_function. "
            "Use _train_collate_fn or _eval_collate_fn instead."
        )

    def _process_trajectories(
        self, trajs: Sequence[Trajectory]
    ) -> Tuple[torch.Tensor, torch.Tensor, List[int]]:
        tokenizer = self.tokenizer
        tokens_list = []
        spatial_list = []
        lengths = []

        boundary = tokenizer.web_grid.boundary  # type: ignore
        step_x = tokenizer.web_grid.step_x  # type: ignore
        # Match original TrajCL behavior for spatial features
        ref_length = step_x * 11 / 1.414

        for traj in trajs:
            result = tokenizer.encode_traj(traj, return_as="pt", return_coords=True)  # type: ignore
            spatial_features = generate_spatial_features(
                result.coords,
                boundary.min_x,
                boundary.max_x,
                boundary.min_y,
                boundary.max_y,
                ref_length,
            )
            spatial_tensor = torch.tensor(spatial_features, dtype=torch.float32)

            tokens_list.append(result.token_ids)
            spatial_list.append(spatial_tensor)
            lengths.append(len(result.token_ids))

        cell_seq = pad_sequence(
            tokens_list, batch_first=True, padding_value=tokenizer.pad
        )

        max_len = cell_seq.shape[1]
        spatial_feat = torch.zeros(len(spatial_list), max_len, 4)
        for i, feat in enumerate(spatial_list):
            spatial_feat[i, : feat.shape[0], :] = feat

        return cell_seq, spatial_feat, lengths

    def _train_collate_fn(self, batch: List[Tuple[int, Trajectory]]) -> TrajSimiSample:
        indices = [item[0] for item in batch]
        trajs = [item[1] for item in batch]

        cell_seq, spatial_feat, lengths = self._process_trajectories(trajs)

        # Get sub-matrix
        idx_tensor = torch.tensor(indices, dtype=torch.long)
        if self.train_simi_matrix is None:
            raise RuntimeError("call setup() first")
        sub_simi = self.train_simi_matrix[idx_tensor][:, idx_tensor]

        return TrajSimiSample(
            cell_seq=cell_seq,
            spatial_feat=spatial_feat,
            lengths=lengths,
            sub_simi=sub_simi,  # type: ignore
        )

    def _eval_collate_fn(self, batch: List[Tuple[int, Trajectory]]) -> TrajSimiSample:
        # For eval/test, we don't need the sub_simi per batch, because we compute global metric
        trajs = [item[1] for item in batch]
        cell_seq, spatial_feat, lengths = self._process_trajectories(trajs)

        return TrajSimiSample(
            cell_seq=cell_seq,
            spatial_feat=spatial_feat,
            lengths=lengths,
            sub_simi=None,
        )
