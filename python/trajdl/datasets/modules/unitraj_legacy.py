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

"""The pre-rework UniTraj dataset (output snapshot of the old pickle implementation, only for generating dataset parity fixtures).

Copied from TrajectoryDataset in python/trajdl/datasets/modules/unitraj.py;
the only difference: the constructor takes the pickle DataFrame directly
instead of a path. After the Arrow rework this file is kept as the
reproducible source of the fixtures.

The implementation was migrated to polars and then to pure numpy (ruling 13,
polars-free runtime); the per-row output semantics
(bin grid, bin means, interval derivation) are frozen against the retired
reference implementation by the anchored equivalence test
``py_tests/datasets/modules/test_unitraj_legacy_equivalence.py``.

Internal module, not exported from ``trajdl.datasets``: dev-parity-fixture-only
(its only consumer is scripts/benchmark/unitraj/scripts/gen_dataset_parity_fixtures.py),
not a public API.
"""

import math
import random
from typing import Dict

import numpy as np
import torch
from rdp import rdp
from torch.utils.data import Dataset

MIN_POINTS = 36
MAX_POINTS = 600
MIN_SAMPLING_RATIO = 0.35


class Normalize:
    """Center/scale with per-corpus coordinate statistics (explicit only).

    Same contract as arrow.ext.unitraj.Normalize: mean/std are corpus
    properties and must be supplied by the caller; the author-protocol
    replica keeps the numeric behaviour for explicit pairs.
    """

    def __init__(self, mean=None, std=None):
        if mean is None or std is None:
            raise ValueError(
                "Normalize requires explicit mean and std (per-corpus "
                "coordinate statistics); measure them on the corpus being "
                "normalized or load the pair from the model's training config"
            )
        self.mean = torch.tensor(mean, dtype=torch.float32)
        self.std = torch.tensor(std, dtype=torch.float32)

    def __call__(self, trajectory):
        return (trajectory - self.mean) / self.std


def logarithmic_sampling_ratio(length, min_points=36, max_points=600, min_ratio=0.35):
    if length <= min_points:
        return 1.0
    elif length >= max_points:
        return min_ratio
    else:
        ratio = 1.0 - math.log(length - min_points + 1) / math.log(
            max_points - min_points + 1
        ) * (1.0 - min_ratio)
        return max(ratio, min_ratio)


def _grouped_kahan_means(values, group_idx):
    """Per-group means with the polars float64 kernel (bit-compatible).

    Mirrors ``arrow.ext.unitraj._grouped_kahan_means`` (the two modules are
    deliberately independent copies: this one is the parity-replica oracle).
    ``group_idx`` must be non-decreasing; each group is summed with the
    compensated (Kahan) kernel polars' mean uses — sum seeded with the first
    value, compensated running correction, divided by the group length — so
    the aggregates stay bit-identical to the retired polars/pandas captures.
    """
    bins = []
    means = []
    current = None
    s = 0.0
    c = 0.0
    n = 0
    for b, v in zip(group_idx, values):
        b = int(b)
        v = float(v)
        if b != current:
            if current is not None:
                means.append(s / n)
            current = b
            bins.append(b)
            s = v
            c = 0.0
            n = 1
        else:
            y = v - c
            t = s + y
            c = (t - s) - y
            s = t
            n += 1
    if current is not None:
        means.append(s / n)
    return bins, means


class LegacyUnitrajDataset(Dataset):
    def __init__(self, data, max_len=200, transform=None, mask_ratio=0.5):
        self.data = data
        self.transform = transform
        self.max_len = max_len
        self.mask_ratio = mask_ratio
        self.num_masked_points = int(self.max_len * self.mask_ratio)
        self.sampling_ratios = [
            logarithmic_sampling_ratio(length)
            for length in np.arange(MIN_POINTS, MAX_POINTS + 1, 1)
        ]
        self.mask_strategy = "random"

    def set_mask_ratio(self, mask_ratio):
        self.mask_ratio = mask_ratio
        self.num_masked_points = int(self.max_len * self.mask_ratio)

    def __len__(self):
        return len(self.data)

    def __getitem__(self, idx):
        # Step 1: get a trajectory data
        resampled = self.resample_trajectory(idx)
        # Step 2: get coordinates and time interval
        trajectory = torch.tensor(
            np.column_stack((resampled["longitude"], resampled["latitude"])),
            dtype=torch.float32,
        )
        intervals = torch.tensor(resampled["interval"], dtype=torch.float32)
        # Step 3: masking
        trajectory_length = len(resampled["time"])
        mask_strategy = random.random()
        if mask_strategy < 0.7:
            # random
            mask = self.apply_random_mask(trajectory_length)
        elif mask_strategy < 0.85:
            # rdp
            mask = self.apply_rdp_mask(trajectory)
        elif mask_strategy < 0.9:
            # block
            mask = self.apply_block_mask(trajectory_length)
        else:
            # lastn
            mask = self.apply_last_n_mask(trajectory_length)

        original = trajectory[0]
        trajectory = trajectory - original
        # apply transform
        if self.transform:
            trajectory = self.transform(trajectory)

        # Step 4: padding or truncate
        trajectory, attention_mask = self.pad_or_truncate(trajectory)
        intervals, _ = self.pad_or_truncate(intervals)

        # Step 5: make sure mask is consistent as trajectory
        mask = np.pad(
            mask, (0, max(0, self.max_len - trajectory_length)), constant_values=0
        )
        current_masked_points = mask.sum()
        if current_masked_points < self.num_masked_points:
            additional_mask_needed = self.num_masked_points - current_masked_points
            padding_indices = np.where(mask == 0)[0]
            additional_indices = np.random.choice(
                padding_indices, size=additional_mask_needed, replace=False
            )
            mask[additional_indices] = 1

        # Step 6: return information
        trajectory = trajectory.transpose(0, 1)
        mask_indices = torch.tensor(np.where(mask == 1)[0]).long()

        inputs = {
            "trajectory": trajectory,
            "attention_mask": attention_mask,
            "original": original,
            "intervals": intervals,
            "indices": mask_indices,
        }

        return inputs

    def apply_random_mask(self, trajectory_length):
        trajectory_length = min(trajectory_length, self.max_len)
        num_points = int(trajectory_length * self.mask_ratio)

        mask = np.full(trajectory_length, False, dtype=bool)
        mask_indices = np.random.choice(
            trajectory_length, size=num_points, replace=False
        )
        mask[mask_indices] = True
        return mask

    def apply_last_n_mask(self, trajectory_length, n=8):
        n = np.random.randint(3, 8)
        trajectory_length = min(trajectory_length, self.max_len)
        num_points = int(trajectory_length * self.mask_ratio)
        additional_mask_points = num_points - n
        mask = np.full(trajectory_length, False, dtype=bool)
        mask[-n:] = True
        indices = np.arange(trajectory_length - n)
        additional_indices = np.random.choice(
            indices, size=additional_mask_points, replace=False
        )
        mask[additional_indices] = True
        return mask

    def apply_block_mask(self, trajectory_length, block_size=8):
        block_size = np.random.randint(5, 15)

        trajectory_length = min(trajectory_length, self.max_len)
        num_points = int(trajectory_length * self.mask_ratio)
        additional_mask_points = num_points - block_size

        mask = np.full(trajectory_length, False, dtype=bool)

        start_idx = np.random.randint(0, trajectory_length - block_size + 1)

        mask[start_idx : start_idx + block_size] = True
        non_block_indices = np.where(~mask)[0]
        additional_indices = np.random.choice(
            non_block_indices, size=additional_mask_points, replace=False
        )
        mask[additional_indices] = True

        return mask

    def apply_rdp_mask(self, trajectory, epsilon=1e-4):
        trajectory = trajectory[: self.max_len]
        trajectory_length = len(trajectory)
        num_points = int(trajectory_length * self.mask_ratio)

        rdp_mask = rdp(trajectory, epsilon=epsilon, return_mask=True)
        rdp_mask = np.array(rdp_mask)
        rdp_mask[0], rdp_mask[-1] = False, False

        num_rdp_mask = rdp_mask.sum()

        if num_rdp_mask > num_points:
            indices = np.where(rdp_mask)[0]
            masked_indices = np.random.choice(indices, size=num_points, replace=False)
            rdp_mask[:] = False
            rdp_mask[masked_indices] = True

        elif num_rdp_mask < num_points:
            non_rdp_indices = np.where(~rdp_mask)[0]
            additional_mask_points = num_points - num_rdp_mask
            additional_indices = np.random.choice(
                non_rdp_indices, size=additional_mask_points, replace=False
            )
            rdp_mask[additional_indices] = True

        return rdp_mask

    def resample_trajectory(self, idx) -> Dict[str, np.ndarray]:
        """Resample one row of the author frame into numpy columns.

        Returns ``{"time": int64 epoch s, "longitude": float64, "latitude":
        float64, "interval": float32}`` — the same per-row semantics the
        retired polars/pandas implementations produced (bit-for-bit locked by
        ``py_tests/datasets/modules/test_unitraj_legacy_equivalence.py``).
        """
        sample = self.data.iloc[idx]
        # authors' rows carry second-level naive timestamps (array or
        # list of datetimes/strings; numpy normalizes both to us).
        time_us = np.asarray(sample["time"], dtype="datetime64[us]").astype(np.int64)
        seconds = time_us // 1_000_000
        longitude = np.array(
            [point[1] for point in sample["trajectory"]], dtype=np.float64
        )
        latitude = np.array(
            [point[0] for point in sample["trajectory"]], dtype=np.float64
        )
        trajectory_length = len(seconds)

        if random.random() < 0.3 and trajectory_length >= 360:
            # interval consistent resampling
            if trajectory_length > 540:
                sampling_interval = random.randint(8, 15)
            elif trajectory_length > 360:
                sampling_interval = random.randint(6, 10)
            elif trajectory_length >= 240:
                sampling_interval = random.randint(3, 6)

            # Fixed-interval bins anchored at midnight of the first
            # timestamp's day — the retired implementation let the frame's
            # naive datetime index resolve resample's default
            # ``origin="start_day"`` to exactly this midnight, pure calendar
            # arithmetic in the timestamps' own (naive) domain, so the grid
            # is timezone-invariant.  Bins are left-closed
            # ``[edge, edge + interval)`` labelled by their left edge and
            # span the whole time range (author timestamps are
            # second-resolution and monotonic, the legacy index contract),
            # so empty bins are kept as null-coordinate rows (which surface
            # as NaN in the tensor conversion).  Same construction as
            # ``arrow.ext.unitraj._resample_time_bins`` (mirrored semantics,
            # including the Kahan-kernel grouped means locked by the
            # equivalence anchor).
            day_origin = int(seconds[0]) // 86_400 * 86_400
            first_bin = (
                day_origin
                + (int(seconds[0]) - day_origin)
                // sampling_interval
                * sampling_interval
            )
            last_bin = (
                day_origin
                + (int(seconds[-1]) - day_origin)
                // sampling_interval
                * sampling_interval
            )
            n_bins = (last_bin - first_bin) // sampling_interval + 1
            bin_index = (seconds - first_bin) // sampling_interval
            filled_bins, lon_means = _grouped_kahan_means(longitude, bin_index)
            _, lat_means = _grouped_kahan_means(latitude, bin_index)
            lon_mean = np.full(n_bins, np.nan)
            lat_mean = np.full(n_bins, np.nan)
            lon_mean[filled_bins] = lon_means
            lat_mean[filled_bins] = lat_means
            times = first_bin + np.arange(n_bins, dtype=np.int64) * sampling_interval
            interval = np.zeros(n_bins, dtype=np.float32)
            if n_bins > 1:
                interval[1:] = float(sampling_interval)
            return {
                "time": times,
                "longitude": lon_mean,
                "latitude": lat_mean,
                "interval": interval,
            }
        # dynamic resampling with logarithmic ratio
        sampling_ratio = (
            1.0
            if trajectory_length <= MIN_POINTS
            else (
                MIN_SAMPLING_RATIO
                if trajectory_length >= MAX_POINTS
                else self.sampling_ratios[trajectory_length - MIN_POINTS]
            )
        )

        num_sampled_points = int(trajectory_length * sampling_ratio)
        resampled_indices = np.random.choice(
            np.arange(trajectory_length), size=num_sampled_points, replace=False
        )
        # Row-selection from the sorted numpy index array (no Python
        # materialization of rows).
        selected = np.sort(resampled_indices)
        times = seconds[selected]
        interval = np.zeros(len(times), dtype=np.float32)
        if len(times) > 1:
            interval[1:] = np.diff(times)
        return {
            "time": times,
            "longitude": longitude[selected],
            "latitude": latitude[selected],
            "interval": interval,
        }

    def pad_or_truncate(self, tensor):
        seq_len = len(tensor)
        if seq_len > self.max_len:
            tensor = tensor[: self.max_len]
            attention_mask = torch.ones(self.max_len)
            return tensor, attention_mask
        else:
            if tensor.dim() == 2:
                padded_tensor = torch.zeros((self.max_len, 2), dtype=tensor.dtype)
                attention_mask = torch.zeros(self.max_len, dtype=torch.float32)
                attention_mask[:seq_len] = 1
            else:
                padded_tensor = torch.zeros(self.max_len, dtype=tensor.dtype)
                attention_mask = None
            padded_tensor[:seq_len] = tensor

        return padded_tensor, attention_mask
