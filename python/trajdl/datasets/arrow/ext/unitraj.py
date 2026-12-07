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

# Provenance: Apache-2.0 port of UniTraj (https://github.com/Yasoz/UniTraj),
# upstream face ``utils/dataset.py``; attribution registered in NOTICE.

"""UniTraj L3 sample adapter: L2 TrajectoryDataset → resampling + four masks + normalized sample.

Ported bit-for-bit from ``UniTraj/utils/dataset.py`` in the UniTraj authors' public reference implementation
(snapshot of the legacy DataFrame implementation: python/trajdl/datasets/modules/unitraj_legacy.py):

- Input = one L2 TrajectoryDataset row (seq [lon, lat] + ts_seq in epoch
  seconds); each sample builds plain numpy columns (<= 646 points);
- Resampling: with 30% probability (and length >= 360) resample into time bins
  (legacy resample semantics reproduced exactly: bins are ``sampling_interval``
  wide, anchored at midnight (UTC calendar) of the first timestamp's day, empty
  bins kept as NaN rows — retained for bit-for-bit alignment); otherwise sample
  points at random using the logarithmic sampling ratio and restore the original
  order;
- Masking: 70% random / 15% RDP / 5% block / 10% last-n, uniformly topped up to
  mask_ratio * max_len;
- First-point centering + Normalize (the authors' corpus statistics) injected
  through transform.

The RNG consumption order matches the old implementation bit-for-bit (the call
sequence of random.random / random.randint / np.random.choice is left untouched);
parity is locked by py_tests/algorithms/parity/test_unitraj_dataset_parity.py.
"""

import math
import random
from typing import Tuple

import numpy as np
import torch
from rdp import rdp
from torch.utils.data import Dataset

MIN_POINTS = 36
MAX_POINTS = 600
MIN_SAMPLING_RATIO = 0.35
SECONDS_PER_DAY = 86400


def _grouped_kahan_means(values, group_idx):
    """Per-group means with the polars float64 kernel (bit-compatible).

    ``group_idx`` must be non-decreasing (monotonic timestamps ⇒ monotonic bin
    indices); each group's values are summed with the compensated (Kahan)
    kernel polars' mean uses — sum seeded with the first value, compensated
    running correction, divided by the group length — so the aggregates stay
    bit-identical to the frozen goldens (plain ``np.mean`` pairwise summation
    differs in the last bits and flips parity loudly).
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


def _resample_time_bins(
    time: np.ndarray, longitude: np.ndarray, latitude: np.ndarray, interval_s: int
) -> Tuple[np.ndarray, np.ndarray]:
    """Fixed-interval time-bin resampling (the legacy DataFrame semantics, exact).

    Bins are left-closed ``[edge, edge + interval_s)`` labelled by their left
    edge; the bin grid is anchored at midnight of the first timestamp's day
    (UTC calendar — the pre-migration naive epoch-based datetime index resolved
    its resample origin to exactly this) and spans the whole time range, so
    empty bins are kept as NaN-coordinate rows. ``time`` is int64 epoch seconds
    and must be monotonic (dataset contract, like the legacy monotonic-index
    requirement).

    Returns ``(coords, interval)``: an (n_bins, 2) float64 ``[lon, lat]``
    matrix (empty bins NaN) and the float32 interval column (0 for the first
    bin, ``interval_s`` afterwards).
    """
    day_origin = int(time[0]) // SECONDS_PER_DAY * SECONDS_PER_DAY
    first_bin = day_origin + (int(time[0]) - day_origin) // interval_s * interval_s
    last_bin = day_origin + (int(time[-1]) - day_origin) // interval_s * interval_s
    n_bins = (last_bin - first_bin) // interval_s + 1
    bin_idx = (time - first_bin) // interval_s
    interval = np.zeros(n_bins, dtype=np.float32)
    if n_bins > 1:
        interval[1:] = float(interval_s)
    # Grouped means with polars' Kahan-sum kernel (see _grouped_kahan_means for
    # the bit-identity argument); empty bins are not produced and stay
    # NaN-filled below, like the legacy NaN rows.
    lon_mean = np.full(n_bins, np.nan)
    lat_mean = np.full(n_bins, np.nan)
    filled_bins, lon_means = _grouped_kahan_means(longitude, bin_idx)
    lon_mean[filled_bins] = lon_means
    _, lat_means = _grouped_kahan_means(latitude, bin_idx)
    lat_mean[filled_bins] = lat_means
    coords = np.column_stack((lon_mean, lat_mean))
    return coords, interval


class Normalize:
    """Center/scale a trajectory with per-corpus coordinate statistics.

    mean/std are properties of the training corpus, not of the algorithm:
    a pair measured on one corpus silently corrupts coordinates on any
    other, so they must be supplied by the caller (benchmark config,
    evaluation command line) and no default can be honest here.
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
    """Logarithmic sampling ratio: decays from 1.0 -> min_ratio logarithmically with length"""
    if length <= min_points:
        return 1.0
    elif length >= max_points:
        return min_ratio
    else:
        ratio = 1.0 - math.log(length - min_points + 1) / math.log(
            max_points - min_points + 1
        ) * (1.0 - min_ratio)
        return max(ratio, min_ratio)


class UnitrajSampleDataset(Dataset):
    """Per-sample adapter over an L2 TrajectoryDataset (resampling/masking inside each __getitem__).

    Parameters
    ----------
    ds : TrajectoryDataset
        L2 Arrow dataset whose seq is [lon, lat] and ts_seq is epoch seconds.
    transform : callable, optional
        Applied to the centered trajectory (e.g. Normalize(mean=..., std=...)
        with the corpus statistics the model was trained under).
    """

    def __init__(self, ds, max_len=200, transform=None, mask_ratio=0.5):
        self.ds = ds
        self.transform = transform
        self.max_len = max_len
        self.mask_ratio = mask_ratio
        self.num_masked_points = int(self.max_len * self.mask_ratio)
        self.sampling_ratios = [
            logarithmic_sampling_ratio(length)
            for length in np.arange(MIN_POINTS, MAX_POINTS + 1, 1)
        ]

    def __len__(self):
        return len(self.ds)

    def _row_frame(self, idx) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
        view = self.ds.get_view(idx)
        seq = view.seq
        return (
            np.asarray(view.ts_seq, dtype=np.int64),
            np.array([p[0] for p in seq], dtype=np.float64),
            np.array([p[1] for p in seq], dtype=np.float64),
        )

    def __getitem__(self, idx):
        resampled_coords, resampled_interval = self.resample_trajectory(
            *self._row_frame(idx)
        )

        # Step 2: get coordinates and time interval
        trajectory = torch.tensor(resampled_coords, dtype=torch.float32)
        intervals = torch.tensor(resampled_interval, dtype=torch.float32)
        # Step 3: masking
        trajectory_length = resampled_coords.shape[0]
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

        return {
            "trajectory": trajectory,
            "attention_mask": attention_mask,
            "original": original,
            "intervals": intervals,
            "indices": mask_indices,
        }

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
        """Mask the last n points + randomly top up to 50% (n is actually drawn randomly from 3-7)"""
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
        """A contiguous block (5-14 points) + randomly top up to 50%"""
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
        """RDP key-point mask (randomly add/remove points when below/above 50%)"""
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

    def resample_trajectory(
        self,
        time: np.ndarray,
        longitude: np.ndarray,
        latitude: np.ndarray,
    ) -> Tuple[np.ndarray, np.ndarray]:
        """Resample one row; returns ``(coords, interval)`` float64 (N,2) / float32 (N,)."""
        trajectory_length = len(time)

        if random.random() < 0.3 and trajectory_length >= 360:
            # interval consistent resampling
            if trajectory_length > 540:
                sampling_interval = random.randint(8, 15)
            elif trajectory_length > 360:
                sampling_interval = random.randint(6, 10)
            elif trajectory_length >= 240:
                sampling_interval = random.randint(3, 6)

            return _resample_time_bins(time, longitude, latitude, sampling_interval)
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
            trajectory_length, size=num_sampled_points, replace=False
        )
        selected = np.sort(resampled_indices).astype(np.int64)
        times = time[selected]
        interval = np.zeros(len(times), dtype=np.float32)
        if len(times) > 1:
            interval[1:] = np.diff(times)
        coords = np.column_stack((longitude[selected], latitude[selected]))
        return coords, interval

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
