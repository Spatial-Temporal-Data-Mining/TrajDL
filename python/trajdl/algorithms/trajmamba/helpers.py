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

"""TrajMamba tensor helpers—bit-for-bit identical to the authors' source ``TrajMamba/utils.py``
(only the subset needed by the model hot path; preprocessing/metric functions stay in the benchmark layer).
"""

import numpy as np
import torch
from einops import rearrange


def get_batch_mask(B, L, valid_len):
    mask = torch.arange(end=L, device=valid_len.device).unsqueeze(
        0
    ) >= valid_len.unsqueeze(
        -1
    )  # (B, L)
    return mask


def tokenize_timestamp(t):
    week = t[..., 0] % (7 * 24 * 60 * 60) / (24 * 60 * 60)
    hour = t[..., 0] % (24 * 60 * 60) / (60 * 60)
    minute = t[..., 0] % (60 * 60) / 60
    d_minute = t[..., 1] / 60
    timestamp = t[..., 0] / 60
    return week, hour, minute, d_minute, timestamp


def pack_input(hidden_states, mask):
    """Pack the valid timesteps of a padded batch into a flat sequence.

    Parameters
    ----------
    hidden_states : torch.Tensor
        Shape is [B,L,H].
    mask : torch.Tensor
        Shape is [B,L].

    Returns
    -------
    tuple
        (packed hidden states, the indices of the nonzero mask entries).
    """
    hidden_states = rearrange(hidden_states, "b s ... -> (b s) ...")
    indices = torch.nonzero(mask.flatten(), as_tuple=False).flatten()
    packed_hidden_states = hidden_states[indices]
    return packed_hidden_states, indices


def pad_input(hidden_states, indices, batch, seqlen):
    """Scatter packed timesteps back into a zero-filled padded layout.

    Parameters
    ----------
    hidden_states : torch.Tensor
        Shape is [B*L,H] not [B,L,H].
    indices : torch.Tensor
        The indices returned by ``pack_input``.

    Returns
    -------
    torch.Tensor
        The padded tensor, shape [B,L,H].
    """
    output = torch.zeros(
        batch * seqlen,
        *hidden_states.shape[1:],
        device=hidden_states.device,
        dtype=hidden_states.dtype,
    )
    output[indices] = hidden_states
    return rearrange(output, "(b s) ... -> b s ...", b=batch)


def lamda_scheduler(
    start_warmup_value, base_value, epochs, niter_per_ep, warmup_epochs=5
):
    warmup_schedule = np.array([])
    warmup_iters = warmup_epochs * niter_per_ep
    if warmup_epochs > 0:
        warmup_schedule = np.linspace(start_warmup_value, base_value, warmup_iters)

    schedule = np.ones(epochs * niter_per_ep - warmup_iters) * base_value
    schedule = np.concatenate((warmup_schedule, schedule))
    if len(schedule) != epochs * niter_per_ep:
        raise ValueError(
            f"epochs * niter_per_ep must equal the schedule length, got "
            f"epochs={epochs}, niter_per_ep={niter_per_ep}, "
            f"warmup_epochs={warmup_epochs}, "
            f"len(schedule)={len(schedule)}"
        )
    return schedule


def cal_tensor_geo_distance(a_coor: torch.Tensor, b_coor: torch.Tensor):
    """Calculcate the geographical distance between two points (or one target point and an array of points)."""
    a_coor, b_coor = torch.deg2rad(a_coor), torch.deg2rad(b_coor)
    a_x, a_y = a_coor[..., 0], a_coor[..., 1]
    b_x, b_y = b_coor[..., 0], b_coor[..., 1]
    d_x = a_x - b_x
    d_y = a_y - b_y

    a = (
        torch.sin(d_y / 2) ** 2
        + torch.cos(a_y) * torch.cos(b_y) * torch.sin(d_x / 2) ** 2
    )
    distance = 2 * torch.arcsin(torch.sqrt(a)) * 6371 * 1000
    return distance


def pad_batch(batch):
    """Pad the batch to the maximum length of the batch.

    Parameters
    ----------
    batch : list
        The batch of arrays to pad, [(L1, F), (L2, F), ...] or [(L1), (L2), ...].

    Returns
    -------
    np.array
        The padded array.
    """
    max_len = max([arr.shape[0] for arr in batch])
    padded_batch = (
        np.full((len(batch), max_len, batch[0].shape[-1]), 0, dtype=np.float64)
        if batch[0].ndim > 1
        else np.full((len(batch), max_len), 0, dtype=np.float64)
    )
    for i, arr in enumerate(batch):
        padded_batch[i, : arr.shape[0]] = arr

    return padded_batch
