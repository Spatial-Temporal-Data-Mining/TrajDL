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

"""Teacher-pass embedding materialization for the TrajMamba distill stage.

Invariant I1 (unshuffled trip-index order): the returned tensor's row ``i``
is the embedding of trip ``i`` in the store's trip-index order. The distill
stage indexes these rows by trip index, so the dataloader MUST iterate with
``shuffle=False``; any reordering silently corrupts the teacher targets.

Verbatim port of the author benchmark driver's ``teacher_embeddings``
helper: a no-shuffle, no-grad teacher pass over the pretrain corpus.

The mamba gate stays lazy: this module never imports ``mamba_ssm`` or
``TrajClip`` at runtime; the teacher is passed in already constructed.
"""

from __future__ import annotations

from typing import TYPE_CHECKING

import numpy as np
import torch

from trajdl.datasets.modules.trajmamba import TripColumnarStore

if TYPE_CHECKING:
    from .trajclip import TrajClip


@torch.no_grad()
def materialize_teacher_embeddings(
    teacher: TrajClip,
    store: TripColumnarStore,
    batch_size: int,
    device: torch.device,
) -> torch.Tensor:
    """Teacher-pass embeddings in trip-index order (no shuffle, no autograd graph).

    Parameters
    ----------
    teacher : TrajClip
        A trained teacher (caller moves it to ``device`` and sets eval mode).
    store : TripColumnarStore
        The trip store whose trips are embedded, in trip-index order.
    batch_size : int
        Number of trips per forward batch.
    device : torch.device
        Device the teacher forward runs on.

    Returns
    -------
    torch.Tensor
        float32 CPU tensor of shape ``(num_trips, d_model)``; row ``i`` is
        the embedding of trip ``i`` (invariant I1).
    """
    embed_chunks = []
    for points, valid_lens in store.pretrain_dataloader(batch_size, shuffle=False):
        h, _, _ = teacher.forward_w_processtime_cal(
            points.to(device), valid_lens.to(device)
        )
        embed_chunks.append(h.cpu().numpy())
    return torch.from_numpy(np.concatenate(embed_chunks, 0)).float()
