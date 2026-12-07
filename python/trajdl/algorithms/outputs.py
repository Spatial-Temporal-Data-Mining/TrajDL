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

"""Standardized output types for trajectory encoders."""

from dataclasses import dataclass
from typing import Optional

import torch


@dataclass
class TrajectoryEncoderOutput:
    """Standardized output from a trajectory encoder.

    All trajectory encoders should return this dataclass from their
    ``encode()`` method. This enables unified downstream usage
    (evaluation pipelines, downstream tasks, etc.) regardless of the
    specific encoder architecture.

    Parameters
    ----------
    embedding : torch.Tensor
        Trajectory embeddings with shape ``(batch_size, output_size)``.
        This is the primary output used for retrieval, classification, etc.
    hidden_states : Optional[torch.Tensor]
        Per-step hidden states with shape ``(batch_size, seq_len, hidden_size)``.
        Available for sequence-level tasks or visualization. None if not applicable.
    attention_weights : Optional[torch.Tensor]
        Attention weights from the encoder (if applicable).
        Useful for interpretability and visualization. None if not applicable.
    """

    embedding: torch.Tensor
    hidden_states: Optional[torch.Tensor] = None
    attention_weights: Optional[torch.Tensor] = None
