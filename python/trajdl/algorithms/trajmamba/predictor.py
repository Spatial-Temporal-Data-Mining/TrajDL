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

import torch
from torch import nn
from torch.nn import functional as F


class MlpPredictor(nn.Module):
    """Feed-forward prediction head (Linear -> norm -> LeakyReLU -> Linear).

    Parameters
    ----------
    input_size : int
        Width of the incoming trajectory embedding.
    hidden_size : int
        Width of the hidden layer.
    output_size : int
        Width of the prediction output.
    pred_type : str
        ``'regression'`` or ``'classification'``; selects the loss branch.
        Classification inserts a LayerNorm before the activation, regression
        does not.
    spatial_border : list
        ``[lower, upper]`` coordinate bounds, stored as a non-trainable
        parameter so ``.to(device)`` moves it along.
    dropout : float, optional
        Dropout probability between the activation and the output layer
        (default: no dropout).
    """

    def __init__(
        self,
        input_size,
        hidden_size,
        output_size,
        pred_type,
        spatial_border,
        dropout=0.0,
    ):
        super().__init__()
        # stage order: project -> (norm | passthrough) -> activate ->
        # (dropout | passthrough) -> project out
        norm_layer = (
            nn.LayerNorm(hidden_size)
            if pred_type == "classification"
            else nn.Identity()
        )
        drop_layer = nn.Dropout(dropout) if dropout != 0 else nn.Identity()
        self.net = nn.Sequential(
            nn.Linear(input_size, hidden_size),
            norm_layer,
            nn.LeakyReLU(),
            drop_layer,
            nn.Linear(hidden_size, output_size),
        )
        self.pred_type = pred_type
        # Frozen min/max corner of the spatial domain; loss() rescales raw
        # labels against these bounds when denormalize is requested.
        border = torch.tensor(spatial_border)
        self.spatial_border = nn.Parameter(border, requires_grad=False)

    def forward(self, traj_h):
        return self.net(traj_h)

    def loss(self, traj_h, label, denormalize=False):
        """Scalar training loss for the configured ``pred_type``."""
        if self.pred_type == "classification":
            return F.cross_entropy(self.forward(traj_h), label.long().squeeze(-1))

        if self.pred_type != "regression":
            raise NotImplementedError(f"No prediction type: {self.pred_type}.")

        # regression branch
        y_pred = self.forward(traj_h)
        y_true = label
        if denormalize:
            # map raw world coordinates onto the unit interval spanned by
            # the two spatial_border corners, matching label normalisation
            lo = self.spatial_border[0].unsqueeze(0)
            width = (self.spatial_border[1] - self.spatial_border[0]).unsqueeze(0)
            y_true = (y_true - lo) / width
        return F.mse_loss(y_pred, y_true)
