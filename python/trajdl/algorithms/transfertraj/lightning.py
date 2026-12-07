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

"""Lightning wrapper for TransferTraj pre-training.

The training protocol aligns with the source pipeline.train_model: Adam(lr) +
best-checkpoint on the per-epoch mean loss (yaml side: ModelCheckpoint
monitor=train_loss, save_top_k=1). The source has no val loop (Declared
deviation recorded); this wrapper optionally provides val_loss monitoring as a
training-health observation only, not involved in checkpoint selection.
"""

from typing import ClassVar

import numpy as np
import torch

from ..abstract import BaseLightningModel
from .model import TransferTraj, use_math_sdp


class TransferTrajLightning(BaseLightningModel):
    path_params: ClassVar[tuple[str, ...]] = (
        "poi_embed_path",
        "poi_coors_path",
        "road_embed_path",
        "road_coors_path",
    )

    def __init__(
        self,
        embed_size: int = 64,
        d_model: int = 128,
        rafee_layer: int = 2,
        poi_dist: float = 100.0,
        rn_dist: float = 100.0,
        poi_embed_path: str | None = None,
        poi_coors_path: str | None = None,
        road_embed_path: str | None = None,
        road_coors_path: str | None = None,
        learning_rate: float = 1e-3,
    ):
        super().__init__(optimizer_type="adam", learning_rate=learning_rate)
        self.save_hyperparameters()
        use_math_sdp()

        poi_embed = np.load(self.hparams.poi_embed_path)
        poi_coors = np.load(self.hparams.poi_coors_path)
        road_embed = np.load(self.hparams.road_embed_path)
        road_coors = np.load(self.hparams.road_coors_path)
        self.model = TransferTraj(
            embed_size=self.hparams.embed_size,
            d_model=self.hparams.d_model,
            rafee_layer=self.hparams.rafee_layer,
            poi_dist=self.hparams.poi_dist,
            rn_dist=self.hparams.rn_dist,
            poi_embed=poi_embed,
            poi_coors=poi_coors,
            road_embed=road_embed,
            road_coors=road_coors,
        )

    @torch.no_grad()
    def forward(self, input_seq, positions, first_point):
        return self.model(input_seq, positions, first_point)

    def compute_loss(self, batch):
        loss = self.model.loss(
            batch.input_seq, batch.target_seq, batch.positions, batch.first_point
        )
        return loss, batch.batch_size

    def training_step(self, batch, batch_idx):
        loss, batch_size = self.compute_loss(batch)
        self.log("train_loss", loss, prog_bar=True, batch_size=batch_size)
        return loss

    def validation_step(self, batch, batch_idx):
        loss, batch_size = self.compute_loss(batch)
        self.log("val_loss", loss, prog_bar=True, batch_size=batch_size)
        return loss

    def configure_optimizers(self, optimizer_type=None, learning_rate=None):
        optimizer_type = optimizer_type or self.optimizer_type
        learning_rate = learning_rate or self.learning_rate
        if optimizer_type != "adam":
            raise ValueError(f"Unsupported optimizer type: {optimizer_type}")
        return torch.optim.Adam(self.parameters(), lr=learning_rate)
