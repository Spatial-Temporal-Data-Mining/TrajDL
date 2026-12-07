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

"""Lightning wrapper for UniTraj pre-training.

The training protocol aligns with the source main.py: Adam(1e-3) +
ReduceLROnPlateau(factor=0.5, patience=2, monitor=val_loss) + early stopping on
eval loss (patience 20, EarlyStopping callback on the yaml side).
Loss = masked MSE × atten_mask / mask_ratio(0.5), where the mask is returned by
the model (reconstructing the mask of the masked points), bit-for-bit aligned
with the source.
"""

import torch

from ...common.samples import UniTrajSample
from ..abstract import BaseLightningModel
from .model import UniTraj


class UnitrajLightning(BaseLightningModel):
    def __init__(
        self,
        trajectory_length: int = 200,
        patch_size: int = 1,
        embedding_dim: int = 128,
        encoder_layers: int = 8,
        encoder_heads: int = 4,
        decoder_layers: int = 4,
        decoder_heads: int = 4,
        mask_ratio: float = 0.5,
        learning_rate: float = 1e-3,
        scheduler_factor: float = 0.5,
        scheduler_patience: int = 2,
    ):
        super().__init__(optimizer_type="adam", learning_rate=learning_rate)
        self.save_hyperparameters()
        self.model = UniTraj(
            trajectory_length=trajectory_length,
            patch_size=patch_size,
            embedding_dim=embedding_dim,
            encoder_layers=encoder_layers,
            encoder_heads=encoder_heads,
            decoder_layers=decoder_layers,
            decoder_heads=decoder_heads,
            mask_ratio=mask_ratio,
        )

    @torch.no_grad()
    def forward(self, sample: UniTrajSample):
        return self.model(sample.trajectory, sample.intervals, sample.indices)

    def compute_loss(self, batch: UniTrajSample, rng=None):
        """Masked MSE × atten_mask / mask_ratio.

        Parameters
        ----------
        batch : UniTrajSample
            The UniTraj batch.
        rng : np.random.RandomState, optional
            Forwarded to the model's patch permutation. ``None`` keeps the
            global ``np.random`` stream (the source behavior, used by the
            training hooks); an explicit ``np.random.RandomState(seed)``
            makes the mask draw repeatable.
        """
        traj = batch.trajectory
        atten_mask = batch.attention_mask.unsqueeze(1).expand_as(traj)
        predicted_traj, mask = self.model(traj, batch.intervals, batch.indices, rng=rng)
        loss = torch.mean((predicted_traj - traj) ** 2 * mask * atten_mask) / 0.5
        return loss, batch.batch_size

    def training_step(self, batch: UniTrajSample, batch_idx):
        loss, batch_size = self.compute_loss(batch)
        self.log("train_loss", loss, batch_size=batch_size, prog_bar=True)
        return loss

    def validation_step(self, batch: UniTrajSample, batch_idx):
        loss, batch_size = self.compute_loss(batch)
        self.log("val_loss", loss, batch_size=batch_size)
        return loss

    def configure_optimizers(self, optimizer_type=None, learning_rate=None):
        optimizer_type = optimizer_type or self.optimizer_type
        learning_rate = learning_rate or self.learning_rate
        if optimizer_type != "adam":
            raise ValueError(f"Unsupported optimizer type: {optimizer_type}")
        optimizer = torch.optim.Adam(self.parameters(), lr=learning_rate)
        scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(
            optimizer,
            mode="min",
            factor=self.hparams.scheduler_factor,
            patience=self.hparams.scheduler_patience,
        )
        return {
            "optimizer": optimizer,
            "lr_scheduler": {"scheduler": scheduler, "monitor": "val_loss"},
        }
