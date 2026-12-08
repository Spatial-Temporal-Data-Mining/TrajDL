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

"""Tests for BaseLightningModel epoch progress logging."""

import logging

import lightning as L
import torch
from torch.utils.data import DataLoader, Dataset
from trajdl.algorithms.abstract import BaseLightningModel


class _DummyDataset(Dataset):
    def __len__(self) -> int:
        return 8

    def __getitem__(self, idx: int) -> torch.Tensor:
        return torch.randn(4)


class _DummyModel(BaseLightningModel):
    def __init__(self):
        super().__init__()
        self.linear = torch.nn.Linear(4, 1)

    def training_step(self, batch, batch_idx):
        loss = self.linear(batch).mean()
        self.log("train_loss", loss, batch_size=batch.shape[0])
        return loss

    def validation_step(self, batch, batch_idx):
        loss = self.linear(batch).mean()
        self.log("val_loss", loss, batch_size=batch.shape[0])
        return loss

    def train_dataloader(self):
        return DataLoader(_DummyDataset(), batch_size=4)

    def val_dataloader(self):
        return DataLoader(_DummyDataset(), batch_size=4)


class TestBaseLightningModel:
    def test_epoch_progress_logged_once_per_epoch(self, caplog):
        caplog.set_level(logging.INFO, logger="trajdl.algorithms.abstract")
        trainer = L.Trainer(
            max_epochs=1,
            accelerator="cpu",
            logger=False,
            enable_checkpointing=False,
            enable_progress_bar=False,
            enable_model_summary=False,
            limit_train_batches=2,
            limit_val_batches=2,
            num_sanity_val_steps=2,
        )
        trainer.fit(_DummyModel())

        lines = [
            record.message
            for record in caplog.records
            if record.message.startswith("epoch:")
        ]
        assert len(lines) == 1
        assert "train_loss: " in lines[0]
        assert "val_loss: " in lines[0]
