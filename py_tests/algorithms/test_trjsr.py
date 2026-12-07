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

"""Algorithm-level unit tests for TrjSR (Generator, Discriminator, TrjSRLightning).

Tests cover:
- Generator forward pass and output shape
- Discriminator forward pass and embedding dimension
- TrjSRLightning forward pass (generator only)
- TrjSRSample construction and batch_size property
- BaseLightningModel inheritance
"""

import pytest
import torch
from lightning import Trainer
from trajdl.algorithms.abstract import BaseLightningModel
from trajdl.algorithms.trjsr import Discriminator, Generator, TrjSRLightning
from trajdl.common.samples import TrjSRSample

# ── Image dimensions matching the official TrjSR defaults ────────────────────
HR_HEIGHT, HR_WIDTH = 256, 324
LR_HEIGHT, LR_WIDTH = 128, 162
SCALE_FACTOR = 2


class TestGenerator:
    """Tests for the SR Generator network."""

    def test_forward_shape(self):
        generator = Generator(
            scale_factor=SCALE_FACTOR, num_channels=16, num_residual_blocks=3
        )
        batch_size = 4
        lr_input = torch.rand(batch_size, 1, LR_HEIGHT, LR_WIDTH)
        sr_output = generator(lr_input)

        assert sr_output.shape == (batch_size, 1, HR_HEIGHT, HR_WIDTH)

    def test_output_range(self):
        """Generator uses (tanh + 1) / 2, so output should be in [0, 1]."""
        generator = Generator(
            scale_factor=SCALE_FACTOR, num_channels=16, num_residual_blocks=3
        )
        lr_input = torch.rand(2, 1, LR_HEIGHT, LR_WIDTH)
        sr_output = generator(lr_input)

        assert sr_output.min() >= 0.0
        assert sr_output.max() <= 1.0

    def test_single_sample(self):
        generator = Generator(
            scale_factor=SCALE_FACTOR, num_channels=16, num_residual_blocks=3
        )
        lr_input = torch.rand(1, 1, LR_HEIGHT, LR_WIDTH)
        sr_output = generator(lr_input)

        assert sr_output.shape == (1, 1, HR_HEIGHT, HR_WIDTH)


class TestDiscriminator:
    """Tests for the Discriminator / embedding network."""

    def test_forward_shape(self):
        discriminator = Discriminator(embedding_dim=1280)
        hr_input = torch.rand(4, 1, HR_HEIGHT, HR_WIDTH)
        embedding = discriminator(hr_input)

        assert embedding.shape == (4, 1280)

    def test_embedding_dim_mismatch(self):
        """Wrong input size should raise RuntimeError."""
        discriminator = Discriminator(embedding_dim=1280)
        wrong_input = torch.rand(2, 1, 64, 64)

        with pytest.raises(
            RuntimeError, match="Discriminator output dimension mismatch"
        ):
            discriminator(wrong_input)

    def test_single_sample(self):
        discriminator = Discriminator(embedding_dim=1280)
        hr_input = torch.rand(1, 1, HR_HEIGHT, HR_WIDTH)
        embedding = discriminator(hr_input)

        assert embedding.shape == (1, 1280)


class TestTrjSRSample:
    """Tests for the TrjSRSample dataclass."""

    def test_construction_and_batch_size(self):
        batch_size = 8
        sample = TrjSRSample(
            lr_images=torch.rand(batch_size, 1, LR_HEIGHT, LR_WIDTH),
            hr_images=torch.rand(batch_size, 1, HR_HEIGHT, HR_WIDTH),
        )

        assert sample.batch_size == batch_size
        assert sample.lr_images.shape == (batch_size, 1, LR_HEIGHT, LR_WIDTH)
        assert sample.hr_images.shape == (batch_size, 1, HR_HEIGHT, HR_WIDTH)


class TestTrjSRLightning:
    """Tests for the TrjSRLightning module."""

    def test_inherits_base(self):
        model = TrjSRLightning()
        assert isinstance(model, BaseLightningModel)

    def test_forward_shape(self):
        """forward() should produce SR images from LR input."""
        model = TrjSRLightning(
            scale_factor=SCALE_FACTOR,
            num_channels=16,
            num_residual_blocks=3,
        )
        lr_input = torch.rand(2, 1, LR_HEIGHT, LR_WIDTH)
        sr_output = model(lr_input)

        assert sr_output.shape == (2, 1, HR_HEIGHT, HR_WIDTH)

    def test_manual_optimization(self):
        """TrjSR uses manual optimization (two optimizers)."""
        model = TrjSRLightning()
        assert model.automatic_optimization is False

    def test_configure_optimizers(self):
        """Should return two optimizers (generator, discriminator)."""
        model = TrjSRLightning()
        optimizers = model.configure_optimizers()

        assert isinstance(optimizers, list)
        assert len(optimizers) == 2

    def test_fit_smoke_manual_optimization(self):
        """One-step fit smoke: manual optimization double backward + finite train/val loss."""
        from torch.utils.data import DataLoader, Dataset

        model = TrjSRLightning(
            scale_factor=SCALE_FACTOR, num_channels=8, num_residual_blocks=1
        )

        class TinyDS(Dataset):
            def __len__(self):
                return 2

            def __getitem__(self, i):
                return TrjSRSample(
                    lr_images=torch.rand(LR_HEIGHT, LR_WIDTH),
                    hr_images=torch.rand(HR_HEIGHT, HR_WIDTH),
                )

        loader = DataLoader(
            TinyDS(),
            batch_size=2,
            collate_fn=lambda b: TrjSRSample(
                lr_images=torch.stack([x.lr_images for x in b]).unsqueeze(1),
                hr_images=torch.stack([x.hr_images for x in b]).unsqueeze(1),
            ),
        )
        trainer = Trainer(
            max_epochs=1,
            accelerator="cpu",
            logger=False,
            enable_checkpointing=False,
            enable_progress_bar=False,
            enable_model_summary=False,
            num_sanity_val_steps=0,
        )
        trainer.fit(model, train_dataloaders=loader, val_dataloaders=loader)
        assert torch.isfinite(trainer.callback_metrics["train_loss"])
        assert torch.isfinite(trainer.callback_metrics["val_loss"])

    def test_hyperparameters_saved(self):
        model = TrjSRLightning(
            scale_factor=2,
            num_channels=16,
            num_residual_blocks=3,
            learning_rate=1e-4,
        )
        assert model.hparams["scale_factor"] == 2
        assert model.hparams["num_channels"] == 16
        assert model.hparams["num_residual_blocks"] == 3
        assert model.hparams["learning_rate"] == 1e-4

    def test_generator_and_discriminator_exist(self):
        model = TrjSRLightning()
        assert isinstance(model.generator, Generator)
        assert isinstance(model.discriminator, Discriminator)
