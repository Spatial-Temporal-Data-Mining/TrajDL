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

"""TrjSR network components: Generator and Discriminator.

Based on the SRGAN architecture from the TrjSR paper:
"On Accurate Computation of Trajectory Similarity via Single Image Super-Resolution"

The Generator uses residual blocks with pixel-shuffle upsampling.
The Discriminator produces an embedding vector for each image,
used both as a GAN critic and for downstream similarity computation.
"""

import math
from typing import Any, Dict, Tuple

import torch
import torch.optim as optim
from torch import nn

from trajdl.algorithms.abstract import BaseLightningModel
from trajdl.common.samples import TrjSRSample


class ResidualBlock(nn.Module):
    """Residual block: Conv-BN-PReLU-Conv-BN + skip connection."""

    def __init__(self, channels: int):
        super().__init__()
        self.conv1 = nn.Conv2d(channels, channels, kernel_size=3, padding=1)
        self.bn1 = nn.BatchNorm2d(channels)
        self.prelu = nn.PReLU()
        self.conv2 = nn.Conv2d(channels, channels, kernel_size=3, padding=1)
        self.bn2 = nn.BatchNorm2d(channels)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        residual = self.bn1(self.conv1(x))
        residual = self.prelu(residual)
        residual = self.bn2(self.conv2(residual))
        return x + residual


class UpsampleBlock(nn.Module):
    """Sub-pixel convolution upsampling block (PixelShuffle)."""

    def __init__(self, in_channels: int, scale_factor: int):
        super().__init__()
        self.conv = nn.Conv2d(
            in_channels,
            in_channels * scale_factor**2,
            kernel_size=3,
            padding=1,
        )
        self.pixel_shuffle = nn.PixelShuffle(scale_factor)
        self.prelu = nn.PReLU()

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.prelu(self.pixel_shuffle(self.conv(x)))


class Generator(nn.Module):
    """SR Generator based on SRResNet architecture.

    Takes a single-channel LR image and produces a single-channel SR image
    with ``scale_factor`` times the spatial resolution.

    Parameters
    ----------
    scale_factor : int
        Upscaling factor (must be a power of 2). Default: 2.
    num_channels : int
        Number of intermediate feature channels. Default: 16.
    num_residual_blocks : int
        Number of residual blocks. Default: 3.
    """

    def __init__(
        self,
        scale_factor: int = 2,
        num_channels: int = 16,
        num_residual_blocks: int = 3,
    ):
        super().__init__()
        num_upsample_blocks = int(math.log2(scale_factor))

        self.input_block = nn.Sequential(
            nn.Conv2d(1, num_channels, kernel_size=9, padding=4),
            nn.PReLU(),
        )

        self.residual_blocks = nn.Sequential(
            *[ResidualBlock(num_channels) for _ in range(num_residual_blocks)]
        )

        self.post_residual = nn.Sequential(
            nn.Conv2d(num_channels, num_channels, kernel_size=3, padding=1),
            nn.BatchNorm2d(num_channels),
        )

        upsample_layers = [
            UpsampleBlock(num_channels, 2) for _ in range(num_upsample_blocks)
        ]
        upsample_layers.append(nn.Conv2d(num_channels, 1, kernel_size=9, padding=4))
        self.upsample_block = nn.Sequential(*upsample_layers)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """Forward pass.

        Parameters
        ----------
        x : torch.Tensor
            LR image tensor of shape ``(B, 1, H, W)``.

        Returns
        -------
        torch.Tensor
            SR image tensor of shape ``(B, 1, H*s, W*s)`` with values in [0, 1].
        """
        shallow = self.input_block(x)
        deep = self.residual_blocks(shallow)
        deep = self.post_residual(deep)
        upsampled = self.upsample_block(shallow + deep)
        return (torch.tanh(upsampled) + 1) / 2


class Discriminator(nn.Module):
    """Discriminator / embedding network.

    Strictly aligned with the original TrjSR ``MyDiscriminator`` (model.py
    L120-138 in the official repo). Produces a flat embedding vector from a
    single-channel image, used both as GAN critic and for downstream
    trajectory similarity computation.

    Architecture (for HR input ``(B, 1, 256, 324)``):

    ===========================  ==================  ==========================
    Layer                         Output (B,C,H,W)    Notes
    ===========================  ==================  ==========================
    Input                         (B, 1, 256, 324)
    MaxPool2d(2, 2)               (B, 1, 128, 162)
    Conv2d(1→16, k=3, s=2, p=1)   (B, 16, 64, 81)
    BatchNorm2d(16) + LeakyReLU
    MaxPool2d(2, 2)               (B, 16, 32, 40)    ← floor for 81 / 2
    Conv2d(16→8, k=3, s=1, p=1)   (B, 8, 32, 40)
    BatchNorm2d(8) + LeakyReLU
    Conv2d(8→1, k=3, s=1, p=1)    (B, 1, 32, 40)
    view(-1, 32 * 40)             (B, 1280)
    ===========================  ==================  ==========================

    Parameters
    ----------
    embedding_dim : int
        Expected embedding dimension. Default: 1280 (= 32 × 40, from HR
        256×324 after the pooling/striding pipeline above). The forward pass
        asserts the actual flattened size matches this value, catching any
        upstream image-size misconfiguration immediately.
    """

    def __init__(self, embedding_dim: int = 1280):
        super().__init__()
        self.embedding_dim = embedding_dim

        # NOTE: deliberately NOT using ``inplace=True`` for LeakyReLU.
        # In-place activations on tensors that are still needed by the
        # autograd graph (the discriminator is invoked twice per step on
        # ``hr`` and ``sr.detach()``) can silently corrupt gradients in
        # some PyTorch versions. The official repo does not use inplace.
        self.net = nn.Sequential(
            nn.MaxPool2d(2, 2),
            nn.Conv2d(1, 16, kernel_size=3, stride=2, padding=1),
            nn.BatchNorm2d(16),
            nn.LeakyReLU(0.2),
            nn.MaxPool2d(2, 2),
            nn.Conv2d(16, 8, kernel_size=3, padding=1),
            nn.BatchNorm2d(8),
            nn.LeakyReLU(0.2),
            nn.Conv2d(8, 1, kernel_size=3, padding=1),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """Forward pass.

        Parameters
        ----------
        x : torch.Tensor
            Image tensor of shape ``(B, 1, H, W)``. For the embedding
            dimension to match ``self.embedding_dim``, the spatial
            dimensions must be exactly the HR size the network was
            designed for (default: 256×324).

        Returns
        -------
        torch.Tensor
            Embedding tensor of shape ``(B, embedding_dim)``.
        """
        features = self.net(x)
        flat = features.view(features.size(0), -1)
        if flat.size(1) != self.embedding_dim:
            raise RuntimeError(
                f"Discriminator output dimension mismatch: got {flat.size(1)}, "
                f"expected {self.embedding_dim}. Check that the input image "
                f"has the expected spatial size (HR: 256×324 → 1280)."
            )
        return flat


class TrjSRLightning(BaseLightningModel):
    """Lightning module wrapping TrjSR GAN training.

    Strictly aligned with the official ``train.py`` training loop:

    Per step (in this exact order):

    1. ``sr = G(lr)``
    2. **D step**: ``netD.zero_grad()`` → ``d_loss = L1(D(hr), D(sr.detach()))``
       → ``d_loss.backward()`` → ``optimizerD.step()``
    3. **G step**: ``netG.zero_grad()`` → ``image_loss = MSE(sr, hr)`` →
       ``g_loss = image_weight * image_loss + d_loss.data * adv_weight``
       → ``g_loss.backward()`` → ``optimizerG.step()``

    Note that ``d_loss.data`` is detached from the autograd graph in the
    official code, so the adversarial term contributes **no gradient** to
    G's update — the generator is effectively trained by MSE alone, while
    the discriminator independently learns an embedding such that
    ``D(hr) ≈ D(sr)`` in L1 distance. Keeping the term in ``g_loss`` only
    affects what gets logged.

    Parameters
    ----------
    scale_factor : int
        Upscaling factor for the generator. Default: 2.
    num_channels : int
        Number of intermediate feature channels in the generator. Default: 16
        (matches official ``MyGenerator`` ``kernels=16``).
    num_residual_blocks : int
        Number of residual blocks in the generator. Default: 3 (matches
        official ``MyGenerator`` which only forwards through block2/3/4;
        block5/6 are dead code in the official forward()).
    embedding_dim : int
        Expected embedding dimension from the discriminator. Default: 1280.
    learning_rate : float
        Learning rate for both G and D optimizers. Default: 1e-4.
    image_weight : float
        Weight for the image reconstruction loss (MSE). Default: 0.1
        (official ``g_loss = 0.1 * image_loss + ...``).
    adv_weight : float
        Weight for the adversarial loss term in ``g_loss`` for **logging
        only** (gradient is already detached). Default: 1.0 (official
        ``alpha = 1``).
    """

    def __init__(
        self,
        scale_factor: int = 2,
        num_channels: int = 16,
        num_residual_blocks: int = 3,
        embedding_dim: int = 1280,
        learning_rate: float = 1e-4,
        image_weight: float = 0.1,
        adv_weight: float = 1.0,
    ):
        super().__init__(optimizer_type="adam", learning_rate=learning_rate)
        self.save_hyperparameters()

        self.generator = Generator(
            scale_factor=scale_factor,
            num_channels=num_channels,
            num_residual_blocks=num_residual_blocks,
        )
        self.discriminator = Discriminator(embedding_dim=embedding_dim)

        # Match official: criterion = nn.MSELoss(reduction="sum")
        # Match official: criterion_e = nn.L1Loss(reduction="sum")
        self.image_loss_fn = nn.MSELoss(reduction="sum")
        self.adv_loss_fn = nn.L1Loss(reduction="sum")

        self.image_weight = image_weight
        self.adv_weight = adv_weight

        # GAN training requires manual optimization (two optimizers).
        self.automatic_optimization = False

    @torch.no_grad()
    def forward(self, lr_images: torch.Tensor) -> torch.Tensor:
        """Generate SR images from LR inputs."""
        return self.generator(lr_images)

    def training_step(self, batch: TrjSRSample, batch_idx: int) -> None:
        lr_images, hr_images = batch.lr_images, batch.hr_images
        optimizer_g, optimizer_d = self.optimizers()

        # sr_img = netG(data)
        sr_images = self.generator(lr_images)

        # ── (1) Update embedding block (Discriminator) ──
        # netD.zero_grad()
        # real_out = netD(target); fake_out = netD(sr_img.detach())
        # d_loss = criterion_e(real_out, fake_out); d_loss.backward(); optimizerD.step()
        optimizer_d.zero_grad()
        real_embeddings = self.discriminator(hr_images)
        fake_embeddings = self.discriminator(sr_images.detach())
        d_loss = self.adv_loss_fn(real_embeddings, fake_embeddings)
        self.manual_backward(d_loss)
        optimizer_d.step()

        # ── (2) Update SR network (Generator) ──
        # netG.zero_grad()
        # image_loss = criterion(sr_img, target)
        # alpha = 1
        # g_loss = 0.1 * image_loss + d_loss.data * alpha
        # g_loss.backward(); optimizerG.step()
        optimizer_g.zero_grad()
        image_loss = self.image_loss_fn(sr_images, hr_images)
        g_loss = self.image_weight * image_loss + self.adv_weight * d_loss.detach()
        self.manual_backward(g_loss)
        optimizer_g.step()

        batch_size = lr_images.shape[0]
        # train_loss = g_loss（G 的实际优化目标；D 分量单独 log，GAN 双优化器
        # manual optimization 属豁免族，loss 不抽 compute_loss）
        self.log("train_loss", g_loss, prog_bar=True, batch_size=batch_size)
        self.log_dict(
            {
                "train_d_loss": d_loss,
                "train_image_loss": image_loss,
                "train_g_loss": g_loss,
            },
            on_step=True,
            on_epoch=True,
            batch_size=batch_size,
        )

    def _eval_losses(self, batch: TrjSRSample) -> Dict[str, torch.Tensor]:
        """Shared by val/test: embedding L1 and image MSE (reduction=sum) from a single forward pass."""
        lr_images, hr_images = batch.lr_images, batch.hr_images
        sr_images = self.generator(lr_images)

        real_embeddings = self.discriminator(hr_images)
        fake_embeddings = self.discriminator(sr_images)

        # vec_mse = criterion_e(real_out, fake_out); img_mse = criterion(val_hr, val_sr)
        vec_loss = self.adv_loss_fn(real_embeddings, fake_embeddings)
        img_loss = self.image_loss_fn(hr_images, sr_images)
        batch_size = lr_images.shape[0]
        return {
            "batch_size": batch_size,
            "vec_loss": vec_loss,
            "img_loss": img_loss,
        }

    def validation_step(self, batch: TrjSRSample, batch_idx: int) -> None:
        out = self._eval_losses(batch)
        # val_loss = vec_loss：与官方按 vec_mse 选最优模型的口径一致
        self.log(
            "val_loss", out["vec_loss"], prog_bar=True, batch_size=out["batch_size"]
        )
        self.log_dict(
            {
                "val_vec_loss": out["vec_loss"],
                "val_img_loss": out["img_loss"],
            },
            on_epoch=True,
            batch_size=out["batch_size"],
        )

    def configure_optimizers(
        self, optimizer_type: str | None = None, learning_rate: float | None = None
    ) -> Tuple[Dict[str, Any], Dict[str, Any]]:
        # GAN 双优化器（基类单 optimizer 分派不适用）；作者协议固定 Adam
        optimizer_type = optimizer_type or self.optimizer_type
        learning_rate = learning_rate or self.learning_rate
        if optimizer_type != "adam":
            raise ValueError(f"Unsupported optimizer type: {optimizer_type}")
        optimizer_g = optim.Adam(self.generator.parameters(), lr=learning_rate)
        optimizer_d = optim.Adam(self.discriminator.parameters(), lr=learning_rate)
        return [optimizer_g, optimizer_d]
