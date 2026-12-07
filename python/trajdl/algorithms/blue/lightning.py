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

"""Lightning wrapper for the BLUE training protocol.

The training protocol aligns with the source train.py/downstream: Adam(lr) +
timm CosineLRScheduler (single cycle, epoch-level step, linear warmup ->
cosine decay down to lr_min). The source calls sched.step(ep) at the start of
each epoch (epoch e trains at lr(e)); Lightning calls step() at the end of the
epoch and already has lr = value(0) (warmup_lr_init) at construction, so epoch
e likewise trains at lr(e). The scheduling formula is bit-for-bit aligned with
timm (pinned by py_tests/algorithms/test_blue_lightning.py).

Downstream classification aligns with the source downstream/classification.py:
encoder + MLP head (d_model -> n_classes), cross-entropy, early stopping on
eval loss (patience 7) with the best epoch tested; with probe_linear=True the
encoder is frozen (the source does not expose this switch; the authors'
historical logs use False = full-parameter fine-tuning).
"""

import math
from dataclasses import asdict
from typing import ClassVar

import torch
import torch.nn.functional as F
from torch import nn
from torch.optim.lr_scheduler import LRScheduler

from ...common.samples import BluePretrainSample
from ..abstract import BaseLightningModel
from .model import BlueConfig, BlueNet


class BlueCosineWarmup(LRScheduler):
    """Equivalent of the timm CosineLRScheduler (BLUE protocol config:
    cycle_mul=1, cycle_decay=1, cycle_limit=1, warmup_prefix=False, k_decay=1,
    no noise).

    The lr sequence is bit-for-bit equal to timm's (matching expression
    order): linear warmup for t < warmup_t, cosine decay for t >= warmup_t
    (lr_min once t >= t_initial).
    """

    def __init__(
        self,
        optimizer,
        t_initial: int,
        warmup_t: int = 0,
        warmup_lr_init: float = 0.0,
        lr_min: float = 0.0,
        last_epoch: int = -1,
    ):
        self.t_initial = t_initial
        self.warmup_t = warmup_t
        self.warmup_lr_init = warmup_lr_init
        self.lr_min = lr_min
        super().__init__(optimizer, last_epoch)

    def get_lr(self) -> list[float]:
        t = self.last_epoch
        if t < self.warmup_t:
            # timm: warmup_steps = [(v - warmup_lr_init) / warmup_t]（先除），
            #       lr = warmup_lr_init + t * s——运算顺序影响末位 ulp，逐位对齐
            return [
                self.warmup_lr_init + t * ((base - self.warmup_lr_init) / self.warmup_t)
                for base in self.base_lrs
            ]
        # timm: i = t // t_initial, gamma = 1, t_curr = t - t_initial * i
        i = t // self.t_initial
        t_curr = t - self.t_initial * i
        t_i = self.t_initial
        if i < 1:
            return [
                self.lr_min
                + 0.5
                * (base * 1.0 - self.lr_min)
                * (1 + math.cos(math.pi * t_curr / t_i))
                for base in self.base_lrs
            ]
        return [self.lr_min for _ in self.base_lrs]


def _blue_config(hparams) -> BlueConfig:
    return BlueConfig(
        d_model=hparams.d_model,
        n_heads=hparams.n_heads,
        d_ff=hparams.d_ff,
        dropout=hparams.dropout,
        n_layers_s5=hparams.n_layers_s5,
        n_layers_s3=hparams.n_layers_s3,
        n_layers_s2=hparams.n_layers_s2,
        cls=hparams.cls,
    )


def load_blue_encoder(net: BlueNet, ckpt_path) -> None:
    """Load encoder weights from a pre-training checkpoint (compatible with both the Lightning and source-code formats)."""
    ckpt = torch.load(ckpt_path, map_location="cpu", weights_only=True)
    state = ckpt["state_dict"] if "state_dict" in ckpt else ckpt["model"]
    state = {k[len("net.") :]: v for k, v in state.items() if k.startswith("net.")}
    net.load_state_dict(state, strict=True)


class BLUESelfSupervised(BaseLightningModel):
    """BLUE pre-training (point-level spatial regression + temporal-feature regression)."""

    def __init__(
        self,
        d_model: int = 128,
        n_heads: int = 4,
        d_ff: int = 512,
        dropout: float = 0.1,
        n_layers_s5: int = 2,
        n_layers_s3: int = 4,
        n_layers_s2: int = 2,
        cls: bool = True,
        learning_rate: float = 1e-4,
        n_epochs: int = 30,
        warmup_epoch: int = 5,
        warmup_lr_init: float = 1e-6,
        lr_min: float = 1e-6,
    ):
        super().__init__(optimizer_type="adam", learning_rate=learning_rate)
        self.save_hyperparameters()
        self.net = BlueNet(_blue_config(self.hparams))

    @torch.no_grad()
    def forward(self, sample: BluePretrainSample) -> torch.Tensor:
        return self.net.forward_encoder(asdict(sample))

    def compute_loss(self, batch: BluePretrainSample):
        spa_loss, time_loss = self.net.forward_loss(asdict(batch))
        return spa_loss + time_loss, batch.batch_size

    def training_step(self, batch: BluePretrainSample, batch_idx):
        loss, batch_size = self.compute_loss(batch)
        self.log("train_loss", loss, batch_size=batch_size, prog_bar=True)
        return loss

    def validation_step(self, batch: BluePretrainSample, batch_idx):
        loss, batch_size = self.compute_loss(batch)
        self.log("val_loss", loss, batch_size=batch_size)
        return loss

    def configure_optimizers(self, optimizer_type=None, learning_rate=None):
        optimizer_type = optimizer_type or self.optimizer_type
        learning_rate = learning_rate or self.learning_rate
        if optimizer_type != "adam":
            raise ValueError(f"Unsupported optimizer type: {optimizer_type}")
        optimizer = torch.optim.Adam(self.parameters(), lr=learning_rate)
        scheduler = BlueCosineWarmup(
            optimizer,
            t_initial=self.hparams.n_epochs,
            warmup_t=self.hparams.warmup_epoch,
            warmup_lr_init=self.hparams.warmup_lr_init,
            lr_min=self.hparams.lr_min,
        )
        return {
            "optimizer": optimizer,
            "lr_scheduler": {"scheduler": scheduler, "interval": "epoch"},
        }


class BLUEClassifier(BaseLightningModel):
    """BLUE downstream classification (call_type A/B/C): encoder + MLP head, cross-entropy."""

    path_params: ClassVar[tuple[str, ...]] = ("pretrained_ckpt_path",)

    def __init__(
        self,
        pretrained_ckpt_path: str | None = None,
        probe_linear: bool = False,
        d_model: int = 128,
        n_heads: int = 4,
        d_ff: int = 512,
        dropout: float = 0.1,
        n_layers_s5: int = 2,
        n_layers_s3: int = 4,
        n_layers_s2: int = 2,
        cls: bool = True,
        n_classes: int = 3,
        learning_rate: float = 1e-4,
        n_epochs: int = 30,
        warmup_epoch: int = 10,
        warmup_lr_init: float = 1e-6,
        lr_min: float = 1e-6,
    ):
        super().__init__(optimizer_type="adam", learning_rate=learning_rate)
        self.save_hyperparameters()
        self.net = BlueNet(_blue_config(self.hparams))
        if self.hparams.pretrained_ckpt_path is not None:
            load_blue_encoder(self.net, self.hparams.pretrained_ckpt_path)
        if self.hparams.probe_linear:
            for param in self.net.parameters():
                param.requires_grad = False
        self.mlp = nn.Sequential(
            nn.Linear(d_model, d_model),
            nn.ReLU(inplace=True),
            nn.Linear(d_model, n_classes),
        )

    def forward(self, data: dict[str, torch.Tensor]) -> torch.Tensor:
        return self.mlp(self.net.forward_encoder(data))

    def compute_loss(self, batch: tuple[dict[str, torch.Tensor], torch.Tensor]):
        data, labels = batch
        loss = F.cross_entropy(self(data), labels)
        return loss, labels.shape[0]

    def training_step(self, batch, batch_idx):
        loss, batch_size = self.compute_loss(batch)
        self.log("train_loss", loss, batch_size=batch_size, prog_bar=True)
        return loss

    def validation_step(self, batch, batch_idx):
        loss, batch_size = self.compute_loss(batch)
        self.log("val_loss", loss, batch_size=batch_size)
        return loss

    def configure_optimizers(self, optimizer_type=None, learning_rate=None):
        optimizer_type = optimizer_type or self.optimizer_type
        learning_rate = learning_rate or self.learning_rate
        if optimizer_type != "adam":
            raise ValueError(f"Unsupported optimizer type: {optimizer_type}")
        optimizer = torch.optim.Adam(self.parameters(), lr=learning_rate)
        scheduler = BlueCosineWarmup(
            optimizer,
            t_initial=self.hparams.n_epochs,
            warmup_t=self.hparams.warmup_epoch,
            warmup_lr_init=self.hparams.warmup_lr_init,
            lr_min=self.hparams.lr_min,
        )
        return {
            "optimizer": optimizer,
            "lr_scheduler": {"scheduler": scheduler, "interval": "epoch"},
        }
