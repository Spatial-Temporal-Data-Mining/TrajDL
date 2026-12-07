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

import logging
import os
from typing import ClassVar, Optional, Union

import torch
from torch import nn

from ..common.enum import Mode
from ..common.samples import CtlePretrainSample, NextLocPredSample
from ..tokenizers import AbstractTokenizer
from ..utils import find_best_checkpoint, load_tokenizer
from .embeddings.ctle import CTLETokenEmbeddingWithTransformer
from .framework import PretrainTrainFramework

logger = logging.getLogger(__name__)


class MaskedLM(nn.Module):
    def __init__(
        self,
        input_size: int,
        output_size: int,
        dropout: float = 0.1,
        reduction: str = "mean",
    ):
        super().__init__()
        self.linear = nn.Linear(in_features=input_size, out_features=output_size)
        self.dropout = nn.Dropout(p=dropout)
        self.loss_func = nn.CrossEntropyLoss(reduction=reduction)

        self.output_size = output_size

    def forward(
        self,
        src: torch.LongTensor,
        mask: torch.BoolTensor,
        transformer_output: torch.Tensor,
    ):
        """
        src: shape is (B, T)
        mask: mask is (B, T)
        x: shape is (B, T, C)
        """
        # 使用dropout和线性变化处理transformer生成的embedding (B, T, C)，这里要映射到token上，要做分类用, (B, T, V)
        transformer_pred = self.linear(self.dropout(transformer_output))

        # shape is (M,)
        original_tokens = src[mask]

        # shape is (M, V)
        pred = transformer_pred[mask]

        # shape is (M,)
        return self.loss_func(pred, original_tokens)


class CTLETrainingFramework(PretrainTrainFramework):
    path_params: ClassVar[tuple[str, ...]] = ("tokenizer", "pretrained_ckpt_folder")

    def __init__(
        self,
        embedding_type: str,
        embedding_dim: int,
        max_len: int,
        num_layers: int,
        n_heads: int,
        tokenizer: Union[str, AbstractTokenizer],
        hidden_size: int,
        dropout: float = 0.1,
        predictor: Optional[nn.Module] = None,
        mode: str = "pretrain",
        optimizer_type: str = "adam",
        learning_rate: float = 1e-3,
        ctle_detach: bool = False,
        pretrained_ckpt_folder: Optional[str] = None,
    ):
        super().__init__(
            mode=mode, optimizer_type=optimizer_type, learning_rate=learning_rate
        )
        self.save_hyperparameters()

        tokenizer = load_tokenizer(tokenizer=tokenizer)

        self.ctle_emb = CTLETokenEmbeddingWithTransformer(
            embedding_type=embedding_type,
            embedding_dim=embedding_dim,
            max_len=max_len,
            num_layers=num_layers,
            n_heads=n_heads,
            tokenizer=tokenizer,
            hidden_size=hidden_size,
            dropout=dropout,
        )

        self.mlm_loss = MaskedLM(
            input_size=embedding_dim,
            output_size=len(tokenizer),
            dropout=dropout,
        )
        self.mh_loss = MaskedLM(
            input_size=embedding_dim,
            output_size=24,
            dropout=dropout,
        )

        self.predictor_loss = nn.CrossEntropyLoss()
        self.ctle_detach = ctle_detach

        if not self.mode == Mode.PRETRAIN:
            if predictor is None:
                raise ValueError(
                    "predictor should not be None when mode is set to 'train'"
                )
            if getattr(predictor, "embedding_layer", None) is None:
                # 作者协议：下游 embed_layer 就是完整 CTLE 模型（含 transformer），
                # 由框架注入；predictor 自带嵌入层时（random 基线）不注入
                predictor.embedding_layer = self.ctle_emb
                predictor.add_module("embedding_layer", self.ctle_emb)
            if pretrained_ckpt_folder is not None:
                self.init_from_pretrained_ckpt(pretrained_ckpt_folder)

        self.predictor = predictor

    def init_from_pretrained_ckpt(self, ckpt_folder: str):
        """
        Load encoder weights (CTLETokenEmbeddingWithTransformer) from the pretrain-stage checkpoint.

        Only parameters with the ctle_emb.* prefix are loaded: the pretrain
        checkpoint contains no predictor weights, so a strict load of the
        whole model would fail on missing keys; mlm_loss/mh_loss are auxiliary
        heads specific to the pretrain stage and are not reused in the train
        stage.
        """
        if self.mode == Mode.TRAIN:
            ckpt_filename = find_best_checkpoint(ckpt_folder, is_maximizing=False)
            ckpt_path = os.path.join(ckpt_folder, ckpt_filename)
            logger.info(f"load ctle_emb weights from {ckpt_path}")
            # torch>=2.6 默认 weights_only=True，无法反序列化 Lightning ckpt
            checkpoint = torch.load(ckpt_path, map_location="cpu", weights_only=False)
            ctle_emb_state = {
                key[len("ctle_emb.") :]: value
                for key, value in checkpoint["state_dict"].items()
                if key.startswith("ctle_emb.")
            }
            self.ctle_emb.load_state_dict(ctle_emb_state)

    @torch.no_grad()
    def forward(
        self,
        loc_src: torch.LongTensor,
        ts_src: torch.LongTensor,
        mask: Optional[torch.BoolTensor] = None,
    ):
        if self.mode == Mode.PRETRAIN:
            return self.ctle_emb(loc_src=loc_src, ts_src=ts_src, mask=mask)
        elif self.mode == Mode.TRAIN:
            raise ValueError(
                "downstream inference requires a NextLocPredSample batch; "
                "use compute_loss or the injected predictor directly"
            )
        raise ValueError(f"mode only support {{'pretrain', 'train'}}, got {self.mode}")

    def downstream_logits(self, batch) -> torch.Tensor:
        """Downstream inference: next-location logits from the injected predictor.

        batch: NextLocPredSample; embed kwargs are passed through to the
        injected ctle_emb, matching the call semantics of the authors' code
        predictor(embed_layer=ctle_model, ...)
        """
        return self.predictor(
            batch.full_seq,
            batch.valid_len,
            batch.pre_len,
            batch.ts_src,
            ts_src=batch.ts_src,
            downstream_len=batch.pre_len,
            detach=self.ctle_detach,
        )

    def compute_loss(self, batch: Union[CtlePretrainSample, NextLocPredSample]):
        # PRETRAIN 臂吃 CtlePretrainSample（loc_src/ts_src/mask），TRAIN 臂吃
        # NextLocPredSample（trg_seq/full_seq，downstream_logits 已按此形制消费）
        # ——两臂样本类都在 common/samples 登记（AC-2 契约位，deepmove.py:474 同族形制）。
        if self.mode == Mode.PRETRAIN:
            loc_src, ts_src, mask = batch.loc_src, batch.ts_src, batch.mask

            # shape is (B, T, C)
            output = self.ctle_emb(loc_src=loc_src, ts_src=ts_src, mask=mask)

            mlm_loss = self.mlm_loss(loc_src, mask, output)

            # torch.LongTensor, shape is (B, T)
            hour_src = ts_src % (24 * 60 * 60) // 3600

            mh_loss = self.mh_loss(hour_src, mask, output)
            return mlm_loss + mh_loss, loc_src.shape[0]

        elif self.mode == Mode.TRAIN:
            logits = self.downstream_logits(batch)
            loss = self.predictor_loss(
                logits.reshape(-1, logits.size(-1)),
                batch.trg_seq.reshape(-1),
            )
            return loss, batch.full_seq.shape[0]

        raise ValueError(f"mode only support {{'pretrain', 'train'}}, got {self.mode}")

    def training_step(self, batch, batch_idx: int):
        loss, batch_size = self.compute_loss(batch)
        self.log("train_loss", loss, batch_size=max(1, batch_size))
        return loss

    def _next_loc_acc1(self, batch) -> torch.Tensor:
        """Validation-stage acc@1 (single-math principle): the author-protocol
        (the adapted baseline version) per-position accuracy (accuracy_score).
        """
        logits = self.downstream_logits(batch)
        return (logits.argmax(-1) == batch.trg_seq).float().mean()

    def validation_step(self, batch, batch_idx: int):
        loss, batch_size = self.compute_loss(batch)
        self.log("val_loss", loss, batch_size=max(1, batch_size))
        if self.mode == Mode.TRAIN:
            # Author-protocol model-selection metric, monitored by
            # EarlyStopping/ModelCheckpoint through the val_acc1 key.
            self.log(
                "val_acc1", self._next_loc_acc1(batch), batch_size=max(1, batch_size)
            )
        return loss
