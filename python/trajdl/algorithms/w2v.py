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

# Provenance: MIT port of the TALE (https://github.com/Logan-Lin/TALE) baseline
# training loop; attribution registered in NOTICE.

import logging
from typing import Optional, Union

import torch
from gensim.models import KeyedVectors
from lightning.pytorch import LightningModule
from torch import nn

from trajdl.tokenizers import AbstractTokenizer
from trajdl.utils import load_tokenizer

from .embeddings.w2v import HS, NS

logger = logging.getLogger(__name__)


class W2VTrainingFramework(LightningModule):
    """
    Lightning wrapper for the TrajDL-native word2vec (ns / hs) pre-training,
    ported from the TALE baseline training loop.

    Protocol-critical choices (do not "fix"):
    - ``SparseAdam`` with a constant lr — the baseline's Adam branch applies no
      decay; gensim's linear decay is the main source of its ~0.7x downstream
      gap against the baseline.
    - The loss aggregates all ``2 * window_size`` contexts of one center into a
      single update, and negative samples are drawn from the clipped
      frequency^0.75 table per batch (baseline semantics).

    On training end the final-epoch ``u_embeddings`` matrix is exported as a
    gensim ``KeyedVectors`` file so that
    :class:`trajdl.algorithms.embeddings.base.Word2VecEmbedding` loads it
    through the exact same downstream path as gensim-trained artifacts.

    Contract surface: ``training_step`` / ``validation_step`` share one loss
    path (``_compute_loss``) and log ``train_loss`` / ``val_loss``; ``forward``
    is the pure-inference embedding lookup on ``u_embeddings`` (no loss). The
    remaining deviations from ``BaseLightningModel`` (no ``optimizer_type``
    knob, no own ``test_step``) are registered as the stock exception
    (declared here, not silently).
    """

    def __init__(
        self,
        tokenizer: Union[str, AbstractTokenizer],
        method: str = "ns",
        embedding_dim: int = 128,
        window_size: int = 2,
        num_neg: int = 5,
        sample: float = 1e-3,
        learning_rate: float = 1e-3,
        model_path: Optional[str] = None,
    ):
        super().__init__()
        if method not in ("ns", "hs"):
            raise ValueError("method can only be {'ns', 'hs'}")
        self.save_hyperparameters()

        self.tokenizer = load_tokenizer(tokenizer=tokenizer)
        self.method = method
        self.window_size = window_size
        self.num_neg = num_neg
        self.learning_rate = learning_rate
        self.model_path = model_path

        num_vocab = len(self.tokenizer)
        if method == "ns":
            self.model: nn.Module = NS(
                num_vocab=num_vocab, embed_dimension=embedding_dim
            )
        else:
            self.model = HS(num_vocab=num_vocab, embed_dimension=embedding_dim)

        self._epoch_losses: list = []
        self._epoch = 0

    def configure_optimizers(self):
        # Constant lr: the baseline Adam branch never decays.
        return torch.optim.SparseAdam(self.model.parameters(), lr=self.learning_rate)

    def _compute_loss(self, batch: dict) -> torch.Tensor:
        """
        Shared forward + negative-sampling loss path for one batch (dict
        batch, baseline semantics). Used verbatim by ``training_step`` and
        ``validation_step`` so the two can never drift apart numerically.
        """
        if self.method == "ns":
            batch_size = batch["pos_u"].shape[0]
            neg_v = self.trainer.datamodule.get_neg_v_sampling(batch_size, self.num_neg)
            return self.model(
                batch["pos_u"].to(self.device),
                batch["pos_v"].to(self.device),
                neg_v.to(self.device),
            )
        return self.model(
            batch["pos_u"].to(self.device),
            batch["pos_w"].to(self.device),
            batch["neg_w"].to(self.device),
        )

    def training_step(self, batch: dict, batch_idx: int):
        loss = self._compute_loss(batch)
        self._epoch_losses.append(loss.detach().item())
        self.log("train_loss", loss, batch_size=batch["pos_u"].shape[0])
        return loss

    def validation_step(self, batch: dict, batch_idx: int):
        """
        Score one validation batch with the *exact* training loss path (the
        Lightning validation context already runs it without gradients) and
        log it as ``val_loss``.

        Stochasticity note: the hs path is fully deterministic, so ``val_loss``
        is reproducible for fixed weights. The ns path re-draws negatives from
        the clipped frequency^0.75 table per batch (there is no fixed
        validation negative set), so its ``val_loss`` is a stochastic
        Monte-Carlo score — noisy across runs, still valid for monitoring.
        ``_epoch_losses`` is train-only bookkeeping and is not touched here.
        """
        loss = self._compute_loss(batch)
        self.log("val_loss", loss, batch_size=batch["pos_u"].shape[0])
        return loss

    @torch.no_grad()
    def forward(self, sample: torch.Tensor) -> torch.Tensor:
        """
        Pure inference: look the learned token embeddings up in the vocab
        table.

        ``sample`` is a LongTensor of tokenizer token ids — ``(B,)`` for the
        pair-center unit the pair table batches — and the return is the
        ``u_embeddings`` lookup result: ``(B, embedding_dim)`` for a 1-D input
        (any leading shape is preserved and ``embedding_dim`` is appended).
        ``u_embeddings`` is the tokenizer-keyed input table that is the
        training artifact exported to ``KeyedVectors`` in
        :meth:`on_train_end` (identical role for both ns and hs).

        Why this is the only defensible pure-inference semantics: the model
        is a CBOW-style pre-training objective whose only production output
        is the embedding matrix (see the class docstring), so there is no
        label head to predict. The hs ``w_embeddings`` table must *not* be
        exposed here — it is keyed by 1-based Huffman inner-node ids, not
        tokenizer ids. No
        loss computation, no negative sampling, no datamodule access, no
        state mutation.
        """
        return self.model.u_embeddings(sample.to(self.device))

    def on_train_epoch_end(self) -> None:
        avg_loss = sum(self._epoch_losses) / max(len(self._epoch_losses), 1)
        logger.info("[w2v epoch %d] avg loss: %.5f" % (self._epoch, avg_loss))
        self._epoch += 1
        self._epoch_losses = []

    def on_train_end(self) -> None:
        if not self.model_path:
            return
        matrix = self.model.u_embeddings.weight.detach().cpu().numpy()
        keys = [self.tokenizer.id_to_token(idx) for idx in range(len(self.tokenizer))]
        kv = KeyedVectors(vector_size=self.model.embed_dimension, count=len(keys))
        kv.add_vectors(keys, matrix)
        kv.save(self.model_path)
        logger.info("word2vec embedding matrix saved to {}".format(self.model_path))
