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

"""DeepMove (WWW 2018) TrajDL implementation.

Model semantics align with the DeepMove authors' public reference
implementation (vonfeng/DeepMove, py3-adapted); there are exactly two
engineering changes, both listed below:

1. attention: the authors' double python loop replaced by batched matrix
   ops (elementwise mathematically equivalent; float rounding differences are
   covered by the atol of the L1 parity fixture)
2. long-history mean-pool: per-group python loop replaced by scatter
   vectorization

RNN semantics: the authors run a **single** RNN (zero initial state) over the
concatenation of (flattened history + current session[:-1]) and take the last
target_len output positions for prediction. Under in-batch padding this is
equivalently implemented as: run one packed RNN over the left-aligned ``src``
(history+session concatenation), then gather the session positions over
``[hist_len, hist_len + sess_len)``—exactly matching the authors' per-sample
``out[-target_len:]``. TrajPreLocalAttnLong is the exception: the authors run
two independent RNNs (each with its own zero initial state), one per segment
(history / session), so the decoder input needs a left-shifted gather.

Initialization replicates the authors' Keras default initialization (xavier_uniform ih
/ orthogonal hh / zero bias, applied to RNN weights only; fc keeps the
PyTorch defaults)—this is part of the reproduction protocol.

Batch invariants (guaranteed by DeepMoveDataModule): every sample of an attn
model has at least 1 history record and at least 1 current-session position,
so all packed-RNN lengths are positive.
"""

from typing import Union

import numpy as np
import torch
import torch.nn.functional as F
from torch import nn

from ..common.samples import DeepMoveSample
from ..tokenizers import AbstractTokenizer
from ..utils import load_tokenizer
from .abstract import BaseLightningModel


def _init_rnn_weights(module: nn.Module) -> None:
    """The authors' init_weights: Keras default-initialization scheme (RNN weights only)."""
    ih = (p.data for name, p in module.named_parameters() if "weight_ih" in name)
    hh = (p.data for name, p in module.named_parameters() if "weight_hh" in name)
    b = (p.data for name, p in module.named_parameters() if "bias" in name)
    for t in ih:
        nn.init.xavier_uniform_(t)
    for t in hh:
        nn.init.orthogonal_(t)
    for t in b:
        nn.init.constant_(t, 0)


class DeepMoveAttention(nn.Module):
    """Vectorized version of the authors' Attn (dot / general / concat).

    The authors' implementation computes scores elementwise with a double
    python loop over (state_len × seq_len), with no masking (single sample, no
    padding); here key positions covered by in-batch padding get their scores
    set to -inf before softmax.
    Inputs: query (B, Tq, H), key (B, Tk, H), key_mask (B, Tk).
    """

    def __init__(self, method: str, hidden_size: int):
        super().__init__()
        self.method = method
        if method == "general":
            self.attn = nn.Linear(hidden_size, hidden_size)
        elif method == "concat":
            self.attn = nn.Linear(hidden_size * 2, hidden_size)
            # 作者未初始化该参数；此处用固定均匀分布保证可复现
            self.other = nn.Parameter(torch.empty(hidden_size))
            nn.init.uniform_(self.other)
        elif method != "dot":
            raise ValueError("attn method only support {'dot', 'general', 'concat'}")

    def score(self, query: torch.Tensor, key: torch.Tensor) -> torch.Tensor:
        if self.method == "dot":
            # hidden.dot(encoder_output)
            return query @ key.transpose(1, 2)
        if self.method == "general":
            # hidden.dot(attn(encoder_output))
            projected = key @ self.attn.weight.T + self.attn.bias
            return query @ projected.transpose(1, 2)
        # concat：energy[i, j] = other · (W [q_i; k_j] + b)。W 的输入维前半对应
        # query、后半对应 key；线性可分解为 (W_q q_i)·other + (W_k k_j)·other +
        # b·other，避免 (B, Tq, Tk, H) 中间量
        half = query.size(-1)
        w_q = query @ self.attn.weight[:, :half].T
        w_k = key @ self.attn.weight[:, half:].T
        return (
            (w_q @ self.other).unsqueeze(2)
            + (w_k @ self.other).unsqueeze(1)
            + self.other @ self.attn.bias
        )

    def forward(
        self, query: torch.Tensor, key: torch.Tensor, key_mask: torch.BoolTensor
    ) -> torch.Tensor:
        energies = self.score(query, key)
        energies = energies.masked_fill(~key_mask.unsqueeze(1), float("-inf"))
        return F.softmax(energies, dim=-1)


class _DeepMoveBase(nn.Module):
    """Shared structure: emb_loc/emb_tim + single-layer unidirectional RNN + the authors' initialization."""

    def __init__(
        self,
        loc_size: int,
        tim_size: int,
        loc_emb_size: int,
        tim_emb_size: int,
        hidden_size: int,
        rnn_type: str,
        dropout_p: float,
    ):
        super().__init__()
        self.emb_loc = nn.Embedding(loc_size, loc_emb_size)
        self.emb_tim = nn.Embedding(tim_size, tim_emb_size)
        input_size = loc_emb_size + tim_emb_size
        if rnn_type == "GRU":
            self.rnn = nn.GRU(input_size, hidden_size, 1)
        elif rnn_type == "LSTM":
            self.rnn = nn.LSTM(input_size, hidden_size, 1)
        elif rnn_type == "RNN":
            self.rnn = nn.RNN(input_size, hidden_size, 1)
        else:
            raise ValueError("rnn_type only support {'GRU', 'LSTM', 'RNN'}")
        self.rnn_type = rnn_type
        self.hidden_size = hidden_size
        self.dropout = nn.Dropout(p=dropout_p)
        _init_rnn_weights(self)

    def _embed(self, loc_ids: torch.Tensor, tim_ids: torch.Tensor) -> torch.Tensor:
        """The authors' forward entry: dropout applied once to the whole cat(loc_emb, tim_emb)."""
        emb = torch.cat((self.emb_loc(loc_ids), self.emb_tim(tim_ids)), dim=2)
        return self.dropout(emb)

    def _run_rnn(
        self, rnn: nn.Module, emb: torch.Tensor, lengths: torch.Tensor
    ) -> torch.Tensor:
        """Run a left-aligned, possibly padded (B, L, E) sequence through the rnn (zero initial state).

        Returns the pad_packed output (B, L_max, H); for each row only the
        first lengths[i] steps are real outputs.
        """
        packed = nn.utils.rnn.pack_padded_sequence(
            emb, lengths.cpu(), batch_first=True, enforce_sorted=False
        )
        out, _ = rnn(packed)
        out, _ = nn.utils.rnn.pad_packed_sequence(out, batch_first=True)
        return out

    def _sess_positions(self, sample: DeepMoveSample, width: int) -> torch.Tensor:
        """Each session's output position [hist_len_i + t] (t < width), clamped to the last valid index so padding cannot push it out of bounds."""
        device = sample.src.device
        pos = sample.src_hist_len.unsqueeze(1) + torch.arange(width, device=device)
        return pos.clamp(max=sample.src.size(1) - 1)


class TrajPreSimple(_DeepMoveBase):
    """The authors' TrajPreSimple: baseline RNN, input = current session[:-1].

    Shared by simple / simple_long (a simple_long sample is a single long
    stream spanning the whole split).
    """

    def __init__(self, **kwargs):
        super().__init__(**kwargs)
        self.fc = nn.Linear(self.hidden_size, kwargs["loc_size"])

    def forward(self, sample: DeepMoveSample) -> torch.Tensor:
        out = self._run_rnn(
            self.rnn,
            self._embed(sample.src, sample.src_tim),
            sample.src_mask.sum(dim=1),
        )
        out = F.selu(out)
        out = self.dropout(out)
        return F.log_softmax(self.fc(out), dim=-1)


class TrajPreAttnAvgLongUser(_DeepMoveBase):
    """The authors' headline model: single RNN over (history+session) + long-history mean-pool
    attention + uid embedding concatenation.

    - mean-pool: the authors' per-group loop (loc = mean within the group, tim
      = first record of the group) → scatter vectorization
    - attention: query = the session positions of the RNN output (the authors'
      out[-target_len:]), key = the mean-pool groups
    """

    def __init__(self, uid_size: int, uid_emb_size: int, attn_type: str, **kwargs):
        super().__init__(**kwargs)
        self.emb_uid = nn.Embedding(uid_size, uid_emb_size)
        self.attn = DeepMoveAttention(attn_type, self.hidden_size)
        self.fc_attn = nn.Linear(
            kwargs["loc_emb_size"] + kwargs["tim_emb_size"], self.hidden_size
        )
        self.fc_final = nn.Linear(
            2 * self.hidden_size + uid_emb_size, kwargs["loc_size"]
        )

    def _pool_history(self, sample: DeepMoveSample) -> torch.Tensor:
        """Flattened (B, H) history → (B, G, hidden) as tanh(fc_attn(mean-pool groups))."""
        hist_emb = self.emb_loc(sample.hist_loc) * sample.hist_mask.unsqueeze(-1)
        group_exp = sample.hist_group.unsqueeze(-1).expand_as(hist_emb)
        pooled = torch.zeros(
            sample.hist_group_len.size(0),
            sample.hist_group_len.size(1),
            hist_emb.size(-1),
            dtype=hist_emb.dtype,
            device=hist_emb.device,
        )
        pooled.scatter_add_(1, group_exp, hist_emb)
        pooled = pooled / sample.hist_group_len.clamp(min=1).unsqueeze(-1)
        tim_feat = self.emb_tim(sample.hist_tim_group)
        return torch.tanh(self.fc_attn(torch.cat((pooled, tim_feat), dim=2)))

    def forward(self, sample: DeepMoveSample) -> torch.Tensor:
        # 作者语义：单 RNN over history+会话 拼接，零初始状态
        out = self._run_rnn(
            self.rnn,
            self._embed(sample.src, sample.src_tim),
            sample.src_mask.sum(dim=1),
        )
        # 会话位置输出（等价于作者 out[-target_len:] 的批内版）
        sess_out = out.gather(
            1,
            self._sess_positions(sample, sample.target.size(1))
            .unsqueeze(-1)
            .expand(-1, -1, self.hidden_size),
        )

        hist_feat = self._pool_history(sample)  # (B, G, hidden)
        attn_weights = self.attn(sess_out, hist_feat, sample.hist_group_mask)
        context = attn_weights.bmm(hist_feat)  # (B, T, hidden)

        uid_emb = self.emb_uid(sample.uid).unsqueeze(1).expand(-1, sess_out.size(1), -1)
        out = torch.cat((sess_out, context, uid_emb), dim=2)
        out = self.dropout(out)
        return F.log_softmax(self.fc_final(out), dim=-1)


class TrajPreLocalAttnLong(_DeepMoveBase):
    """The authors' TrajPreLocalAttnLong: two independent RNNs for the encoder (history
    segment) / decoder (session) segments (each with its own zero initial state, attention as
    the bridge), per-record attention.
    """

    def __init__(self, attn_type: str, **kwargs):
        super().__init__(**kwargs)
        input_size = self.rnn.input_size
        del self.rnn  # 作者该模型只有独立的 encoder/decoder RNN
        self.attn = DeepMoveAttention(attn_type, self.hidden_size)
        if self.rnn_type == "GRU":
            self.rnn_encoder = nn.GRU(input_size, self.hidden_size, 1)
            self.rnn_decoder = nn.GRU(input_size, self.hidden_size, 1)
        elif self.rnn_type == "LSTM":
            self.rnn_encoder = nn.LSTM(input_size, self.hidden_size, 1)
            self.rnn_decoder = nn.LSTM(input_size, self.hidden_size, 1)
        else:
            self.rnn_encoder = nn.RNN(input_size, self.hidden_size, 1)
            self.rnn_decoder = nn.RNN(input_size, self.hidden_size, 1)
        # 基类初始化时 encoder/decoder 尚未创建，这里补作者 Keras 口径
        _init_rnn_weights(self)
        self.fc_final = nn.Linear(2 * self.hidden_size, kwargs["loc_size"])

    def forward(self, sample: DeepMoveSample) -> torch.Tensor:
        total_len = sample.src.size(1)
        arange = torch.arange(total_len, device=sample.src.device).unsqueeze(0)
        hist_mask = sample.src_mask & (arange < sample.src_hist_len.unsqueeze(1))

        # 作者对同一次 dropout 后的 x 切两段：embedding+dropout 只算一次
        emb = self._embed(sample.src, sample.src_tim)

        # encoder：history 段左对齐，直接 pack
        encoder_out = self._run_rnn(self.rnn_encoder, emb, hist_mask.sum(dim=1))

        # decoder：会话段跟在 history 之后，gather 左移到左对齐
        shift = self._sess_positions(sample, total_len)
        dec_emb = emb.gather(1, shift.unsqueeze(-1).expand(-1, -1, emb.size(-1)))
        sess_lengths = sample.src_mask.sum(dim=1) - sample.src_hist_len
        decoder_out = self._run_rnn(self.rnn_decoder, dec_emb, sess_lengths)

        # 逐记录 attention：key = history 段 encoder 输出（pad_packed 零填充，
        # 由 hist_mask 屏蔽）
        attn_weights = self.attn(
            decoder_out, encoder_out, hist_mask[:, : encoder_out.size(1)]
        )
        context = attn_weights.bmm(encoder_out)

        out = torch.cat((decoder_out, context), dim=2)
        out = self.dropout(out)
        return F.log_softmax(self.fc_final(out), dim=-1)


def markov(train_locs: dict, test_locs: dict, seed: int = 1) -> tuple:
    """Per-user first-order transition control baseline of the authors' train.py::markov.

    Parameters
    ----------
    train_locs / test_locs: dict[user] -> list[list[int]] (loc ids of the sessions)

    Returns
    -------
    (avg_acc, user_acc): user-macro acc@1 (the authors' basis; the randomization
    when argmax lands on the last column matches the authors', using an
    independent RandomState with a fixed seed for reproducibility)
    """
    rng = np.random.RandomState(seed)
    user_acc = {}
    for u in train_locs:
        topk = list({loc for sess in train_locs[u] for loc in sess})
        transfer = np.zeros((len(topk), len(topk)))
        for sess in train_locs[u]:
            for j, loc in enumerate(sess[:-1]):
                r, c = topk.index(loc), topk.index(sess[j + 1])
                transfer[r, c] += 1
        s = transfer.sum(axis=1, keepdims=True)
        transfer = np.divide(transfer, s, out=np.zeros_like(transfer), where=s > 0)

        hits, total = 0, 0
        for sess in test_locs[u]:
            for j, loc in enumerate(sess[:-1]):
                total += 1
                if loc not in topk:
                    continue
                pred = int(np.argmax(transfer[topk.index(loc)]))
                if pred >= len(topk) - 1:
                    pred = rng.randint(len(topk))
                if topk[pred] == sess[j + 1]:
                    hits += 1
        user_acc[u] = hits / total if total else 0.0
    return float(np.mean(list(user_acc.values()))), user_acc


class DeepMoveTrainingFramework(BaseLightningModel):
    """DeepMove's Lightning framework (Style B: evaluation embedded in training, test acc picks best).

    Alignment with the authors' main.py semantics:
    - evaluate on test at the end of every epoch (user-macro acc@1),
      ReduceLROnPlateau('max') monitors val_acc1
    - ModelCheckpoint (val_acc1=max) restores the best epoch's weights as the
      final result
    - loss = per-session mean NLL → equally weighted average across sessions;
      the authors' code performs a double update (manual-SGD + Adam, wrapped in
      a try/except for historical reasons) after gradient clipping; this
      framework follows the intended semantics with gradient_clip_val + a
      single Adam step (a declared deviation)

    The uid embedding depends on the dataset's user count: the model is built
    in ``setup()`` after reading ``uid_size`` from the datamodule (the config
    yaml needs no uid_size field).
    """

    def __init__(
        self,
        tokenizer: Union[str, AbstractTokenizer],
        model_mode: str = "attn_avg_long_user",
        loc_emb_size: int = 100,
        tim_emb_size: int = 10,
        uid_emb_size: int = 30,
        hidden_size: int = 300,
        dropout_p: float = 0.2,
        learning_rate: float = 1e-3,
        lr_step: int = 5,
        lr_decay: float = 0.1,
        L2: float = 1e-5,
        rnn_type: str = "LSTM",
        attn_type: str = "dot",
    ):
        super().__init__(optimizer_type="adam", learning_rate=learning_rate)
        self.save_hyperparameters(ignore=["tokenizer"])
        # Route the path-or-instance tokenizer param through the unified
        # load_tokenizer helper (AC-21); a hand-rolled isinstance branch
        # would only accept str and reject Path inputs.
        tokenizer = load_tokenizer(tokenizer)
        self.tokenizer = tokenizer
        self.model = None  # setup() 中构建（依赖 uid_size）

    def _build_model(self, uid_size: int):
        common = dict(
            loc_size=len(self.tokenizer),
            tim_size=48,
            loc_emb_size=self.hparams.loc_emb_size,
            tim_emb_size=self.hparams.tim_emb_size,
            hidden_size=self.hparams.hidden_size,
            rnn_type=self.hparams.rnn_type,
            dropout_p=self.hparams.dropout_p,
        )
        mode = self.hparams.model_mode
        if mode in ("simple", "simple_long"):
            return TrajPreSimple(**common)
        if mode == "attn_avg_long_user":
            return TrajPreAttnAvgLongUser(
                uid_size=uid_size,
                uid_emb_size=self.hparams.uid_emb_size,
                attn_type=self.hparams.attn_type,
                **common,
            )
        if mode == "attn_local_long":
            return TrajPreLocalAttnLong(
                attn_type=self.hparams.attn_type,
                **common,
            )
        raise ValueError(f"unknown model_mode: {mode}")

    def setup(self, stage: str | None = None):
        if self.model is None:
            uid_size = self.trainer.datamodule.uid_size
            self.model = self._build_model(uid_size)

    @torch.no_grad()
    def forward(self, sample: DeepMoveSample) -> torch.Tensor:
        return self.model(sample.to(self.device))

    def configure_optimizers(self, optimizer_type=None, learning_rate=None):
        optimizer_type = optimizer_type or self.optimizer_type
        learning_rate = learning_rate or self.learning_rate
        if optimizer_type != "adam":
            raise ValueError(f"Unsupported optimizer type: {optimizer_type}")
        optimizer = torch.optim.Adam(
            filter(lambda p: p.requires_grad, self.parameters()),
            lr=learning_rate,
            weight_decay=self.hparams.L2,
        )
        scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(
            optimizer,
            mode="max",
            patience=self.hparams.lr_step,
            factor=self.hparams.lr_decay,
            threshold=1e-3,
        )
        return {
            "optimizer": optimizer,
            "lr_scheduler": {"scheduler": scheduler, "monitor": "val_acc1"},
        }

    def _per_session_loss(
        self, log_probs: torch.Tensor, sample: DeepMoveSample
    ) -> torch.Tensor:
        """Per-session mean NLL (the authors' NLLLoss reduction='mean') → equally weighted average across sessions."""
        pad = self.tokenizer.pad
        batch, seq_len, vocab = log_probs.shape
        nll = F.nll_loss(
            log_probs.reshape(-1, vocab),
            sample.target.reshape(-1),
            ignore_index=pad,
            reduction="none",
        ).view(batch, seq_len)
        valid = sample.target_mask
        return (nll * valid).sum(dim=1) / valid.sum(dim=1).clamp(min=1)

    def compute_loss(self, batch: DeepMoveSample):
        sample = batch.to(self.device)
        log_probs = self.model(sample)  # (B, T, V)
        return self._per_session_loss(log_probs, sample).mean(), sample.batch_size

    def _eval_step(self, sample: DeepMoveSample) -> dict:
        """Shared by validation/test: a single forward pass produces both the loss and the acc accumulation metadata."""
        log_probs = self.model(sample)  # (B, T, V)
        loss = self._per_session_loss(log_probs, sample).mean()
        # Block (registered exception, no_grad_standard.md #21): the loss above
        # is computed outside the block, so the method cannot carry the decorator.
        with torch.no_grad():
            pred = log_probs.argmax(dim=-1)
            hits = ((pred == sample.target) & sample.target_mask).sum(dim=1)
            totals = sample.target_mask.sum(dim=1)
        return {
            "loss": loss,
            "batch_size": sample.batch_size,
            "hits": hits.detach().cpu(),
            "totals": totals.detach().cpu(),
            "uid": sample.uid.detach().cpu(),
        }

    def training_step(self, batch: DeepMoveSample, batch_idx: int):
        loss, batch_size = self.compute_loss(batch)
        self.log("train_loss", loss, prog_bar=True, batch_size=batch_size)
        return loss

    def validation_step(self, batch: DeepMoveSample, batch_idx: int):
        # 作者用 test 集做模型选择：test 样本走 validation loop，指标名
        # val_acc1（user-macro 口径）
        out = self._eval_step(batch.to(self.device))
        self.log("val_loss", out["loss"], batch_size=out["batch_size"])
        self._accumulate_epoch_metrics(out, "_val_hits", "_val_weighted")
        return out

    def test_step(self, batch: DeepMoveSample, batch_idx: int):
        # Same evaluation logic as validation, but metrics go into dedicated
        # _test_* accumulators and are logged under the test_ prefix (the
        # prefix distinguishes the stage);
        # the val_* chain must never be reused or overwritten here
        out = self._eval_step(batch.to(self.device))
        self.log("test_loss", out["loss"], batch_size=out["batch_size"])
        self._accumulate_epoch_metrics(out, "_test_hits", "_test_weighted")
        return out

    def _accumulate_epoch_metrics(
        self, out: dict, hits_key: str, weighted_key: str
    ) -> None:
        """Accumulate per-user hits/totals and micro counters into the given accumulator pair (separate sets for val and test)."""
        hits = getattr(self, hits_key, {})
        for uid, h, t in zip(
            out["uid"].tolist(), out["hits"].tolist(), out["totals"].tolist()
        ):
            acc = hits.setdefault(uid, [0, 0])
            acc[0] += h
            acc[1] += t
        setattr(self, hits_key, hits)
        weighted = getattr(self, weighted_key, None) or [0, 0]
        weighted[0] += out["hits"].sum().item()
        weighted[1] += out["totals"].sum().item()
        setattr(self, weighted_key, weighted)

    def _finalize_epoch_metrics(
        self,
        hits_key: str,
        weighted_key: str,
        acc_key: str,
        acc_micro_key: str,
    ) -> None:
        """Log user-macro acc@1 (plus the micro reference) and reset this stage's own accumulators.

        The validation-loop and test-loop epoch-end hooks each pass their own
        stage's accumulators and log keys; otherwise trainer.callback_metrics
        would never see val_acc1 / test_acc1.
        """
        hits = getattr(self, hits_key, {})
        if hits:
            user_acc = [h / t if t else 0.0 for h, t in hits.values()]
            self.log(acc_key, float(np.mean(user_acc)), prog_bar=True)
        weighted = getattr(self, weighted_key, None)
        if weighted and weighted[1]:
            self.log(
                acc_micro_key,
                weighted[0] / weighted[1],
                batch_size=weighted[1],
            )
        setattr(self, hits_key, {})
        setattr(self, weighted_key, [0, 0])

    def on_validation_epoch_end(self):
        self._finalize_epoch_metrics(
            "_val_hits", "_val_weighted", "val_acc1", "val_acc1_micro"
        )
        if self._trainer is not None:
            # 基类每 epoch 进度行（容器 stdout 观测）；未挂 trainer 的单测直调跳过
            super().on_validation_epoch_end()

    def on_test_epoch_end(self):
        self._finalize_epoch_metrics(
            "_test_hits", "_test_weighted", "test_acc1", "test_acc1_micro"
        )
