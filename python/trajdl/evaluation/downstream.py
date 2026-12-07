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

"""Downstream-task evaluation framework on the UniTE basis (a unified multi-algorithm abstraction).

Three-layer structure and boundaries:

1. **EmbeddingSource** (the model side's only protocol boundary): adapters
   implement this protocol structurally, ``encode(batch: EmbeddingBatch) ->
   torch.Tensor``—data carrier in, embedding matrix out; it never imports model
   classes and never touches encoder internals. This is the lesson absorbed from
   the UniTE framework flaw (Loss/Adapter intruding into the encoder); a fake
   implementation that "satisfies the semantics but has a different signature"
   would weaken the protocol's binding force, so integrators must implement it
   structurally.
2. **TaskHead** (matrix in → metrics out): ``ProbingHead`` (linear probe,
   classification/regression) and ``RetrievalHead`` (cosine retrieval, reusing
   the boundary philosophy of ``SimilarityRetrievalEvaluator`` but implementing
   the hit@k basis independently).
3. **DownstreamAdapter** (configuration-driven composition): UniTE's 4 downstream
   tasks = 4 instances, not 4 parallel classes—Destination is simply the
   ``TruncateLastK`` truncation policy + a classification head (truncation is a
   data-side transformation, orthogonal to the evaluation logic).

run_mode (``wo_finetune`` / ``wo_pretrain`` / ``full``) is orchestration metadata
consumed by the training loop; this framework only handles "given embeddings and
labels → metrics".
"""

from collections.abc import Sequence
from dataclasses import dataclass
from typing import Protocol, runtime_checkable

import numpy as np
import torch
from sklearn.metrics import f1_score
from torch import nn

ArrayLike = np.ndarray | torch.Tensor


@dataclass
class EmbeddingBatch:
    """The input carrier of one encode call (ragged, row-aligned).

    The three payloads are row-aligned (row i = the token sequence / coordinates
    / timestamps of the i-th trajectory); each adapter consumes the payloads its
    own ``input_kind`` needs:

    - tokens      — symbolic token sequences (road ids / grid symbols; algorithm
                    agnostic, the vocab → id mapping is the adapter's job)
    - coords      — (L_i, 2) float64 GPS coordinates (raw input for coordinate-based models)
    - timestamps  — per-point epoch seconds (for time-encoding models; row-aligned with tokens/coords)

    The reason for ragged (no pre-padding): padding values and padding semantics
    are model-side knowledge (pad id, full-length mean or masked mean); the data
    layer does not decide for the model; the interface is closed and the data is
    open—shape differences are resolved when building the carrier, not by poking
    holes in the encode signature.
    """

    tokens: tuple[list, ...] | None = None
    coords: tuple[np.ndarray, ...] | None = None
    timestamps: tuple[list, ...] | None = None

    def __post_init__(self):
        if self.tokens is None and self.coords is None:
            raise ValueError("EmbeddingBatch needs at least a tokens or coords payload")
        self.tokens = tuple(self.tokens) if self.tokens is not None else None
        self.coords = tuple(self.coords) if self.coords is not None else None
        self.timestamps = (
            tuple(self.timestamps) if self.timestamps is not None else None
        )
        n = len(self.tokens if self.tokens is not None else self.coords)
        for name in ("tokens", "coords", "timestamps"):
            value = getattr(self, name)
            if value is not None and len(value) != n:
                raise ValueError(
                    f"{name} row count ({len(value)}) inconsistent with carrier row count ({n})"
                )

    def __len__(self) -> int:
        return len(self.tokens if self.tokens is not None else self.coords)

    def __getitem__(self, key) -> "EmbeddingBatch":
        """Row selection (int / slice / integer sequence), used by ``encode_batched`` and
        fine-tuning minibatch chunking.
        """

        def _take(value):
            if value is None:
                return None
            if isinstance(key, slice):
                return value[key]
            if isinstance(key, int):
                return (value[key],)
            # 整型序列（list / ndarray / Tensor）：逐行 gather（行是引用，代价可忽略）
            idx = key.tolist() if isinstance(key, torch.Tensor) else key
            return tuple(value[i] for i in idx)

        return EmbeddingBatch(
            tokens=_take(self.tokens),
            coords=_take(self.coords),
            timestamps=_take(self.timestamps),
        )


@runtime_checkable
class EmbeddingSource(Protocol):
    """The model side's only protocol boundary: carrier in, (N, D) embedding (a Tensor on
    the model's device) out. Integrators must implement this protocol structurally (matching
    signature, isinstance-assertable); the contract test uses ``isinstance(x, EmbeddingSource)``
    as its first assertion.
    """

    def encode(self, batch: EmbeddingBatch) -> torch.Tensor: ...


# ---------------------------------------------------------------------------
# 输入策略（数据侧元数据；真正的截断发生在 Dataset/collate 层）
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class FullTrajectory:
    """The full trajectory as input (classification / TTE / search)."""

    name: str = "full"


@dataclass(frozen=True)
class TruncateLastK:
    """Input after cutting off the last K points (the Destination prediction basis)."""

    k: int
    name: str = "truncate_last_k"


InputPolicy = FullTrajectory | TruncateLastK


# ---------------------------------------------------------------------------
# 指标
# ---------------------------------------------------------------------------


def classification_metrics(
    y_true: np.ndarray, scores: np.ndarray, ks: Sequence[int] = (1, 5, 10)
) -> dict[str, float]:
    """acc@k (top-k hit rate) + macro-F1.

    Parameters
    ----------
    y_true : (N,) int
    scores : (N, C) classification-head output (logits or probabilities, only the ranking matters)
    """
    order = np.argsort(-scores, axis=1)
    out: dict[str, float] = {}
    for k in ks:
        topk = order[:, :k]
        hit = (topk == y_true[:, None]).any(axis=1)
        out[f"acc@{k}"] = float(hit.mean())
    pred = order[:, 0]
    out["macro_f1"] = float(f1_score(y_true, pred, average="macro"))
    return out


def regression_metrics(
    y_true: np.ndarray, y_pred: np.ndarray, skip_zero: bool = True
) -> dict[str, float]:
    """MAE / RMSE / MAPE.

    MAPE follows the UniTE TTE convention by default: points where ``y_true == 0``
    are excluded (``skip_zero=True``). Passing ``skip_zero=False`` includes those
    points, so the division by zero may yield ``inf`` / ``nan`` (numpy semantics,
    not intercepted here). An all-zero ``y_true`` with ``skip_zero=True`` yields
    ``nan`` (no point participates).

    Parameters
    ----------
    y_true : (N,)
    y_pred : (N,)
    skip_zero : bool
        ``True`` (default) = the UniTE convention (exclude ``y_true == 0`` points);
        ``False`` = keep all points, possibly producing ``inf`` / ``nan``.
    """
    diff = y_pred - y_true
    mask = y_true != 0 if skip_zero else np.ones_like(y_true, dtype=bool)
    return {
        "mae": float(np.abs(diff).mean()),
        "rmse": float(np.sqrt((diff**2).mean())),
        "mape": (
            float((np.abs(diff[mask] / y_true[mask])).mean() * 100.0)
            if mask.any()
            else float("nan")
        ),
    }


def retrieval_hit_rate(
    query_emb: ArrayLike,
    db_emb: ArrayLike,
    gt_indices: np.ndarray,
    ks: Sequence[int] = (1, 5, 10),
    metric: str = "l2",
) -> dict[str, float]:
    """The UniTE Search basis: the fraction of queries whose GT lands in the top-k candidates (hit@k).

    metric semantics (the candidate-set composition is decided by the caller; the UniTE
    paper = 1 positive sample + shared negatives per query, gt_indices pointing at each
    query's positive):

    - ``"l2"`` (default, UniTE ``cal_pres_and_labels``): score = negative Euclidean distance
    - ``"l1"``: score = negative Manhattan distance
    - ``"cosine"``: score = cosine similarity
    """
    q = torch.as_tensor(query_emb, dtype=torch.float32)
    d = torch.as_tensor(db_emb, dtype=torch.float32)
    if metric == "l2":
        scores = -torch.cdist(q, d)
    elif metric == "l1":
        scores = -torch.cdist(q, d, p=1)
    elif metric == "cosine":
        scores = (
            torch.nn.functional.normalize(q, dim=-1)
            @ torch.nn.functional.normalize(d, dim=-1).T
        )
    else:
        raise ValueError(f"invalid metric: {metric!r} (expected l2/l1/cosine)")
    order = torch.argsort(scores, dim=1, descending=True)
    out: dict[str, float] = {}
    gt = torch.as_tensor(gt_indices, dtype=torch.int64)
    for k in ks:
        hit = (order[:, :k] == gt[:, None]).any(dim=1)
        out[f"hit@{k}"] = float(hit.float().mean())
    return out


# ---------------------------------------------------------------------------
# TaskHead
# ---------------------------------------------------------------------------


class ProbingHead:
    """Linear probe: a linear classification/regression head on frozen embeddings (UniTE adapter semantics)."""

    def __init__(
        self,
        task: str,
        num_classes: int | None = None,
        hidden_size: int | None = None,
        max_epochs: int = 100,
        lr: float = 1e-3,
        weight_decay: float = 0.0,
        batch_size: int = 256,
        device: str | None = None,
        seed: int = 42,
    ):
        if task not in ("classification", "regression"):
            raise ValueError(f"invalid task: {task}")
        self.task = task
        self.num_classes = num_classes
        self.hidden_size = hidden_size
        self.max_epochs = max_epochs
        self.lr = lr
        self.weight_decay = weight_decay
        self.batch_size = batch_size
        self.device = device or ("cuda" if torch.cuda.is_available() else "cpu")
        self.seed = seed
        self.model: nn.Module | None = None

    def _make_model(self, input_dim: int) -> nn.Module:
        out_dim = self.num_classes if self.task == "classification" else 1
        if self.hidden_size is None:
            return nn.Linear(input_dim, out_dim)
        # UniTE FCPredictor 口径（downstream/predictor.py）：Linear→BN→ReLU→Linear
        return nn.Sequential(
            nn.Linear(input_dim, self.hidden_size),
            nn.BatchNorm1d(self.hidden_size),
            nn.ReLU(inplace=True),
            nn.Linear(self.hidden_size, out_dim),
        )

    def fit(self, embeddings: ArrayLike, labels: ArrayLike) -> "ProbingHead":
        torch.manual_seed(self.seed)
        x = torch.as_tensor(np.asarray(embeddings), dtype=torch.float32)
        if self.task == "classification":
            y = torch.as_tensor(np.asarray(labels), dtype=torch.int64)
            num_classes = int(max(y.max().item(), y.min().item())) + 1
        else:
            y = torch.as_tensor(np.asarray(labels), dtype=torch.float32).view(-1, 1)
            num_classes = 1
        if self.num_classes is None and self.task == "classification":
            self.num_classes = num_classes

        self.model = self._make_model(x.shape[1]).to(self.device)
        opt = torch.optim.Adam(
            self.model.parameters(), lr=self.lr, weight_decay=self.weight_decay
        )
        loss_fn = (
            nn.CrossEntropyLoss() if self.task == "classification" else nn.MSELoss()
        )

        dataset = torch.utils.data.TensorDataset(x, y)
        loader = torch.utils.data.DataLoader(
            dataset, batch_size=self.batch_size, shuffle=True
        )
        self.model.train()
        for _ in range(self.max_epochs):
            for xb, yb in loader:
                xb, yb = xb.to(self.device), yb.to(self.device)
                opt.zero_grad()
                loss = loss_fn(self.model(xb), yb)
                loss.backward()
                opt.step()
        return self

    @torch.no_grad()
    def scores(self, embeddings: ArrayLike) -> np.ndarray:
        """Classification task: outputs (N, C) logits; regression task: outputs (N,) predictions."""
        if self.model is None:
            raise RuntimeError("call fit() first")
        x = torch.as_tensor(np.asarray(embeddings), dtype=torch.float32).to(self.device)
        self.model.eval()
        out = self.model(x)
        out = out.cpu().numpy()
        return out if self.task == "classification" else out.reshape(-1)

    def evaluate(
        self,
        embeddings: ArrayLike,
        labels: ArrayLike,
        ks: Sequence[int] = (1, 5, 10),
    ) -> dict[str, float]:
        scores = self.scores(embeddings)
        if self.task == "classification":
            y = np.asarray(labels, dtype=np.int64)
            return classification_metrics(y, scores, ks=ks)
        return regression_metrics(np.asarray(labels, dtype=np.float64), scores)


class RetrievalHead:
    """Retrieval head (the UniTE Search task; hit@k basis, defaulting to the UniTE paper's L2 metric)."""

    def evaluate(
        self,
        query_emb: ArrayLike,
        db_emb: ArrayLike,
        gt_indices: np.ndarray,
        ks: Sequence[int] = (1, 5, 10),
        metric: str = "l2",
    ) -> dict[str, float]:
        return retrieval_hit_rate(query_emb, db_emb, gt_indices, ks=ks, metric=metric)


class FinetuneHead(ProbingHead):
    """L3 adapter: joint fine-tuning of encoder + task head (run_mode=full).

    Unlike ProbingHead (L2, a probe over pre-computed embeddings from a frozen
    encoder), every training step calls ``source.encode`` live from the carrier,
    gradients flow back into the encoder, and the optimizer covers the head and
    encoder parameters together. Losses/metrics are reused from ProbingHead (CE /
    MSE + acc@k/macro-F1 or MAE/RMSE/MAPE); minibatches are row-selected from the
    :class:`EmbeddingBatch` carrier (shuffling driven by a Generator derived from
    ``seed``, deterministic and reproducible).

    Encoder train/eval switching follows the duck-typing convention on
    ``source.model`` (every adapter holds the underlying network in ``.model``);
    when the source has no ``model`` attribute its encode is assumed to have no
    train/eval behavioral difference. Note that if the adapter has eval-time
    randomness (e.g. transfertraj's SCMoE router noise), the training semantics
    are retained consistently with the source code.
    """

    def __init__(
        self, source: EmbeddingSource, encode_batch_size: int | None = None, **kwargs
    ):
        super().__init__(**kwargs)
        self.source = source
        self.encode_batch_size = encode_batch_size

    def _encode_chunk(self, fallback: int) -> int:
        """Encode chunk upper bound: explicitly specified > adapter-declared chunk_size > fallback.

        The adapter's chunk_size (e.g. transfertraj's 64) is a GPU-memory constraint (the
        (B,T,N_poi) distance matrix); the joint fine-tuning optimizer batch may be larger than
        it—training steps split by this upper bound into micro-batches for gradient accumulation
        (the loss is weighted by sample count, equivalent to the macro-batch mean).
        """
        return int(
            self.encode_batch_size or getattr(self.source, "chunk_size", 0) or fallback
        )

    def _encoder_module(self) -> nn.Module | None:
        return getattr(self.source, "model", None)

    @torch.no_grad()
    def _encoder_dim(self, batch: EmbeddingBatch) -> int:
        enc = self._encoder_module()
        if enc is not None:
            enc.eval()
        return int(self.source.encode(batch[0:1]).shape[1])

    def fit(self, batch: EmbeddingBatch, labels: ArrayLike) -> "FinetuneHead":
        torch.manual_seed(self.seed)
        labels = np.asarray(labels)
        if self.task == "classification":
            y = torch.as_tensor(labels, dtype=torch.int64)
            if self.num_classes is None:
                self.num_classes = int(y.max().item()) + 1
        else:
            y = torch.as_tensor(labels, dtype=torch.float32).view(-1, 1)

        self.model = self._make_model(self._encoder_dim(batch)).to(self.device)
        loss_fn = (
            nn.CrossEntropyLoss() if self.task == "classification" else nn.MSELoss()
        )

        enc = self._encoder_module()
        if enc is not None:
            enc.train()
        self.model.train()
        params = list(self.model.parameters())
        if enc is not None:
            params += list(enc.parameters())
        opt = torch.optim.Adam(params, lr=self.lr, weight_decay=self.weight_decay)

        n = len(batch)
        generator = torch.Generator().manual_seed(self.seed)
        for _ in range(self.max_epochs):
            perm = torch.randperm(n, generator=generator).tolist()
            for start in range(0, n, self.batch_size):
                idx = perm[start : start + self.batch_size]
                opt.zero_grad()
                chunk = self._encode_chunk(len(idx))
                for cstart in range(0, len(idx), chunk):
                    cidx = idx[cstart : cstart + chunk]
                    emb = self.source.encode(batch[cidx])
                    # 加权累积：等效 optimizer batch 均值损失（余数 micro 正确）
                    loss = loss_fn(self.model(emb), y[cidx].to(self.device)) * (
                        len(cidx) / len(idx)
                    )
                    loss.backward()
                opt.step()
        return self

    @torch.no_grad()
    def scores(self, batch: EmbeddingBatch) -> np.ndarray:
        """Classification task: outputs (N, C) logits; regression task: outputs (N,) predictions."""
        if self.model is None:
            raise RuntimeError("call fit() first")
        enc = self._encoder_module()
        if enc is not None:
            enc.eval()
        self.model.eval()
        n = len(batch)
        step = self._encode_chunk(n)
        chunks = []
        for start in range(0, n, step):
            out = self.model(self.source.encode(batch[start : start + step]))
            chunks.append(out.detach().cpu().numpy())
        out = np.concatenate(chunks, axis=0)
        return out if self.task == "classification" else out.reshape(-1)

    def evaluate(
        self,
        batch: EmbeddingBatch,
        labels: ArrayLike,
        ks: Sequence[int] = (1, 5, 10),
    ) -> dict[str, float]:
        scores = self.scores(batch)
        if self.task == "classification":
            return classification_metrics(
                np.asarray(labels, dtype=np.int64), scores, ks=ks
            )
        return regression_metrics(np.asarray(labels, dtype=np.float64), scores)


# ---------------------------------------------------------------------------
# DownstreamAdapter
# ---------------------------------------------------------------------------


@dataclass
class DownstreamAdapter:
    """One downstream evaluation instance = head + input policy + metric set + training-strategy metadata.

    The standard construction for the 4 UniTE tasks::

        adapter = DownstreamAdapter(
            name="driver_classification",
            head=ProbingHead("classification"),
            input_policy=FullTrajectory(),
            metrics_ks=(1, 5, 10),
        )

    Destination prediction = ``ProbingHead("classification")`` +
    ``TruncateLastK(k)``—truncation executes in the Dataset/collate layer; this class only
    declares the basis.
    """

    name: str
    head: ProbingHead | RetrievalHead | FinetuneHead
    input_policy: InputPolicy = FullTrajectory()
    metrics_ks: tuple[int, ...] = (1, 5, 10)
    run_mode: str = "full"  # wo_finetune | wo_pretrain | full（编排元数据）

    def __post_init__(self):
        if self.run_mode not in ("wo_finetune", "wo_pretrain", "full"):
            raise ValueError(f"invalid run_mode: {self.run_mode}")

    def run(
        self,
        train_embeddings: ArrayLike,
        train_labels: ArrayLike,
        eval_embeddings: ArrayLike,
        eval_labels: ArrayLike,
    ) -> dict[str, float]:
        """Probing task: fit the probe on train, produce metrics on eval."""
        if not isinstance(self.head, ProbingHead):
            raise TypeError(
                "run(train, eval) only applies to ProbingHead; use run_retrieval() for retrieval tasks"
            )
        self.head.fit(train_embeddings, train_labels)
        return self.head.evaluate(eval_embeddings, eval_labels, ks=self.metrics_ks)

    def run_retrieval(
        self,
        query_embeddings: ArrayLike,
        db_embeddings: ArrayLike,
        gt_indices: np.ndarray,
    ) -> dict[str, float]:
        """Search task."""
        if not isinstance(self.head, RetrievalHead):
            raise TypeError("run_retrieval() only applies to RetrievalHead")
        return self.head.evaluate(
            query_embeddings, db_embeddings, gt_indices, ks=self.metrics_ks
        )

    def run_finetune(
        self,
        train_batch: EmbeddingBatch,
        train_labels: ArrayLike,
        eval_batch: EmbeddingBatch,
        eval_labels: ArrayLike,
    ) -> dict[str, float]:
        """L3 finetune task: carrier in (no pre-encoding), head+encoder trained jointly."""
        if not isinstance(self.head, FinetuneHead):
            raise TypeError("run_finetune() only applies to FinetuneHead")
        self.head.fit(train_batch, train_labels)
        return self.head.evaluate(eval_batch, eval_labels, ks=self.metrics_ks)
