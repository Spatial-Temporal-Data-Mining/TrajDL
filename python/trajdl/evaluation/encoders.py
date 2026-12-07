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
# 唯一实现声明：EmbeddingSource 注册表与 UniTE adapter 基类的唯一实现在此
# （框架公开 API）。产品内置 adapter 见 `trajdl.evaluation.adapters`；
# 用户用 `register_embedding_source` 扩展。
"""Framework public API: EmbeddingSource registry + UniTE encoder adapter base class and utilities.

The algorithm-agnostic skeleton shared by the built-in adapters in
:mod:`trajdl.evaluation.adapters` (P4.3, structural implementation of the library protocol):

- :data:`EMBEDDING_SOURCES` / :func:`register_embedding_source`: the registry—name is
  exactly the CLI ``--adapter`` value, duplicate registration errors out (guards against
  accidental overwrite);
- :class:`UniTEEncoderAdapter`: the adapter base class, structurally implementing
  :class:`~trajdl.evaluation.EmbeddingSource` (matching signature, isinstance-assertable);
- :func:`resolve_device` / :func:`to_numpy`: device probing and the numpy boundary at the
  evaluation exit;
- :func:`find_best_checkpoint_by_val_loss`: picks the best from a Lightning ckpt directory
  (benchmark convention).

Interface closed, data open: ragged carriers (``EmbeddingBatch``) in (padding / vocab
mapping are the adapter's job), Tensor out (numpy conversion happens uniformly in
:func:`to_numpy`).
"""

from abc import ABC, abstractmethod
from pathlib import Path
from typing import ClassVar

import numpy as np
import torch

from trajdl.utils import find_best_checkpoint

from .downstream import EmbeddingBatch, EmbeddingSource


def resolve_device(device: str | None = None) -> str:
    """Explicit device takes priority; when omitted, auto-detect (GPU containers take cuda, dev machines fall back to cpu)."""
    if device is not None:
        return device
    return "cuda" if torch.cuda.is_available() else "cpu"


def to_numpy(out: torch.Tensor) -> np.ndarray:
    """The unified numpy boundary at the protocol output (evaluation heads consume only numpy/host memory)."""
    return out.detach().cpu().numpy().astype(np.float32)


EMBEDDING_SOURCES: dict[str, type["UniTEEncoderAdapter"]] = {}


def register_embedding_source(name: str):
    """Registrar: ``@register_embedding_source("ctle")`` registers on declaration.

    name is exactly the CLI ``--adapter`` value; duplicate registration errors out (guards
    against accidental overwrite). Onboarding a new algorithm = a decorated adapter class +
    ``input_kind`` + ``from_args``, with not a single runner line changed.
    """

    def _deco(cls):
        if name in EMBEDDING_SOURCES:
            raise ValueError(f"duplicate embedding source registration: {name}")
        EMBEDDING_SOURCES[name] = cls
        cls.source_name = name
        return cls

    return _deco


class UniTEEncoderAdapter(EmbeddingSource, ABC):
    """Adapter base class: structurally implements the ``EmbeddingSource`` protocol.

    - ``encode(batch: EmbeddingBatch) -> torch.Tensor``: a batch of ragged inputs →
      ``(N, D)`` embeddings (Tensor on the model's device; callers no longer migrate devices)
    - ``encode_batched``: chunked encoding (a single full forward would blow up activation memory)
    - ``from_args``: construct from evaluate.py's argparse namespace (pairs with the registrar;
      each adapter's constructor differences stay inside itself, the runner has no if-elif dispatch)
    """

    input_kind: ClassVar[str]
    source_name: ClassVar[str]
    dim: int

    def __init_subclass__(cls, **kwargs):
        super().__init_subclass__(**kwargs)
        kind = cls.__dict__.get("input_kind")
        if kind is not None and kind not in ("tokens", "coords"):
            raise ValueError(f"input_kind of {cls.__name__} must be tokens/coords")

    @abstractmethod
    def encode(self, batch: EmbeddingBatch) -> torch.Tensor: ...

    @classmethod
    @abstractmethod
    def from_args(cls, args) -> "UniTEEncoderAdapter": ...

    def encode_batched(
        self, batch: EmbeddingBatch, batch_size: int = 256
    ) -> torch.Tensor:
        """Encode in chunks then concatenate (intra-chunk padding is encode's own business)."""
        outs = [
            self.encode(batch[i : i + batch_size])
            for i in range(0, len(batch), batch_size)
        ]
        return torch.cat(outs, dim=0)


def find_best_checkpoint_by_val_loss(ckpt_dir: str | Path) -> Path:
    """Select the .ckpt with the smallest val_loss from a Lightning ckpt directory (benchmark convention)."""
    return Path(find_best_checkpoint(str(ckpt_dir), is_maximizing=False))
