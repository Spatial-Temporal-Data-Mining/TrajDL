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

from dataclasses import dataclass
from typing import Any, Dict, List, Optional, Tuple, Union

import numpy as np
import torch
from lightning.pytorch import LightningDataModule
from torch.utils.data import DataLoader

from trajdl.datasets import LocSeqDataset
from trajdl.tokenizers import AbstractTokenizer
from trajdl.utils import load_tokenizer

from ...algorithms.embeddings.w2v import HSData, NSData


class W2VPairTable:
    """
    Columnar store of the flat pair rows for the word2vec pre-training,
    mirroring ``TALEPairTable`` (``datasets.modules.tale``).

    ns rows are ``[target, context]`` with a fixed-width context; hs rows are
    ``[context, pos_path, neg_path]`` where Huffman paths are zero-padded to
    the table width. Inner node ids start above the vocab ids (0 is the
    reserved padding id), so trailing zeros are pure padding and ``batch``
    trims them to the batch maximum — batches are numerically identical to
    the legacy ``zip_longest`` collate while no per-row Python objects are
    kept.
    """

    _CHUNK_ROWS = 1 << 16

    def __init__(self, method: str, ctx_width: int, path_width: int = 0):
        self.method = method
        self.ctx_width = ctx_width
        self.path_width = path_width
        self._n = 0
        self._pos_u = np.zeros(0, dtype=np.int64)  # ns: (N,)
        self._pos_v = np.zeros((0, ctx_width), dtype=np.int64)  # ns: (N, ctx_width)
        self._ctx = np.zeros((0, ctx_width), dtype=np.int64)  # hs: (N, ctx_width)
        self._pos_w = np.zeros((0, path_width), dtype=np.int64)  # hs: (N, path_width)
        self._neg_w = np.zeros((0, path_width), dtype=np.int64)  # hs: (N, path_width)

    def __len__(self) -> int:
        return self._n

    @staticmethod
    def _ns_rows_to_arrays(rows: List[tuple], ctx_width: int) -> Tuple[np.ndarray, ...]:
        n = len(rows)
        pos_u = np.empty(n, dtype=np.int64)
        pos_v = np.zeros((n, ctx_width), dtype=np.int64)
        for i, (target, context) in enumerate(rows):
            pos_u[i] = target
            pos_v[i, : len(context)] = context
        return pos_u, pos_v

    @staticmethod
    def _hs_rows_to_arrays(
        rows: List[tuple], ctx_width: int, path_width: int
    ) -> Tuple[np.ndarray, ...]:
        n = len(rows)
        ctx = np.zeros((n, ctx_width), dtype=np.int64)
        pos = np.zeros((n, path_width), dtype=np.int64)
        neg = np.zeros((n, path_width), dtype=np.int64)
        for i, (context, pos_path, neg_path) in enumerate(rows):
            ctx[i, : len(context)] = context
            pos[i, : len(pos_path)] = pos_path
            neg[i, : len(neg_path)] = neg_path
        return ctx, pos, neg

    @classmethod
    def from_ns_pairs(cls, pairs: List[list], ctx_width: int) -> "W2VPairTable":
        parts: List[Tuple[np.ndarray, ...]] = []
        chunk: List[tuple] = []
        for row in pairs:
            chunk.append((row[0], row[1]))
            if len(chunk) >= cls._CHUNK_ROWS:
                parts.append(cls._ns_rows_to_arrays(chunk, ctx_width))
                chunk = []
        if chunk:
            parts.append(cls._ns_rows_to_arrays(chunk, ctx_width))
        table = cls("ns", ctx_width)
        if parts:
            table._pos_u = np.concatenate([p[0] for p in parts], axis=0)
            table._pos_v = np.concatenate([p[1] for p in parts], axis=0)
            table._n = table._pos_u.shape[0]
        return table

    @classmethod
    def from_hs_pairs(
        cls, pairs: List[list], ctx_width: int, path_width: int
    ) -> "W2VPairTable":
        parts: List[Tuple[np.ndarray, ...]] = []
        chunk: List[tuple] = []
        for row in pairs:
            chunk.append((row[0], row[1], row[2]))
            if len(chunk) >= cls._CHUNK_ROWS:
                parts.append(cls._hs_rows_to_arrays(chunk, ctx_width, path_width))
                chunk = []
        if chunk:
            parts.append(cls._hs_rows_to_arrays(chunk, ctx_width, path_width))
        table = cls("hs", ctx_width, path_width)
        if parts:
            table._ctx = np.concatenate([p[0] for p in parts], axis=0)
            table._pos_w = np.concatenate([p[1] for p in parts], axis=0)
            table._neg_w = np.concatenate([p[2] for p in parts], axis=0)
            table._n = table._ctx.shape[0]
        return table

    def batch(self, idxs: Any) -> Dict[str, torch.Tensor]:
        idxs = np.asarray(idxs, dtype=np.int64).reshape(-1)
        if self.method == "ns":
            if idxs.size == 0:
                return {
                    "pos_u": torch.empty(0, dtype=torch.long),
                    "pos_v": torch.empty(0, self.ctx_width, dtype=torch.long),
                }
            return {
                "pos_u": torch.from_numpy(np.take(self._pos_u, idxs, axis=0)),
                "pos_v": torch.from_numpy(np.take(self._pos_v, idxs, axis=0)),
            }
        if idxs.size == 0:
            return {
                "pos_u": torch.empty(0, self.ctx_width, dtype=torch.long),
                "pos_w": torch.empty(0, 0, dtype=torch.long),
                "neg_w": torch.empty(0, 0, dtype=torch.long),
            }
        ctx = np.take(self._ctx, idxs, axis=0)
        pos = np.take(self._pos_w, idxs, axis=0)
        neg = np.take(self._neg_w, idxs, axis=0)
        pos_w = int((pos != 0).sum(axis=1).max()) if self.path_width else 0
        neg_w = int((neg != 0).sum(axis=1).max()) if self.path_width else 0
        return {
            "pos_u": torch.from_numpy(ctx),
            "pos_w": torch.from_numpy(np.ascontiguousarray(pos[:, :pos_w])),
            "neg_w": torch.from_numpy(np.ascontiguousarray(neg[:, :neg_w])),
        }


@dataclass
class W2VDataModule(LightningDataModule):
    """
    Data module for the TrajDL-native word2vec (ns / hs) pre-training.

    Materializes the flat pair rows once in ``setup`` as a columnar
    :class:`W2VPairTable` (same pattern as ``TaleDataModule``): ns rows are
    ``[target, context]`` with a fixed ``2 * window_size`` context, hs rows
    are ``[context, pos_path, neg_path]`` over a single Huffman tree of the
    whole vocab. Batching is row-level with the remainder batch kept
    (baseline ``next_batch`` semantics).

    Negative sampling happens in the training step (main process) through
    :meth:`get_neg_v_sampling`, mirroring the baseline loop.
    """

    tokenizer: Optional[Union[str, AbstractTokenizer]] = None
    ds_path: Optional[str] = None
    method: str = "ns"
    window_size: int = 2
    num_neg: int = 5
    sample: float = 1e-3
    indi_context: bool = False
    train_batch_size: int = 64
    num_cpus: int = 0

    def __post_init__(self):
        super().__init__()
        if self.method not in ("ns", "hs"):
            raise ValueError("method can only be {'ns', 'hs'}")
        if self.num_cpus == -1:
            from trajdl.utils import get_num_cpus

            self.num_cpus = get_num_cpus()
        self.tokenizer = load_tokenizer(tokenizer=self.tokenizer)
        self.w2v_data = None
        ctx_width = 1 if self.indi_context else 2 * self.window_size
        self.pairs: W2VPairTable = W2VPairTable(self.method, ctx_width)

    def setup(self, stage: Optional[str] = None) -> None:
        if self.w2v_data is not None:
            return
        ds = LocSeqDataset.load(self.ds_path)
        sentences = [
            self.tokenizer.encode_locseq(loc_seq=ds.seq[idx], return_as="py")  # type: ignore[union-attr]
            for idx in range(len(ds))
        ]
        ctx_width = 1 if self.indi_context else 2 * self.window_size
        if self.method == "ns":
            self.w2v_data = NSData(
                sentences, indi_context=self.indi_context, sample=self.sample
            )
            self.pairs = W2VPairTable.from_ns_pairs(
                self.w2v_data.gen_pos_pairs(self.window_size), ctx_width=ctx_width
            )
        else:
            self.w2v_data = HSData(sentences, indi_context=self.indi_context)
            tree = self.w2v_data.huffman_tree
            path_width = max(
                (
                    len(path)
                    for paths in (tree.id2pos, tree.id2neg)
                    for path in paths.values()
                ),
                default=0,
            )
            self.pairs = W2VPairTable.from_hs_pairs(
                self.w2v_data.get_path_pairs(self.window_size),
                ctx_width=ctx_width,
                path_width=path_width,
            )

    def get_neg_v_sampling(self, batch_size: int, num_neg: int) -> torch.Tensor:
        return torch.as_tensor(
            self.w2v_data.get_neg_v_sampling(batch_size, num_neg), dtype=torch.long
        )

    def train_dataloader(self) -> DataLoader:
        return DataLoader(
            range(len(self.pairs)),
            batch_size=self.train_batch_size,
            shuffle=True,
            collate_fn=self.pairs.batch,
            num_workers=self.num_cpus,
        )
