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

import numpy as np
import torch

from ...common.samples import NextLocPredSample
from ..arrow import BaseArrowDataset
from ..arrow.convert import flat_values_offsets, varlen_to_padded
from .abstract import BaseLocSeqDataModule


@dataclass
class NextLocPredDataModule(BaseLocSeqDataModule):
    """Generic data module for the next-location prediction task.

    Each sequence is split into a history part and the last ``pre_len``
    locations as prediction targets. Batches follow the baseline layout:
    ``full_seq`` rows are the history padded to the batch-wide width with
    the tokenizer's pad id, followed by the target locations;
    ``valid_len`` holds the original (unpadded) sequence lengths.

    Parameters
    ----------
    pre_len : int, optional
        Number of future locations to predict, by default 3. Sequences
        shorter than ``pre_len + 1`` must be filtered out upstream.
    """

    pre_len: int = 3

    def __post_init__(self):
        super().__post_init__()

    def collate_function(self, ds: BaseArrowDataset) -> NextLocPredSample:
        # 批量编码 + 向量化 padding，替代逐行 ListScalar 迭代与逐值 as_py
        flat, offsets = self.tokenizer.encode_locseq_batch(ds.seq)
        ts_values, ts_offsets = flat_values_offsets(ds.ts_seq)
        padded = varlen_to_padded(flat, offsets, pad_value=self.tokenizer.pad)
        ts_padded = varlen_to_padded(ts_values, ts_offsets, pad_value=0)

        lens = np.diff(offsets)
        his_lens = lens - self.pre_len
        if (his_lens < 0).any():
            raise ValueError(
                "Every sequence must be longer than pre_len; filter shorter sequences upstream."
            )
        his_width = int(his_lens.max())
        width = his_width + self.pre_len

        full_seq = np.full((len(ds), width), self.tokenizer.pad, dtype=np.int64)
        ts_src = np.zeros((len(ds), width), dtype=np.int64)
        for i in range(len(ds)):
            h = int(his_lens[i])
            # 旧布局：history 左对齐，pad 填充 history 与 target 之间的间隙，
            # target 固定占末尾 pre_len 列
            full_seq[i, :h] = padded[i, :h]
            full_seq[i, his_width:] = padded[i, h : lens[i]]
            ts_src[i, :h] = ts_padded[i, :h]
            ts_src[i, his_width:] = ts_padded[i, h : lens[i]]

        rows = np.arange(len(ds))
        trg_seq = padded[rows[:, None], his_lens[:, None] + np.arange(self.pre_len)]

        return NextLocPredSample(
            full_seq=torch.from_numpy(full_seq),
            valid_len=torch.from_numpy(lens),
            trg_seq=torch.from_numpy(trg_seq),
            ts_src=torch.from_numpy(ts_src),
            pre_len=self.pre_len,
        )
