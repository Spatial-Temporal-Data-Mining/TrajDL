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

import torch

from ...common.samples import CtlePretrainSample
from ..arrow import LocSeqDataset
from ..arrow.convert import flat_values_offsets, varlen_to_padded
from .abstract import BaseLocSeqDataModule


@dataclass
class CTLEDataModule(BaseLocSeqDataModule):
    mask_prob: float = 0.2

    def __post_init__(self):
        super().__post_init__()

    def collate_function(self, ds: LocSeqDataset):
        # loc/ts 均零拷贝化：整列一次展平 + 批量编码 + 向量化 padded 写
        # （替代逐行 ListScalar 迭代 + pad_sequence）
        loc_flat, loc_offsets = self.tokenizer.encode_locseq_batch(ds.seq)
        loc_src = torch.from_numpy(
            varlen_to_padded(loc_flat, loc_offsets, pad_value=self.tokenizer.pad)
        )

        ts_values, ts_offsets = flat_values_offsets(ds.ts_seq)
        ts_src = torch.from_numpy(varlen_to_padded(ts_values, ts_offsets, pad_value=0))
        mask = (torch.rand(size=loc_src.shape) < self.mask_prob) & (
            loc_src != self.tokenizer.pad
        )

        return CtlePretrainSample(loc_src=loc_src, ts_src=ts_src, mask=mask)
