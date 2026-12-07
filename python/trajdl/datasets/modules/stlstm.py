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
from typing import Any, Optional

import numpy as np
import torch

from ...common.samples import STLSTMSample
from ...utils import load_bucketizer, valid_lengths_to_mask
from ..arrow import LocSeqDataset
from ..arrow.convert import flat_values_offsets, varlen_to_padded
from ..sampler.bucket import BucketSampler
from .abstract import BaseLocSeqDataModule


@dataclass
class STLSTMDataModule(BaseLocSeqDataModule):
    num_train_batches: int = 10
    num_val_batches: int = 10

    num_train_buckets: int = 10
    num_val_buckets: int = 10

    ts_bucketizer: Optional[Any] = None
    loc_bucketizer: Optional[Any] = None

    def __post_init__(self):
        super().__post_init__()

    def setup(self, stage: str):
        super().setup(stage=stage)
        self.train_sampler = BucketSampler(
            ds=self.train_ds,
            num_buckets=self.num_train_buckets,
            num_batches=self.num_train_batches,
            batch_size=self.train_batch_size,
        )
        self.val_sampler = BucketSampler(
            ds=self.val_ds,
            num_buckets=self.num_val_buckets,
            num_batches=self.num_val_batches,
            batch_size=self.val_batch_size,
        )
        self.ts_bucketizer = load_bucketizer(self.ts_bucketizer)
        self.loc_bucketizer = load_bucketizer(self.loc_bucketizer)

    def collate_function(self, batch_ds: LocSeqDataset):
        # 批量编码 + 向量化 padding / 分桶，替代逐行 ListScalar 迭代、
        # iter_feature 逐值 as_py 与逐行 torch.Tensor
        flat, offsets = self.tokenizer.encode_locseq_batch(batch_ds.seq)
        lens = np.diff(offsets)
        valid_lengths = [int(x) - 1 for x in lens]
        if any(v < 1 for v in valid_lengths):
            raise ValueError("The length of sequence must be greater than 1.")

        def _drop_row_edges(arr, drop_last: bool):
            # 去掉每行首/尾元素后重新计算 offsets（rows 均长 ≥2，上方已校验）
            drop_at = np.repeat(offsets[1:] - 1 if drop_last else offsets[:-1], lens)
            keep = np.ones(len(arr), dtype=bool)
            keep[drop_at] = False
            return arr[keep], np.concatenate([[0], np.cumsum(lens - 1)])

        loc_flat, loc_trunc_offsets = _drop_row_edges(flat, drop_last=True)
        label_flat, label_trunc_offsets = _drop_row_edges(flat, drop_last=False)
        loc_seq = torch.from_numpy(
            varlen_to_padded(loc_flat, loc_trunc_offsets, pad_value=self.tokenizer.pad)
        )
        labels = torch.from_numpy(
            varlen_to_padded(
                label_flat, label_trunc_offsets, pad_value=self.tokenizer.pad
            )
        )

        def _bucket_pair(feature_col: str, bucketizer):
            values, col_offsets = flat_values_offsets(
                batch_ds.get_feature_column(feature_col)
            )
            # torch.Tensor(float64) → float32，与旧逐行 torch.Tensor(ndarray) 一致；
            # values 是 arrow 零拷贝视图，此处显式 copy() 正是跨入 torch 的交接点
            # （torch.Tensor() 本就会拷贝，数值不变，copy() 消除 NumPy 数组不可写的 UserWarning）
            flat_t = torch.Tensor(values.copy())
            upper, upper_offsets = _drop_row_edges(
                bucketizer.get_bucket_indices(bucketizer.upper_bound - flat_t).numpy(),
                drop_last=True,
            )
            lower, lower_offsets = _drop_row_edges(
                bucketizer.get_bucket_indices(flat_t - bucketizer.lower_bound).numpy(),
                drop_last=True,
            )
            return (
                torch.from_numpy(varlen_to_padded(upper, upper_offsets, pad_value=0)),
                torch.from_numpy(varlen_to_padded(lower, lower_offsets, pad_value=0)),
            )

        td_upper_seq, td_lower_seq = _bucket_pair("ts_delta", self.ts_bucketizer)
        sd_upper_seq, sd_lower_seq = _bucket_pair("dis_delta", self.loc_bucketizer)
        mask = valid_lengths_to_mask(valid_lengths)

        return STLSTMSample(
            loc_seq=loc_seq,
            td_upper_seq=td_upper_seq,
            td_lower_seq=td_lower_seq,
            sd_upper_seq=sd_upper_seq,
            sd_lower_seq=sd_lower_seq,
            valid_lengths=valid_lengths,
            labels=labels,
            mask=mask,
        )
