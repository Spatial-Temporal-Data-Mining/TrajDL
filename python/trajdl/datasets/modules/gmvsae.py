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
from typing import Optional

import numpy as np
import torch

from ...common.samples import GMVSAESample
from ...utils import valid_lengths_to_mask
from ..arrow import LocSeqDataset
from ..arrow.convert import varlen_to_padded
from ..sampler.bucket import BucketSampler
from .abstract import BaseLocSeqDataModule


@dataclass
class GMVSAEDataModule(BaseLocSeqDataModule):
    # None = 每 epoch 批次数由数据量自动推导：len(ds) // batch_size，
    # 与 old_version 的 `range(total_traj_num // batch_size)` 语义一致；
    # 显式给整数则沿用 BucketSampler 的"人为定义训练单位"用法（t2vec 风格）
    num_train_batches: Optional[int] = None
    num_val_batches: Optional[int] = None

    num_train_buckets: int = 10
    num_val_buckets: int = 10

    # val 走顺序全量（作者 compute_loss 的 iterate_all_data 语义）：确定性、
    # 无采样噪声的早停信号。置 True 则恢复随机桶抽样（不推荐，仅留逃生口）
    use_bucket_val_sampler: bool = False

    def __post_init__(self):
        super().__post_init__()

    def setup(self, stage: str):
        super().setup(stage=stage)

        if self.train_ds:
            self.train_sampler = BucketSampler(
                ds=self.train_ds,
                num_buckets=self.num_train_buckets,
                num_batches=self.num_train_batches
                or len(self.train_ds) // self.train_batch_size,
                batch_size=self.train_batch_size,
            )
        if self.val_ds:
            if self.use_bucket_val_sampler:
                self.val_sampler = BucketSampler(
                    ds=self.val_ds,
                    num_buckets=self.num_val_buckets,
                    num_batches=self.num_val_batches
                    or len(self.val_ds) // self.val_batch_size,
                    batch_size=self.val_batch_size,
                )
            # else: val_sampler 保持 None，val_dataloader 顺序全量迭代

    def collate_function(self, ds: LocSeqDataset) -> GMVSAESample:
        """
        Returns 6 items
        1. the encoder sequence
        2. the encoder length
        3. the decoder input sequence
        4. the length of the decoder input sequence
        5. the label of the sequence decoded by the decoder
        6. the mask marking where the decoder must compute the loss
        """
        # 批量编码：整列一次展平 + 一次 vocab 扫描（encoder 无特殊 token，
        # decoder 带 BOS/EOS），替代逐行 ListScalar 迭代 + pad_sequence
        enc_flat, enc_offsets = self.tokenizer.encode_locseq_batch(ds.seq)
        be_flat, be_offsets = self.tokenizer.encode_locseq_batch(
            ds.seq, add_bos=True, add_eos=True
        )

        encoder_seq = torch.from_numpy(
            varlen_to_padded(enc_flat, enc_offsets, pad_value=self.tokenizer.pad)
        )
        with_be_token_seq = torch.from_numpy(
            varlen_to_padded(be_flat, be_offsets, pad_value=self.tokenizer.pad)
        )
        encoder_lengths = [int(x) for x in np.diff(enc_offsets)]
        decoder_lengths = [i + 1 for i in encoder_lengths]
        decoder_seq = with_be_token_seq[:, :-1]
        decoder_labels = with_be_token_seq[:, 1:]

        mask = valid_lengths_to_mask(decoder_lengths)

        return GMVSAESample(
            encoder_seq=encoder_seq,
            encoder_lengths=encoder_lengths,
            decoder_seq=decoder_seq,
            decoder_lengths=decoder_lengths,
            decoder_labels=decoder_labels,
            mask=mask,
        )
