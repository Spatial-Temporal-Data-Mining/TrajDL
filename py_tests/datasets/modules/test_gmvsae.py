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

import numpy as np
import pytest
from trajdl import LocSeq
from trajdl.datasets import LocSeqDataset
from trajdl.datasets.modules.gmvsae import GMVSAEDataModule
from trajdl.tokenizers import LocSeqTokenizer


def _make_ds(n: int, seq_len: int = 30) -> LocSeqDataset:
    return LocSeqDataset.init_from_seqs(
        [
            LocSeq.from_list([f"x{j}" for j in range(seq_len)], entity_id=str(i))
            for i in range(n)
        ]
    )


def test_num_train_batches_auto_derivation():
    # null -> len(ds) // batch_size，作者 range(N // BS) 语义
    module = GMVSAEDataModule(
        tokenizer=None,
        train_table=_make_ds(100),
        val_table=_make_ds(50),
        train_batch_size=256,
        val_batch_size=256,
    )
    module.setup("fit")
    assert module.train_sampler is not None
    assert len(module.train_sampler) == 100 // 256
    # val_sampler 默认 None：val_dataloader 顺序全量
    assert module.val_sampler is None

    # N 整除时恰为 N // BS
    module2 = GMVSAEDataModule(
        tokenizer=None,
        train_table=_make_ds(512),
        train_batch_size=256,
    )
    module2.setup("fit")
    assert len(module2.train_sampler) == 2

    # 显式整数优先于自动推导（t2vec 风格的"人为训练单位"用法保留）
    module3 = GMVSAEDataModule(
        tokenizer=None,
        train_table=_make_ds(100),
        train_batch_size=256,
        num_train_batches=10,
    )
    module3.setup("fit")
    assert len(module3.train_sampler) == 10


def test_val_dataloader_sequential_full_pass(locseq_tokenizer: LocSeqTokenizer):
    # val 顺序全量：样本恰好出现一次（无放回）、无采样器
    n = 700
    module = GMVSAEDataModule(
        tokenizer=locseq_tokenizer,
        val_table=_make_ds(n),
        val_batch_size=256,
    )
    module.setup("fit")
    loader = module.val_dataloader()
    seen = []
    for batch in loader:
        # collate 产出 GMVSAESample，顺序全量断言用 encoder_lengths 的总数
        seen.append(batch.encoder_seq.shape[0])
    assert sum(seen) == n  # 700 = 2*256 + 188，末尾短批保留（不像训练丢尾批）
    assert max(seen) == 256


def test_use_bucket_val_sampler_escape_hatch():
    # 置 True 恢复随机桶抽样（逃生口），批次数同样支持自动推导
    module = GMVSAEDataModule(
        tokenizer=None,
        val_table=_make_ds(100),
        val_batch_size=16,
        use_bucket_val_sampler=True,
    )
    module.setup("fit")
    assert module.val_sampler is not None
    assert len(module.val_sampler) == 100 // 16


@pytest.mark.parametrize("bs", [16, 256])
def test_train_sampler_batch_composition(bs):
    # BucketSampler 语义回归：每 batch 恰好 batch_size 个样本
    np.random.seed(0)
    module = GMVSAEDataModule(
        tokenizer=None,
        train_table=_make_ds(1000, seq_len=32),
        train_batch_size=bs,
    )
    module.setup("fit")
    for batch_idx in module.train_sampler:
        assert len(batch_idx) == bs


def test_collate_with_tokenizer(locseq_tokenizer: LocSeqTokenizer):
    # 端到端冒烟：collate 在真实 tokenizer 下产出合法 GMVSAESample
    module = GMVSAEDataModule(
        tokenizer=locseq_tokenizer,
        train_table=_make_ds(8, seq_len=6),
        train_batch_size=4,
    )
    module.setup("fit")
    batch = module.collate_function(module.train_ds)
    assert batch.encoder_seq.shape[0] == 8
    assert batch.decoder_labels.shape == batch.decoder_seq.shape
    assert batch.mask.shape == batch.decoder_seq.shape
