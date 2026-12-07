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

import torch
from trajdl.algorithms.ctle import CTLETrainingFramework, MaskedLM
from trajdl.algorithms.loc_pred.erpp import ErppNextLocPredictor
from trajdl.common.samples import CtlePretrainSample, NextLocPredSample
from trajdl.tokenizers.locseq import LocSeqTokenizer


def test_ctlm_mlm(locseq_tokenizer: LocSeqTokenizer):
    batch_size, seq_length, embedding_dim = 3, 6, 32
    pad_value = locseq_tokenizer.pad

    src = torch.LongTensor(
        [
            [0, 1, 2, 3, pad_value, pad_value],
            [1, 2, 3, pad_value, pad_value, pad_value],
            [5, 6, 7, 8, 9, 10],
        ]
    )
    hour = torch.LongTensor(
        [
            [8, 9, 10, 11, pad_value, pad_value],
            [11, 12, 13, 14, pad_value, pad_value],
            [15, 16, 17, 18, 19, 20],
        ]
    )
    _ = [4, 3, 6]

    mask_prob = 0.2
    mask = (torch.rand(size=(batch_size, seq_length)) < mask_prob) & (src != pad_value)

    x = torch.rand(size=(batch_size, seq_length, embedding_dim))

    mlm = MaskedLM(input_size=embedding_dim, output_size=len(locseq_tokenizer))
    assert isinstance(mlm(src, mask, x).item(), float)

    mh = MaskedLM(input_size=embedding_dim, output_size=24)
    assert isinstance(mh(hour, mask, x).item(), float)


def test_ctle(locseq_tokenizer: LocSeqTokenizer):
    batch_size, seq_length, embedding_dim, max_len, hidden_size = 3, 6, 32, 100, 64
    pad_value = locseq_tokenizer.pad

    loc_src = torch.LongTensor(
        [
            [0, 1, 2, 3, pad_value, pad_value],
            [1, 2, 3, pad_value, pad_value, pad_value],
            [5, 6, 7, 8, 9, 10],
        ]
    )
    ts_src = torch.LongTensor(
        [
            [1725516770, 1725516771, 1725516772, 1725516773, 0, 0],
            [1725516783, 1725516784, 1725516785, 0, 0, 0],
            [1725516783, 1725516784, 1725516785, 1725516786, 1725516787, 1725516788],
        ]
    )

    mask_prob = 0.2
    mask = (torch.rand(size=(batch_size, seq_length)) < mask_prob) & (
        loc_src != pad_value
    )

    ctle = CTLETrainingFramework(
        embedding_type="tp",
        embedding_dim=embedding_dim,
        max_len=max_len,
        num_layers=1,
        n_heads=8,
        tokenizer=locseq_tokenizer,
        hidden_size=hidden_size,
    )

    sample = CtlePretrainSample(loc_src=loc_src, ts_src=ts_src, mask=mask)
    loss, batch_size = ctle.compute_loss(sample)
    assert isinstance(loss.item(), float)
    assert batch_size == 3
    assert sample.batch_size == 3
    assert isinstance(ctle.training_step(batch=sample, batch_idx=0).item(), float)
    assert isinstance(ctle.validation_step(batch=sample, batch_idx=0).item(), float)


def test_ctle_downstream_embedding(locseq_tokenizer: LocSeqTokenizer):
    batch_size, seq_length, pre_len, embedding_dim, hidden_size = 3, 7, 3, 32, 64
    loc_src = torch.randint(0, 10, size=(batch_size, seq_length), dtype=torch.long)
    ts_src = torch.arange(1_725_000_000, 1_725_000_000 + seq_length).repeat(
        batch_size, 1
    )

    ctle_emb = CTLETrainingFramework(
        embedding_type="tp",
        embedding_dim=embedding_dim,
        max_len=100,
        num_layers=1,
        n_heads=8,
        tokenizer=locseq_tokenizer,
        hidden_size=hidden_size,
    ).ctle_emb

    # downstream 模式：目标位置对 history 不可见、目标之间因果可见
    out = ctle_emb(
        loc_src=loc_src,
        ts_src=ts_src,
        mask=None,
        downstream_len=pre_len,
    )
    assert out.shape == (batch_size, seq_length, embedding_dim)
    assert out.requires_grad

    # detach=True 时阻断梯度（作者代码 detach 开关语义）
    out_detached = ctle_emb(
        loc_src=loc_src,
        ts_src=ts_src,
        mask=None,
        downstream_len=pre_len,
        detach=True,
    )
    assert not out_detached.requires_grad


def _build_finetune_batch(locseq_tokenizer: LocSeqTokenizer) -> NextLocPredSample:
    pre_len = 3
    full_seq = torch.LongTensor(
        [
            [0, 1, 2, 3, 4, 5, 6],
            [1, 2, 3, locseq_tokenizer.pad, 4, 5, 6],
            [5, 6, 7, 8, 9, 10, 3],
        ]
    )
    valid_len = torch.LongTensor([7, 6, 7])
    ts_base = 1_725_000_000
    ts_src = torch.stack(
        [
            torch.arange(ts_base, ts_base + 7),
            torch.arange(ts_base, ts_base + 7),
            torch.arange(ts_base, ts_base + 7),
        ]
    )
    return NextLocPredSample(
        full_seq=full_seq,
        valid_len=valid_len,
        trg_seq=full_seq[:, -pre_len:].clone(),
        ts_src=ts_src,
        pre_len=pre_len,
    )


def test_ctle_finetune_step(locseq_tokenizer: LocSeqTokenizer):
    embedding_dim, hidden_size = 32, 64
    sample = _build_finetune_batch(locseq_tokenizer)

    predictor = ErppNextLocPredictor(
        embedding_dim=embedding_dim,
        lstm_hidden_size=hidden_size,
        fc_hidden_size=hidden_size,
        output_size=len(locseq_tokenizer),
        num_layers=2,
    )
    model = CTLETrainingFramework(
        embedding_type="tp",
        embedding_dim=embedding_dim,
        max_len=100,
        num_layers=1,
        n_heads=8,
        tokenizer=locseq_tokenizer,
        hidden_size=hidden_size,
        predictor=predictor,
        mode="train",
    )

    # 作者协议：embed_layer 就是完整 CTLE 模型，由框架注入
    assert model.predictor.embedding_layer is model.ctle_emb

    logits = model.downstream_logits(sample)
    assert logits.shape == (3, sample.pre_len, len(locseq_tokenizer))

    loss, batch_size = model.compute_loss(sample)
    assert torch.isfinite(loss)
    assert batch_size == 3

    # detach=False（baseline 默认）：梯度应流回 ctle_emb 的 transformer
    model.training_step(batch=sample, batch_idx=0)
    loss.backward()
    encoder_weight = model.ctle_emb.encoder.layers[0].self_attn.in_proj_weight
    assert encoder_weight.grad is not None
    assert encoder_weight.grad.abs().sum() > 0

    model.zero_grad()
    model.validation_step(batch=sample, batch_idx=0)


def test_ctle_finetune_pretrain_ckpt_load(locseq_tokenizer: LocSeqTokenizer, tmp_path):
    common = dict(
        embedding_type="tp",
        embedding_dim=32,
        max_len=100,
        num_layers=1,
        n_heads=8,
        tokenizer=locseq_tokenizer,
        hidden_size=64,
    )
    pretrain_model = CTLETrainingFramework(mode="pretrain", **common)
    ckpt_dir = tmp_path / "checkpoints"
    ckpt_dir.mkdir()
    torch.save(
        {"state_dict": pretrain_model.state_dict()},
        ckpt_dir / "model-epoch=000-val_loss=1.000000.ckpt",
    )

    predictor = ErppNextLocPredictor(
        embedding_dim=32,
        lstm_hidden_size=64,
        fc_hidden_size=64,
        output_size=len(locseq_tokenizer),
        num_layers=2,
    )
    model = CTLETrainingFramework(mode="train", predictor=predictor, **common)
    # init_from_pretrained_ckpt 之后 predictor 里注入的 embed 与 ctle_emb 权重一致
    model.init_from_pretrained_ckpt(str(ckpt_dir))
    for k, v in pretrain_model.ctle_emb.state_dict().items():
        assert torch.equal(model.predictor.embedding_layer.state_dict()[k], v)


def test_ctle_init_from_pretrained_ckpt(locseq_tokenizer: LocSeqTokenizer, tmp_path):
    common = dict(
        embedding_type="tp",
        embedding_dim=32,
        max_len=100,
        num_layers=1,
        n_heads=8,
        tokenizer=locseq_tokenizer,
        hidden_size=64,
    )

    pretrain_model = CTLETrainingFramework(mode="pretrain", **common)
    # 给 ctle_emb 注入可辨识的值
    with torch.no_grad():
        for p in pretrain_model.ctle_emb.parameters():
            p.add_(1.0)
    expected = {k: v.clone() for k, v in pretrain_model.ctle_emb.state_dict().items()}

    ckpt_dir = tmp_path / "checkpoints"
    ckpt_dir.mkdir()
    torch.save(
        {"state_dict": pretrain_model.state_dict()},
        ckpt_dir / "model-epoch=000-val_loss=1.000000.ckpt",
    )

    model = CTLETrainingFramework(
        mode="train", predictor=torch.nn.Linear(2, 2), **common
    )
    model.init_from_pretrained_ckpt(str(ckpt_dir))

    for k, v in expected.items():
        assert torch.equal(model.ctle_emb.state_dict()[k], v)
