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
import torch
import torch.nn.functional as F
from torch import nn
from trajdl.algorithms.gmvsae import GMVSAE, Decoder, Encoder, LatentSpace
from trajdl.common.samples import GMVSAESample
from trajdl.tokenizers.locseq import LocSeqTokenizer


def test_encoder(locseq_tokenizer: LocSeqTokenizer):
    num_layers = 2
    num_hiddens = 16
    embedding_size = 3
    mem_num = 10
    emb = nn.Embedding(10, embedding_size)

    # test encoder
    batch_size = 2
    x = torch.LongTensor([[0, 1, 2], [1, 2, 3]])
    assert x.shape[0] == batch_size
    lengths = [3, 2]
    model = Encoder(embedding_layer=emb, hidden_size=num_hiddens, num_layers=num_layers)
    hidden_state = model(x, lengths)
    assert hidden_state.shape == (num_layers, batch_size, num_hiddens)

    # test latent space
    latent = LatentSpace(hidden_size=num_hiddens, num_layers=num_layers, c=mem_num)
    z, batch_gaussian_loss, batch_uniform_loss = latent(hidden_state)
    assert z.shape == (batch_size, num_hiddens)
    assert batch_gaussian_loss.shape == (batch_size,)
    # 边际熵是批级标量，不再有逐样本版本
    assert batch_uniform_loss.dim() == 0

    for c_idx in range(mem_num):
        assert latent.get_mean_c(c_idx).shape == (1, num_hiddens)

    with pytest.raises(Exception):
        latent.get_mean_c(-1)

    # test decoder
    decoder = Decoder(
        emb=emb,
        hidden_size=num_hiddens,
        padding_value=locseq_tokenizer.pad,
        num_layers=num_layers,
    )
    decoder_output = decoder(x, lengths, z)
    assert decoder_output.shape == (num_layers, max(lengths), num_hiddens)
    assert (decoder_output[1, 2, :] - locseq_tokenizer.pad).sum() == 0

    # test gmvsae
    model = GMVSAE(
        tokenizer=locseq_tokenizer,
        embedding_dim=embedding_size,
        hidden_size=num_hiddens,
        mem_num=mem_num,
        num_layers=num_layers,
        mode="train",
    )
    encoder_seq = torch.LongTensor([[0, 1, 2], [1, 2, locseq_tokenizer.pad]])
    encoder_lengths = [3, 2]
    decoder_seq = torch.LongTensor(
        [[locseq_tokenizer.bos, 0, 1, 2], [locseq_tokenizer.bos, 1, 2, 3]]
    )
    decoder_lengths = [4, 3]
    decoder_labels = torch.LongTensor(
        [
            [0, 1, 2, locseq_tokenizer.eos],
            [1, 2, locseq_tokenizer.eos, locseq_tokenizer.pad],
        ]
    )
    mask = torch.BoolTensor([[True, True, True, True], [True, True, True, False]])

    optimizer = torch.optim.Adam(model.parameters(), lr=1e-3)

    batch = GMVSAESample(
        encoder_seq=encoder_seq,
        encoder_lengths=encoder_lengths,
        decoder_seq=decoder_seq,
        decoder_lengths=decoder_lengths,
        decoder_labels=decoder_labels,
        mask=mask,
    )

    assert isinstance(model.training_step(batch=batch, batch_idx=0).item(), float)
    assert isinstance(model.validation_step(batch=batch, batch_idx=0).item(), float)

    for _ in range(10):
        loss, _ = model.compute_loss(batch)

        optimizer.zero_grad()
        loss.backward()
        optimizer.step()

    with torch.inference_mode():
        model.eval()

        for c_idx in range(mem_num):
            init_state = model.init_decoder_state_for_inference(
                batch_size=batch_size, c_idx=c_idx
            )
            assert init_state.shape == (batch_size, num_hiddens)

            batch_likelihood = model.decode(
                init_state, decoder_seq, decoder_lengths, decoder_labels, mask
            )
            assert batch_likelihood.shape == (batch_size,)

        scores = model.abnormal_detect(
            decoder_seq, decoder_lengths, decoder_labels, mask
        )
        assert scores.shape == (batch_size,)


def _save_pretrain_artifacts(model: GMVSAE, tmp_path, mem_num: int, hidden_size: int):
    """把一个模型包装成 pretrain 产物：可解析命名的 ckpt + KMeans mu_c 的 npy。"""
    ckpt_dir = tmp_path / "checkpoints"
    ckpt_dir.mkdir()
    torch.save(
        {"state_dict": model.state_dict()},
        ckpt_dir / "model-epoch=000-val_loss=1.000000.ckpt",
    )
    mu_c_path = tmp_path / "pretrained_init_mu_c.npy"
    np.save(mu_c_path, np.full(shape=(mem_num, hidden_size), fill_value=7.0))
    return str(ckpt_dir), str(mu_c_path)


def test_gmvsae_on_train_start_loads_pretrained_ckpt(
    locseq_tokenizer: LocSeqTokenizer, tmp_path
):
    common = dict(
        tokenizer=locseq_tokenizer,
        embedding_dim=8,
        hidden_size=16,
        mem_num=3,
        num_layers=1,
    )

    pretrain_model = GMVSAE(mode="pretrain", **common)
    with torch.no_grad():
        pretrain_model.emb.weight.fill_(0.5)
    ckpt_folder, mu_c_path = _save_pretrain_artifacts(
        pretrain_model, tmp_path, mem_num=3, hidden_size=16
    )

    model = GMVSAE(
        mode="train",
        pretrain_ckpt_folder=ckpt_folder,
        init_mu_c_pretrained_path=mu_c_path,
        **common,
    )
    # 加载前：随机初始化，不等于 pretrain 产物
    assert not torch.allclose(model.emb.weight, torch.full_like(model.emb.weight, 0.5))
    assert not torch.allclose(
        model.latent.mean_c, torch.full_like(model.latent.mean_c, 7.0)
    )

    model.on_train_start()

    # ckpt 权重与 KMeans mu_c 都被加载
    assert torch.allclose(model.emb.weight, torch.full_like(model.emb.weight, 0.5))
    assert torch.allclose(
        model.latent.mean_c, torch.full_like(model.latent.mean_c, 7.0)
    )

    # eval 模式下加载是无操作
    eval_model = GMVSAE(
        mode="eval",
        pretrain_ckpt_folder=ckpt_folder,
        init_mu_c_pretrained_path=mu_c_path,
        **common,
    )
    before = eval_model.latent.mean_c.clone()
    eval_model.on_train_start()
    assert torch.equal(before, eval_model.latent.mean_c)


def test_gmvsae_decode_uses_log_sigmoid(locseq_tokenizer: LocSeqTokenizer):
    model = GMVSAE(
        tokenizer=locseq_tokenizer,
        embedding_dim=8,
        hidden_size=16,
        mem_num=3,
        mode="eval",
    )
    model.eval()

    decoder_seq = torch.LongTensor(
        [
            [locseq_tokenizer.bos, 0, 1, 2],
            [locseq_tokenizer.bos, 1, 2, locseq_tokenizer.eos],
        ]
    )
    decoder_lengths = [4, 4]
    decoder_labels = torch.LongTensor(
        [
            [0, 1, 2, locseq_tokenizer.eos],
            [1, 2, locseq_tokenizer.eos, locseq_tokenizer.pad],
        ]
    )
    mask = torch.BoolTensor([[True, True, True, True], [True, True, True, False]])

    with torch.inference_mode():
        scores = model.abnormal_detect(
            decoder_seq, decoder_lengths, decoder_labels, mask
        )
        # log 域：每项 log_sigmoid <= 0，masked 均值必然 <= 0
        # （旧实现是 sigmoid 的均值，恒 > 0，可据此区分两种实现）
        assert (scores <= 0).all()

        # 与作者公式逐一对齐：log_sigmoid(h · w_y + b_y) 按 mask 求均值
        init_state = model.init_decoder_state_for_inference(batch_size=2, c_idx=0)
        decoder_output = model.decoder(decoder_seq, decoder_lengths, init_state)
        manual = (
            F.logsigmoid(
                (decoder_output * model.w[decoder_labels]).sum(dim=-1)
                + model.b[decoder_labels].squeeze(dim=-1)
            )
            * mask
        ).sum(dim=1) / mask.sum(dim=1)
        assert torch.allclose(
            model.decode(
                init_state, decoder_seq, decoder_lengths, decoder_labels, mask
            ),
            manual,
        )


def test_latent_space_matches_author_reference():
    num_hiddens, mem_num, batch_size = 8, 5, 2

    latent = LatentSpace(hidden_size=num_hiddens, num_layers=1, c=mem_num)

    with torch.no_grad():
        latent.mean_linear.weight.copy_(torch.eye(num_hiddens))
        latent.mean_linear.bias.zero_()
        latent.log_var_linear.weight.zero_()
        latent.log_var_linear.bias.fill_(-0.7)
        latent.mean_c.copy_(torch.arange(mem_num).unsqueeze(1) * 10.0)

    encoder_state = torch.zeros(1, batch_size, num_hiddens)
    encoder_state[0, 0] = 31.0
    encoder_state[0, 1] = 9.0
    mean_z = encoder_state[0]
    log_var_z = torch.full_like(mean_z, -0.7)

    torch.manual_seed(123)
    z, batch_gaussian_loss, batch_uniform_loss = latent(encoder_state)

    torch.manual_seed(123)
    eps = torch.normal(mean=0.0, std=1.0, size=mean_z.shape)
    z_ref = eps * torch.exp(log_var_z) + mean_z
    assert torch.allclose(z, z_ref, atol=1e-6)

    # 作者实现的参考公式（GMVSAE.py 的 att / batch_latent_loss），σ²_c 恒为 1：
    # q(c|z) = softmax(-‖z-μc‖²)，gaussian loss 的 μ 项用 mean_z 而非采样 z
    # 1e-10 同作者的 att epsilon，防止远簇 softmax 下溢为 0 后 log(0) 出 nan
    d = ((z_ref.unsqueeze(1) - latent.mean_c.unsqueeze(0)) ** 2).sum(dim=-1)
    pi_ref = torch.softmax(-d, dim=-1) + 1e-10
    per_c = (
        torch.exp(log_var_z).unsqueeze(1)
        + (mean_z.unsqueeze(1) - latent.mean_c.unsqueeze(0)) ** 2
    ).mean(dim=-1)
    gauss_ref = 0.5 * (pi_ref * per_c).sum(dim=-1) - 0.5 * (1 + log_var_z).mean(dim=-1)

    assert batch_gaussian_loss.shape == (batch_size,)
    assert torch.allclose(batch_gaussian_loss, gauss_ref, atol=1e-5)

    # 作者的 batch_cate_loss：边际熵 mean_c(mean_B(att) * log(mean_B(att)))，批级标量
    q_bar = pi_ref.mean(dim=0)
    cate_ref = (q_bar * torch.log(q_bar)).mean()
    assert batch_uniform_loss.dim() == 0
    assert torch.allclose(batch_uniform_loss, cate_ref, atol=1e-5)


def test_compute_loss_weights_uniform_loss_at_0_1(locseq_tokenizer: LocSeqTokenizer):
    model = GMVSAE(
        tokenizer=locseq_tokenizer,
        embedding_dim=3,
        hidden_size=16,
        mem_num=5,
        num_layers=2,
        mode="train",
    )
    pad = locseq_tokenizer.pad
    batch = GMVSAESample(
        encoder_seq=torch.LongTensor([[0, 1, 2], [1, 2, pad]]),
        encoder_lengths=[3, 2],
        decoder_seq=torch.LongTensor(
            [[locseq_tokenizer.bos, 0, 1, 2], [locseq_tokenizer.bos, 1, 2, 3]]
        ),
        decoder_lengths=[4, 3],
        decoder_labels=torch.LongTensor(
            [
                [0, 1, 2, locseq_tokenizer.eos],
                [1, 2, locseq_tokenizer.eos, pad],
            ]
        ),
        mask=torch.BoolTensor([[True, True, True, True], [True, True, True, False]]),
    )

    rec, gaussian, uniform = torch.tensor(2.0), torch.tensor(0.5), torch.tensor(-1.0)
    z = torch.zeros(2, 16)

    class _ConstLoss(nn.Module):
        def forward(self, *args):
            return rec

    # 固定三个分量，单独验证 TRAIN 分支的组合权重：rec + gaussian + 0.1 * uniform
    model.generate_z = lambda **kwargs: (z, gaussian, uniform)
    model.reconstruct_loss = _ConstLoss()

    loss, batch_size = model.compute_loss(batch)
    assert batch_size == 2
    assert torch.allclose(loss, torch.tensor(2.4), atol=1e-6)
