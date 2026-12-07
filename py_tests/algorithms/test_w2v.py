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

"""Tests for the Lightning wrapper ``W2VTrainingFramework`` (audit H6).

Scope (compliance remediation wave-1, Task 10): the test chain of the
training-framework layer — ``validation_step`` (logged as ``val_loss``),
the pure-inference ``forward`` (vocab-table lookup), and the top-level
``trajdl.algorithms`` export. The pair-table / datamodule layer is covered
by ``py_tests/datasets/modules/test_w2v.py``; numeric parity of the HS/NS
loss math is pinned by ``py_tests/algorithms/parity``.

The vocab table vs inner-node table adjudication (Task 9) matters here:
``u_embeddings`` is the tokenizer-keyed vocab table (the inference
artifact, identical for NS and HS), while ``w_embeddings`` (HS) is the
1-based Huffman inner-node table — ``forward`` must therefore read the
``u`` table, never the ``w`` table.
"""

from types import MethodType

import lightning.pytorch as pl
import pytest
import torch
from torch.utils.data import DataLoader
from trajdl import LocSeq
from trajdl.algorithms.w2v import W2VTrainingFramework
from trajdl.datasets import LocSeqDataset
from trajdl.datasets.modules.w2v import W2VDataModule
from trajdl.tokenizers import LocSeqTokenizer

# ---------------------------------------------------------------------------
# Micro fixtures (vocab 8, embedding_dim 4, hs method)
# ---------------------------------------------------------------------------


def _micro_tokenizer() -> LocSeqTokenizer:
    # 3 business tokens + the 5 special tokens (BOS/EOS/UNK/MASK/PAD) ->
    # exactly the vocab-8 micro model of the task brief. With
    # count_start_end_token=True the BOS/EOS counts rank them among the
    # top-frequency ids, so specials are not necessarily at the tail; what
    # matters here is that id 0 stays a real business token and ``pad`` (id 7)
    # never coincides with a business row.
    seqs = [LocSeq.from_list(["a", "b", "c", "a"], entity_id="u0")]
    return LocSeqTokenizer.fit(splits=[seqs], count_start_end_token=True)


def _micro_seqs():
    return [
        LocSeq.from_list(
            ["a", "b", "c", "a"], entity_id=f"u{i}", ts_seq=[0, 60, 120, 180]
        )
        for i in range(3)
    ]


def _attach_val_dataloader(dm: W2VDataModule) -> W2VDataModule:
    # The production W2VDataModule intentionally ships a single train
    # dataloader (the pre-training protocol scores no held-out split), and
    # the base class raises MisconfigurationException for val_dataloader.
    # Validation coverage is a test-chain concern (H6), so the test attaches
    # a val view of the same pair table instead of changing the production
    # datamodule. Iteration is index-order over the flat pair rows (no
    # shuffle), i.e. the val_loss is a deterministic score of the train
    # pairs — that is fine for a logging/shape test.
    def val_dataloader(self):
        return DataLoader(
            range(len(self.pairs)),
            batch_size=self.train_batch_size,
            shuffle=False,
            collate_fn=self.pairs.batch,
            num_workers=0,
        )

    dm.val_dataloader = MethodType(val_dataloader, dm)
    return dm


@pytest.fixture()
def micro_hs(tmp_path):
    """A micro HS W2VTrainingFramework (dim 4) + its HS datamodule."""
    torch.manual_seed(0)
    tokenizer = _micro_tokenizer()
    assert len(tokenizer) == 8, f"micro vocab-8 expected, got {len(tokenizer)}"

    ds_path = tmp_path / "train_ds"
    LocSeqDataset.init_from_seqs(_micro_seqs()).save(str(ds_path))
    dm = W2VDataModule(
        tokenizer=tokenizer,
        ds_path=str(ds_path),
        method="hs",
        window_size=1,
        train_batch_size=4,
        num_cpus=0,
    )
    dm.setup("fit")
    assert len(dm.pairs) > 0
    _attach_val_dataloader(dm)

    model = W2VTrainingFramework(
        tokenizer=tokenizer, method="hs", embedding_dim=4, learning_rate=1e-2
    )
    return model, dm


def _first_batch(dm: W2VDataModule) -> dict:
    return next(iter(dm.val_dataloader()))


# ---------------------------------------------------------------------------
# validation_step: trainer.validate() logs val_loss, no train-state mutation
# ---------------------------------------------------------------------------


def test_validation_step_logs_val_loss(micro_hs, tmp_path):
    model, dm = micro_hs

    trainer = pl.Trainer(
        logger=pl.loggers.CSVLogger(tmp_path, name="logs"),
        enable_checkpointing=False,
        enable_progress_bar=False,
        num_sanity_val_steps=0,
    )
    metrics = trainer.validate(model=model, datamodule=dm)

    assert "val_loss" in trainer.callback_metrics, sorted(trainer.callback_metrics)
    val_loss = trainer.callback_metrics["val_loss"]
    assert val_loss.numel() == 1
    assert torch.isfinite(val_loss)
    assert metrics[0]["val_loss"] == pytest.approx(val_loss.item())
    # validation must not feed the train-epoch loss bookkeeping
    assert model._epoch_losses == []


def test_validation_step_matches_training_step_math(micro_hs):
    # The hs loss path is deterministic: validation_step must reuse the very
    # same forward/negative-sampling computation as training_step (no second
    # math implementation to drift).
    model, dm = micro_hs
    batch = _first_batch(dm)

    loss_val = model.validation_step(batch, batch_idx=0)
    loss_train = model.training_step(batch, batch_idx=0)

    assert torch.isfinite(loss_val)
    assert torch.allclose(loss_val, loss_train)
    # training_step records the train-epoch bookkeeping, validation_step not
    assert len(model._epoch_losses) == 1
    assert model._epoch_losses[0] == pytest.approx(loss_train.item())


# ---------------------------------------------------------------------------
# forward: pure inference on the vocab (u) table
# ---------------------------------------------------------------------------


def test_forward_returns_vocab_embeddings_shape_and_values(micro_hs):
    model, _ = micro_hs
    ids = torch.LongTensor([0, 2, 4, 1])

    out = model(ids)

    assert out.shape == (4, 4)  # (B, dim)
    assert torch.equal(out, model.model.u_embeddings.weight[ids])
    # pure inference: no autograd graph, no parameters involved in a loss
    assert not out.requires_grad


def test_forward_does_not_mutate_model_state(micro_hs):
    model, _ = micro_hs
    params_before = {n: p.detach().clone() for n, p in model.named_parameters()}
    ids = torch.LongTensor([1, 3, 0])

    model(ids)

    assert model._epoch_losses == []
    for name, param in model.named_parameters():
        assert torch.equal(param.detach(), params_before[name]), name
        assert param.grad is None


# ---------------------------------------------------------------------------
# Top-level export
# ---------------------------------------------------------------------------


def test_w2v_framework_exported():
    import trajdl.algorithms as algorithms

    assert "W2VTrainingFramework" in algorithms.__all__
    assert algorithms.W2VTrainingFramework is W2VTrainingFramework
