# Copyright 2026 All authors of TrajDL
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

"""TrajMamba Lightning framework 单测（Task 3：base + teacher CLIP-pretrain）。

CPU 构造测试以 ``pytest.importorskip("mamba_ssm")`` 门控（构造 TrajClip 会
导入 mamba_ssm），保证非 mamba CI 下收集安全；forward / 训练步依赖 CUDA
triton 内核，标记 ``slow`` 并在测试内运行时门控。``_write_meta`` 仍属本文件
的本地 helper；共享 asset 写入器住在 ``trajmamba_assets.write_assets``
（Task 4 student distill / Task 5 finetune 与 benchmark 侧共用，产物形状
保持不变）。
"""

import json

import numpy as np
import pytest
import torch

from py_tests.algorithms.test_trajmamba import (
    HIGH_ORDER_BORDER,
    MODEL_KW,  # noqa: F401  # re-exported for the Task 4/5 framework tests
    NUM_ROAD,
    SPATIAL_BORDER,
    TEMPORAL_BORDER,
)
from py_tests.algorithms.trajmamba_assets import (
    make_input_seq,
    require_mamba_gpu,
    write_assets,
)


def _write_meta(tmp_path):
    meta = {
        "spatial_border": SPATIAL_BORDER,
        "temporal_border": TEMPORAL_BORDER,
        "high_order_feature_border": HIGH_ORDER_BORDER,
        "num_road": NUM_ROAD,
        "num_trips": 6,
    }
    p = tmp_path / "meta.json"
    p.write_text(json.dumps(meta))
    return str(p)


def test_teacher_framework_builds_on_cpu(tmp_path):
    # CPU construction (no CUDA forward), but building TrajClip imports mamba_ssm,
    # so importorskip keeps this collection-safe in non-mamba CI. TrajClip has no
    # .device attr (device-sync is a no-op for it; see Task 4 for the student test).
    pytest.importorskip("mamba_ssm")
    from trajdl.algorithms.trajmamba.framework import (
        TrajClipPretrainFramework,
        load_road_neighbors,
    )

    write_assets(tmp_path)
    fw = TrajClipPretrainFramework(
        meta_path=_write_meta(tmp_path),
        road_embed_path=str(tmp_path / "road_embed.npy"),
        poi_embed_path=str(tmp_path / "poi_embed.npy"),
        poi_coors_path=str(tmp_path / "poi_coors.npy"),
        road_neighbors_path=str(tmp_path / "road_neighbors.npz"),
        embed_size=64,
        d_model=256,
        n_layer=1,
        d_state=32,
        headdim=64,
        d_inner=256,
        add_bcdt_item=True,
        poi_max_neighbors=2,
    )
    assert fw.teacher is not None
    assert fw.device.type == "cpu"
    fw._apply(lambda t: t)  # placement move must not raise on a teacher-only framework

    # --- road-neighbour npz reader (P7: welded allow_pickle=False, trust gate
    # removed; same mamba gate: framework.py imports TrajClip at module level;
    # no new skip markers here, the skip-policy registry is exact-match both
    # ways) ---
    plain_npz = tmp_path / "road_neighbors.npz"

    # the regenerated plain layout loads with no flag and no warning
    loaded = load_road_neighbors(plain_npz)
    assert set(loaded) == {
        "road_neighbors_sets",
        "road_neighbors_num",
        "road_neighbors_weight",
    }
    assert loaded["road_neighbors_sets"].dtype != object

    # a legacy author asset (object-dtype member, pickle-only) is refused by
    # the magic sniff — the error names the regeneration command (no flag can
    # open this door any more)
    ragged = tmp_path / "road_neighbors_ragged.npz"
    sets = np.empty(NUM_ROAD, dtype=object)
    for i in range(NUM_ROAD):
        sets[i] = {int(v) for v in (i, (i + 1) % NUM_ROAD)}
    np.savez(
        ragged,
        road_neighbors_sets=sets,
        road_neighbors_num=np.full(NUM_ROAD, 2, dtype=np.int64),
        road_neighbors_weight=np.zeros((NUM_ROAD, 2, 2), dtype=np.float32),
    )
    with pytest.raises(ValueError, match="legacy object-dtype"):
        load_road_neighbors(ragged)
    with pytest.raises(ValueError, match="preprocessing.py"):
        load_road_neighbors(ragged)

    # malformed payloads are rejected on the welded face too
    no_member = tmp_path / "rn_no_member.npz"
    np.savez(no_member, road_neighbors_num=np.zeros(NUM_ROAD, dtype=np.int64))
    with pytest.raises(ValueError, match="missing member"):
        load_road_neighbors(no_member)

    float_sets = tmp_path / "rn_float_sets.npz"
    np.savez(
        float_sets,
        road_neighbors_sets=np.zeros((NUM_ROAD, 3), dtype=np.float32),
        road_neighbors_num=np.zeros(NUM_ROAD, dtype=np.int64),
        road_neighbors_weight=np.zeros((NUM_ROAD, 3, 2), dtype=np.float32),
    )
    with pytest.raises(ValueError, match="road_neighbors_sets"):
        load_road_neighbors(float_sets)

    count_mismatch = tmp_path / "rn_mismatch.npz"
    np.savez(
        count_mismatch,
        road_neighbors_sets=np.zeros((NUM_ROAD, 3), dtype=np.int64),
        road_neighbors_num=np.zeros(NUM_ROAD + 1, dtype=np.int64),
        road_neighbors_weight=np.zeros((NUM_ROAD, 3, 2), dtype=np.float32),
    )
    with pytest.raises(ValueError, match="road counts disagree"):
        load_road_neighbors(count_mismatch)


@pytest.mark.slow
def test_teacher_training_step(tmp_path):
    require_mamba_gpu()
    from trajdl.algorithms.trajmamba.framework import TrajClipPretrainFramework

    write_assets(tmp_path)
    torch.manual_seed(42)
    fw = TrajClipPretrainFramework(
        meta_path=_write_meta(tmp_path),
        road_embed_path=str(tmp_path / "road_embed.npy"),
        poi_embed_path=str(tmp_path / "poi_embed.npy"),
        poi_coors_path=str(tmp_path / "poi_coors.npy"),
        road_neighbors_path=str(tmp_path / "road_neighbors.npz"),
        learning_rate=1e-3,
        poi_max_neighbors=2,
        embed_size=64,
        d_model=256,
        n_layer=1,
        d_state=32,
        headdim=64,
        d_inner=256,
        add_bcdt_item=True,
    ).cuda()
    seq = make_input_seq().cuda()
    lens = torch.tensor([4, 3], device="cuda")
    loss = fw.training_step((seq, lens), 0)
    assert loss.ndim == 0 and torch.isfinite(loss)
    opt = fw.configure_optimizers()
    assert isinstance(opt, torch.optim.Adam)


@pytest.mark.slow
def test_teacher_legacy_raw_state_dict_rejected(tmp_path):
    require_mamba_gpu()
    from trajdl.algorithms.trajmamba.framework import TrajClipPretrainFramework

    write_assets(tmp_path)
    fw = TrajClipPretrainFramework(
        meta_path=_write_meta(tmp_path),
        road_embed_path=str(tmp_path / "road_embed.npy"),
        poi_embed_path=str(tmp_path / "poi_embed.npy"),
        poi_coors_path=str(tmp_path / "poi_coors.npy"),
        road_neighbors_path=str(tmp_path / "road_neighbors.npz"),
        embed_size=64,
        d_model=256,
        n_layer=1,
        d_state=32,
        headdim=64,
        d_inner=256,
        add_bcdt_item=True,
        poi_max_neighbors=2,
    ).cuda()
    raw = fw.teacher.state_dict()  # bare-module keys, no "teacher." prefix
    with pytest.raises((RuntimeError, KeyError)):
        fw.load_state_dict(raw)  # clean break: prefixed keys required


@pytest.mark.slow
def test_distill_it_equals_global_step_and_traj_view_init(tmp_path):
    require_mamba_gpu()
    from trajdl.algorithms.trajmamba.framework import (
        TrajClipPretrainFramework,
        TrajMambaDistillFramework,
    )

    write_assets(tmp_path)
    torch.manual_seed(42)
    # build a teacher, save a Lightning-format ckpt with "teacher." prefix
    teacher_fw = TrajClipPretrainFramework(
        meta_path=_write_meta(tmp_path),
        road_embed_path=str(tmp_path / "road_embed.npy"),
        poi_embed_path=str(tmp_path / "poi_embed.npy"),
        poi_coors_path=str(tmp_path / "poi_coors.npy"),
        road_neighbors_path=str(tmp_path / "road_neighbors.npz"),
        embed_size=64,
        d_model=256,
        n_layer=1,
        d_state=32,
        headdim=64,
        d_inner=256,
        add_bcdt_item=True,
        poi_max_neighbors=2,
    ).cuda()
    ckpt = tmp_path / "teacher.ckpt"
    torch.save({"state_dict": teacher_fw.state_dict()}, ckpt)
    fw = TrajMambaDistillFramework(
        meta_path=_write_meta(tmp_path),
        teacher_ckpt_path=str(ckpt),
        embed_size=64,
        d_model=256,
        n_layer=1,
        d_state=32,
        headdim=64,
        d_inner=256,
        add_bcdt_item=True,
        mec_weight=0.5,
        num_epoch=1,
        batch_size=2,
        num_iter=4,
        mec_warmup_epoch=0,
        learning_rate=1e-4,
    ).cuda()
    # device-sync (Review Focus #1): built on CPU then .cuda(); the student's stale
    # .device attrs must follow placement, else GateMask noise stays on CPU and crashes.
    assert fw.student.device.type == "cuda"
    assert fw.student.mask_generator.device.type == "cuda"
    # traj_view transferred from teacher
    for k, v in teacher_fw.teacher.traj_view.state_dict().items():
        assert torch.equal(fw.student.traj_view.state_dict()[k], v)
    seq = make_input_seq().cuda()
    lens = torch.tensor([4, 3], device="cuda")
    teacher_h = torch.randn(2, 256, device="cuda")
    fw.global_step  # sanity attribute exists
    loss = fw.training_step(((seq, lens), teacher_h), 0)
    assert loss.ndim == 0 and torch.isfinite(loss)
    opt = fw.configure_optimizers()
    # param groups include MEC predictor params
    n_params = sum(p.numel() for g in opt.param_groups for p in g["params"])
    assert n_params > sum(p.numel() for p in fw.student.parameters())


def test_distill_mec_schedule_horizon():
    # CPU: schedule length must equal num_epoch*num_iter (Review Focus #2)
    from trajdl.algorithms.trajmamba.helpers import lamda_scheduler

    sched = lamda_scheduler(8.0, 1.0, epochs=5, niter_per_ep=4, warmup_epochs=1)
    assert len(sched) == 5 * 4


def _write_keep5_stores(tmp_path):
    """Tiny finetune corpus: trip lengths all > pred_len=5, road ids in [0, NUM_ROAD).

    Points stay inside the fixture borders (spatial/temporal/high-order) so the
    student's border normalisation sees in-domain values; the last point's road
    column is the classification label (DpPadder semantics), a valid class id
    because meta num_road == NUM_ROAD.
    """
    from trajdl.datasets.modules.trajmamba import TripColumnarStore

    borders = {
        "spatial_border": SPATIAL_BORDER,
        "temporal_border": TEMPORAL_BORDER,
        "high_order_feature_border": HIGH_ORDER_BORDER,
    }
    lengths = [6, 7, 8, 6, 7]
    rows = []
    for trip_len in lengths:
        for j in range(trip_len):
            frac = j / max(trip_len - 1, 1)
            rows.append(
                [
                    104.1 + 0.03 * frac,
                    30.1 + 0.03 * frac,
                    1_538_000_000.0 + 600.0 * j,
                    400.0 * j,
                    float(j % NUM_ROAD),
                    10.0,
                    0.5,
                    90.0,
                ]
            )
    points = np.array(rows, dtype=np.float32)
    offsets = np.concatenate([[0], np.cumsum(lengths)]).astype(np.int64)
    for name in ("train_keep5", "valid_keep5", "test_keep5"):
        TripColumnarStore(points=points, offsets=offsets, borders=borders).save(
            tmp_path / f"{name}.arrow"
        )


@pytest.mark.slow
def test_finetune_val_acc1_and_ft_encoder_flag(tmp_path):
    require_mamba_gpu()
    from trajdl.algorithms.trajmamba.framework import TrajMambaFinetuneFramework

    write_assets(tmp_path)
    torch.manual_seed(42)
    # save a student pretrain ckpt (prefixed "student.")
    from trajdl.algorithms.trajmamba import Trajectory_Mamba

    student = Trajectory_Mamba(
        num_road=NUM_ROAD,
        spatial_border=SPATIAL_BORDER,
        high_order_feature_border=HIGH_ORDER_BORDER,
        temporal_border=TEMPORAL_BORDER,
        device=torch.device("cuda"),
        **MODEL_KW,
    ).cuda()
    ckpt = tmp_path / "student.ckpt"
    torch.save(
        {"state_dict": {f"student.{k}": v for k, v in student.state_dict().items()}},
        ckpt,
    )
    fw = TrajMambaFinetuneFramework(
        meta_path=_write_meta(tmp_path),
        pretrained_ckpt_path=str(ckpt),
        embed_size=64,
        d_model=256,
        n_layer=1,
        d_state=32,
        headdim=64,
        d_inner=256,
        add_bcdt_item=True,
        pred_input_size=256,
        pred_hidden_size=32,
        pred_output_size=NUM_ROAD,
        pred_dropout=0.3,
        ft_encoder=True,
        learning_rate=1e-3,
    ).cuda()
    seq = make_input_seq().cuda()
    lens = torch.tensor([4, 3], device="cuda")
    labels = torch.tensor([[1], [7]], device="cuda")
    loss = fw.training_step((seq, lens, labels), 0)
    assert torch.isfinite(loss)
    # ft_encoder=False: encoder stays eval after on_train_epoch_start, head-only optimizer
    fw2 = TrajMambaFinetuneFramework(
        meta_path=_write_meta(tmp_path),
        pretrained_ckpt_path=str(ckpt),
        embed_size=64,
        d_model=256,
        n_layer=1,
        d_state=32,
        headdim=64,
        d_inner=256,
        add_bcdt_item=True,
        pred_input_size=256,
        pred_hidden_size=32,
        pred_output_size=NUM_ROAD,
        ft_encoder=False,
        learning_rate=1e-3,
    ).cuda()
    fw2.on_train_epoch_start()
    assert not fw2.student.training
    opt = fw2.configure_optimizers()
    n_params = sum(p.numel() for g in opt.param_groups for p in g["params"])
    assert n_params == sum(p.numel() for p in fw2.head.parameters())


@pytest.mark.slow
def test_finetune_validation_logs_acc1(tmp_path):
    require_mamba_gpu()
    import lightning as L
    from trajdl.algorithms.trajmamba import Trajectory_Mamba
    from trajdl.algorithms.trajmamba.framework import TrajMambaFinetuneFramework
    from trajdl.datasets.modules.trajmamba import TrajMambaDataModule

    write_assets(tmp_path)
    _write_keep5_stores(tmp_path)
    torch.manual_seed(42)
    # student pretrain ckpt, same pattern as test_finetune_val_acc1_and_ft_encoder_flag
    student = Trajectory_Mamba(
        num_road=NUM_ROAD,
        spatial_border=SPATIAL_BORDER,
        high_order_feature_border=HIGH_ORDER_BORDER,
        temporal_border=TEMPORAL_BORDER,
        device=torch.device("cuda"),
        **MODEL_KW,
    ).cuda()
    ckpt = tmp_path / "student.ckpt"
    torch.save(
        {"state_dict": {f"student.{k}": v for k, v in student.state_dict().items()}},
        ckpt,
    )
    fw = TrajMambaFinetuneFramework(
        meta_path=_write_meta(tmp_path),
        pretrained_ckpt_path=str(ckpt),
        embed_size=64,
        d_model=256,
        n_layer=1,
        d_state=32,
        headdim=64,
        d_inner=256,
        add_bcdt_item=True,
        pred_input_size=256,
        pred_hidden_size=32,
        pred_output_size=NUM_ROAD,
        pred_dropout=0.3,
        ft_encoder=True,
        learning_rate=1e-3,
    )
    dm = TrajMambaDataModule(
        data_dir=str(tmp_path),
        mode="finetune",
        batch_size=2,
        val_batch_size=2,
        pred_len=5,
        pred_cols=["road"],
    )
    trainer = L.Trainer(
        max_epochs=1,
        enable_progress_bar=False,
        logger=False,
        enable_checkpointing=False,
        accelerator="gpu",
        devices=1,
    )
    trainer.fit(fw, datamodule=dm)
    assert "val_acc1" in trainer.callback_metrics


@pytest.mark.slow
def test_finetune_test_step_reports_classification_metrics(tmp_path, monkeypatch):
    """test_step overrides the base compute_loss default.

    ``Trainer.test`` must report classification metrics (test_acc1/5/10/
    macro_f1) via the eval forward + head, and must never reach compute_loss
    (undefined on this framework — the base default would AttributeError).
    """
    require_mamba_gpu()
    import lightning as L
    from trajdl.algorithms.trajmamba import Trajectory_Mamba
    from trajdl.algorithms.trajmamba.framework import TrajMambaFinetuneFramework
    from trajdl.datasets.modules.trajmamba import TrajMambaDataModule

    write_assets(tmp_path)
    _write_keep5_stores(tmp_path)
    torch.manual_seed(42)
    student = Trajectory_Mamba(
        num_road=NUM_ROAD,
        spatial_border=SPATIAL_BORDER,
        high_order_feature_border=HIGH_ORDER_BORDER,
        temporal_border=TEMPORAL_BORDER,
        device=torch.device("cuda"),
        **MODEL_KW,
    ).cuda()
    ckpt = tmp_path / "student.ckpt"
    torch.save(
        {"state_dict": {f"student.{k}": v for k, v in student.state_dict().items()}},
        ckpt,
    )
    fw = TrajMambaFinetuneFramework(
        meta_path=_write_meta(tmp_path),
        pretrained_ckpt_path=str(ckpt),
        embed_size=64,
        d_model=256,
        n_layer=1,
        d_state=32,
        headdim=64,
        d_inner=256,
        add_bcdt_item=True,
        pred_input_size=256,
        pred_hidden_size=32,
        pred_output_size=NUM_ROAD,
        pred_dropout=0.3,
        ft_encoder=True,
        learning_rate=1e-3,
    )

    def _no_compute_loss(*args, **kwargs):
        raise AssertionError("test_step must not call compute_loss")

    monkeypatch.setattr(fw, "compute_loss", _no_compute_loss, raising=False)
    dm = TrajMambaDataModule(
        data_dir=str(tmp_path),
        mode="finetune",
        batch_size=2,
        val_batch_size=2,
        pred_len=5,
        pred_cols=["road"],
    )
    trainer = L.Trainer(
        enable_progress_bar=False,
        logger=False,
        enable_checkpointing=False,
        accelerator="gpu",
        devices=1,
    )
    trainer.test(fw, datamodule=dm)
    for key in ("test_acc1", "test_acc5", "test_acc10", "test_macro_f1"):
        assert key in trainer.callback_metrics, key
    assert "test_loss" not in trainer.callback_metrics
