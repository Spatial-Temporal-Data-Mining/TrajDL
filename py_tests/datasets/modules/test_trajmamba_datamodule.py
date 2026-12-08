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

import numpy as np
import pytest
import torch
from trajdl.datasets.modules.trajmamba import (
    TrajMambaDataModule,
    TripColumnarStore,
    trajmamba_meta,
)


# build a tiny store fixture: 6 trips (default lengths [6,7,5,8,6,7]), 8 feature cols
def _make_store(tmp_path, lengths=(6, 7, 5, 8, 6, 7)):
    rng = np.random.RandomState(0)
    offsets = np.concatenate([[0], np.cumsum(lengths)]).astype(np.int64)
    points = rng.rand(int(offsets[-1]), 8).astype(np.float32)
    points[:, 4] = np.arange(int(offsets[-1])) % 8  # road ids
    borders = {
        "spatial_border": [[104.0, 30.0], [105.0, 31.0]],
        "temporal_border": [[0.0, 0.0], [604800.0, 3600.0]],
        "high_order_feature_border": [[0.0, -5.0, 0.0], [30.0, 5.0, 360.0]],
    }
    store = TripColumnarStore(points=points, offsets=offsets, borders=borders)
    store.save(tmp_path / "train_keep0.arrow")
    np.save(tmp_path / "road_embed.npy", rng.randn(8, 12).astype(np.float32))
    return store


def test_trajmamba_meta(tmp_path):
    _make_store(tmp_path)
    meta = trajmamba_meta(tmp_path)
    assert meta["num_road"] == 8
    assert meta["num_trips"] == 6
    assert meta["spatial_border"] == [[104.0, 30.0], [105.0, 31.0]]
    assert set(meta) == {
        "spatial_border",
        "temporal_border",
        "high_order_feature_border",
        "num_road",
        "num_trips",
    }


def test_pretrain_mode_batch_shape(tmp_path):
    _make_store(tmp_path)
    dm = TrajMambaDataModule(data_dir=str(tmp_path), mode="pretrain", batch_size=4)
    dm.setup("fit")
    points, lens = next(iter(dm.train_dataloader()))
    assert points.ndim == 3 and points.shape[2] == 8
    assert lens.shape[0] == points.shape[0]


def test_distill_union_collate_indexes_teacher_embeds(tmp_path):
    _make_store(tmp_path)
    teacher = torch.arange(6 * 256, dtype=torch.float32).reshape(6, 256)
    torch.save(teacher, tmp_path / "teacher_embeds.pt")
    dm = TrajMambaDataModule(
        data_dir=str(tmp_path),
        mode="distill",
        batch_size=6,
        teacher_embeds_path=str(tmp_path / "teacher_embeds.pt"),
    )
    dm.setup("fit")
    # force deterministic order: shuffle=False via a fixed sampler is not exposed;
    # instead assert the collate maps idxs->teacher rows correctly by calling it directly
    idxs = np.array([2, 0, 4])
    (points, lens), teacher_h = dm._union_collate(idxs)
    assert torch.equal(teacher_h, teacher[idxs])


def test_finetune_mode_dp_batch(tmp_path):
    # keep-5 (downstream) stores must contain only trips longer than pred_len:
    # batch_dp removes pred_len points and asserts remaining input length > 0
    store = _make_store(tmp_path, lengths=[6, 7, 8, 6, 7])
    store.save(tmp_path / "train_keep5.arrow")
    store.save(tmp_path / "valid_keep5.arrow")
    store.save(tmp_path / "test_keep5.arrow")
    dm = TrajMambaDataModule(
        data_dir=str(tmp_path),
        mode="finetune",
        batch_size=4,
        pred_len=5,
        pred_cols=["road"],
    )
    dm.setup("fit")
    points, lens, labels = next(iter(dm.train_dataloader()))
    assert (lens > 0).all()
    assert points.shape[2] == 8
    assert labels.shape == (points.shape[0], 1)  # road column, last point


def test_pred_cols_default_not_shared():
    # mutable-default trap pin: each default-taking instance owns its list
    dm1 = TrajMambaDataModule(data_dir="unused", mode="pretrain")
    dm2 = TrajMambaDataModule(data_dir="unused", mode="pretrain")
    assert dm1.pred_cols == ["road"]
    assert dm1.pred_cols is not dm2.pred_cols
    dm1.pred_cols.append("poi")
    assert dm2.pred_cols == ["road"]


def test_pred_cols_rejects_positional_selectors(tmp_path):
    # The pred_cols selector is
    # name-only — positional bare ints and unknown names raise at batch time
    # instead of passing through the 8-column layout silently. Asserted
    # through the public loader surface (no private-name reach-in).
    store = _make_store(tmp_path, lengths=[10, 8, 12, 6])
    for name in ("train_keep5.arrow", "valid_keep5.arrow", "test_keep5.arrow"):
        store.save(tmp_path / name)

    def _finetune_dm(pred_cols):
        return TrajMambaDataModule(
            data_dir=str(tmp_path),
            mode="finetune",
            batch_size=4,
            pred_len=2,
            pred_cols=pred_cols,
        )

    for bad in (4, np.int64(4), [4], [np.int64(4)], ["poi"]):
        dm = _finetune_dm(bad)
        dm.setup("fit")
        with pytest.raises(ValueError, match="column names"):
            next(iter(dm.train_dataloader()))
