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

"""BLUE 数据模块 L2 数据协议单测（转换器 → FeatureStore → loader）."""

import numpy as np
import pyarrow as pa
import pytest
from trajdl import CoordinateSystem, trajdl_rust
from trajdl.datasets import TrajectoryDataset
from trajdl.datasets.modules.blue import BlueDataModule, BlueFeatureStore

PORTO_MBR = dict(min_lon=-8.69, min_lat=41.13, max_lon=-8.55, max_lat=41.19)


def _tiny_traj(i, n_pts, with_label):
    pts = [[-8.63 + 0.001 * j, 41.16 + 0.0005 * j] for j in range(n_pts)]
    ts = (1_380_000_000 + i * 1000 + np.arange(n_pts) * 15).tolist()
    t = trajdl_rust.Trajectory.from_list(
        pts, coord_system=CoordinateSystem.Wgs84, entity_id=str(100 + i)
    )
    t.ts_seq = ts
    t.start_ts = ts[0]
    return t, pts


def _build_l2_dir(tmp_path, name, n, with_labels):
    trajs, gps_expect = [], []
    for i in range(n):
        t, pts = _tiny_traj(i, 10 + 3 * i, with_labels)
        trajs.append(t)
        gps_expect.append(np.asarray(pts, dtype=np.float64))
    ds = TrajectoryDataset.init_from_seqs(trajs)
    if with_labels:
        ds = ds.with_feature_table(
            pa.table(
                {
                    "traj_id": np.arange(n, dtype=np.int64),
                    "call_type": (np.arange(n, dtype=np.int64) % 3),
                }
            )
        )
    ds.save(tmp_path / name)
    return gps_expect


@pytest.fixture()
def data_dir(tmp_path):
    _build_l2_dir(tmp_path, "traj_arrow", 6, with_labels=True)
    _build_l2_dir(tmp_path, "database_traj_arrow", 3, with_labels=False)
    for name in ("train", "eval", "test"):
        np.save(tmp_path / f"{name}_index.npy", np.arange(6, dtype=np.int64))
    return tmp_path


def test_store_row_order_and_labels(data_dir):
    dm = BlueDataModule(
        data_dir=str(data_dir),
        mbr=PORTO_MBR,
        batch_size=2,
        num_workers=0,
        cache_dir=data_dir / "cache",
    )
    store = dm._base_store()
    assert len(store) == 6
    # 行序 = L2 行序；label 来自 feature table call_type
    assert store.labels.tolist() == [0, 1, 2, 0, 1, 2]
    view = TrajectoryDataset.load(data_dir / "traj_arrow").get_view(2)
    np.testing.assert_array_equal(
        store[2]["gps"], np.asarray(view.seq, dtype=np.float64)
    )
    # 无 call_type 的库（检索三件套）label 全 -1
    sim_store = dm._similarity_loader("database_traj").dataset.store
    assert sim_store.labels.tolist() == [-1, -1, -1]


def test_pretrain_loader_shapes(data_dir):
    from trajdl.common.samples import BluePretrainSample

    dm = BlueDataModule(
        data_dir=str(data_dir),
        mbr=PORTO_MBR,
        batch_size=4,
        num_workers=0,
        cache_dir=data_dir / "cache",
    )
    batch = next(iter(dm.train_dataloader()))
    assert isinstance(batch, BluePretrainSample)
    x = batch.x
    assert x.shape[0] == 4 and x.shape[2] == 6
    assert batch.mask_y.shape == x.shape[:2]
    assert batch.time_x.shape[2] == 6

    val_batch = next(iter(dm.val_dataloader()))
    assert val_batch.traj_len_s5.tolist() == [10, 13, 16, 19]


def test_classification_loader_returns_labels(data_dir):
    dm = BlueDataModule(
        data_dir=str(data_dir),
        mbr=PORTO_MBR,
        batch_size=3,
        num_workers=0,
        with_label=True,
        cache_dir=data_dir / "cache",
    )
    data, labels = next(iter(dm.val_dataloader()))
    assert labels.tolist() == [0, 1, 2]
    assert data["x"].shape[0] == 3


def test_store_arrow_ipc_roundtrip(data_dir):
    # save → load 全字段逐位一致（Arrow IPC 落盘替换 npz）
    dm = BlueDataModule(
        data_dir=str(data_dir),
        mbr=PORTO_MBR,
        batch_size=2,
        num_workers=0,
        cache_dir=data_dir / "cache",
    )
    store = dm._base_store()
    path = data_dir / "cache" / "roundtrip.arrow"
    store.save(path)
    loaded = BlueFeatureStore.load(path)
    for name in ("gps_flat", "time_fea_flat"):
        np.testing.assert_array_equal(getattr(loaded, name), getattr(store, name))
    for name in (
        "fwd_dist",
        "bk_dist",
        "fwd_az",
        "bk_az",
        "offsets",
        "patch_len_s3",
        "traj_len_s3",
        "patch_len_s2",
        "traj_len_s2",
        "labels",
    ):
        np.testing.assert_array_equal(getattr(loaded, name), getattr(store, name))
    # 行级访问语义不变
    np.testing.assert_array_equal(loaded[2]["gps"], store[2]["gps"])
