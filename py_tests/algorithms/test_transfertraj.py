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

"""TransferTraj port 的 parity 与语义单测。

核心断言：
1. collate 与源码 df 版 PretrainPadder 逐位一致（同 RNG 流）
2. loss 的 masked 语义（UNKNOWN 位置空间/时间 MSE + PAD 位置 token CE clamp）
3. padding 行的 NaN 只污染 padding 行
4. 坐标变换与 pyproj 直接调用一致
"""

import math
import warnings

import numpy as np
import torch
from trajdl.algorithms.transfertraj import TransferTraj
from trajdl.algorithms.transfertraj.model import (
    S_COLS,
    T_COLS,
    gen_causal_mask,
    tokenize_timestamp,
)
from trajdl.algorithms.transfertraj.point_state import FEATURE_NULL, PointState
from trajdl.datasets.modules.transfertraj import (
    TransferTrajDataModule,
    TransferTrajFeatureStore,
    build_transfertraj_feature_store,
    materialize_transfertraj_sample,
    transfertraj_pretrain_collate,
)
from trajdl.utils.geo import coord_transform_GPS_UTM

# 与源码 data.py 一致的列名常量（参照实现用）
X_COL, Y_COL, X_norm_COL, Y_norm_COL = "lng", "lat", "first_lng", "first_lat"
T_COL, DT_COL = "timestamp", "delta_t"
ST_MAP = {"spatial": S_COLS, "temporal": T_COLS}


# ---------------------------------------------------------------------------
# 源码 PretrainPadder 逐字参照实现（df 载体）
# ---------------------------------------------------------------------------


class ReferencePretrainPadder:
    """锚点仓库 TransferTraj/data.py PretrainPadder 的逐字拷贝（锚点仓库不随开源分发）。"""

    def __init__(self, span_div_ratio, span_mask_ratio, feature_mask_prob):
        self.span_div_ratio = span_div_ratio
        self.span_mask_ratio = span_mask_ratio
        self.feature_mask_prob = feature_mask_prob

    def __call__(self, raw_batch):

        input_batch, output_batch, pos_batch = [], [], []
        first_point = []
        for traj in raw_batch:
            prompt = traj[[X_COL, Y_COL, T_COL, DT_COL]].to_numpy()
            _UTM = traj[[X_norm_COL, Y_norm_COL]].to_numpy()
            first_point.append(_UTM[0])
            valid_len = prompt.shape[0]

            span_div_idx = sorted(
                set(
                    np.random.choice(
                        valid_len,
                        math.ceil(valid_len * self.span_div_ratio),
                        replace=False,
                    )
                )
                | {0, valid_len}
            )
            spans_idx = np.stack([span_div_idx[:-1], span_div_idx[1:]], axis=1)
            masked_span_i = np.random.choice(
                spans_idx.shape[0],
                math.ceil(spans_idx.shape[0] * self.span_mask_ratio),
                replace=False,
            )

            input_row = np.stack([prompt, np.ones_like(prompt) * PointState.KNOWN], -1)
            output_row = np.copy(input_row)

            mask_index = []
            for i, (lo, hi) in enumerate(spans_idx):
                if i in masked_span_i:
                    mask_index = mask_index + list(range(lo, hi))
            input_row[np.ix_(mask_index, ST_MAP["spatial"], [0])] = FEATURE_NULL
            input_row[np.ix_(mask_index, ST_MAP["spatial"], [1])] = PointState.MASK
            input_row[np.ix_(mask_index, ST_MAP["temporal"], [0])] = FEATURE_NULL
            input_row[np.ix_(mask_index, ST_MAP["temporal"], [1])] = PointState.MASK
            output_row[np.ix_(mask_index, ST_MAP["spatial"], [1])] = PointState.UNKNOWN
            output_row[np.ix_(mask_index, ST_MAP["temporal"], [1])] = PointState.UNKNOWN

            prompt_mask = np.random.rand(input_row.shape[0]) < self.feature_mask_prob
            spatial_mask = np.random.rand(input_row.shape[0]) < 0.5
            temporal_mask = ~spatial_mask
            # 源码 einops repeat('L -> L F')：逐元素沿新轴复制 F 次，与
            # np.repeat(x[:, None], F, axis=1) 严格等价
            spatial_mask = np.repeat(
                (prompt_mask & spatial_mask)[:, None], input_row.shape[1], axis=1
            )
            spatial_mask[:, ST_MAP["temporal"]] = False
            temporal_mask = np.repeat(
                (prompt_mask & temporal_mask)[:, None], input_row.shape[1], axis=1
            )
            temporal_mask[:, ST_MAP["spatial"]] = False
            input_row[spatial_mask, 0] = FEATURE_NULL
            input_row[spatial_mask, 1] = PointState.MASK
            input_row[temporal_mask, 0] = FEATURE_NULL
            input_row[temporal_mask, 1] = PointState.MASK
            output_row[spatial_mask, 1] = PointState.UNKNOWN
            output_row[temporal_mask, 1] = PointState.UNKNOWN

            pos_row = np.arange(input_row.shape[0])
            input_batch.append(input_row)
            output_batch.append(output_row)
            pos_batch.append(pos_row)

        from trajdl.datasets.modules.transfertraj import pad_batch_2d, pad_batch_3d

        input_batch = torch.tensor(pad_batch_3d(input_batch)).float()
        output_batch = torch.tensor(pad_batch_3d(output_batch)).float()
        pos_batch = torch.tensor(pad_batch_2d(pos_batch)).long()
        first_point = torch.tensor(np.stack(first_point)).float()
        return input_batch, output_batch, pos_batch, first_point


def _make_samples(n_samples=4, seed=7):
    """构造 (utm, ts) 样本（绝对 UTM 坐标 + epoch 秒）。"""
    rng = np.random.RandomState(seed)
    samples = []
    for _ in range(n_samples):
        L = rng.randint(3, 12)
        utm = rng.uniform(0.0, 5000.0, size=(L, 2))
        ts = np.sort(rng.uniform(1.5e9, 1.5e9 + 7 * 86400, size=L))
        samples.append((utm, ts))
    return samples


def _materialized(samples):
    """(utm, ts) → setup 期物化形态 (prompt, first_point)（collate 的新输入契约）。"""
    from trajdl.datasets.modules.transfertraj import materialize_transfertraj_sample

    return [materialize_transfertraj_sample(utm, ts) for utm, ts in samples]


def _samples_to_dfs(samples):
    """(utm, ts) → 源码 getitem 等价的 df（相对坐标 + 绝对 ts + delta）。"""
    import pandas as pd

    dfs = []
    for utm, ts in samples:
        rel = utm - utm[0:1]
        df = pd.DataFrame(
            {
                X_COL: rel[:, 0],
                Y_COL: rel[:, 1],
                T_COL: ts,
                DT_COL: ts - ts[0],
                X_norm_COL: utm[:, 0],
                Y_norm_COL: utm[:, 1],
            }
        )
        dfs.append(df)
    return dfs


def test_collate_parity_with_reference_padder():
    samples = _make_samples()
    dfs = _samples_to_dfs(samples)
    padder = ReferencePretrainPadder(0.2, 0.4, 0.2)

    np.random.seed(123)
    ref = padder(dfs)
    np.random.seed(123)
    port = transfertraj_pretrain_collate(_materialized(samples), 0.2, 0.4, 0.2)

    for a, b in zip(
        ref, (port.input_seq, port.target_seq, port.positions, port.first_point)
    ):
        assert torch.equal(a, b)


def test_collate_first_point_is_absolute_utm():
    samples = _make_samples(n_samples=2)
    first_point = transfertraj_pretrain_collate(
        _materialized(samples), 0.2, 0.4, 0.2
    ).first_point
    for i, (utm, _) in enumerate(samples):
        assert torch.equal(first_point[i], torch.tensor(utm[0]).float())


def test_collate_mask_semantics():
    """Masked positions: input value=FEATURE_NULL, token=MASK; target token=UNKNOWN."""
    utm = np.array([[100.0, 200.0], [110.0, 210.0], [130.0, 220.0]])
    ts = np.array([1000.0, 1030.0, 1090.0])
    np.random.seed(0)
    batch = transfertraj_pretrain_collate(_materialized([(utm, ts)]), 0.2, 0.4, 0.2)
    inp, out, pos = batch.input_seq, batch.target_seq, batch.positions
    assert inp.shape == (1, 3, 4, 2) and out.shape == (1, 3, 4, 2)
    assert pos.shape == (1, 3)
    spatial_unknown = out[0, :, S_COLS[0], 1] == PointState.UNKNOWN
    assert (inp[0, spatial_unknown, S_COLS[0], 0] == FEATURE_NULL).all()
    assert (inp[0, spatial_unknown, S_COLS[0], 1] == PointState.MASK).all()
    # 未被 span mask 的时间通道保持 KNOWN + 真实值
    known = out[0, :, T_COLS[0], 1] == PointState.KNOWN
    assert torch.equal(
        inp[0, known, T_COLS[0], 0], torch.tensor(ts[known.numpy()]).float()
    )


def _tiny_model(seed=0):
    rng = np.random.RandomState(seed)
    torch.manual_seed(seed)
    return TransferTraj(
        embed_size=16,
        d_model=32,
        rafee_layer=1,
        poi_dist=100.0,
        rn_dist=100.0,
        poi_embed=rng.randn(20, 64),
        poi_coors=rng.uniform(0, 5000, (20, 2)),
        road_embed=rng.randn(10, 64),
        road_coors=rng.uniform(0, 5000, (10, 2)),
    )


def _build_batch(samples, model_device="cpu"):
    np.random.seed(42)
    return transfertraj_pretrain_collate(_materialized(samples), 0.2, 0.4, 0.2)


def test_loss_masked_semantics():
    """loss = UNKNOWN 位置 spatial/temporal MSE + PAD 位置 token CE（clamp max=4）。"""
    model = _tiny_model()
    samples = _make_samples(n_samples=3)
    batch = _build_batch(samples)

    torch.manual_seed(999)
    loss = model.loss(
        batch.input_seq, batch.target_seq, batch.positions, batch.first_point
    )

    # 同 seed 下独立前向，手工重算 masked 聚合
    torch.manual_seed(999)
    target_spatial = batch.target_seq[..., S_COLS, 0]
    target_temp_token = tokenize_timestamp(batch.target_seq[:, :, T_COLS, 0])
    target_token = batch.target_seq[..., [S_COLS[0], T_COLS[0]], 1].long()
    feature_mask = target_token != PointState.UNKNOWN
    token_mask = target_token == PointState.PAD

    _, mem_seq = model(batch.input_seq, batch.positions, batch.first_point)
    pred_spatial, pred_temporal_token, pred_token_dist, _ = model.pred(mem_seq)

    from trajdl.algorithms.transfertraj.model import masked_mean

    exp_spatial = masked_mean(
        torch.nn.functional.mse_loss(pred_spatial, target_spatial, reduction="none"),
        feature_mask[..., 0].unsqueeze(-1),
    )
    exp_temporal = masked_mean(
        torch.nn.functional.mse_loss(
            pred_temporal_token, target_temp_token, reduction="none"
        ),
        feature_mask[..., 1].unsqueeze(-1),
    )
    exp_token = masked_mean(
        torch.stack(
            [
                torch.nn.functional.cross_entropy(
                    pred_token_dist[:, :, i].reshape(-1, pred_token_dist.size(-1)),
                    torch.clamp(target_token[..., i], max=4).reshape(-1),
                    reduction="none",
                )
                for i in range(2)
            ],
            -1,
        ).view(target_token.shape[0], target_token.shape[1], 2),
        token_mask,
    )
    assert torch.allclose(loss, exp_spatial + exp_temporal + exp_token)


def test_padding_rows_do_not_poison_valid_rows():
    """padding 行输出是有限垃圾值（因果窗口内总有 key 0 可见，softmax 不至于
    全 -inf），且不污染有效行——被 loss 的 mask 语义排除。
    """
    model = _tiny_model()
    samples = _make_samples(n_samples=3)
    batch = _build_batch(samples)
    _, mem_seq = model(batch.input_seq, batch.positions, batch.first_point)
    lengths = [s[0].shape[0] for s in samples]
    for i, length in enumerate(lengths):
        valid_rows = mem_seq[i, :length]
        assert not torch.isnan(valid_rows).any()
        assert not torch.isinf(valid_rows).any()


def test_token_pred_target_clamps_pad_to_unknown():
    """token CE 的 target clamp(max=4)：PAD(5) → UNKNOWN(4)，且只在 PAD 位置计入。"""
    target_token = torch.tensor(
        [[PointState.KNOWN, PointState.PAD], [PointState.UNKNOWN, PointState.PAD]]
    )
    assert torch.clamp(target_token, max=4).max().item() == 4


def test_gen_causal_mask_and_tokenize_timestamp():
    mask = gen_causal_mask(4)
    assert mask.dtype == torch.bool
    assert mask.tolist() == [
        [False, True, True, True],
        [False, False, True, True],
        [False, False, False, True],
        [False, False, False, False],
    ]
    t = torch.tensor([[0.0, 0.0], [3661.0, 61.0], [86400.0, 86400.0]])
    tok = tokenize_timestamp(t)
    assert tok[0].tolist() == [0.0, 0.0, 0.0, 0.0]
    assert torch.allclose(
        tok[1], torch.tensor([3661 / 86400, 3661 / 3600, 61 / 60, 61 / 60])
    )
    # 86400s = 1 天整：week=1, hour=0, minute=0, d_minute=1440
    assert torch.allclose(tok[2], torch.tensor([1.0, 0.0, 0.0, 1440.0]))


def test_coord_transform_roundtrip():
    warnings.filterwarnings("ignore")
    gps = np.array([[104.065, 30.572], [104.12, 30.61], [103.98, 30.5]])
    utm = coord_transform_GPS_UTM(gps.copy(), 48)
    back = coord_transform_GPS_UTM(utm.copy(), 48, origin_coord="utm")
    assert np.allclose(back, gps, atol=1e-6)
    # 与 pyproj 直接调用一致（同 API 同路径）
    from pyproj import Proj, transform

    origin = Proj(proj="latlong", datum="WGS84")
    dest = Proj(proj="utm", zone=48, datum="WGS84")
    e, n = transform(origin, dest, gps[:, 0], gps[:, 1])
    assert np.allclose(utm[:, 0], e) and np.allclose(utm[:, 1], n)


def test_datamodule_collate_from_trajectory_dataset(tmp_path):
    """TrajectoryDataset（GPS + ts_seq）→ collate：UTM 变换 + 形状/首点语义。"""
    from trajdl import CoordinateSystem, Trajectory
    from trajdl.datasets import TrajectoryDataset

    gps = np.array(
        [
            [104.065, 30.572],
            [104.07, 30.58],
            [104.08, 30.59],
            [104.09, 30.60],
        ]
    )
    ts = [1000, 1030, 1090, 1200]
    traj = Trajectory.from_numpy(gps, CoordinateSystem.Wgs84, entity_id="d1")
    traj.start_ts = ts[0]
    traj.ts_seq = ts
    ds = TrajectoryDataset.init_from_seqs([traj])

    dm = TransferTrajDataModule(utm_zone=48)
    batch = dm.collate_function(ds)
    inp, out, fp = batch.input_seq, batch.target_seq, batch.first_point

    expected_utm = coord_transform_GPS_UTM(gps.copy(), 48)
    assert torch.allclose(fp[0], torch.tensor(expected_utm[0]).float())
    # 输入空间通道 = 相对首点 UTM（未 mask 的位置）
    rel = expected_utm - expected_utm[0:1]
    spatial_known = out[0, :, S_COLS[0], 1] == PointState.KNOWN
    if spatial_known.any():
        assert torch.allclose(
            inp[0, spatial_known, S_COLS[0], 0],
            torch.tensor(rel[spatial_known.numpy(), 0]).float(),
        )
        assert torch.allclose(
            inp[0, spatial_known, S_COLS[0], 1],
            torch.tensor(rel[spatial_known.numpy(), 1]).float(),
        )


def test_datamodule_materialized_loader_matches_collate(tmp_path):
    """setup 期 UTM 物化后，loader 批输出与 collate_function（逐批 pyproj）逐位一致."""
    from trajdl import CoordinateSystem, Trajectory
    from trajdl.datasets import TrajectoryDataset

    rng = np.random.default_rng(7)
    trajs = []
    for i in range(5):
        gps = np.stack(
            [104.0 + rng.normal(size=6) * 0.01, 30.5 + rng.normal(size=6) * 0.01],
            axis=1,
        )
        ts = (1_500_000_000 + i * 10_000 + np.arange(6) * 30).tolist()
        traj = Trajectory.from_numpy(gps, CoordinateSystem.Wgs84, entity_id=str(i))
        traj.start_ts = ts[0]
        traj.ts_seq = ts
        trajs.append(traj)

    train_dir = tmp_path / "train_ds"
    val_dir = tmp_path / "val_ds"
    TrajectoryDataset.init_from_seqs(trajs).save(train_dir)
    TrajectoryDataset.init_from_seqs(trajs).save(val_dir)

    dm = TransferTrajDataModule(
        train_ds_path=str(train_dir),
        val_ds_path=str(val_dir),
        train_batch_size=2,
        val_batch_size=3,
        num_cpus=0,
    )
    dm.setup("fit")

    np.random.seed(123)
    b_loader = next(iter(dm.val_dataloader()))

    np.random.seed(123)
    b_ref = dm.collate_function(dm.val_ds.__getitems__([0, 1, 2]))

    assert torch.equal(b_loader.input_seq, b_ref.input_seq)
    assert torch.equal(b_loader.target_seq, b_ref.target_seq)
    assert torch.equal(b_loader.positions, b_ref.positions)
    assert torch.equal(b_loader.first_point, b_ref.first_point)


def test_state_dict_contains_embedding_buffers(tmp_path):
    model = _tiny_model()
    sd = model.state_dict()
    assert "poi_embed_mat" in sd and "road_embed_mat" in sd
    assert "poi_coors" in sd and "road_coors" in sd

    model2 = _tiny_model(seed=1)
    model2.load_state_dict(sd)
    samples = _make_samples(n_samples=2)
    batch = _build_batch(samples)
    torch.manual_seed(3)
    l1 = model.loss(
        batch.input_seq, batch.target_seq, batch.positions, batch.first_point
    )
    torch.manual_seed(3)
    l2 = model2.loss(
        batch.input_seq, batch.target_seq, batch.positions, batch.first_point
    )
    assert torch.allclose(l1, l2)


def test_point_state_single_source_shapes_and_values():
    """C8 regression anchor: the PointState member values equal the historical
    model.py literals, and every state-space-derived ckpt shape is derived from
    the enum (embedding rows = len(PointState), prediction-head width =
    PointState.PAD).
    """
    from trajdl.algorithms.transfertraj import model as transfertraj_model
    from trajdl.algorithms.transfertraj.point_state import (
        FEATURE_NULL,
        POSITION_PAD,
        PointState,
    )

    # The pre-C8 model.py literals are the numeric zero-change anchor.
    assert [int(member) for member in PointState] == [0, 1, 2, 3, 4, 5]
    assert PointState.KNOWN == 0
    assert PointState.MASK == 1
    assert PointState.START == 2
    assert PointState.END == 3
    assert PointState.UNKNOWN == 4
    assert PointState.PAD == 5
    # Distinct names, deliberate alias-by-value (Q6).
    assert FEATURE_NULL == 0
    assert POSITION_PAD == 0

    # The old constants are deleted with no aliases kept behind (Q7).
    for old_name in (
        "FEATURE_PAD",
        "KNOWN_TOKEN",
        "MASK_TOKEN",
        "START_TOKEN",
        "END_TOKEN",
        "UNKNOWN_TOKEN",
        "PAD_TOKEN",
    ):
        assert not hasattr(transfertraj_model, old_name)

    model = _tiny_model()
    embedding = model.token_embed_layer[0]
    assert embedding.num_embeddings == len(PointState)
    assert embedding.padding_idx == PointState.PAD
    # ckpt-shape relation: the token embedding table stays (6, embed_size),
    # byte-compatible with every checkpoint saved before the C8 rewire.
    assert tuple(model.state_dict()["token_embed_layer.0.weight"].shape) == (6, 16)
    for layer in model.token_pred_layers:
        assert layer.out_features == PointState.PAD == 5


def test_buffers_are_not_trainable():
    model = _tiny_model()
    param_names = {n for n, _ in model.named_parameters()}
    assert (
        not {"poi_embed_mat", "road_embed_mat", "poi_coors", "road_coors"} & param_names
    )


# ---------------------------------------------------------------------------
# matmul 优化 vs 源码 materialize 的统计等价（loss + 梯度）
# ---------------------------------------------------------------------------


class _VerbatimCalModalH(TransferTraj):
    """cal_modal_h 的 poi/road 分支换回源码 (B,T,N,D) materialize 实现，
    其余与 port 完全一致——用于证明 matmul 加权与 materialize 求和统计等价。
    """

    def cal_modal_h(self, spatial, temporal_token, token, positions, first_point):
        B = spatial.size(0)
        token_e = self.token_embed_layer(token)
        feature_e_mask = ~torch.isin(
            token, torch.tensor([PointState.KNOWN, PointState.UNKNOWN]).to(token.device)
        )
        norm_coord = spatial
        spatial_e = self.spatial_embed_layer(norm_coord)
        spatial_e += token_e[:, :, 0]

        poi_distance = (
            (
                self.poi_coors.unsqueeze(0).unsqueeze(0)
                - (spatial + first_point.unsqueeze(1)).unsqueeze(2)
            )
            ** 2
        ).sum(-1)
        poi_mask = poi_distance < self.poi_dist
        poi_selected = (
            self.poi_embed_layer(self.poi_embed_mat)
            .unsqueeze(0)
            .unsqueeze(0)
            .expand(poi_distance.shape[0], poi_distance.shape[1], -1, -1)
        )
        poi_selected = poi_selected * poi_mask.unsqueeze(-1)
        valid_counts = poi_mask.sum(-1, keepdim=True).clamp(min=1)
        poi_e = poi_selected.sum(dim=2) / valid_counts
        poi_e.masked_fill_(feature_e_mask[..., 0].unsqueeze(-1), 0)
        poi_e += token_e[:, :, 0]

        road_distance = (
            (
                self.road_coors.unsqueeze(0).unsqueeze(0)
                - (spatial + first_point.unsqueeze(1)).unsqueeze(2)
            )
            ** 2
        ).sum(-1)
        road_mask = road_distance < self.rn_dist
        road_selected = (
            self.road_embed_layer(self.road_embed_mat)
            .unsqueeze(0)
            .unsqueeze(0)
            .expand(road_distance.shape[0], road_distance.shape[1], -1, -1)
        )
        road_selected = road_selected * road_mask.unsqueeze(-1)
        valid_counts = road_mask.sum(-1, keepdim=True).clamp(min=1)
        road_e = road_selected.sum(dim=2) / valid_counts
        road_e.masked_fill_(feature_e_mask[..., 0].unsqueeze(-1), 0)
        road_e += token_e[:, :, 0]

        temporal_e = torch.cat(
            [
                module(temporal_token[..., i])
                for i, module in enumerate(self.temporal_embed_modules)
            ],
            -1,
        )
        temporal_e = self.temporal_embed_layer(temporal_e)
        temporal_e.masked_fill_(feature_e_mask[..., 1].unsqueeze(-1), 0)
        temporal_e += token_e[:, :, 1]

        modal_e = torch.stack([spatial_e, temporal_e, poi_e, road_e], 2).flatten(0, 1)
        modal_h = (
            self.modal_mixer(modal_e).view(B, -1, 4, modal_e.size(-1)).mean(axis=2)
        )
        modal_h += self.pos_encode_layer(positions)
        return modal_h, norm_coord


def _tiny_model_with_poi_hits(seed=0):
    """构造 poi/road 坐标使轨迹点附近有命中（mask 非空，等价性才有判别力）。"""
    model = _tiny_model(seed)
    rng = np.random.RandomState(seed + 1)
    model.poi_coors.copy_(
        torch.as_tensor(rng.uniform(0, 5000, (20, 2)), dtype=torch.float32)
    )
    model.road_coors.copy_(
        torch.as_tensor(rng.uniform(0, 5000, (10, 2)), dtype=torch.float32)
    )
    return model


def _clone_as_verbatim(model):
    """同权重、poi/road 分支为源码 materialize 实现的参照模型。"""
    ref = _VerbatimCalModalH(
        embed_size=16,
        d_model=32,
        rafee_layer=1,
        poi_dist=100.0,
        rn_dist=100.0,
        poi_embed=np.zeros((20, 64)),
        poi_coors=np.zeros((20, 2)),
        road_embed=np.zeros((10, 64)),
        road_coors=np.zeros((10, 2)),
    )
    ref.load_state_dict(model.state_dict())
    ref.eval()
    return ref


def test_matmul_optimization_statistical_equivalence():
    model = _tiny_model_with_poi_hits(seed=0)
    ref = _clone_as_verbatim(model)

    samples = _make_samples(n_samples=3)
    batch = _build_batch(samples)

    # 同 seed 下 SCMoE 噪声抽取一致，两侧差异只来自 matmul vs materialize
    # 的浮点累加顺序（统计等价）
    torch.manual_seed(123)
    loss = model.loss(
        batch.input_seq, batch.target_seq, batch.positions, batch.first_point
    )
    torch.manual_seed(123)
    ref_loss = ref.loss(
        batch.input_seq, batch.target_seq, batch.positions, batch.first_point
    )
    rel = float((loss - ref_loss).abs() / ref_loss.abs().clamp(min=1e-6))
    assert rel < 1e-4

    # 梯度：poi/road 投影层
    model.zero_grad()
    torch.manual_seed(21)
    model.loss(
        batch.input_seq, batch.target_seq, batch.positions, batch.first_point
    ).backward()
    ref.zero_grad()
    torch.manual_seed(21)
    ref.loss(
        batch.input_seq, batch.target_seq, batch.positions, batch.first_point
    ).backward()
    for name in ("poi_embed_layer.1.weight", "road_embed_layer.1.weight"):
        g1 = dict(model.named_parameters())[name].grad
        g2 = dict(ref.named_parameters())[name].grad
        assert (
            float((g1 - g2).abs().max() / g2.abs().max().clamp(min=1e-12)) < 1e-4
        ), name


# ---------------------------------------------------------------------------
# L3 特征库（#248）：单遍物化 + Arrow 落盘复用
# ---------------------------------------------------------------------------


def _make_traj_dataset(n_trajs=8, seed=11):
    from trajdl import CoordinateSystem, Trajectory
    from trajdl.datasets import TrajectoryDataset

    rng = np.random.default_rng(seed)
    trajs = []
    for i in range(n_trajs):
        n = int(rng.integers(1, 15))
        gps = np.stack(
            [104.0 + rng.normal(size=n) * 0.01, 30.5 + rng.normal(size=n) * 0.01],
            axis=1,
        )
        ts = (1_500_000_000 + i * 10_000 + np.arange(n) * 30).tolist()
        traj = Trajectory.from_numpy(gps, CoordinateSystem.Wgs84, entity_id=str(i))
        traj.start_ts = ts[0]
        traj.ts_seq = ts
        trajs.append(traj)
    return TrajectoryDataset.init_from_seqs(trajs)


def test_feature_store_single_pass_matches_per_traj_materialization():
    """单遍物化（一次 pyproj + 向量化四通道）与逐样本路径逐位一致."""
    ds = _make_traj_dataset()
    store = build_transfertraj_feature_store(ds, utm_zone=48)
    assert len(store) == len(ds)
    total = 0
    for i, view in enumerate(ds.iter_as_seqs()):
        utm = coord_transform_GPS_UTM(np.asarray(view.seq, dtype=np.float64), 48)
        ts = np.asarray(view.ts_seq, dtype=np.float64)
        prompt, fp = materialize_transfertraj_sample(utm, ts)
        p_i, fp_i = store[i]
        assert np.array_equal(prompt, p_i)
        assert np.array_equal(fp, fp_i)
        total += prompt.shape[0]
    assert store.prompt_flat.shape == (total, 4)


def test_feature_store_save_load_roundtrip(tmp_path):
    ds = _make_traj_dataset(seed=13)
    store = build_transfertraj_feature_store(ds, utm_zone=48)
    path = tmp_path / "train.arrow"
    store.save(path)
    loaded = TransferTrajFeatureStore.load(path)
    assert np.array_equal(loaded.prompt_flat, store.prompt_flat)
    assert np.array_equal(loaded.offsets, store.offsets)
    assert np.array_equal(loaded.first_point, store.first_point)

    # 同 seed 下落盘复用与内存 store 的 collate 输出逐位一致
    idxs = [0, 3, 5]
    np.random.seed(123)
    b_mem = transfertraj_pretrain_collate([store[i] for i in idxs], 0.2, 0.4, 0.2)
    np.random.seed(123)
    b_fs = transfertraj_pretrain_collate([loaded[i] for i in idxs], 0.2, 0.4, 0.2)
    for a, b in zip(
        (b_mem.input_seq, b_mem.target_seq, b_mem.positions, b_mem.first_point),
        (b_fs.input_seq, b_fs.target_seq, b_fs.positions, b_fs.first_point),
    ):
        assert torch.equal(a, b)


def test_feature_store_single_point_trajectory():
    """L=1 corner：相对量全 0，collate 可正常出批."""
    from trajdl import CoordinateSystem, Trajectory
    from trajdl.datasets import TrajectoryDataset

    traj1 = Trajectory.from_numpy(
        np.array([[104.06, 30.57]]), CoordinateSystem.Wgs84, entity_id="s1"
    )
    traj1.start_ts = 1_500_000_000
    traj1.ts_seq = [1_500_000_000]
    traj2 = Trajectory.from_numpy(
        np.array([[104.06, 30.57], [104.07, 30.58], [104.08, 30.59]]),
        CoordinateSystem.Wgs84,
        entity_id="s2",
    )
    traj2.start_ts = 1_500_001_000
    traj2.ts_seq = [1_500_001_000, 1_500_001_030, 1_500_001_090]
    ds = TrajectoryDataset.init_from_seqs([traj1, traj2])

    store = build_transfertraj_feature_store(ds, utm_zone=48)
    prompt, _ = store[0]
    assert prompt.shape == (1, 4)
    assert np.array_equal(prompt[0], [0.0, 0.0, 1_500_000_000.0, 0.0])

    batch = transfertraj_pretrain_collate([store[0], store[1]], 0.2, 0.4, 0.2)
    assert batch.input_seq.shape == (2, 3, 4, 2)
    assert batch.positions.shape == (2, 3)


def test_datamodule_feature_store_dir_reuse(tmp_path):
    """feature_store_dir：首次 setup 构建落盘，二次 setup 直接加载，批次逐位一致."""
    from trajdl import CoordinateSystem, Trajectory
    from trajdl.datasets import TrajectoryDataset

    rng = np.random.default_rng(7)
    trajs = []
    for i in range(5):
        gps = np.stack(
            [104.0 + rng.normal(size=6) * 0.01, 30.5 + rng.normal(size=6) * 0.01],
            axis=1,
        )
        ts = (1_500_000_000 + i * 10_000 + np.arange(6) * 30).tolist()
        traj = Trajectory.from_numpy(gps, CoordinateSystem.Wgs84, entity_id=str(i))
        traj.start_ts = ts[0]
        traj.ts_seq = ts
        trajs.append(traj)

    train_dir = tmp_path / "train_ds"
    val_dir = tmp_path / "val_ds"
    TrajectoryDataset.init_from_seqs(trajs).save(train_dir)
    TrajectoryDataset.init_from_seqs(trajs).save(val_dir)
    fs_dir = tmp_path / "fs"

    kwargs = dict(
        train_ds_path=str(train_dir),
        val_ds_path=str(val_dir),
        train_batch_size=2,
        val_batch_size=3,
        num_cpus=0,
        feature_store_dir=str(fs_dir),
    )
    dm1 = TransferTrajDataModule(**kwargs)
    dm1.setup("fit")
    assert (fs_dir / "train.arrow").exists()
    assert (fs_dir / "val.arrow").exists()

    dm2 = TransferTrajDataModule(**kwargs)
    dm2.setup("fit")

    np.random.seed(123)
    b1 = next(iter(dm1.val_dataloader()))
    np.random.seed(123)
    b2 = next(iter(dm2.val_dataloader()))
    for a, b in zip(
        (b1.input_seq, b1.target_seq, b1.positions, b1.first_point),
        (b2.input_seq, b2.target_seq, b2.positions, b2.first_point),
    ):
        assert torch.equal(a, b)
