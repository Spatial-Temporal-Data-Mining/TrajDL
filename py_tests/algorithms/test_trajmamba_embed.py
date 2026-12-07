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

"""materialize_teacher_embeddings 单测：trip-index 顺序不变量（I1）。

复用 ``trajmamba_assets`` 的真实 run kernel 形状 fixtures（tiny 形状会命中
未验证的 triton autotune 分支），标记 ``slow`` 并在测试内运行时门控。
"""

import numpy as np
import pytest
import torch
from trajdl.algorithms.trajmamba.feature_layout import NUM_FEATURES  # noqa: F401

from py_tests.algorithms.test_trajmamba import (
    HIGH_ORDER_BORDER,
    MODEL_KW,
    NUM_ROAD,
    SPATIAL_BORDER,
    TEMPORAL_BORDER,
)
from py_tests.algorithms.trajmamba_assets import (
    make_input_seq,
    make_poi,
    make_road_neighbors,
    require_mamba_gpu,
)


@pytest.mark.slow
def test_materialize_teacher_embeddings_row_order(tmp_path):
    require_mamba_gpu()
    from trajdl.algorithms.trajmamba import TrajClip
    from trajdl.algorithms.trajmamba.embed import materialize_teacher_embeddings
    from trajdl.datasets.modules.trajmamba import TripColumnarStore

    torch.manual_seed(42)
    device = torch.device("cuda")
    road_embed = np.random.RandomState(0).randn(NUM_ROAD, 12).astype(np.float32)
    poi_embed, poi_coors = make_poi()
    teacher = (
        TrajClip(
            road_embed=road_embed,
            road_neighbors=make_road_neighbors(),
            poi_embed=poi_embed,
            poi_coors=poi_coors,
            spatial_border=SPATIAL_BORDER,
            high_order_feature_border=HIGH_ORDER_BORDER,
            device=device,
            poi_max_neighbors=2,
            **MODEL_KW,
        )
        .to(device)
        .eval()
    )
    # store of 3 trips built from the fixture input seq rows
    seq = make_input_seq()  # (B=2, L=4, 8)
    points = np.concatenate([seq[0].numpy(), seq[1].numpy(), seq[0].numpy()], 0).astype(
        np.float32
    )
    offsets = np.array([0, 4, 8, 12], dtype=np.int64)
    store = TripColumnarStore(
        points=points,
        offsets=offsets,
        borders={
            "spatial_border": SPATIAL_BORDER,
            "temporal_border": TEMPORAL_BORDER,
            "high_order_feature_border": HIGH_ORDER_BORDER,
        },
    )
    embeds = materialize_teacher_embeddings(teacher, store, batch_size=2, device=device)
    assert embeds.shape == (3, MODEL_KW["d_model"])
    assert embeds.device.type == "cpu"
    # row order == trip index order: re-embed trip 2 alone, must equal embeds[2]
    single = TripColumnarStore(
        points=points[8:12], offsets=np.array([0, 4]), borders=store.borders
    )
    e2 = materialize_teacher_embeddings(teacher, single, batch_size=1, device=device)
    assert torch.allclose(embeds[2], e2[0], atol=1e-5)
