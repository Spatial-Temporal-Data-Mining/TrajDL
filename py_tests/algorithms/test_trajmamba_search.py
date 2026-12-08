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

"""TrajMamba search retrieval helpers 单测。

CPU 子集（pad_ragged_points）随默认 pytest 执行；run_search_eval 走
Trajectory_Mamba GPU kernel，标记 ``slow`` 并在测试内运行时门控。
"""

import numpy as np
import pytest
import torch
from trajdl.algorithms.trajmamba.search import pad_ragged_points


def test_pad_ragged_points():
    a = np.ones((3, 8))
    b = np.ones((5, 8)) * 2
    out = pad_ragged_points([a, b])
    assert out.shape == (2, 5, 8)
    assert (out[0, 3:] == 0).all()  # right-pad with 0
    assert (out[1] == 2).all()
    assert out.dtype == np.float64


@pytest.mark.slow
def test_run_search_eval_neg_pool_is_full_corpus(tmp_path, monkeypatch):
    from py_tests.algorithms.test_trajmamba import (
        HIGH_ORDER_BORDER,
        MODEL_KW,
        NUM_ROAD,
        SPATIAL_BORDER,
        TEMPORAL_BORDER,
    )
    from py_tests.algorithms.trajmamba_assets import require_mamba_gpu

    require_mamba_gpu()
    from trajdl.algorithms.trajmamba import Trajectory_Mamba
    from trajdl.algorithms.trajmamba import search as search_mod
    from trajdl.datasets.modules.trajmamba import TripColumnarStore

    torch.manual_seed(42)
    device = torch.device("cuda")
    model = (
        Trajectory_Mamba(
            num_road=NUM_ROAD,
            spatial_border=SPATIAL_BORDER,
            high_order_feature_border=HIGH_ORDER_BORDER,
            temporal_border=TEMPORAL_BORDER,
            device=device,
            **MODEL_KW,
        )
        .cuda()
        .eval()
    )
    # neg store: 4 trips; qrytgt npz: 2 query + 2 target, neg_indices into [0,4)
    rng = np.random.RandomState(0)
    neg_points = rng.rand(20, 8).astype(np.float32)
    neg_store = TripColumnarStore(
        points=neg_points,
        offsets=np.array([0, 5, 10, 15, 20]),
        borders={
            "spatial_border": SPATIAL_BORDER,
            "temporal_border": TEMPORAL_BORDER,
            "high_order_feature_border": HIGH_ORDER_BORDER,
        },
    )
    qrytgt = rng.rand(4, 6, 8).astype(np.float64)  # 4 arrays of len 6
    neg_indices = np.array([0, 1, 2, 3])
    np.savez(
        tmp_path / "qrytgt_negidx_2025May-2-4-50.npz",
        qrytgt=qrytgt,
        neg_indices=neg_indices,
    )

    # pin I5: spy on embed_trajectory_arrays and record the arrays of each call;
    # the second call must embed the FULL neg_store corpus (len(neg_store)
    # trips), not a targets/similar-trips view.
    calls = []
    orig_embed = search_mod.embed_trajectory_arrays

    def spy(model, arrays, device, batch_size=16):
        calls.append(list(arrays))
        return orig_embed(model, arrays, device, batch_size)

    monkeypatch.setattr(search_mod, "embed_trajectory_arrays", spy)
    metrics = search_mod.run_search_eval(
        model,
        str(tmp_path),
        neg_store,
        num_target=2,
        num_negative=4,
        same_OD_thres=50,
        device=device,
    )
    assert set(metrics) == {"acc@1", "acc@5", "mean_rank"}
    assert len(calls) == 2
    assert len(calls[0]) == len(qrytgt)  # first call: qrytgt arrays
    # second call: recorded neg array count == len(neg_store) == 4, and the
    # arrays are exactly the full-corpus trip slices of neg_store.points
    assert len(calls[1]) == len(neg_store) == 4
    for i, arr in enumerate(calls[1]):
        expected = neg_store.points[neg_store.offsets[i] : neg_store.offsets[i + 1]]
        assert np.array_equal(arr, expected)


# --- search-meta npz plain-array reader (P7: welded allow_pickle=False,
# trust gate removed; CPU-only: the model is a stub and
# embed_trajectory_arrays is monkeypatched, so no mamba/CUDA is reached and
# no skip marker is needed — the skip-policy registry is exact-match both
# ways) ---


class _StubModel:
    def eval(self):
        pass


def _neg_store(n_trips=4, trip_len=5):
    from trajdl.datasets.modules.trajmamba import TripColumnarStore

    from py_tests.algorithms.test_trajmamba import (
        HIGH_ORDER_BORDER,
        SPATIAL_BORDER,
        TEMPORAL_BORDER,
    )

    rng = np.random.RandomState(0)
    points = rng.rand(n_trips * trip_len, 8).astype(np.float32)
    return TripColumnarStore(
        points=points,
        offsets=np.arange(n_trips + 1, dtype=np.int64) * trip_len,
        borders={
            "spatial_border": SPATIAL_BORDER,
            "temporal_border": TEMPORAL_BORDER,
            "high_order_feature_border": HIGH_ORDER_BORDER,
        },
    )


def _fake_embed(record):
    def embed(model, arrays, device, batch_size=16):
        record.append(list(arrays))
        return np.random.RandomState(1).rand(len(arrays), 4)

    return embed


def _run(tmp_path, monkeypatch, npz_payload, *, num_target=2, num_negative=4, **kw):
    from trajdl.algorithms.trajmamba import search as search_mod

    if npz_payload is not None:
        np.savez(
            tmp_path / f"qrytgt_negidx_2025May-{num_target}-{num_negative}-50.npz",
            **npz_payload,
        )
    calls = []
    monkeypatch.setattr(
        search_mod, "embed_trajectory_arrays", _fake_embed(calls), raising=True
    )
    return search_mod.run_search_eval(
        _StubModel(),
        str(tmp_path),
        _neg_store(num_negative),
        num_target=num_target,
        num_negative=num_negative,
        same_OD_thres=50,
        device="cpu",
        **kw,
    )


def _object_qrytgt(n_pairs=2, trip_len=6, num_features=8):
    rng = np.random.RandomState(2)
    qrytgt = np.empty(2 * n_pairs, dtype=object)
    for i in range(2 * n_pairs):
        qrytgt[i] = rng.rand(trip_len, num_features)
    return qrytgt


def _ragged_rows(n_rows=4, base_len=5, num_features=8):
    rng = np.random.RandomState(2)
    return [rng.rand(base_len + i, num_features) for i in range(n_rows)]


def _stacked_rows(n_rows=4, trip_len=6, num_features=8):
    # equal-length encodings (the stacked plain layout)
    rng = np.random.RandomState(3)
    return [rng.rand(trip_len, num_features) for _ in range(n_rows)]


def _ragged_payload(rows):
    offsets = np.concatenate([[0], np.cumsum([r.shape[0] for r in rows])]).astype(
        np.int64
    )
    return {
        "_schema_version": np.int64(1),
        "qrytgt_flat": np.concatenate(rows),
        "qrytgt_offsets": offsets,
    }


def test_run_search_eval_accepts_stacked_payload(tmp_path, monkeypatch):
    # the regenerated plain layout (equal-length encodings): stacked numeric
    # array + the author-protocol 2-D per-query neg_indices, read flag-free
    # with allow_pickle=False, drives the metric path
    payload = {
        "qrytgt": np.stack(_stacked_rows()).astype(np.float64),
        "neg_indices": np.tile(np.arange(4, dtype=np.int64), (2, 1)),
    }
    metrics = _run(tmp_path, monkeypatch, payload)
    assert set(metrics) == {"acc@1", "acc@5", "mean_rank"}


def test_run_search_eval_accepts_ragged_payload(tmp_path, monkeypatch):
    # the regenerated plain layout (ragged encodings): flat matrix + int64
    # prefix offsets, reassembled into per-trip views in row order
    rows = _ragged_rows(4)
    payload = _ragged_payload(rows)
    payload["neg_indices"] = np.arange(4, dtype=np.int64)
    calls = []
    from trajdl.algorithms.trajmamba import search as search_mod

    monkeypatch.setattr(
        search_mod, "embed_trajectory_arrays", _fake_embed(calls), raising=True
    )
    np.savez(
        tmp_path / "qrytgt_negidx_2025May-2-4-50.npz",
        **payload,
    )
    metrics = search_mod.run_search_eval(
        _StubModel(),
        str(tmp_path),
        _neg_store(4),
        num_target=2,
        num_negative=4,
        same_OD_thres=50,
        device="cpu",
    )
    assert set(metrics) == {"acc@1", "acc@5", "mean_rank"}
    embedded = calls[0]
    assert len(embedded) == 4
    for got, expected in zip(embedded, rows):
        assert np.array_equal(got, expected)


def test_run_search_eval_refuses_legacy_object_meta(tmp_path, monkeypatch):
    # the author handback layout (object-dtype qrytgt) is never unpickled:
    # the welded allow_pickle=False read refuses and names the regeneration
    # command (no flag can open this door any more)
    payload = {
        "qrytgt": _object_qrytgt(),
        "neg_indices": np.arange(4, dtype=np.int64),
    }
    with pytest.raises(ValueError, match="allow_pickle=False"):
        _run(tmp_path, monkeypatch, payload)
    with pytest.raises(ValueError, match="preprocessing"):
        _run(tmp_path, monkeypatch, payload)


def test_run_search_eval_malformed_payload_rejected(tmp_path, monkeypatch):
    # missing member
    with pytest.raises(ValueError, match=r"missing member\(s\)"):
        _run(
            tmp_path,
            monkeypatch,
            {"qrytgt": np.stack(_stacked_rows())},
        )
    # non-integer neg_indices
    with pytest.raises(ValueError, match="neg_indices.*integer array"):
        _run(
            tmp_path,
            monkeypatch,
            {
                "qrytgt": np.stack(_stacked_rows()),
                "neg_indices": np.ones((2, 4), dtype=np.float64),
            },
        )
    # 2-D neg_indices whose first axis is not num_target
    with pytest.raises(ValueError, match="num_target = 2 rows"):
        _run(
            tmp_path,
            monkeypatch,
            {
                "qrytgt": np.stack(_stacked_rows()),
                "neg_indices": np.zeros((3, 4), dtype=np.int64),
            },
        )
    # neg_indices leaving the negative-pool trip order
    with pytest.raises(ValueError, match="leaves the \\[0, 4\\) range"):
        _run(
            tmp_path,
            monkeypatch,
            {
                "qrytgt": np.stack(_stacked_rows()),
                "neg_indices": np.array([0, 1, 2, 9], dtype=np.int64),
            },
        )
    # qrytgt length inconsistent with 2 * num_target
    with pytest.raises(ValueError, match="expected 2 \\* num_target"):
        _run(
            tmp_path,
            monkeypatch,
            {
                "qrytgt": np.stack(_stacked_rows(n_rows=6)),
                "neg_indices": np.arange(4, dtype=np.int64),
            },
            num_target=2,
        )
    # stacked qrytgt is not a 3-D numeric array
    with pytest.raises(ValueError, match="stacked"):
        _run(
            tmp_path,
            monkeypatch,
            {
                "qrytgt": np.zeros((4, 6), dtype=np.float64),
                "neg_indices": np.arange(4, dtype=np.int64),
            },
        )
    # ragged offsets do not span the flat matrix
    rows = _ragged_rows(4)
    bad = _ragged_payload(rows)
    bad["qrytgt_offsets"] = bad["qrytgt_offsets"][:-1]  # wrong length
    bad["neg_indices"] = np.arange(4, dtype=np.int64)
    with pytest.raises(ValueError, match="qrytgt_offsets"):
        _run(tmp_path, monkeypatch, bad)
    # ragged offsets not strictly increasing (zero-length trip)
    bad2 = _ragged_payload(rows)
    bad2["qrytgt_offsets"][2] = bad2["qrytgt_offsets"][1]
    bad2["neg_indices"] = np.arange(4, dtype=np.int64)
    with pytest.raises(ValueError, match="strictly increasing"):
        _run(tmp_path, monkeypatch, bad2)
    # schema marker newer than this reader understands
    newer = {
        "_schema_version": np.int64(99),
        "qrytgt": np.stack(_stacked_rows()),
        "neg_indices": np.arange(4, dtype=np.int64),
    }
    with pytest.raises(ValueError, match="schema_version 99"):
        _run(tmp_path, monkeypatch, newer)
