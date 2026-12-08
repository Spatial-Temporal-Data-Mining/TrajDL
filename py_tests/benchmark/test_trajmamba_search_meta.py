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

"""Search-meta generator (P7): determinism, author protocol lock, plain layout.

The regenerated qrytgt/neg_indices asset replaces the author npz at the data
stage; these CPU tests pin what the parity story rests on:

1. determinism — the same inputs produce member-wise identical assets
   (the author's own neg draws were NOT reproducible: their np.random was
   unseeded; the port seeds numpy at the protocol-relative position);
2. protocol lock — the RNG call ORDER the bit-exactness of the sampling
   claims: random.seed(10) -> random.sample (not-self stratum) ->
   random.seed(10) -> random.sample (self stratum) -> np.random.seed(neg_seed)
   -> per-query np.random.choice(replace=False);
3. plain layout — equal-length encodings stack into one numeric member,
   ragged encodings emit qrytgt_flat + int64 prefix offsets, everything is
   loadable with allow_pickle=False;
4. self-branch gathering — the recompress path (even/odd halves through
   cal_high_order_features + gen_compressed_traj) runs end to end on a tiny
   synthetic corpus and returns (L, 8) float64 encodings;
5. no-pickle regression — the trajmamba asset face never calls
   ``np.load(..., allow_pickle=True)`` (the removed P2 trust gate must not
   sneak back in).
"""

import importlib.util
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

REPO_ROOT = Path(__file__).resolve().parents[2]
SCRIPTS_DIR = REPO_ROOT / "scripts" / "benchmark" / "trajmamba" / "scripts"


def _load_search_meta_glue():
    spec = importlib.util.spec_from_file_location(
        "trajmamba_search_meta", SCRIPTS_DIR / "search_meta.py"
    )
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def _synthetic_inputs(n_trips=12, trip_len=7, not_self=()):
    """similar_trips table + per-trip (L, 8) query/target encodings."""
    rng = np.random.RandomState(7)
    trip_ids = list(range(1, n_trips + 1))
    similar_trips = pd.DataFrame(
        {
            "query_trip_id": trip_ids,
            "target_trip_id": [
                trip_ids[i] if i not in not_self else trip_ids[(i + 1) % n_trips]
                for i in range(n_trips)
            ],
            "target_trip_index": list(range(n_trips)),
            "non_neg_indices": [
                np.array([i, (i + 1) % n_trips], dtype=np.int64) for i in range(n_trips)
            ],
        }
    )
    all_queries = [rng.rand(trip_len, 8) for _ in range(n_trips)]
    all_targets = [rng.rand(trip_len, 8) for _ in range(n_trips)]
    return similar_trips, all_queries, all_targets


def _compare_assets(path_a, path_b):
    za = np.load(path_a, allow_pickle=False)
    zb = np.load(path_b, allow_pickle=False)
    assert za.files == zb.files
    return all(np.array_equal(za[k], zb[k]) for k in za.files)


def test_generate_search_meta_is_deterministic(tmp_path):
    glue = _load_search_meta_glue()
    similar_trips, queries, targets = _synthetic_inputs()
    kwargs = dict(num_target=8, num_negative=3, same_od_thres=50)
    a = glue.generate_search_meta(
        tmp_path / "a", "chengdu", queries, targets, [], similar_trips, **kwargs
    )
    b = glue.generate_search_meta(
        tmp_path / "b", "chengdu", queries, targets, [], similar_trips, **kwargs
    )
    assert _compare_assets(a["qrytgt_negidx"], b["qrytgt_negidx"])
    assert _compare_assets(a["sim_indices"], b["sim_indices"])
    # a different neg_seed changes ONLY the negative draws (the stdlib
    # sampling keeps the author's hardcoded seed(10) and is seed-independent)
    c = glue.generate_search_meta(
        tmp_path / "c",
        "chengdu",
        queries,
        targets,
        [],
        similar_trips,
        num_target=8,
        num_negative=3,
        same_od_thres=50,
        neg_seed=11,
    )
    zc = np.load(c["qrytgt_negidx"], allow_pickle=False)
    za = np.load(a["qrytgt_negidx"], allow_pickle=False)
    assert np.array_equal(zc["qrytgt"], za["qrytgt"])
    assert not np.array_equal(zc["neg_indices"], za["neg_indices"])


def test_generator_rng_call_order_is_the_author_protocol(monkeypatch, tmp_path):
    # bit-exactness of the sampling rests on this exact seed/sample order;
    # any reorder (or dropping a re-seed) silently changes the asset
    glue = _load_search_meta_glue()
    log = []

    real_seed, real_sample = glue.random.seed, glue.random.sample
    real_npseed, real_choice = glue.np.random.seed, glue.np.random.choice

    def seed(s):
        log.append(("seed", s))
        return real_seed(s)

    def sample(pop, k):
        log.append(("sample", len(pop), k))
        return real_sample(pop, k)

    def npseed(s):
        log.append(("npseed", s))
        return real_npseed(s)

    def choice(pop, size, replace=False):
        log.append(("npchoice", int(size), replace))
        return real_choice(pop, size, replace=replace)

    monkeypatch.setattr(glue.random, "seed", seed)
    monkeypatch.setattr(glue.random, "sample", sample)
    monkeypatch.setattr(glue.np.random, "seed", npseed)
    monkeypatch.setattr(glue.np.random, "choice", choice)

    similar_trips, queries, targets = _synthetic_inputs(not_self=(2, 5))
    kwargs = dict(num_target=8, num_negative=3, same_od_thres=50)
    glue.generate_search_meta(
        tmp_path, "chengdu", queries, targets, [2, 5], similar_trips, **kwargs
    )

    kinds = [entry[0] for entry in log]
    assert kinds[:5] == ["seed", "sample", "seed", "sample", "npseed"]
    # both strata re-seed the stdlib RNG with the author's hardcoded 10
    assert log[0] == ("seed", 10) and log[2] == ("seed", 10)
    # 3:1 not-self / self split of num_target=8
    assert log[1] == ("sample", 2, 2)  # not-self stratum (exhaustive here)
    # self stratum: population is the remain list (all rows minus not-self)
    assert log[3][0] == "sample" and log[3][1] == 10 and log[3][2] == 6
    # negatives: numpy seeded once, then one without-replacement draw per query
    assert log[4] == ("npseed", 10)
    assert [entry for entry in log if entry[0] == "npchoice"] == [
        ("npchoice", 3, False)
    ] * 8


def test_plain_layout_stacked_and_ragged(tmp_path):
    glue = _load_search_meta_glue()
    similar_trips, queries, targets = _synthetic_inputs()

    # equal-length encodings -> single stacked numeric member
    out = glue.generate_search_meta(
        tmp_path / "stacked",
        "chengdu",
        queries,
        targets,
        [],
        similar_trips,
        num_target=8,
        num_negative=3,
        same_od_thres=50,
    )
    z = np.load(out["qrytgt_negidx"], allow_pickle=False)
    assert set(z.files) == {"_schema_version", "qrytgt", "neg_indices"}
    assert z["qrytgt"].ndim == 3 and z["qrytgt"].shape[0] == 2 * 8
    assert np.issubdtype(z["qrytgt"].dtype, np.number)
    assert z["neg_indices"].shape == (8, 3)

    # ragged encodings -> flat matrix + int64 prefix offsets
    ragged = [q[: 4 + i % 3] for i, q in enumerate(queries)]
    out = glue.generate_search_meta(
        tmp_path / "ragged",
        "chengdu",
        ragged,
        targets,
        [],
        similar_trips,
        num_target=8,
        num_negative=3,
        same_od_thres=50,
    )
    z = np.load(out["qrytgt_negidx"], allow_pickle=False)
    assert set(z.files) == {
        "_schema_version",
        "qrytgt_flat",
        "qrytgt_offsets",
        "neg_indices",
    }
    offsets = z["qrytgt_offsets"]
    assert offsets.dtype == np.int64 and len(offsets) == 2 * 8 + 1
    assert int(offsets[0]) == 0
    assert int(offsets[-1]) == z["qrytgt_flat"].shape[0]
    assert (np.diff(offsets) > 0).all()

    # the companion index asset is plain as well
    zs = np.load(out["sim_indices"], allow_pickle=False)
    assert {"qry_idx", "tgt_idx", "neg_idx"} <= set(zs.files)


def test_generator_clamps_target_and_negative_counts(tmp_path):
    # the author clamps num_target to len(similar)-1 and num_negative to the
    # remainder; the asset name must carry the CLAMPED values (the reader
    # reconstructs the name from the eval-side num_target/num_negative)
    glue = _load_search_meta_glue()
    similar_trips, queries, targets = _synthetic_inputs(n_trips=6)
    out = glue.generate_search_meta(
        tmp_path,
        "chengdu",
        queries,
        targets,
        [],
        similar_trips,
        num_target=1000,
        num_negative=5000,
        same_od_thres=50,
    )
    assert Path(out["qrytgt_negidx"]).name == "qrytgt_negidx_2025May-5-1-50.npz"
    z = np.load(out["qrytgt_negidx"], allow_pickle=False)
    assert z["qrytgt"].shape[0] == 2 * 5
    assert z["neg_indices"].shape == (5, 1)


def test_gather_similar_trips_self_branch(tmp_path):
    # tiny synthetic corpus: self-similar rows go through the author
    # recompress path (even/odd halves -> features -> keep-0 compression)
    glue = _load_search_meta_glue()
    base_timestamp = 1_700_000_000 - (1_700_000_000 - 1_699_900_000) % 604800

    def trip_frame(trip_id, n=6):
        lng = 104.0 + 0.001 * np.arange(n)
        lat = 30.0 + 0.001 * np.arange(n)
        return pd.DataFrame(
            {
                "trip": [trip_id] * n,
                "lng": lng,
                "lat": lat,
                "timestamp": (base_timestamp + 600 * np.arange(n)).astype(np.float64),
                "delta_t": (600.0 * np.arange(n)),
                "road": np.arange(n, dtype=np.float64) + trip_id,
                "speed": np.full(n, 10.0),
                "acc": np.zeros(n),
                "courseAngle": np.full(n, 45.0),
            }
        )

    test_trips = pd.concat([trip_frame(1), trip_frame(2)], ignore_index=True)
    similar_trips = pd.DataFrame(
        {
            "query_trip_id": [1, 2],
            "target_trip_id": [1, 2],  # self-similar both rows
            "target_trip_index": [0, 1],
            "non_neg_indices": [np.array([0, 1]), np.array([0, 1])],
        }
    )
    queries, targets, not_self = glue.gather_similar_trips(
        similar_trips, test_trips, test_trips, base_timestamp
    )
    assert not_self == []
    assert len(queries) == len(targets) == 2
    for arr in queries + targets:
        assert isinstance(arr, np.ndarray) and arr.ndim == 2 and arr.shape[1] == 8
        assert arr.dtype == np.float64 and len(arr) >= 2
    # timestamps were rebased against the Monday base (small positive values)
    assert max(float(q[:, 2].max()) for q in queries) < 86_400 * 8


def test_gather_similar_trips_rejects_order_mismatch():
    glue = _load_search_meta_glue()
    df = pd.DataFrame(
        {
            "trip": [1, 2],
            "lng": [0.0, 1.0],
            "lat": [0.0, 1.0],
            "timestamp": [0.0, 60.0],
        }
    )
    similar = pd.DataFrame({"query_trip_id": [2, 1]})
    with pytest.raises(AssertionError, match="trip order"):
        glue.gather_similar_trips(similar, df, df, 0.0)


def test_no_pickle_reads_in_trajmamba_asset_face():
    """Regression lock: the asset face never opens a pickle door again.

    AST-based (docstrings may name the retired call forms as ledger context):
    no ``np.load(..., allow_pickle=True)`` call and no
    ``trust_external_assets=`` keyword survives in any trajmamba python file
    (library + benchmark scripts).
    """
    import ast

    offenders = []
    faces = [
        REPO_ROOT / "python" / "trajdl" / "algorithms" / "trajmamba",
        REPO_ROOT / "scripts" / "benchmark" / "trajmamba",
    ]
    for face in faces:
        for py in sorted(face.rglob("*.py")):
            tree = ast.parse(py.read_text(encoding="utf-8"))
            for node in ast.walk(tree):
                if not isinstance(node, ast.Call):
                    continue
                func = node.func
                is_np_load = (
                    isinstance(func, ast.Attribute)
                    and func.attr == "load"
                    and isinstance(func.value, ast.Name)
                    and func.value.id == "np"
                )
                for kw in node.keywords:
                    if kw.arg is None:
                        continue
                    if is_np_load and kw.arg == "allow_pickle":
                        if (
                            isinstance(kw.value, ast.Constant)
                            and kw.value.value is True
                        ):
                            offenders.append(
                                f"{py.relative_to(REPO_ROOT)}:{node.lineno}: pickle load"
                            )
                    if kw.arg == "trust_external_assets":
                        offenders.append(
                            f"{py.relative_to(REPO_ROOT)}:{node.lineno}: revived trust kwarg"
                        )
    assert offenders == [], "trajmamba asset face must stay pickle-free: " + "; ".join(
        offenders
    )
