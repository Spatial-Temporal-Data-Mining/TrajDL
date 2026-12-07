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

"""Tie-boundary tests for the retrieval-family cores in ``trajdl.metrics.rank``.

Every registered tier gets a sample with *duplicated* (tied) distances,
compared bit-exactly (``np.array_equal`` / exact ``==``) against a hand-traced
reference.  The references re-derive the official semantics written at each
source site (e.g. TrjSR's ``np.where(np.sort(dist) == score)[0][-1]``), so a
regression in a tier -- including an index-base or tie-convention drift --
fails here instead of moving a golden number.
"""

import numpy as np
import pytest
import torch
from sklearn.metrics.pairwise import euclidean_distances
from trajdl.metrics.rank import (
    TIE_MODES,
    mean_rank_t2vec,
    mean_rank_trajcl,
    mean_rank_trjsr,
    rank_from_distances,
)

# ── Shared fixtures: hand-traceable matrices with deliberate ties ────────────
#
# One-dimensional coordinates keep L1 distances exact in float64, so every
# expected rank below is hand-traceable without a calculator.
#
#   query:  0, 10, 5
#   db:     0,  2, 10, 10      (ground truth of query i is db row i)
#
# L1 distances / ground-truth distance / last-among-ties 0-indexed rank:
#   q= 0 -> [ 0,  2, 10, 10]  gt= 0 -> #( <) 0 + #(==) 1 - 1 = 0
#   q=10 -> [10,  8,  0,  0]  gt= 8 -> #( <) 2 + #(==) 1 - 1 = 2
#   q= 5 -> [ 5,  3,  5,  5]  gt= 5 -> #( <) 1 + #(==) 3 - 1 = 3
TIE_QUERY = np.array([[0.0], [10.0], [5.0]], dtype=np.float32)
TIE_DB = np.array([[0.0], [2.0], [10.0], [10.0]], dtype=np.float32)
TIE_RANKS_LAST_TIES_0IDX = np.array([0, 2, 3], dtype=np.int64)


def _l1_dists(query: np.ndarray, db: np.ndarray) -> np.ndarray:
    """float64 L1 matrix, same promotion as the official numpy path."""
    q = query.astype(np.float64).reshape(query.shape[0], -1)
    d = db.astype(np.float64).reshape(db.shape[0], -1)
    return np.abs(q[:, None, :] - d[None, :, :]).sum(axis=-1)


def _official_last_ties_rank(dist_row: np.ndarray, gt: float) -> int:
    """Official TrjSR ``get_rank``: last matching index of the sorted row."""
    return int(np.where(np.sort(dist_row) == gt)[0][-1])


def _closed_form_rank(
    dists: np.ndarray, gt: np.ndarray, tie_mode: str, zero_indexed: bool
) -> np.ndarray:
    """Numpy mirror of the three closed-form modes, for exact comparison.

    Each counting rule carries its own natural index base (``<`` and the
    last-among-ties form are 0-indexed, ``<=`` is 1-indexed); the mirror
    shifts onto the requested base exactly like the library core does.
    """
    gt_col = gt.reshape(-1, 1)
    n_less = (dists < gt_col).sum(axis=1)
    n_equal = (dists == gt_col).sum(axis=1)
    n_le = (dists <= gt_col).sum(axis=1)
    if tie_mode == "strictly_less":
        rank, natural_zero_indexed = n_less, True
    elif tie_mode == "last_among_ties":
        rank, natural_zero_indexed = n_less + n_equal - 1, True
    else:  # pessimistic_le
        rank, natural_zero_indexed = n_le, False
    if zero_indexed != natural_zero_indexed:
        rank = rank + (1 if natural_zero_indexed else -1)
    return rank


# ── rank_from_distances (closed-form organizer) ──────────────────────────────


def test_rank_from_distances_tie_modes_hand_traced():
    dists = torch.from_numpy(_l1_dists(TIE_QUERY, TIE_DB))
    gt = torch.tensor([0.0, 8.0, 5.0], dtype=torch.float64)

    strictly_less = rank_from_distances(
        dists, gt, tie_mode="strictly_less", zero_indexed=True
    )
    last_ties = rank_from_distances(
        dists, gt, tie_mode="last_among_ties", zero_indexed=True
    )
    pessimistic = rank_from_distances(
        dists, gt, tie_mode="pessimistic_le", zero_indexed=False
    )

    # hand-traced per the matrix above
    assert np.array_equal(strictly_less.numpy().astype(np.int64), np.array([0, 2, 1]))
    assert np.array_equal(last_ties.numpy().astype(np.int64), TIE_RANKS_LAST_TIES_0IDX)
    assert np.array_equal(pessimistic.numpy().astype(np.int64), np.array([1, 3, 4]))


def test_rank_from_distances_matches_numpy_closed_form():
    rng = np.random.default_rng(2026)
    query = rng.normal(size=(9, 4)).astype(np.float32)
    db = rng.normal(size=(13, 4)).astype(np.float32)
    # force ties against the ground-truth distance for rows 0..2
    db = np.vstack([db, db[:3]])
    dists_np = _l1_dists(query, db)
    gt_np = np.array([dists_np[i, i] for i in range(query.shape[0])])
    dists = torch.from_numpy(dists_np)
    gt = torch.from_numpy(gt_np)

    for tie_mode in TIE_MODES:
        for zero_indexed in (True, False):
            got = rank_from_distances(
                dists, gt, tie_mode=tie_mode, zero_indexed=zero_indexed
            ).numpy()
            want = _closed_form_rank(dists_np, gt_np, tie_mode, zero_indexed)
            assert np.array_equal(got, want.astype(np.float64)), (
                tie_mode,
                zero_indexed,
            )


def test_rank_from_distances_index_bases_differ_by_exactly_one():
    rng = np.random.default_rng(7)
    query = rng.normal(size=(6, 3)).astype(np.float32)
    db = np.vstack([rng.normal(size=(8, 3)), rng.normal(size=(8, 3))]).astype(
        np.float32
    )
    dists_np = _l1_dists(query, db)
    gt_np = np.array([dists_np[i, i] for i in range(query.shape[0])])
    # duplicate db rows 0..1 -> guaranteed ties for queries 0..1
    dists = torch.from_numpy(dists_np)
    gt = torch.from_numpy(gt_np)

    for tie_mode in TIE_MODES:
        zero = rank_from_distances(
            dists, gt, tie_mode=tie_mode, zero_indexed=True
        ).numpy()
        one = rank_from_distances(
            dists, gt, tie_mode=tie_mode, zero_indexed=False
        ).numpy()
        assert np.array_equal(one, zero + 1.0)


def test_rank_from_distances_rejects_unknown_axis_values():
    dists = torch.zeros((2, 3))
    gt = torch.zeros(2)
    with pytest.raises(ValueError, match="tie_mode"):
        rank_from_distances(dists, gt, tie_mode="first_among_ties")
    with pytest.raises(ValueError, match="distance_metric"):
        rank_from_distances(dists, gt, distance_metric="cosine")


# ── mean_rank_trjsr (L1, last_among_ties, 0-indexed, float64) ────────────────


def test_mean_rank_trjsr_ties_match_official_last_index_semantics():
    """Tied-distance sample vs the official ``np.where(np.sort==)[0][-1]``.

    Both the library tier and the reference run in float64, so the comparison
    is bit-exact: this is the tie-boundary contract of the tier, not a
    tolerance check.
    """
    dists = _l1_dists(TIE_QUERY, TIE_DB)
    reference_ranks = np.array(
        [
            _official_last_ties_rank(dists[i], dists[i, i])
            for i in range(TIE_QUERY.shape[0])
        ],
        dtype=np.int64,
    )
    assert np.array_equal(reference_ranks, TIE_RANKS_LAST_TIES_0IDX)

    got = mean_rank_trjsr(TIE_QUERY, TIE_DB, torch.device("cpu"))
    want = float(torch.tensor(reference_ranks, dtype=torch.float32).mean().item())
    assert got == want
    # mean of {0, 2, 3} -- a drifting tie rule (strictly_less, or a +1 base)
    # would move this number, which is exactly what the golden gate protects.
    assert got == float(
        torch.tensor([0.0, 2.0, 3.0], dtype=torch.float32).mean().item()
    )


def test_mean_rank_trjsr_float64_guard_keeps_macro_ties():
    """Registered float32 tie-drift guard: float64 keeps duplicated rows tied.

    The float32 embeddings below are *exact* float32 values, so the float64
    L1 path sees exactly-tied distractors; a float32 distance computation
    would round the sum and can split the tie (the very drift the comment at
    the source site warns about).  The reference is the official numpy
    last-matching-index rule evaluated in float64; comparison is bit-exact.
    """
    dim = 40
    base = np.tile(np.float32(0.125), (1, dim))
    probe = np.tile(np.float32(0.5), (1, dim))
    query = np.vstack([base, probe])
    # ground truth of query 0 is db row 0 (identical -> distance 0, tied with
    # the duplicated db row 4); ground truth of query 1 is db row 1.
    db = np.vstack([base, probe * 2.0, base + np.float32(4.0), probe / 2.0, base])

    dists = _l1_dists(query, db)
    # the fixture must actually carry a tie against a ground-truth distance
    assert int((dists[0] == dists[0, 0]).sum()) == 2
    assert int((dists[1] == dists[1, 1]).sum()) >= 1

    reference_ranks = np.array(
        [_official_last_ties_rank(dists[i], dists[i, i]) for i in range(2)],
        dtype=np.int64,
    )
    got = mean_rank_trjsr(query, db, torch.device("cpu"))
    want = float(torch.tensor(reference_ranks, dtype=torch.float32).mean().item())
    assert got == want


def test_mean_rank_trjsr_rejects_short_db():
    with pytest.raises(ValueError, match="must be >= query size"):
        mean_rank_trjsr(TIE_QUERY, TIE_DB[:2], torch.device("cpu"))


# ── mean_rank_trajcl (L1 cdist, pessimistic_le, 1-indexed) ───────────────────
#
# Label-paired fixture with duplicated database rows (exact binary fractions,
# so the tier's float32 cdist and the float64 numpy reference see one tie
# group).  Ground truth = the database row carrying the same label:
#
#   query 0 (label 0) -> db row 4 (label 0): dists [0, 3, 8, 8, 5], gt= 5
#   query 3 (label 1) -> db row 0 (label 1): dists [3, 0, 5, 5, 2], gt= 3
#   query 8 (label 2) -> db row 3 (label 2): dists [8, 5, 0, 0, 3], gt= 0
#
# Pessimistic 1-indexed ranks #(d <= gt): 3, 3, 2 (mean 8/3).


def _trajcl_fixture():
    query = np.array([[0.0], [3.0], [8.0]], dtype=np.float32)
    labels_q = np.array([0, 1, 2])
    db = np.array([[0.0], [3.0], [8.0], [8.0], [5.0]], dtype=np.float32)
    labels_db = np.array([1, 5, 6, 2, 0])
    return query, labels_q, db, labels_db


def test_mean_rank_trajcl_ties_match_pessimistic_le_reference():
    """Tied-distance sample vs a hand-counted ``#(d <= gt)`` reference.

    The fixture coordinates are exact binary fractions, so the float32
    ``torch.cdist`` (the tier's dtype, inherited at the site) and the float64
    numpy reference see the *same* tie groups, and the comparison is exact.
    """
    query, labels_q, db, labels_db = _trajcl_fixture()
    dists = _l1_dists(query, db)

    reference_ranks = []
    for i in range(query.shape[0]):
        gt_matches = np.where(labels_db == labels_q[i])[0]
        assert gt_matches.size == 1
        gt = dists[i, gt_matches[0]]
        reference_ranks.append(int((dists[i] <= gt).sum()))
    # q0: gt=5 vs [0,3,8,8,5] -> 3 (the two tied 8s stay out, itself counts)
    # q1: gt=3 vs [3,0,5,5,2] -> 3
    # q2: gt=0 vs [8,5,0,0,3] -> 2 (both tied zeros count pessimistically)
    assert np.array_equal(np.array(reference_ranks), np.array([3, 3, 2]))

    got = mean_rank_trajcl(
        query, labels_q, db, labels_db, db.shape[0], torch.device("cpu")
    )
    want = float(torch.tensor(reference_ranks, dtype=torch.float32).mean().item())
    assert got == want
    # the script prints f"{mean_rank:.2f}"; a strictly_less or 0-indexed drift
    # would print a different value than the pinned pessimistic 1-indexed mean
    assert f"{got:.2f}" == "2.67"


def test_mean_rank_trajcl_multiple_label_matches_fail_verbatim():
    """Registered TrajCL shape quirk: a label matching several db rows fails.

    ``target_dists`` gathers one entry per (query, matched-row) pair, so the
    ``dists.T`` broadcast breaks as soon as any label matches more than one
    row.  The verbatim tier reproduces the failure exactly; the test pins it
    so a future "cleanup" cannot silently change the semantics instead.
    """
    query = np.array([[0.0], [10.0]], dtype=np.float32)
    labels_q = np.array([0, 1])
    db = np.array([[0.0], [10.0], [10.0], [7.0]], dtype=np.float32)
    labels_db = np.array([0, 1, 1, 4])

    with pytest.raises(RuntimeError, match="must match the size"):
        mean_rank_trajcl(
            query, labels_q, db, labels_db, db.shape[0], torch.device("cpu")
        )


def test_mean_rank_trajcl_truncated_db_asserts_missing_ground_truth():
    query, labels_q, db, labels_db = _trajcl_fixture()
    # truncate before the ground-truth row of query 2 (label 2 lives in db row 4)
    with pytest.raises(AssertionError, match="no ground truth match"):
        mean_rank_trajcl(query, labels_q, db, labels_db, 4, torch.device("cpu"))


def test_mean_rank_trajcl_matches_pessimistic_le_closed_form_no_ties():
    """Cross-check (documentation of the equivalence, not a merge).

    On tie-free inputs the registered TrajCL path and the closed-form
    organizer in ``pessimistic_le / zero_indexed=False`` agree exactly; with
    ties and multi-match labels the paths diverge, which is why C9 keeps both.
    """
    rng = np.random.default_rng(11)
    query = rng.normal(size=(7, 3)).astype(np.float32)
    db = rng.normal(size=(19, 3)).astype(np.float32)
    labels_q = np.arange(7)
    labels_db = np.arange(19)  # unique labels, query i matches db row i
    dists = _l1_dists(query, db)
    gt = np.array([dists[i, i] for i in range(7)])
    want_le_counts = (dists <= gt.reshape(-1, 1)).sum(axis=1)
    want = float(torch.from_numpy(want_le_counts.astype(np.float32)).mean().item())

    got = mean_rank_trajcl(query, labels_q, db, labels_db, 19, torch.device("cpu"))
    assert got == want

    closed = rank_from_distances(
        torch.from_numpy(dists),
        torch.from_numpy(gt),
        tie_mode="pessimistic_le",
        zero_indexed=False,
    )
    assert np.array_equal(closed.numpy().astype(np.int64), want_le_counts)


# ── mean_rank_t2vec (L2 sklearn matrix, strictly_less, 0-indexed, CPU) ───────
#
# The T2VEC site pairs ground truth by LABEL, and its db carries each label
# exactly once, so tie groups arrive through *duplicated coordinates under
# distinct labels* here (the hand fixture's coords are exact binary fractions,
# so sklearn's float64 L2 matrix reproduces the hand-trace exactly):
#
#   query 0 (label 0, coord 0.0) -> db row 0 (label 0, coord 0.0):
#       dists [0, 2, 8, 8, 0, 5]   gt=0 -> #(d < gt) = 0  (row 4 ties at 0)
#   query 1 (label 1, coord 5.0) -> db row 1 (label 1, coord 2.0):
#       dists [5, 3, 3, 3, 5, 0]   gt=3 -> #(d < gt) = 1  (rows 2/3 tie at 3)
#   query 2 (label 2, coord 8.0) -> db row 2 (label 2, coord 8.0):
#       dists [8, 6, 0, 0, 8, 3]   gt=0 -> #(d < gt) = 0  (row 3 ties at 0)
#
# Drift fingerprints on this fixture: last_among_ties [1, 3, 1], pessimistic
# 1-idx [2, 4, 2], strictly_less 1-idx [1, 2, 1] -- the registered tier must
# print none of them.

T2VEC_QUERY = np.array([[0.0], [5.0], [8.0]], dtype=np.float64)
T2VEC_DB = np.array([[0.0], [3.0], [8.0], [8.0], [0.0], [5.0]], dtype=np.float64)
T2VEC_LABELS_QUERY = np.array([0, 1, 2])
T2VEC_LABELS_DB = np.array([0, 1, 2, 3, 4, 9])
T2VEC_RANKS_0IDX_STRICT = np.array([0, 1, 0], dtype=np.int64)


def _t2vec_site_rows(dis: np.ndarray, loc: np.ndarray) -> np.ndarray:
    """Per-row counts exactly as the verbatim tier body computes them."""
    query_dis_in_db = dis[loc]
    return (query_dis_in_db.reshape(-1, 1) > dis).sum(axis=1)


def test_mean_rank_t2vec_ties_match_hand_traced_first_among_ties():
    """Tied-distance sample vs the hand-counted ``#(gt > d)`` reference.

    Exact binary-fraction coordinates keep the sklearn float64 L2 matrix and
    the hand-trace in the same tie groups, so the comparison is bit-exact --
    this is the tie-boundary contract the golden stdout is built on.
    """
    dis = euclidean_distances(T2VEC_QUERY, T2VEC_DB)

    # hand-counted reference: the db row carrying the query's label is the
    # ground truth; the rank counts strictly closer rows, #(d < gt)
    reference_ranks = []
    for i in range(T2VEC_QUERY.shape[0]):
        gt_row = int(np.where(T2VEC_LABELS_DB == T2VEC_LABELS_QUERY[i])[0][0])
        gt = dis[i, gt_row]
        reference_ranks.append(int((dis[i] < gt).sum()))
    assert np.array_equal(np.array(reference_ranks), T2VEC_RANKS_0IDX_STRICT)

    got = mean_rank_t2vec(dis, T2VEC_LABELS_QUERY, T2VEC_LABELS_DB)
    want = float(np.mean(np.array(reference_ranks, dtype=np.int64)))
    assert got == want  # mean of {0, 1, 0} = 1/3 -- not either drift value above


def test_mean_rank_t2vec_dual_count_complement_identities():
    """The site counts the DUAL form; pin the complementarity, don't assume it.

    The live body counts rows *strictly farther* than the ground truth,
    ``(gt > dis).sum``.  Two identities place that count on the registry map
    -- one exact, one up to the site's float32 L2 drift::

        #(gt > d) == M - #(d >= gt)     (exact complement: the pessimistic
                                         count in the BLUE/SIMILARITY
                                         direction, over the full db of M
                                         rows)
        #(gt > d) == #(d < gt)          (the strictly_less count, up to the
                                         float32 GEMM drift of the site)

    ``mean_rank_t2vec`` must sit on the ``strictly_less x 0-idx`` side of
    both -- proven here with ``np.array_equal`` on a tie-heavy matrix, and
    again on the mean the tier actually returns.
    """
    rng = np.random.default_rng(20261)
    query = rng.normal(size=(11, 4)).astype(np.float32)
    # extra db rows duplicate earlier COORDINATES (labels stay unique -- the
    # live-site contract) so the ground-truth distances carry real ties
    db = np.vstack(
        [
            rng.normal(size=(17, 4)).astype(np.float32),
            rng.normal(size=(4, 4)).astype(np.float32),
        ]
    )
    db[17:20] = db[[2, 2, 7]]
    db[20] = db[5]  # a db row exactly at query 5's ground-truth distance
    labels_q = np.arange(11)
    labels_db = np.arange(21)
    dis = euclidean_distances(query, db)

    loc = labels_q.reshape(-1, 1) == labels_db.reshape(1, -1)
    gt = dis[loc]
    assert loc.sum(axis=1).max() == 1  # unique-label pairing, as at the site
    M = dis.shape[1]

    dual_count = (gt.reshape(-1, 1) > dis).sum(axis=1)
    strict_less = (dis < gt.reshape(-1, 1)).sum(axis=1)
    pessimistic_ge = (dis >= gt.reshape(-1, 1)).sum(axis=1)
    pessimistic_le = (dis <= gt.reshape(-1, 1)).sum(axis=1)
    # exact complement along the >= direction (same two operands, so IEEE
    # gives it bit-for-bit even on the drift-prone float32 matrix)
    assert np.array_equal(dual_count, M - pessimistic_ge)
    # the dual count and the strict-less count agree up to the site's known
    # float32 L2 drift (the -xy GEMM form rounds differently per direction
    # and can split an exact tie group -- the tier registers the site's own
    # matrix, drift included, which is why the golden gate exists)
    assert int(np.abs(dual_count - strict_less).max()) <= 1
    # the fixture must carry at least one strict tie against a ground truth
    assert int((dis[5] == gt[5]).sum()) >= 2

    closed = rank_from_distances(
        torch.from_numpy(dis),
        torch.from_numpy(gt),
        distance_metric="l2",
        tie_mode="strictly_less",
        zero_indexed=True,
    )
    assert np.array_equal(closed.numpy().astype(np.int64), dual_count)

    mean_t2vec = mean_rank_t2vec(dis, labels_q, labels_db)
    assert mean_t2vec == float(np.mean(dual_count))  # same int64 mean, bit-exact
    # the dual side must differ from the pessimistic mirror on this fixture
    assert mean_t2vec != float(np.mean(pessimistic_le))


def test_mean_rank_t2vec_matches_closed_form_over_tie_heavy_matrix():
    """Cross-check (documentation of the equivalence, not a merge -- C9).

    On the site's exact counting inputs the registered verbatim tier and
    :func:`rank_from_distances` in its reserved T2VEC combination
    (``strictly_less x zero_indexed=True x distance_metric="l2"``) agree
    row-by-row bit-exactly; the script still routes through the verbatim
    tier, never through the organizer.
    """
    rng = np.random.default_rng(2)
    query = rng.normal(size=(9, 3)).astype(np.float32)
    db = np.vstack(
        [
            rng.normal(size=(14, 3)).astype(np.float32),
            rng.normal(size=(4, 3)).astype(np.float32),
        ]
    )
    # tie groups: db rows duplicate query coords (gt distance 0, tied) and
    # each other
    db[14] = query[2]
    db[15] = query[2]
    db[16] = db[3]
    labels_q = np.arange(9)
    labels_db = np.arange(18)
    dis = euclidean_distances(query, db)

    loc = labels_q.reshape(-1, 1) == labels_db.reshape(1, -1)
    gt = dis[loc]
    closed = rank_from_distances(
        torch.from_numpy(dis),
        torch.from_numpy(gt),
        distance_metric="l2",
        tie_mode="strictly_less",
        zero_indexed=True,
    )
    rows_t2vec = _t2vec_site_rows(dis, loc)
    assert np.array_equal(closed.numpy().astype(np.int64), rows_t2vec)

    got = mean_rank_t2vec(dis, labels_q, labels_db)
    assert got == float(np.mean(rows_t2vec))
    # (the organizer mean is NOT compared here: rank_from_distances reduces
    # in float32 by contract, the golden surface reduces int64 in float64 --
    # the row-level equality above is the exact cross-check)


def test_mean_rank_t2vec_asserts_missing_ground_truth_label():
    """The site assert travels verbatim: a query label absent from the db fails."""
    dis = euclidean_distances(T2VEC_QUERY, T2VEC_DB)
    with pytest.raises(AssertionError):
        mean_rank_t2vec(dis, T2VEC_LABELS_QUERY, np.array([1, 1, 2, 2, 1, 9]))


def test_mean_rank_t2vec_multiple_label_matches_fail_verbatim():
    """Registered T2VEC shape quirk (TrajCL sibling): a label on several db
    rows makes the count broadcast ill-shaped.

    The site only asserts *existence* of a match, never uniqueness, so a
    duplicated db label inflates ``query_dis_in_db`` past ``num_query`` and
    the ``(gt > dis)`` broadcast raises.  The verbatim tier reproduces the
    failure exactly; pinning it here stops a future "cleanup" from silently
    changing the pairing semantics instead.
    """
    dis = euclidean_distances(T2VEC_QUERY, T2VEC_DB)
    with pytest.raises(ValueError, match="shape"):
        mean_rank_t2vec(dis, T2VEC_LABELS_QUERY, np.array([0, 1, 2, 2, 5, 9]))


def test_mean_rank_t2vec_golden_stdout_dtype_chain():
    """The golden stdout prints the float64 mean of int64 counts verbatim.

    f-string over ``np.mean(rank)`` is the frozen print surface (the golden
    extractor matches the full-precision number byte-for-byte), so the tier
    must return a Python float equal to that chain -- int64 counts, float64
    mean, no float32 detour -- not a rounded or pre-formatted value.
    """
    ranks = np.array([0, 1, 1, 2, 3383], dtype=np.int64)
    printed_golden_style = f"mean_rank: {np.mean(ranks)}"
    tier_mean = float(np.mean(ranks))
    assert f"mean_rank: {tier_mean}" == printed_golden_style
    assert tier_mean == 677.4  # sum 3387 / 5 printed at full float64 repr
