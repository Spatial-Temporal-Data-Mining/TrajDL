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

"""Retrieval-family metric cores extracted as-is from the benchmark scripts.

Wave-6 batch-B Task 1 (design decision C9).  This module is a *registry* of
the mean-rank / hit-ratio math
that previously lived inside the per-algorithm evaluation scripts.  It is an
as-is extraction, **not** a semantic unification:

* every family function body was transplanted verbatim -- the signature and
  the import plumbing are the only allowed edits (migration discipline);
* where the families disagree (tie convention, index base, precision, score
  direction) the disagreement is promoted to a parameter axis of the generic
  closed-form organizer :func:`rank_from_distances`; the axis values are only
  ever the combinations that actually occur at the recorded source sites;
* the closed form is **never** merged with the argsort paths (C9): the
  argsort-based sites rank through ``argsort`` rather than through a comparison
  count, and those paths are kept exactly as their authors wrote them.  Bit
  identity, not algebraic elegance, is the gate here.

Line numbers of the source sites refer to the files as tracked in this
repository.

Family registry
---------------
==================================================  ==================================  ====================================================================
Core                                                Source site (file:lines)            Live tier
==================================================  ==================================  ====================================================================
:func:`rank_from_distances` (closed-form            organizer -- no live site of        documents the axis registry; its T2VEC combination
organizer)                                          its own (see the T2VEC row)         is its golden-bound live tier (next row, pinned
                                                                                        bit-identical by the tie-boundary unit tests:
                                                                                        ``strictly_less`` x ``zero_indexed=True`` x
                                                                                        ``distance_metric=l2``); no script routes here (C9)
:func:`mean_rank_t2vec`                             ``scripts/benchmark/t2vec/          ``L2 x strictly_less x 0-idx x float64-CPU`` -- the first
                                                    scripts/evaluate.py`` L44-L69       golden-bound live tier of the closed form above: the
                                                                                        site pairs ground truth by label and counts
                                                                                        ``(gt_dis > dis).sum(axis=1)`` (strictly-greater count)
:func:`mean_rank_trjsr`                             ``scripts/benchmark/trjsr/          ``L1 x last_among_ties x 0-idx x float64`` (``torch.cdist
                                                    scripts/evaluate.py`` L92-L134      p=1`` on the caller's device; float64 guards tie drift)
:func:`mean_rank_trajcl`                            ``scripts/benchmark/trajcl/         ``L1 x pessimistic_le x 1-idx`` (``torch.cdist p=1`` on the
                                                    scripts/evaluate.py`` L107-L139     caller's device; dtype of the stored embeddings, no cast)
:func:`mean_rank_scores_argsort_trajmamba`          ``scripts/benchmark/trajmamba/      argsort double-sort on score rows (higher is better), tie
                                                    scripts/train.py`` L66-L69          order = ``argsort`` stability, output +1 (1-idx), float32
:func:`top_n_accuracy`                              ``scripts/benchmark/trajmamba/      membership in ``argsort(-preds)[:, :n]``, tie order =
                                                    scripts/train.py`` L49-L51          ``argsort`` stability, denominator = ``truths.shape[0]``
:func:`search_metrics`                              ``scripts/benchmark/trajmamba/      dict assembly: acc@1 / acc@5 / mean_rank of one score matrix
                                                    scripts/train.py`` L71-L73
:func:`mr_blue`                                     ``scripts/benchmark/blue/           ``pessimistic_le x 1-idx x dot-product scores x round-5`` (the
                                                    scripts/similarity_eval.py``        call site's matrix is ``query @ [label; database].T``, higher
                                                    L28-L31                             is better; float32 as stored)
:func:`hit_ratio`                                   ``scripts/benchmark/blue/           HR@k membership of ``truth[i]`` in ``pred[i, :k]`` (descending
                                                    scripts/similarity_eval.py``        score index matrix built at the call site), ``round(hit/n, 5)``
                                                    L34-L43
==================================================  ==================================  ====================================================================

Equivalence notes between the tie modes (documented, never collapsed):

* ``last_among_ties`` (TrjSR, 0-indexed) is the *same* last-among-ties position
  as the 1-indexed ``<=`` counting of the TrajCL site, which this stack will
  register as ``pessimistic_le``::

      pessimistic_le(zero_indexed=False) == last_among_ties(zero_indexed=True) + 1

* ``strictly_less`` (the registered T2VEC tier) is the optimistic end: a
  query tied with ``m`` database rows gets ``rank = #(d < gt)``, i.e. the
  first among ties, 0-indexed.  The site counts the *dual* form -- rows
  strictly farther than the ground truth -- so over a database of ``M``
  rows the complement runs through the BLUE-side counting direction::

      #(gt > d) == M - #(d >= gt)      (exact; the pessimistic >= census)

  while the strict ``<`` reading of the same count holds up to the site's
  float32 L2 drift.  Both identities are pinned on tie-heavy matrices by
  ``py_tests/metrics/test_rank.py``, not just stated.

The TrajMamba tier ranks through double ``argsort`` instead of a comparison
count: tied rows receive some assignment inside the tie block determined by
the sort implementation, not by a documented rule.  That behaviour is kept
exactly as written (C9); it is deliberately *not* re-expressed through the
closed form above.

The evaluation-track core ``trajdl.evaluation.similarity.
SimilarityRetrievalEvaluator._compute_ranks`` deliberately does **not**
delegate here and this module does not delegate there (decision C11): the two
cores coexist by design, because routing the UniTE matrix through this code
would invalidate a frozen matrix ledger for zero numerical gain.
"""

import numpy as np
import torch

__all__ = [
    "hit_ratio",
    "mean_rank_scores_argsort_trajmamba",
    "mean_rank_t2vec",
    "mean_rank_trajcl",
    "mean_rank_trjsr",
    "mr_blue",
    "rank_from_distances",
    "search_metrics",
    "top_n_accuracy",
]

# Parameter axes.  Values are restricted to the tiers recorded at the source
# sites above; anything else would be an invented semantic (design section 2,
# anti-goal "parameter dump"), hence the explicit ValueError guards.
DISTANCE_METRICS = ("l1", "l2")
TIE_MODES = ("strictly_less", "last_among_ties", "pessimistic_le")


def rank_from_distances(
    dists: torch.Tensor,
    gt_dists: torch.Tensor,
    *,
    distance_metric: str = "l1",
    tie_mode: str = "last_among_ties",
    zero_indexed: bool = True,
) -> torch.Tensor:
    """Per-query rank of a ground-truth distance inside a distance matrix.

    This is the *organizing* closed form of the distance-based tiers: it
    exposes the axes the recorded live tiers span without merging any family
    into it (the family functions keep their own verbatim paths).  See the
    module docstring for the registry and the equivalence notes.

    Parameters
    ----------
    dists : torch.Tensor
        ``(num_query, num_db)`` distance matrix, lower is closer.
    gt_dists : torch.Tensor
        ``(num_query,)`` ground-truth distance of each query.  Broadcast
        against ``dists`` as a column vector.
    distance_metric : {"l1", "l2"}
        Metric label of the tier being expressed.  It documents (and gates)
        the axis; the comparison math itself is metric-agnostic once the
        matrix exists -- exactly as at the source sites, where the metric is
        fixed by the distance call (``torch.cdist(..., p=1)`` for TrjSR /
        TrajCL, ``sklearn.euclidean_distances`` for T2VEC).
    tie_mode : {"strictly_less", "last_among_ties", "pessimistic_le"}
        * ``strictly_less``: ``rank = #(d < gt)`` -- T2VEC tier (with
          ``zero_indexed=True``; live body registered as
          :func:`mean_rank_t2vec`, which counts the dual ``#(gt > d)``).
        * ``last_among_ties``: ``rank = #(d < gt) + #(d == gt) - 1`` -- TrjSR
          tier (with ``zero_indexed=True``).
        * ``pessimistic_le``: ``rank = #(d <= gt)`` -- TrajCL tier (with
          ``zero_indexed=False``).
    zero_indexed : bool
        Output index base.  Every counting rule above has a *natural* base --
        ``#(d < gt)`` and the last-among-ties closed form are naturally
        0-indexed, ``#(d <= gt)`` is naturally 1-indexed -- and this axis only
        shifts the result onto the requested base without changing the tie
        convention.  Each live tier keeps its own historical base: TrjSR /
        T2VEC ``True``, TrajCL ``False``.

    Returns
    -------
    torch.Tensor
        ``(num_query,)`` ranks as float tensor (mean-reduction friendly).
    """
    if distance_metric not in DISTANCE_METRICS:
        raise ValueError(
            f"distance_metric must be one of {DISTANCE_METRICS}, got {distance_metric!r}"
        )
    if tie_mode not in TIE_MODES:
        raise ValueError(f"tie_mode must be one of {TIE_MODES}, got {tie_mode!r}")

    gt = gt_dists.reshape(-1, 1)
    if tie_mode == "strictly_less":
        # naturally 0-indexed
        rank = torch.sum(dists < gt, dim=1).float()
        natural_zero_indexed = True
    elif tie_mode == "last_among_ties":
        # naturally 0-indexed
        n_strictly_less = torch.sum(dists < gt, dim=1)
        n_equal = torch.sum(dists == gt, dim=1)
        rank = (n_strictly_less + n_equal - 1).float()
        natural_zero_indexed = True
    else:  # pessimistic_le
        # #d <= gt already counts the ground truth itself, i.e. a 1-indexed
        # position (the same number as last_among_ties plus one)
        rank = torch.sum(torch.le(dists, gt), dim=1).float()
        natural_zero_indexed = False
    if zero_indexed != natural_zero_indexed:
        rank = rank + (1.0 if natural_zero_indexed else -1.0)
    return rank


def mean_rank_trjsr(
    query_vec: np.ndarray, db_vec: np.ndarray, device: torch.device
) -> float:
    """TrjSR mean-rank tier: L1, last-among-ties, 0-indexed, float64.

    Verbatim extraction of ``_compute_mean_rank`` from
    ``scripts/benchmark/trjsr/scripts/evaluate.py`` L92-L134; only the name
    and the import plumbing changed.  The
    float32 tie-drift guard comment below is part of the registered site and
    travels with the body.

    Ground truth for row ``i`` is ``db[i]`` (paired by row index in
    ``generate_eval_data.py``).  Returns the **0-indexed** rank averaged over
    queries, matching the official ``mutilprocess_test.py::get_rank``::

        score = dist[i]                       # GT distance
        rank  = np.where(np.sort(dist) == score)[0][-1]

    The closed-form equivalent (used here for GPU efficiency) is::

        rank = (count of d  < gt) + (count of d == gt) - 1
    """
    num_query = query_vec.shape[0]
    if db_vec.shape[0] < num_query:
        raise ValueError(
            f"db size ({db_vec.shape[0]}) must be >= query size ({num_query}); "
            f"ground-truth pairs require the first {num_query} db rows to match."
        )

    # Use float64 to match the official evaluation precision: the official
    # mutilprocess_test.py loads float32 embeddings into numpy and computes
    # L1 distances via np.sum(np.absolute(...)), which auto-promotes to
    # float64.  Using float32 here would introduce rounding differences in
    # the 1280-dim sum, affecting tie-breaking in rank computation.
    q = torch.from_numpy(query_vec).to(device=device, dtype=torch.float64)
    d = torch.from_numpy(db_vec).to(device=device, dtype=torch.float64)

    # (num_query, num_db) L1 distance matrix
    dists = torch.cdist(q, d, p=1.0)
    # Ground-truth distance per query: dists[i, i]
    gt_idx = torch.arange(num_query, device=device)
    gt_dists = dists[gt_idx, gt_idx].unsqueeze(1)  # (num_query, 1)

    # 0-indexed rank with last-tie semantics:
    #   rank = #{d < gt} + #{d == gt} - 1
    n_strictly_less = torch.sum(dists < gt_dists, dim=1)
    n_equal = torch.sum(dists == gt_dists, dim=1)
    rank = (n_strictly_less + n_equal - 1).float()
    return float(rank.mean().item())


def mean_rank_trajcl(
    vec_in_query: np.ndarray,
    labels_in_query: np.ndarray,
    vec_in_db: np.ndarray,
    labels_in_db: np.ndarray,
    db_size: int,
    device: torch.device,
) -> float:
    """TrajCL mean-rank tier: L1 cdist, pessimistic ``<=`` count, 1-indexed.

    Verbatim extraction of the per-``db_size`` metric block of ``main()`` from
    ``scripts/benchmark/trajcl/scripts/evaluate.py`` L107-L139.  The tier
    inherits the dtype of the stored embeddings (no
    cast at the site); its tie convention is the 1-indexed mirror of TrjSR's
    last-among-ties mode::

        pessimistic_le(zero_indexed=False) == last_among_ties(zero_indexed=True) + 1

    The caller keeps the ``f"mean_rank: {mean_rank:.2f}"`` formatting; the
    ``db_size > len(vec_in_db)`` guard stays script-side with its warning print
    (evaluation orchestration, design section 2 non-goal).
    """
    # Move vectors to device (GPU) for fast distance computation
    query_tensor = torch.from_numpy(vec_in_query).to(device)
    db_tensor = torch.from_numpy(vec_in_db).to(device)

    # Compute L1 (cityblock) distance matrix on GPU: (num_query, db_size)
    dists = torch.cdist(query_tensor, db_tensor[:db_size], p=1)

    # Find query's location in db based on exact label matching
    query_in_db_loc = labels_in_query.reshape(-1, 1) == labels_in_db[:db_size].reshape(
        1, -1
    )

    # Ensure every query has at least one match in the truncated DB
    assert query_in_db_loc.any(
        axis=1
    ).all(), f"Some queries have no ground truth match in DB (size {db_size})!"

    # Extract the distance of the matched ground truth
    query_in_db_loc_tensor = torch.from_numpy(query_in_db_loc).to(device)
    target_dists = dists[query_in_db_loc_tensor]

    # Calculate rank: count how many db items have distance <= target distance
    # Uses '<=' comparison (pessimistic ranking for ties, matches original TrajCL)
    rank = torch.sum(torch.le(dists.T, target_dists), dim=0).float()

    mean_rank = rank.mean().item()
    return mean_rank


def mean_rank_t2vec(
    dis: np.ndarray,
    labels_in_query: np.ndarray,
    labels_in_db: np.ndarray,
) -> float:
    """T2VEC mean-rank tier: label-paired L2 matrix, strictly-greater count, 0-idx.

    Verbatim extraction of the per-``db_size`` metric block of the eval loop
    from ``scripts/benchmark/t2vec/scripts/evaluate.py`` L44-L69: the label
    pairing, its completeness assert and the rank
    counting are transplanted exactly as written (the assert's diagnostic
    message is a local addition; the metric semantics remain verbatim); the
    print formatting and the file loading stayed at the script (stdout
    surface / orchestration).

    The *distance matrix itself* is not part of the tier: the live site
    builds it with ``sklearn.metrics.pairwise.euclidean_distances`` (L2 on
    CPU) and the C14 builder-check ruling keeps that construction at the
    script -- a distance utility, not metric semantics (the C5 kernel census
    in the compliance checker deliberately omits
    ``euclidean_distances``) -- exactly like BLUE's descending-score argsort
    stays at its call site.

    The count ``(gt > dis).sum(axis=1)`` is the optimistic first-among-ties
    end of the registry (``strictly_less`` on the natural 0-indexed base):
    rows at the *same* distance as the ground truth are not counted, and
    because the site compares against the full ``num_query x num_db``
    matrix, the rank spans ``[0, num_db)`` -- the query's own row included
    in the count whenever it is strictly closer.  Distances and labels are
    compared as given (no cast): the tier inherits whatever dtype the
    caller's distance call produced (float32 embeddings through sklearn at
    the live site), while the returned mean is numpy float64 over int64
    counts -- the printed golden stdout surface.

    First golden-bound live tier of the closed-form organizer:
    ``py_tests/metrics/test_rank.py`` pins ``rank_from_distances
    (tie_mode="strictly_less", zero_indexed=True, distance_metric="l2")``
    bit-identical to this body over tie-heavy matrices, while this verbatim
    path -- not the organizer -- is what the script calls (C9).
    """
    # (num_query, num_db), 看一下query在db里面的位置
    query_in_db_loc = labels_in_query.reshape(-1, 1) == labels_in_db.reshape(1, -1)

    # 这里要保证每个query一定在db里面都出现了
    assert query_in_db_loc.any(axis=1).all(), (
        f"some queries have no ground truth label in the db, offending query "
        f"rows: {np.flatnonzero(~query_in_db_loc.any(axis=1)).tolist()}"
    )

    # (num_query,), 看一下query在db里面测算的距离是多少
    query_dis_in_db = dis[query_in_db_loc]

    # (num_query,), 找当前的距离在db里面是第几小的，也就是看db里面有多少数字比当前dis小，以此得到rank
    rank = (query_dis_in_db.reshape(-1, 1) > dis).sum(axis=1)

    return float(rank.mean())


def top_n_accuracy(truths, preds, n):
    """Top-n accuracy of score rows against integer truth ids (TrajMamba tier).

    Verbatim extraction from ``scripts/benchmark/trajmamba/scripts/train.py``
    L49-L51.  Membership is tested inside
    ``np.argsort(-preds, axis=1)[:, :n]``: tied scores are ordered by the
    sort implementation itself, which is kept as-is (C9).  Denominator is
    ``truths.shape[0]`` exactly as at the site.

    Two generations of acc@k coexist on purpose (decision C10): the
    evaluation-track :func:`trajdl.metrics.loc_pred.next_loc_metrics` computes
    ``acc{n}`` with ``torch.topk`` over logits (tie order by topk internals,
    key names ``acc1``/``acc5``), while this tier reproduces the TrajMamba
    author formula (numpy argsort on scores, key style ``acc@n`` at the call
    sites).  They are never merged.
    """
    best_n = np.argsort(-preds, axis=1)[:, :n]
    return (
        float(sum(truth in best_n[i, :] for i, truth in enumerate(truths)))
        / truths.shape[0]
    )


def mean_rank_scores_argsort_trajmamba(scores, target_indices):
    """TrajMamba mean-rank tier: double ``argsort`` on score rows, +1.

    Verbatim extraction of ``mean_rank`` from
    ``scripts/benchmark/trajmamba/scripts/train.py`` L66-L69.  Higher scores
    rank better; the rank of the target column
    is its position in the descending order produced by double ``argsort``
    plus one.  Tied rows are ordered by the sort implementation, not by a
    documented counting rule, so this path stays separate from the
    closed-form organizer (C9) -- the TrajMamba golden rerun compares the
    emitted ``"metrics"`` block byte-for-byte, which is only meaningful
    while the argsort path is preserved exactly.
    """
    ranks = scores.argsort(axis=1)[:, ::-1].argsort(axis=1) + 1
    return float(
        np.mean(ranks[np.arange(len(target_indices)), target_indices.astype(int)])
    )


def search_metrics(pres, labels):
    """TrajMamba search-stage dict: acc@1 / acc@5 / mean_rank.

    Verbatim extraction from ``scripts/benchmark/trajmamba/scripts/train.py``
    L71-L73; the ``mean_rank`` identifier resolves to
    :func:`mean_rank_scores_argsort_trajmamba` after the extraction (import
    plumbing only).  The printed key order of the call site is unchanged
    because the dict literal keeps the source order.
    """
    return {
        "acc@1": top_n_accuracy(labels, pres, 1),
        "acc@5": top_n_accuracy(labels, pres, 5),
        "mean_rank": mean_rank_scores_argsort_trajmamba(pres, labels),
    }


def mr_blue(dists: np.ndarray) -> float:
    """BLUE retrieval mean-rank tier: pessimistic ``>=`` count over score rows.

    Verbatim extraction of ``mr`` from
    ``scripts/benchmark/blue/scripts/similarity_eval.py`` L28-L31.  The call
    site feeds *dot-product similarities* (higher is
    better), so ``np.greater_equal(dists.T, np.diag(dists))`` counts, for each
    query, the database columns at least as similar as the ground truth -- the
    pessimistic last-among-ties rank on the 1-indexed natural base, matching
    the TrajCL convention one index shift away from TrjSR's::

        pessimistic_le(zero_indexed=False) == last_among_ties(zero_indexed=True) + 1

    The ``round(..., 5)`` reporting rounding is part of the golden stdout
    surface and is therefore part of the tier.  Like the TrajCL tier this is
    a matrix-counting path kept verbatim (C9); the closed-form organizer
    documents the same mode but no script is rerouted through it.
    """
    targets = np.diag(dists)
    result = np.sum(np.greater_equal(dists.T, targets)) / dists.shape[0]
    return round(result, 5)


def hit_ratio(truth, pred, ks):
    """BLUE hit-ratio core: HR@k membership of the truth index in top-k rows.

    Verbatim extraction of ``hit_ratio`` from
    ``scripts/benchmark/blue/scripts/similarity_eval.py`` L34-L43.  ``pred``
    is the descending-score index matrix produced by
    the *call site* (``np.argsort(...)[:, ::-1]`` -- that argsort is dispatch
    plumbing and stays in the script); ``truth[i]`` is the ground-truth column
    for row ``i``.  Values are ``round(hit / n, 5)`` exactly as at the site.

    The HR core deliberately does not merge with the TrajMamba
    :func:`top_n_accuracy` tier (C9): the two share a concept but differ in
    input contract (index matrix vs score matrix), per-row tie order and
    rounding, so each benchmark keeps its registered formula.
    """
    hit_k = {}
    for k in ks:
        top_k_pred = pred[:, :k]
        hit = 0
        for i, pred_i in enumerate(top_k_pred):
            if truth[i] in pred_i:
                hit += 1
        hit_k[k] = round(hit / pred.shape[0], 5)
    return hit_k
