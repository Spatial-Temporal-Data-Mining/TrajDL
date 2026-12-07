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

"""TrajMamba trajectory-similarity search evaluation helpers.

Verbatim port of the author benchmark script's search helpers
(``pad_point_arrays`` / ``embed_arrays`` / ``run_search``), renamed to
``pad_ragged_points`` / ``embed_trajectory_arrays`` / ``run_search_eval``.
The only semantic-free deviations are the rename and the clean-break
signature of ``run_search_eval`` (explicit ``num_target`` / ``num_negative``
/ ``same_OD_thres`` instead of the author's ``cfg`` dict).

Import hygiene: this module never imports ``mamba_ssm`` or
``Trajectory_Mamba`` / ``TrajClip`` at module top -- it receives an
already-constructed ``model`` instance, so ``pad_ragged_points`` stays
importable on CPU without mamba installed.
"""

import os
from typing import TYPE_CHECKING

import numpy as np
import torch

from ...metrics.rank import search_metrics

if TYPE_CHECKING:
    from ...datasets.modules.trajmamba import TripColumnarStore

#: Schema version of the regenerated search-meta layout, mirroring
#: ``SEARCH_META_SCHEMA_VERSION`` in the data-stage generator
#: (``scripts/benchmark/trajmamba/scripts/search_meta.py``); files carrying a
#: newer marker are refused.
SEARCH_META_SCHEMA_VERSION = 1


def _load_search_meta(path, num_target, num_negatives):
    """Load + validate the qrytgt/neg_indices search-meta npz (pickle-free face).

    This asset is REGENERATED inside this repository: the data-stage generator
    (``scripts/benchmark/trajmamba/scripts/search_meta.py``, invoked by
    ``preprocessing.py``) replays the author sampling protocol and writes
    PLAIN ndarrays only, so the read is welded to ``np.load(...,
    allow_pickle=False)`` — the interim ``trust_external_assets`` trust gate
    P2 put on this face is gone together with the pickle-bearing author npz it
    guarded. A legacy author asset (object-dtype ``qrytgt``) cannot be read
    here by design; the error below names the regeneration command.

    Validation happens unconditionally: the qrytgt payload must be either a
    stacked numeric ``(2*num_target, L, F)`` array or the ragged plain layout
    (``qrytgt_flat`` 2-D numeric + ``qrytgt_offsets`` 1-D int64 prefix
    offsets); ``neg_indices`` an integer array addressing
    ``[0, num_negatives)`` — 2-D ``(num_target, num_negative)`` per the author
    protocol (per-query pools; ``run_search_eval`` broadcasts it), or 1-D for
    a pool shared across queries. Malformed payloads raise
    :class:`ValueError`.
    """
    regenerate_hint = (
        "the library reads only regenerated plain-array search meta; rebuild "
        "this asset with python scripts/benchmark/trajmamba/scripts/"
        "preprocessing.py --city <city> --author-processed-dir <handback> "
        "--out-dir <DATA_DIR> (generator: scripts/benchmark/trajmamba/scripts/"
        "search_meta.py)"
    )
    try:
        npz = np.load(path, allow_pickle=False)
    except ValueError as exc:
        # numpy's own guard fires on object members (legacy author layout)
        raise ValueError(
            f"search-meta asset {str(path)!r}: refused by numpy "
            f"allow_pickle=False ({exc}); {regenerate_hint}"
        ) from exc

    def _member(name):
        # npz members decode lazily: the object-array guard raises HERE
        try:
            return npz[name]
        except ValueError as exc:
            raise ValueError(
                f"search-meta asset {str(path)!r}: refused by numpy "
                f"allow_pickle=False ({exc}); {regenerate_hint}"
            ) from exc

    if "qrytgt" in npz.files:
        ragged = False
        members = ["qrytgt"]
    elif {"qrytgt_flat", "qrytgt_offsets"} <= set(npz.files):
        ragged = True
        members = ["qrytgt_flat", "qrytgt_offsets"]
    else:
        raise ValueError(
            f"search-meta asset {str(path)!r}: missing member(s); expected "
            "'qrytgt' (stacked) or 'qrytgt_flat' + 'qrytgt_offsets' (ragged) "
            f"plus 'neg_indices', found {list(npz.files)}"
        )
    missing = [key for key in members + ["neg_indices"] if key not in npz.files]
    if missing:
        raise ValueError(
            f"search-meta asset {str(path)!r}: missing member(s) {missing}; "
            "expected the members to include ['qrytgt', 'neg_indices'] or "
            "['qrytgt_flat', 'qrytgt_offsets', 'neg_indices']"
        )
    if "_schema_version" in npz.files:
        version = int(_member("_schema_version"))
        if version > SEARCH_META_SCHEMA_VERSION:
            raise ValueError(
                f"search-meta asset {str(path)!r}: schema_version {version} is "
                f"newer than this TrajDL understands "
                f"({SEARCH_META_SCHEMA_VERSION}); upgrade TrajDL"
            )
    num_queries = 2 * num_target
    if ragged:
        flat = _member("qrytgt_flat")
        offsets = _member("qrytgt_offsets")
        if not np.issubdtype(flat.dtype, np.number) or flat.ndim != 2:
            raise ValueError(
                f"search-meta asset {str(path)!r}: 'qrytgt_flat' must be a 2-D "
                f"numeric point matrix, got dtype={flat.dtype} ndim={flat.ndim}"
            )
        if (
            not np.issubdtype(offsets.dtype, np.integer)
            or offsets.ndim != 1
            or len(offsets) != num_queries + 1
            or int(offsets[0]) != 0
            or int(offsets[-1]) != flat.shape[0]
            or bool((np.diff(offsets) <= 0).any())
        ):
            raise ValueError(
                f"search-meta asset {str(path)!r}: 'qrytgt_offsets' must be a "
                f"1-D strictly increasing int64 prefix table of length "
                f"2*num_target+1 = {num_queries + 1} spanning "
                f"qrytgt_flat rows {flat.shape[0]}, got dtype={offsets.dtype} "
                f"ndim={offsets.ndim} len={len(offsets)} "
                f"first={int(offsets[0]) if len(offsets) else None} "
                f"last={int(offsets[-1]) if len(offsets) else None}"
            )
        qrytgt = [flat[offsets[i] : offsets[i + 1]] for i in range(num_queries)]
    else:
        qrytgt = _member("qrytgt")
        if not (np.issubdtype(qrytgt.dtype, np.number) and qrytgt.ndim == 3):
            raise ValueError(
                f"search-meta asset {str(path)!r}: 'qrytgt' must be a stacked "
                f"numeric (2*num_target, L, F) array (or use the ragged "
                f"qrytgt_flat/qrytgt_offsets layout), got dtype={qrytgt.dtype} "
                f"ndim={qrytgt.ndim}"
            )
    if len(qrytgt) != num_queries:
        raise ValueError(
            f"search-meta asset {str(path)!r}: holds {len(qrytgt)} trip "
            f"arrays, expected 2 * num_target = {num_queries} "
            "(first the queries, then the targets)"
        )
    neg_indices = _member("neg_indices")
    if not np.issubdtype(neg_indices.dtype, np.integer) or neg_indices.ndim not in (
        1,
        2,
    ):
        raise ValueError(
            f"search-meta asset {str(path)!r}: 'neg_indices' must be a 1-D "
            "(shared pool) or 2-D (per-query, author protocol "
            f"(num_target, num_negative)) integer array, got "
            f"dtype={neg_indices.dtype} ndim={neg_indices.ndim}"
        )
    if neg_indices.ndim == 2 and neg_indices.shape[0] != num_target:
        raise ValueError(
            f"search-meta asset {str(path)!r}: 2-D 'neg_indices' must have "
            f"num_target = {num_target} rows (one negative pool per query), "
            f"got shape {tuple(neg_indices.shape)}"
        )
    if neg_indices.size and (
        int(neg_indices.min()) < 0 or int(neg_indices.max()) >= num_negatives
    ):
        raise ValueError(
            f"search-meta asset {str(path)!r}: 'neg_indices' leaves the "
            f"[0, {num_negatives}) range of the negative-pool trip order "
            f"(min {int(neg_indices.min())}, max {int(neg_indices.max())})"
        )
    return qrytgt, neg_indices


def pad_ragged_points(arrays: list[np.ndarray], pad_value: float = 0.0) -> np.ndarray:
    """Right-pad ragged point arrays to ``(B, Lmax, F)`` float64.

    Verbatim port of the author's ``pad_point_arrays``: pad value and
    right-pad order match the author exactly (offline eval, not the hot
    training path, so the author's small loop is kept).
    """
    max_len = max(arr.shape[0] for arr in arrays)
    out = np.full(
        (len(arrays), max_len, arrays[0].shape[-1]), pad_value, dtype=np.float64
    )
    for i, arr in enumerate(arrays):
        out[i, : arr.shape[0]] = arr
    return out


@torch.no_grad()
def embed_trajectory_arrays(model, arrays, device, batch_size=16) -> np.ndarray:
    """Embed ragged point arrays in chunks -> ``(N, d_model)`` float array.

    Verbatim port of the author's ``embed_arrays``: float64 pad ->
    ``.float()`` batch, int64 valid lengths, ``forward_on_search_mode``
    embedding, CPU numpy concat.
    """
    chunks = []
    for s in range(0, len(arrays), batch_size):
        chunk = arrays[s : s + batch_size]
        batch = torch.from_numpy(pad_ragged_points(chunk)).float()
        lens = torch.tensor([a.shape[0] for a in chunk]).long()
        h, _, _ = model.forward_on_search_mode(batch.to(device), lens.to(device))
        chunks.append(h.cpu().numpy())
    return np.concatenate(chunks, 0)


@torch.no_grad()
def run_search_eval(
    model,
    search_meta_dir,
    neg_store: "TripColumnarStore",
    num_target,
    num_negative,
    same_OD_thres,
    device,
    embed_batch_size=16,
) -> dict:
    """Author ``test_model_on_search`` semantics -> {acc@1, acc@5, mean_rank}.

    Verbatim port of the author's ``run_search``; the npz filename is
    ``qrytgt_negidx_2025May-{num_target}-{num_negative}-{same_OD_thres}.npz``.

    The search-meta npz is read through :func:`_load_search_meta`: the asset
    is regenerated at the data stage by the in-repo generator
    (``scripts/benchmark/trajmamba/scripts/search_meta.py``, wired into
    ``preprocessing.py``) as plain ndarrays, so this face is welded to
    ``allow_pickle=False`` and the P2 interim trust flag no longer exists —
    a trust flag for a face that never unpickles is moot.

    Invariants preserved from the author script:

    - **I4**: ``model.eval()`` is called first (author protocol).
    - **I5**: the negative pool is the FULL ``neg_store`` corpus
      (``[neg_store.points[offsets[i]:offsets[i+1]] for i in range(len(neg_store))]``),
      NOT a targets/similar-trips view.  In the author protocol,
      query/target come from the qrytgt npz (first ``num_target`` queries +
      last ``num_target`` targets); negatives are embeddings of the full test
      corpus (``*_test_compressed_keep-0.h5``, trip order = ``similar_trips_df``
      row order) and ``neg_indices`` indexes that trip order.  Using
      ``all_meta["targets"]`` (the odd-half / similar-trips view) instead
      artificially depresses hit@1 (empirically observed on xian: 0.655 vs
      0.895, mean_rank 32 vs 1.4).
    """
    model.eval()
    qrytgt, neg_indices = _load_search_meta(
        os.path.join(
            search_meta_dir,
            f"qrytgt_negidx_2025May-{num_target}-{num_negative}-{same_OD_thres}.npz",
        ),
        num_target,
        len(neg_store),
    )

    qrytgt_embeds = embed_trajectory_arrays(model, qrytgt, device, embed_batch_size)
    neg_arrays = [
        neg_store.points[neg_store.offsets[i] : neg_store.offsets[i + 1]]
        for i in range(len(neg_store))
    ]
    negs_embeds = embed_trajectory_arrays(model, neg_arrays, device, embed_batch_size)

    num_query = len(qrytgt) // 2
    query = qrytgt_embeds[:num_query]
    target = qrytgt_embeds[num_query:]
    negs = negs_embeds[neg_indices]
    dist_qt = np.linalg.norm(query[:, None, :] - target[None, :, :], ord=2, axis=2)
    dist_qn = np.linalg.norm(query[:, None, :] - negs, ord=2, axis=2)
    dist = np.concatenate(
        [dist_qt[np.eye(num_query).astype(bool)][:, None], dist_qn], axis=1
    )
    pres = -1 * dist
    labels = np.zeros(num_query)
    return search_metrics(pres, labels)
