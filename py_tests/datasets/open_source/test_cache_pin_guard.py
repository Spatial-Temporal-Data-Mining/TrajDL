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

"""Cache-pin guard: the code pins vs the artifacts actually on disk.

Tripwire for the accident class "a mmh3 pin silently disagrees with the
cached artifact it pins" (P7: the gowalla pin ``aaecd5d7...`` was never the
digest of any gowalla cache artifact, so every full ``load()`` failed
validation, deleted the whole valid cache dir and rebuilt it — a silent
teardown/rebuild churn loop, caught 2026-11-20 and the pin re-anchored).
Existing teeth only pin the pin *format*
(census HEX32 regex) or load with ``unsafe=True`` / ``n_rows`` prefixes, so a
wrong pin could never turn anything red. This file closes that gap: for every
product open_source dataset table whose cache parquet exists locally, the
whole-table stable digest is recomputed and asserted equal to the code pin.

Constraints honoured (binding, from the P7 plan):

* **Read-only** — the guard only opens Parquet files for reading: no cache
  is ever written, deleted, chmod'ed or truncated, and a missing cache is
  ``pytest.skip``-ped, never downloaded. Works on any machine holding any
  subset of the caches.
* **Memory-safe (streaming)** — instead of the runtime path's full
  ``pq.read_table`` (gowalla ~1.1 GiB, jkt ~1.5 GiB decoded, and a 16 GiB
  per-process sentinel rules out stacking full reads inside one pytest
  process), the digest inputs are streamed: schema/row-counts from the
  Parquet footer, per-column null counts from row-group statistics for flat
  schemas or one-column-at-a-time batches for nested ones, and the sampled
  rows from a bounded head-stream plus the final row group. Peak memory is
  bounded by one batch/row-group, never by the table, so no row-count
  ceiling skip is needed — every locally cached table verifies.
* **Hash logic never duplicated** — the mmh3 chain finalization is the repo's
  own ``Hasher`` and the sample-index set is read from
  ``Hasher.digest_arrow_stable``'s own default parameter. The only streamed
  replica is the byte layout of the digest *inputs* (the same parts
  ``digest_arrow_stable`` feeds to the hasher); it is pinned against drift by
  :func:`test_streaming_replica_matches_repo_hasher`, which cross-checks this
  reader against the live ``digest_arrow_stable`` on synthetic flat and
  nested tables — any divergence between runtime hashing and this test turns
  that tooth red instead of silently muting the guard.
"""

import inspect
import os
from typing import Iterator

import orjson
import pyarrow as pa
import pyarrow.parquet as pq
import pytest
import trajdl.datasets.open_source as open_source_pkg
from trajdl.datasets.open_source.conf import GowallaDataset, OpenSourceDataset
from trajdl.datasets.open_source.hasher import Hasher

# The sample-index set is taken from the live hasher's own default — if the
# runtime sampling ever changes, the streaming replica follows automatically
# and any parts-layout drift is caught by the cross-check tooth below.
SAMPLE_INDICES: tuple = (
    inspect.signature(Hasher.digest_arrow_stable).parameters["sample_indices"].default
)

_STREAM_BATCH_ROWS = 1 << 15


def _subclasses_tree(cls) -> Iterator[type]:
    """Recurse over ``__subclasses__`` (registration happens at import)."""
    for sub in cls.__subclasses__():
        yield sub
        yield from _subclasses_tree(sub)


# Same census discovery as test_open_source_dataset.py: concrete product
# dataset classes only (private intermediate bases carry placeholder pins,
# test-local stubs live outside trajdl.*).
PRODUCT_DATASET_CLASSES = sorted(
    {
        sub
        for sub in _subclasses_tree(OpenSourceDataset)
        if not sub.__name__.startswith("_")
        and sub.__module__.startswith("trajdl.")
        and not inspect.isabstract(sub)
    },
    key=lambda cls: cls.__name__,
)


def _table_cases() -> list[tuple[type, str]]:
    """(dataset class, table name) pairs the guard must cover, deterministically."""
    return [(cls, name) for cls in PRODUCT_DATASET_CLASSES for name in cls.TABLES]


_PARAMS = [
    pytest.param(cls, name, id=f"{cls.__name__}/{name}") for cls, name in _table_cases()
]


def _null_counts(pf: pq.ParquetFile) -> list[int]:
    """Top-level per-column null counts, memory-bounded.

    Must match ``digest_arrow_stable``, which reads ``table.column(c).null_count``
    from the re-read table — the *top-level* Arrow field's count. For flat
    columns the row-group statistics agree exactly; for nested columns the
    chunk-level leaf statistics count element nulls, not list-level nulls,
    so those columns are streamed one column at a time (peak = one batch).
    """
    schema = pf.schema_arrow
    ncols = len(schema)
    counts = [0] * ncols
    use_stats = all(not pa.types.is_nested(schema.field(c).type) for c in range(ncols))
    if use_stats:
        for rg in range(pf.metadata.num_row_groups):
            row_group = pf.metadata.row_group(rg)
            for c in range(ncols):
                stats = row_group.column(c).statistics
                if stats is None or stats.null_count is None or stats.null_count < 0:
                    use_stats = False
                    break
                counts[c] += stats.null_count
            if not use_stats:
                break
    if not use_stats:
        counts = []
        for c in range(ncols):
            total = 0
            for batch in pf.iter_batches(
                columns=[schema.field(c).name], batch_size=_STREAM_BATCH_ROWS
            ):
                total += batch.column(0).null_count
            counts.append(total)
    return counts


def _sampled_rows(pf: pq.ParquetFile) -> list[bytes]:
    """The digest's sampled-row JSON parts, streamed with bounded memory.

    Indices below the head-stream horizon are collected by streaming the
    leading batches once (peak = one batch); the final row is taken from the
    last row group only (peak = one row group). No full table is materialised.
    """
    num_rows = pf.metadata.num_rows
    indices = [i for i in SAMPLE_INDICES if i < num_rows]
    if num_rows > 0 and (num_rows - 1) not in indices:
        indices.append(num_rows - 1)
    if not indices:
        return []

    last_idx = num_rows - 1
    head_indices = [i for i in indices if i != last_idx]
    found: dict[int, pa.Table] = {}
    if head_indices:
        wanted = set(head_indices)
        offset = 0
        for batch in pf.iter_batches(batch_size=_STREAM_BATCH_ROWS):
            for idx in list(wanted):
                if offset <= idx < offset + batch.num_rows:
                    found[idx] = pa.Table.from_batches([batch.slice(idx - offset, 1)])
                    wanted.discard(idx)
            offset += batch.num_rows
            if not wanted:
                break
    if last_idx in indices:
        tail = pf.read_row_group(pf.metadata.num_row_groups - 1)
        found[last_idx] = tail.slice(tail.num_rows - 1, 1)
        del tail
    return [
        orjson.dumps(found[i].to_pydict(), option=orjson.OPT_SORT_KEYS, default=str)
        for i in indices
    ]


def _streaming_digest(tpath: str) -> str:
    """Whole-table stable digest of an on-disk parquet, without a full read.

    Feeds ``Hasher`` (the repo's own mmh3 chain) exactly the byte parts
    ``digest_arrow_stable`` feeds it — schema-without-metadata, row count,
    column count, per-column top-level null counts, sampled-row JSON — in the
    same order; ``test_streaming_replica_matches_repo_hasher`` pins this
    layout against the live implementation.
    """
    pf = pq.ParquetFile(tpath)
    try:
        schema = pf.schema_arrow
        parts = [
            str(schema.remove_metadata()).encode("utf-8"),
            str(pf.metadata.num_rows).encode("utf-8"),
            str(pf.metadata.num_columns).encode("utf-8"),
        ]
        parts.extend(f"{nc}".encode("utf-8") for nc in _null_counts(pf))
        parts.extend(_sampled_rows(pf))
    finally:
        pf.close()
    return Hasher(hasher_type="mmh3")._get_hash(iter(parts))


# ---------------------------------------------------------------------------
# the guard itself
# ---------------------------------------------------------------------------


@pytest.mark.integration
@pytest.mark.parametrize("ds_cls,table_name", _PARAMS)
def test_cache_pin_matches_artifact(ds_cls, table_name):
    """The pin for every locally cached table must equal its recomputed digest.

    Fails loudly when an artifact decouples from its pin (wrong pin at birth,
    a cache()-output change, a corrupted artifact) — the state that made
    gowalla tear down and rebuild its whole cache on every full load (P7).

    Integration tier: this reconciles the code pins against the real full
    corpus, so the default hermetic face deselects it; the controller runs
    it (``pytest -m integration``) after rebuilding the live cache at a
    merge tip.
    """
    ds = ds_cls()
    tpath = ds.table_path(table_name)
    rebuild_dir = os.environ.get("TRAJDL_WORLDTRACE_CACHE")
    if ds.dataset_name == "worldtrace" and rebuild_dir:
        # merge-window face: reconcile the code pins against the controller's
        # isolated rebuild artifact instead of the shared live cache
        tpath = os.path.join(rebuild_dir, f"{table_name}.parquet")
    tist_dir = os.environ.get("TRAJDL_TIST2015_CACHE")
    if ds.dataset_name in ("foursquare_ist", "foursquare_jkt") and tist_dir:
        # same merge-window face for the streamed TIST2015 rebuild (the two
        # cities share one artifact): reconcile the shipped pin against the
        # controller's isolated streamed-build artifact, not the live cache
        tpath = os.path.join(tist_dir, f"{table_name}.parquet")
    if not os.path.isfile(tpath):
        pytest.skip(
            f"no local cache artifact for {ds.dataset_name}/{table_name}; "
            f"the guard never downloads"
        )
    digest = _streaming_digest(tpath)
    pin = ds.mmh3_tables[table_name]
    assert digest == pin, (
        f"cache pin drift for {ds.dataset_name}/{table_name}: code pin {pin} "
        f"!= digest recomputed from the on-disk parquet {digest}. Any full "
        f"load() of this table fails validation and deletes + rebuilds the "
        f"whole cache dir every time (the P7 churn loop) — fix the pin or the "
        f"artifact, do not silence this test."
    )


def test_guard_covered_all_product_tables():
    """Non-vacuity (wiring): every product class/table participates.

    The parametrization must register each product dataset table — gowalla
    ``checkins`` included — even on machines where its cache is absent (there
    its case skips instead of vanishing, so the guard can never be silently
    narrowed by a new dataset or a renamed table).
    """
    cases = {(cls.__name__, name) for cls, name in _table_cases()}
    expected = {
        (cls.__name__, name) for cls in PRODUCT_DATASET_CLASSES for name in cls.TABLES
    }
    assert cases == expected
    assert PRODUCT_DATASET_CLASSES, "product dataset census is empty"
    assert ("GowallaDataset", "checkins") in cases
    assert {"GowallaDataset", "PortoDataset", "PekDataset"} <= {
        cls.__name__ for cls in PRODUCT_DATASET_CLASSES
    }
    exported = {
        obj
        for obj in vars(open_source_pkg).values()
        if isinstance(obj, type)
        and issubclass(obj, OpenSourceDataset)
        and obj is not OpenSourceDataset
    }
    assert exported <= set(PRODUCT_DATASET_CLASSES)


@pytest.mark.integration
def test_gowalla_guard_actually_runs_when_cache_present():
    """P7 regression in its own tooth: the gowalla artifact equals the corrected pin.

    The parametrized case skips on machines without the cache; this makes the
    fix itself assertable wherever the artifact exists (the churn loop is dead
    only while pin == artifact).
    """
    ds = GowallaDataset()
    tpath = ds.table_path("checkins")
    if not os.path.isfile(tpath):
        pytest.skip("no local gowalla cache artifact; the guard never downloads")
    assert _streaming_digest(tpath) == ds.mmh3_tables["checkins"]


# ---------------------------------------------------------------------------
# replica-vs-runtime cross-check: keeps the streaming reader honest
# ---------------------------------------------------------------------------


def _synthetic_table(nested: bool) -> pa.Table:
    """Deterministic table exceeding every default sample index, null-bearing.

    The nested variant puts nulls *inside* list elements while keeping the
    list rows non-null — exactly the shape where parquet chunk statistics
    report a leaf-level null count that differs from the top-level field's,
    forcing the streaming fallback path (the flat variant uses the statistics
    fast path).
    """
    n = 100_002
    cols = {
        "id": pa.array(range(n), type=pa.int64()),
        "name": pa.array(
            [None if i % 977 == 0 else f"s{i}" for i in range(n)], type=pa.string()
        ),
        "value": pa.array(
            [None if i % 131 == 0 else i / 7 for i in range(n)], type=pa.float64()
        ),
        "ts": pa.array(
            pa.chunked_array([[(i % 10_000) * 1000 for i in range(n)]]).cast(
                pa.timestamp("us")
            )
        ),
    }
    if nested:
        cols["poly"] = pa.array(
            [
                None if i % 1013 == 0 else [None if i % 7 == 0 else float(i)]
                for i in range(n)
            ],
            type=pa.list_(pa.float64()),
        )
    return pa.table(cols)


@pytest.mark.parametrize("nested", [False, True], ids=["flat", "nested"])
def test_streaming_replica_matches_repo_hasher(tmp_path, nested):
    """The streaming digest must agree with the live ``digest_arrow_stable``.

    Puts the guard's streaming parts-layout under the runtime implementation
    itself: if ``digest_arrow_stable`` ever changes its digest inputs (order,
    schema rendering, null-count source, row JSON), this tooth goes red on
    synthetic tables (flat schema: statistics fast path; nested schema:
    per-column fallback) instead of the pin guard silently drifting.
    """
    table = _synthetic_table(nested)
    tpath = str(tmp_path / ("nested.parquet" if nested else "flat.parquet"))
    pq.write_table(table, tpath)
    live = Hasher(hasher_type="mmh3").digest_arrow_stable(pq.read_table(tpath))
    assert _streaming_digest(tpath) == live
