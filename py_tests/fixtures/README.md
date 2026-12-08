# Test corpus fixtures (committed cache excerpts)

Two small Parquet excerpts of the hub-published open-source datasets,
committed so the default test face never reads (or rebuilds) the shared live
cache directory (`~/.cache/trajdl/dataset`) — see the contributor-zone
test-strategy standard's cache-hermeticity section.

| file | excerpt of | rows | consumed by |
| --- | --- | --- | --- |
| `gowalla_agg_df.parquet` | Gowalla check-ins (`cache_gowalla/checkins`), first 10 000 rows ordered by `(user_id, check_in_time)`, aggregated to one list row per user | 139 | `py_tests/conftest.py::test_locseqs` |
| `traj_sample_df.parquet` | Porto trips (`cache_porto/trips`), `POLYLINE` column of the first 10 000 rows with `MISSING_DATA` filtered out | 10 000 | `py_tests/conftest.py::traj_samples` |

These are the byte-exact output of the historical `/tmp` staging step, now
versioned; the digest pins live in
`py_tests/datasets/test_corpus_fixtures.py`. Provenance and reproduction:
`python dev/scripts/verification/make_test_corpus_fixtures.py --check` recomputes
both frames from a locally cached, code-pin-validated corpus and refuses
(nonzero exit) on any content drift.  The ``dev/`` tools here are contributor-zone
tooling of the source repository, not part of the release.

Redistribution note: both source datasets are the same hub-published artifacts the product
itself downloads (HuggingFace / ModelScope mirrors maintained by this
project per the dataset-distribution standard); the excerpts are row-capped
subsets carried solely as deterministic test inputs, under the source
datasets' research-redistribution terms.
