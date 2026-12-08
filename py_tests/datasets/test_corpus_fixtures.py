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

"""Digest pins for the committed test corpus fixtures.

The default test face builds its session fixtures from
``py_tests/fixtures/*.parquet`` instead of the shared live cache, so the
fixtures are now a supply-chain surface: a silent content swap would move
every downstream pin without any live-cache artifact to disagree with.
These teeth pin each file's SHA-256 and frame shape; the content link back
to the real corpus is re-established controller-side by the contributor-zone
corpus-fixture checker in its check mode (runs on a
machine holding the pin-validated cache, never in the default face).

Contributor-zone tooling: that checker lives in the contributor zone of the
source repository, not in the release tree; a contributor holding the full
repository can re-run the same check there.
"""

import hashlib
from pathlib import Path

import polars as pl

FIXTURES_DIR = Path(__file__).resolve().parents[1] / "fixtures"

#: (sha256 of the file bytes, row count) — provenance narrative in
#: ``py_tests/fixtures/README.md``.
PINS = {
    "gowalla_agg_df.parquet": (
        "247a98cbae79a587467da4ac3c5427ba82ab95e6504bc378be2548af557ab68e",
        139,
    ),
    "traj_sample_df.parquet": (
        "1837e928a1161cee2c408939230af44f39e341c2e1cf4c96c4269464a8c90322",
        10000,
    ),
}


def test_committed_fixtures_match_digest_pins():
    for name, (sha256, rows) in PINS.items():
        path = FIXTURES_DIR / name
        assert path.is_file(), f"missing committed fixture {path}"
        digest = hashlib.sha256(path.read_bytes()).hexdigest()
        assert digest == sha256, (
            f"{name} digest drifted: {digest} != pinned {sha256}. Regenerate "
            "deliberately with make_test_corpus_fixtures.py --write against "
            "the validated corpus and re-pin here in the same commit."
        )
        assert pl.read_parquet(path).height == rows, f"{name} row count drifted"


def test_fixtures_keep_the_consumer_contract():
    """The two conftest session faces read exactly these columns."""
    agg = pl.read_parquet(FIXTURES_DIR / "gowalla_agg_df.parquet")
    assert agg.columns == ["user_id", "loc_id"]
    assert agg["user_id"].dtype == pl.String
    assert agg["loc_id"].dtype == pl.List(pl.String)

    traj = pl.read_parquet(FIXTURES_DIR / "traj_sample_df.parquet")
    assert traj.columns == ["POLYLINE"]
    assert traj["POLYLINE"].dtype == pl.List(pl.Array(pl.Float64, 2))
