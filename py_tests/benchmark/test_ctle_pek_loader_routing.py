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

"""Lock for the ctle PEK loader routing to ``PekDataset``.

The ctle benchmark must not read the author h5 itself: ``preprocess_pek``
acquires the frame through the product loader
``trajdl.datasets.open_source.pek.PekDataset`` (hub file ``Davidham3/ctle-pek``
-> ``cache_ctle_pek/`` Parquet cache, source switch ``TRAJDL_DATASET_SOURCE``).
This is the ctle sibling of ``test_trajmamba_loader_routing.py`` and pins
that the move from the retired script-tier ``_load_author_h5`` to the class is
data-identical for everything the protocol sees:

1. source scan: zero raw-h5 read calls (and no retired ``--h5_path`` flag) in
   the ctle family's python files;
2. loader equality: the pandas-anchor fixture and the class path
   ``PekDataset().load(return_as="pl").to_pandas()`` agree on columns, order,
   and values (the h5 -> Arrow -> parquet -> pandas round trip must preserve
   the author in-memory dtypes, design failure mode 4);
3. column coverage: the cached frame's columns cover every column the
   remaining protocol bodies (``preprocess_pek`` / ``_split_and_save`` /
   ``_to_user_day_seqs``) touch;
4. protocol golden: the persisted preprocessing artifacts (the five split
   datasets) reproduced from the routed code path with
   ``USE_SMALL_DATASET=200`` match the sha256s generated ONCE from the
   pre-move trunk code (the retired ``_load_author_h5`` direct-h5 pipeline),
   so any ingestion/protocol drift turns the digests red.  The tokenizer
   artifact is checked by JSON document shape instead of bytes: the
   pickle-era file digest was invalidated by the open-format (JSON)
   serialization switch, so a byte pin there would be a dead alarm.

Fixture contract: the tests that touch the author h5 read its path from the
``TRAJDL_TEST_PEK_H5`` environment variable and skip with a reason when it is
unset — the path is deployment data and must never be hardcoded here. The
file it points at must be the author-released ``pek.h5`` (identity rechecked
against the ``PekDataset`` size/sha256 pins inside the fixture). Network is
never used: every download is monkeypatched to a local fixture copy.
"""

import hashlib
import importlib.util
import json
import os
from pathlib import Path

import pandas as pd
import pytest
from trajdl.datasets.open_source import conf as conf_module
from trajdl.datasets.open_source.hasher import Hasher
from trajdl.datasets.open_source.pek import PekDataset

REPO_ROOT = Path(__file__).resolve().parents[2]
CTLE_DIR = REPO_ROOT / "scripts" / "benchmark" / "ctle"
SAMPLES_PATH = CTLE_DIR / "scripts" / "samples.py"

FIXTURE_ENV = "TRAJDL_TEST_PEK_H5"
needs_fixture = pytest.mark.skipif(
    not os.environ.get(FIXTURE_ENV),
    reason=f"{FIXTURE_ENV} not set (controller-owned author pek.h5; hermetic CI skips)",
)

# Every column the remaining protocol code reads off the acquired frame
# (grep of preprocess_pek / _split_and_save / _to_user_day_seqs bodies:
# user_id — small-N filter, day-split grouping, nunique reporting;
# datetime — day normalize/factorize, sort, timestamps;
# poi_id — location tokens (the true author name; the historical latlng
# alias is retired).
PROTOCOL_COLUMNS = {"user_id", "poi_id", "datetime"}

# Protocol golden: sha256 of every split-dataset artifact the
# USE_SMALL_DATASET=200 + pre_len=3 preprocessing produces, harvested ONCE
# from the PRE-MOVE trunk code (retired script-tier ``_load_author_h5``
# pipeline, 2026-11-18) and regenerated here from the PekDataset-routed code
# path — the digests must not move. train_ds/pretrain_train_ds (and
# val_ds/pretrain_val_ds) coincide because every (user, day) sequence of the
# small-N subset passes the finetune length filter.  The tokenizer artifact
# has NO byte pin here: its pickle-era digest was silently invalidated by
# the JSON serialization switch, so the test asserts the JSON document shape
# (TOKENIZER_ARTIFACT / TOKENIZER_CLASS below) instead of a frozen digest.
SMALL_N = 200
PRE_LEN = 3
TOKENIZER_ARTIFACT = "tokenizer.json"
TOKENIZER_CLASS = "LocSeqTokenizer"
GOLDEN_DIGESTS = {
    "pretrain_train_ds/core_table.parquet": (
        "cb81650638f8609c70c9f146a19d11f222eb4816ec56a3a9ac70e5eed73e1f33"
    ),
    "pretrain_train_ds/meta.json": (
        "49b396e3c0dbc4d1552317d271532b178663fe3cd9596aaa967e17df62e533a8"
    ),
    "pretrain_val_ds/core_table.parquet": (
        "2e13c3d8c2800cd3f01e829b99471b9d15b9221b9527a5a2116b260d0e9d93c0"
    ),
    "pretrain_val_ds/meta.json": (
        "49b396e3c0dbc4d1552317d271532b178663fe3cd9596aaa967e17df62e533a8"
    ),
    "train_ds/core_table.parquet": (
        "cb81650638f8609c70c9f146a19d11f222eb4816ec56a3a9ac70e5eed73e1f33"
    ),
    "train_ds/meta.json": (
        "49b396e3c0dbc4d1552317d271532b178663fe3cd9596aaa967e17df62e533a8"
    ),
    "val_ds/core_table.parquet": (
        "2e13c3d8c2800cd3f01e829b99471b9d15b9221b9527a5a2116b260d0e9d93c0"
    ),
    "val_ds/meta.json": (
        "49b396e3c0dbc4d1552317d271532b178663fe3cd9596aaa967e17df62e533a8"
    ),
    "test_ds/core_table.parquet": (
        "eb3c1b265b7dee1f81db94e0c3f150168c3d643bb78584de983e7e033b850aee"
    ),
    "test_ds/meta.json": (
        "49b396e3c0dbc4d1552317d271532b178663fe3cd9596aaa967e17df62e533a8"
    ),
}


@pytest.fixture
def fixture_h5():
    """Path of the author pek.h5, skipping when the env var is unset."""
    path = os.environ.get(FIXTURE_ENV)
    if not path:
        pytest.skip(f"{FIXTURE_ENV} not set")
    assert os.path.isfile(path), f"{FIXTURE_ENV} points to a missing file"
    # the pinned hub identity doubles as the fixture integrity recheck
    # (same discipline as test_pek.py / the trajmamba routing precedent)
    assert os.path.getsize(path) == PekDataset.size
    digest = Hasher(hasher_type="sha256").digest_file(path)
    assert digest == PekDataset.sha256_original
    return path


@pytest.fixture
def isolated_cache(monkeypatch, tmp_path):
    """Point the conf-module CACHE_DATASET_DIR at a tmp dir before any
    construction (the base class resolves the global at __post_init__).
    """
    monkeypatch.setattr(conf_module, "CACHE_DATASET_DIR", str(tmp_path))
    return tmp_path


@pytest.fixture
def fake_download(monkeypatch, fixture_h5):
    """Replace PekDataset.download with a local fixture copy (zero network)."""

    def _download(self, source=None):
        os.makedirs(os.path.dirname(self.path), exist_ok=True)
        import shutil

        shutil.copy(fixture_h5, self.path)
        return self.path

    monkeypatch.setattr(PekDataset, "download", _download)


@pytest.fixture
def routed_samples():
    """The benchmark module loaded by path (samples.py is a script, not a
    package import — same module-by-path pattern as the sibling locks).
    """
    spec = importlib.util.spec_from_file_location("ctle_samples_routed", SAMPLES_PATH)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def _sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def test_no_raw_h5_reads_in_ctle_scripts():
    """DR-1 red line: the family's python files never open h5 directly and
    no longer expose the retired author-h5 CLI knob.
    """
    offenders = []
    for py in CTLE_DIR.rglob("*.py"):
        text = py.read_text(encoding="utf-8")
        # call forms only (docstrings may name the retired contract)
        for token in ("read_hdf(", "HDFStore(", "tables.open_file(", "--h5_path"):
            if token in text:
                offenders.append(f"{py.relative_to(REPO_ROOT)}: {token}")
    assert offenders == [], (
        "scripts/benchmark/ctle must acquire frames via "
        "trajdl.datasets.open_source.pek, not raw h5 reads: " + "; ".join(offenders)
    )


@needs_fixture
def test_class_frame_equals_author_loader(
    fixture_h5, isolated_cache, fake_download, author_h5_loader
):
    """``PekDataset().load(return_as="pl").to_pandas()`` == the pandas-anchor fixture.

    Columns, row order, dtypes and values (h5 -> Arrow -> parquet -> pandas
    must reproduce the old in-memory frame the protocol consumed — float64/
    datetime64[ns]/int64 preservation per design failure mode 4; the HDFStore
    index labels are export artifacts the protocol never consumes).
    """
    pre = author_h5_loader(fixture_h5).reset_index(drop=True)
    post = PekDataset().load(return_as="pl").to_pandas().reset_index(drop=True)
    pd.testing.assert_frame_equal(pre, post)


@needs_fixture
def test_cached_columns_cover_protocol_touchpoints(
    fixture_h5, isolated_cache, fake_download
):
    """Every column the remaining protocol bodies read is a cached column."""
    frame = PekDataset().load(return_as="pa").to_pandas()
    missing = PROTOCOL_COLUMNS - set(frame.columns)
    assert not missing, f"cached frame lacks protocol columns: {sorted(missing)}"


@needs_fixture
def test_protocol_golden_on_small_subset(
    monkeypatch, tmp_path, fixture_h5, isolated_cache, fake_download, routed_samples
):
    """The routed preprocessing reproduces the pre-move artifacts bit-for-bit.

    Regenerates the USE_SMALL_DATASET=200 preprocessing through the edited
    code path (``samples.preprocess_pek`` -> ``PekDataset().load``) and
    compares every produced split-dataset artifact's sha256 against the
    digests harvested once from the pre-move trunk code.  The tokenizer
    artifact is additionally pinned by JSON document shape (schema version +
    class field), which keeps the alarm alive after the pickle -> JSON
    serialization switch without needing the author-era pickle bytes.
    """
    monkeypatch.setenv("USE_SMALL_DATASET", str(SMALL_N))
    output_folder = tmp_path / "ctle_pek_out"
    output_folder.mkdir()

    routed_samples.preprocess_pek(output_folder, PRE_LEN)

    produced = {
        p.relative_to(output_folder).as_posix(): _sha256(p)
        for p in sorted(output_folder.rglob("*"))
        if p.is_file()
    }
    assert (
        produced.pop(TOKENIZER_ARTIFACT, None) is not None
    ), f"preprocessing did not produce {TOKENIZER_ARTIFACT}"
    assert (
        produced == GOLDEN_DIGESTS
    ), "preprocessing artifacts drifted vs the pre-move golden:\n" + "\n".join(
        f"  {name}: {produced.get(name, '<missing>')} != {want}"
        for name, want in sorted(GOLDEN_DIGESTS.items())
        if produced.get(name) != want
    )
    doc = json.loads((output_folder / TOKENIZER_ARTIFACT).read_text("utf-8"))
    assert isinstance(doc.get("schema_version"), int), (
        f"{TOKENIZER_ARTIFACT} is not a versioned TrajDL tokenizer JSON "
        f"document: keys={sorted(doc)}"
    )
    assert doc.get("class") == TOKENIZER_CLASS, (
        f"{TOKENIZER_ARTIFACT} 'class' field drifted: "
        f"{doc.get('class')!r} != {TOKENIZER_CLASS!r}"
    )
