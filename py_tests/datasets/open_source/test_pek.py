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
"""PekDataset tests: hub pins, Parquet cache
convention and raw faithfulness.

Fixture contract: the tests that touch the author h5 read its path from the
``TRAJDL_TEST_PEK_H5`` environment variable and skip with a reason when it is
unset — the path is deployment data and must never be hardcoded here. The
controller sets the variable when running this suite; the file it points at
must be the author-released ``pek.h5`` (size 30448600, sha256 pinned on
``PekDataset`` — the fixture rechecks both).

Network is never used: every download is monkeypatched to a local fixture
copy.
"""

import dataclasses
import os
import re
import shutil

import pandas as pd
import pyarrow as pa
import pyarrow.parquet as pq
import pytest
from trajdl.datasets.open_source import conf as conf_module
from trajdl.datasets.open_source.hasher import Hasher
from trajdl.datasets.open_source.pek import PekDataset

HEX40 = re.compile(r"^[0-9a-f]{40}$")
HEX64 = re.compile(r"^[0-9a-f]{64}$")
HEX32 = re.compile(r"^[0-9a-f]{32}$")

FIXTURE_ENV = "TRAJDL_TEST_PEK_H5"
needs_fixture = pytest.mark.skipif(
    not os.environ.get(FIXTURE_ENV),
    reason=f"{FIXTURE_ENV} not set (controller-owned author pek.h5; hermetic CI skips)",
)

# Author-frame facts of the pinned hub file (944,763 check-ins over 8,319
# users; HDFStore keys /data + /poi, /poi ignored by the loader).
AUTHOR_ROWS = 944763
AUTHOR_COLUMNS = ["user_id", "poi_id", "datetime"]


@pytest.fixture
def fixture_h5():
    """Path of the author pek.h5, skipping when the env var is unset."""
    path = os.environ.get(FIXTURE_ENV)
    if not path:
        pytest.skip(f"{FIXTURE_ENV} not set")
    assert os.path.isfile(path), f"{FIXTURE_ENV} points to a missing file"
    # the pinned identity of the hub file doubles as the fixture integrity
    # recheck (same discipline as the trajmamba loader-routing precedent)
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
        shutil.copy(fixture_h5, self.path)
        return self.path

    monkeypatch.setattr(PekDataset, "download", _download)


# ---------------------------------------------------------------- class contract


def test_class_contract():
    assert PekDataset.TABLES == ("checkins",)
    assert set(PekDataset.mmh3_tables) == set(PekDataset.TABLES)
    assert HEX32.match(PekDataset.mmh3_tables["checkins"])
    d = PekDataset()
    assert d.dataset_name == "ctle_pek"
    assert d.primary_table == "checkins"
    assert d.size == 30448600
    assert HEX64.match(d.sha256_original)
    assert d.cache_dir.endswith("cache_ctle_pek")
    assert d.table_path("checkins").endswith(
        os.path.join("cache_ctle_pek", "checkins.parquet")
    )


def test_hub_pins():
    # Revisions verified live against both hubs 2026-11-18 (ledger pins):
    # HF via the hf-mirror API (5136fd6d = repo head, "Add CTLE pek dataset"),
    # ModelScope via the repo tree API (27136b9e, "Add CTLE pek dataset
    # (batch 1/1)").
    d = PekDataset()
    assert d.hf.repo_id == "Davidham3/ctle-pek"
    assert d.hf.filename == "datasets/pek.h5"
    assert d.ms.repo_id == "Davidham3/ctle-pek"
    assert d.ms.filename == "datasets/pek.h5"
    assert HEX40.match(d.hf.revision)
    assert HEX40.match(d.ms.revision)
    assert d.hf.revision == "5136fd6dfef98605166c9e4f57fe32d553c9180e"
    assert d.ms.revision == "27136b9e7f3cc92b7ee73ac1ebd7e0ecae9e2908"


def test_dataclass_fields():
    # dataclass ctor with no subclass-specific knob: cache_dir stays a base
    # runtime artifact (not a ctor field), and the small-N subset field is
    # gone by ruling — caching must always produce the full author table,
    # otherwise an inherited load() with a subset cache would fail the
    # full-table mmh3 pin and silently delete + re-download on every call.
    # Small-N belongs to the benchmark layer (ctle samples.py::_split_and_save).
    names = [f.name for f in dataclasses.fields(PekDataset)]
    assert "max_users" not in names
    assert "cache_dir" not in names


# ------------------------------------------------------------------ cache build


@needs_fixture
def test_parquet_cache_convention(isolated_cache, fake_download):
    d = PekDataset()
    d.download()
    d.cache()

    cache_dir = isolated_cache / "cache_ctle_pek"
    assert sorted(os.listdir(cache_dir)) == ["checkins.parquet", "meta.json"]
    # no legacy csv, no hash-named file: exactly the base-class Parquet layout
    assert not (cache_dir / "checkins.csv").exists()

    meta = d._read_sidecar()
    assert meta is not None and meta["dataset_name"] == "ctle_pek"
    assert meta["tables"]["checkins"]["num_rows"] == AUTHOR_ROWS

    df = pd.read_parquet(d.table_path("checkins"))
    assert {"user_id", "datetime", "poi_id"} <= set(df.columns)
    # the Parquet round trip preserves the author in-memory dtypes
    # (design failure mode 4: h5 -> Arrow -> parquet -> pandas)
    assert str(df["user_id"].dtype) == "int64"
    assert str(df["poi_id"].dtype) == "int64"
    assert str(df["datetime"].dtype) == "datetime64[ns]"


@needs_fixture
def test_cache_is_raw_faithful_and_digest_pin_live(
    isolated_cache, fake_download, fixture_h5, author_h5_loader
):
    d = PekDataset()
    d.download()
    d.cache()

    # stored columns == exactly what _load_author_h5 produces (no synthetic
    # id column — the UniTE raw-faithfulness precedent)
    stored = pq.read_table(d.table_path("checkins"))
    assert stored.column_names == list(author_h5_loader(fixture_h5).columns)
    assert "checkin_id" not in stored.column_names

    # the code-pinned mmh3 digest reproduces on a real cache build
    # (cross-environment digest canary)
    digest = Hasher(hasher_type="mmh3").digest_arrow_stable(
        pa.parquet.read_table(d.table_path("checkins"))
    )
    assert digest == PekDataset.mmh3_tables["checkins"]

    # with the pin live, the inherited load() finds the cache valid and
    # serves it without re-caching (the full-table cache-hit path)
    loaded = PekDataset().load(return_as="pl").to_pandas()
    pd.testing.assert_frame_equal(loaded, pd.read_parquet(d.table_path("checkins")))


@needs_fixture
def test_sidecar_completeness_on_real_cache(isolated_cache, fake_download):
    """rebar ② 真实缓存面上的齿：sidecar 逐一记录 TABLES 全部表，且 num_rows/
    num_columns 与落盘 parquet 一致（泛化到 TABLES——将来加表漏记账即刻红；
    基类多表面的离线等价齿见 test_open_source_dataset.py 同名测试）。
    """
    d = PekDataset()
    d.download()
    d.cache()

    meta = d._read_sidecar()
    assert meta is not None
    assert set(meta["tables"]) == set(d.TABLES)
    for name, record in meta["tables"].items():
        on_disk = pq.read_metadata(d.table_path(name))
        assert record["num_rows"] == on_disk.num_rows, name
        assert record["num_columns"] == on_disk.num_columns, name


# ------------------------------------------------------------- author h5 frame


@needs_fixture
def test_load_author_h5_frame(fixture_h5, author_h5_loader):
    df = author_h5_loader(fixture_h5)
    assert list(df.columns) == AUTHOR_COLUMNS
    assert len(df) == AUTHOR_ROWS
    assert str(df["user_id"].dtype) == "int64"
    # the fixed layout carries the author poi_id column under its true name
    # (the historical latlng alias is retired); CTLE consumes
    # it as an opaque location token
    assert str(df["poi_id"].dtype) == "int64"
    assert str(df["datetime"].dtype) == "datetime64[ns]"
