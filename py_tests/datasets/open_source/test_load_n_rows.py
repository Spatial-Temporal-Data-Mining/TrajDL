# Copyright 2024 All authors of TrajDL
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

"""load(n_rows=...) truncated reads (P5).

Network-free fixture pattern mirrored from test_open_source_dataset.py's
_TinyDataset: a synthetic Arrow table whose mmh3 digest is computed once and
hard-pinned in code, plus a tmp cache dir. The table is written with a small
row_group_size so the cache holds 3 row groups (400/400/200), exercising the
prefix accumulator across row-group boundaries.
"""

import logging
import os
from dataclasses import dataclass
from typing import ClassVar

import pyarrow as pa
import pyarrow.parquet as pq
import pytest
from trajdl.datasets.open_source.conf import OpenSourceDataset
from trajdl.datasets.open_source.hub import HubFile

TOTAL = 1000
ROW_GROUP_SIZE = 400  # -> 3 row groups: 400 + 400 + 200
# _read_parquet_table's logger follows its defining module: the conf.py split
# moved it (with OpenSourceDataset) into conf_base.
LOGGER_NAME = "trajdl.datasets.open_source.conf_base"


def _synthetic_table() -> pa.Table:
    return pa.table(
        {
            "v": pa.array(range(TOTAL), type=pa.int64()),
            "label": pa.array([f"r{i}" for i in range(TOTAL)]),
        }
    )


@dataclass
class _MultiRowGroupDataset(OpenSourceDataset):
    """Stub with a multi-row-group cached table for n_rows truncated reads."""

    TABLES: ClassVar[tuple[str, ...]] = ("data",)
    mmh3_tables: ClassVar[dict[str, str]] = {
        "data": "95c872a4a5f24cd6c76f56ab16b13947"  # digest_arrow_stable of _synthetic_table()
    }
    dataset_name: str = "tiny_multi_rg"
    size: int = 1
    sha256_original: str = "0" * 64
    hf: HubFile = HubFile(
        repo_id="owner/tiny_multi_rg", filename="tiny.bin", revision="a" * 40
    )
    ms: HubFile = HubFile(
        repo_id="owner/tiny_multi_rg", filename="tiny.bin", revision="b" * 40
    )

    def cache(self) -> None:  # the tests write the cache with explicit row groups
        raise NotImplementedError("tests write the cache via _write_multi_rg_cache")


def _make_ds(tmp_path) -> _MultiRowGroupDataset:
    ds = _MultiRowGroupDataset()
    ds._path = str(tmp_path / "tiny.bin")
    ds._cache_dir = str(tmp_path / "cache_tiny_multi_rg")
    return ds


def _write_multi_rg_cache(ds) -> pa.Table:
    """Write the full synthetic table to the cache with forced row groups."""
    table = _synthetic_table()
    os.makedirs(ds.cache_dir, exist_ok=True)
    pq.write_table(table, ds.table_path("data"), row_group_size=ROW_GROUP_SIZE)
    return table


def _block_download(monkeypatch):
    def fail_download(*args, **kwargs):
        raise ConnectionError("download must not be reached in these tests")

    monkeypatch.setattr(
        "trajdl.datasets.open_source.conf_base.download_hub_file", fail_download
    )


def test_n_rows_truncates_to_prefix_and_warns(tmp_path, monkeypatch, caplog):
    """n_rows < total: exact row count, content == full-read prefix, one warning."""
    ds = _make_ds(tmp_path)
    full = _write_multi_rg_cache(ds)
    _block_download(monkeypatch)

    with caplog.at_level(logging.WARNING, logger=LOGGER_NAME):
        out = ds.load(n_rows=550, return_as="pa")

    assert out.num_rows == 550
    assert out.equals(full.slice(0, 550))
    warns = [r for r in caplog.records if r.levelname == "WARNING"]
    assert len(warns) == 1
    msg = warns[0].getMessage()
    assert "truncated" in msg and "stable-hash check is skipped" in msg


@pytest.mark.parametrize("n_rows", [1, 399, 400, 401, 550, 799, 800, 801, 999])
def test_truncation_is_exact_across_row_group_boundaries(n_rows, tmp_path, monkeypatch):
    """Prefix is exact for every boundary shape: mid-group (incl. inside the
    2nd group), group end, and group end + 1.
    """
    ds = _make_ds(tmp_path)
    full = _write_multi_rg_cache(ds)
    _block_download(monkeypatch)

    out = ds.load(n_rows=n_rows, return_as="pa")
    assert out.num_rows == n_rows
    assert out.equals(full.slice(0, n_rows))


@pytest.mark.parametrize("n_rows", [TOTAL, TOTAL + 1])
def test_n_rows_ge_total_is_full_validated_read_without_warning(
    n_rows, tmp_path, monkeypatch, caplog
):
    """n_rows >= total (free from the footer): full rows, no warning, normal path."""
    ds = _make_ds(tmp_path)
    full = _write_multi_rg_cache(ds)
    _block_download(monkeypatch)

    with caplog.at_level(logging.WARNING, logger=LOGGER_NAME):
        out = ds.load(n_rows=n_rows, return_as="pa")

    assert out.num_rows == TOTAL
    assert out.equals(full)
    assert [r for r in caplog.records if r.levelname == "WARNING"] == []


def test_full_read_still_validates_with_n_rows_ge_total(tmp_path, monkeypatch):
    """Tampered cache + n_rows >= total still fails mmh3 and hits the rebuild path."""
    ds = _make_ds(tmp_path)
    _write_multi_rg_cache(ds)
    tampered = _synthetic_table()
    tampered = tampered.set_column(0, "v", pa.array([0] * TOTAL, type=pa.int64()))
    pq.write_table(tampered, ds.table_path("data"), row_group_size=ROW_GROUP_SIZE)
    _block_download(monkeypatch)

    # validation rejects the tampered cache -> rebuild -> blocked download raises
    with pytest.raises(RuntimeError, match="download must not be reached"):
        ds.load(n_rows=TOTAL, return_as="pa")


def test_truncated_read_skips_validation(tmp_path, monkeypatch):
    """Documented tradeoff: the whole-table mmh3 pin cannot check a prefix.

    A tampered cache still returns its truncated prefix (with the warning)
    instead of triggering a rebuild — the pin is meaningless for a prefix.
    """
    ds = _make_ds(tmp_path)
    _write_multi_rg_cache(ds)
    tampered = _synthetic_table()
    tampered = tampered.set_column(0, "v", pa.array([0] * TOTAL, type=pa.int64()))
    pq.write_table(tampered, ds.table_path("data"), row_group_size=ROW_GROUP_SIZE)
    _block_download(monkeypatch)

    out = ds.load(n_rows=10, return_as="pa")
    assert out.num_rows == 10
    assert out["v"].to_pylist() == [0] * 10


@pytest.mark.parametrize("n_rows", [0, -1])
def test_n_rows_non_positive_raises(n_rows, tmp_path):
    ds = _make_ds(tmp_path)
    _write_multi_rg_cache(ds)

    with pytest.raises(ValueError, match="n_rows must be a positive integer"):
        ds.load(n_rows=n_rows)


@pytest.mark.parametrize("return_as", ["pl", "pa"])
def test_return_as_formats_truncate_consistently(return_as, tmp_path, monkeypatch):
    ds = _make_ds(tmp_path)
    _write_multi_rg_cache(ds)
    _block_download(monkeypatch)

    out = ds.load(n_rows=550, return_as=return_as)
    assert out.shape[0] == 550
    v = out["v"]
    values = v.to_list() if hasattr(v, "to_list") else v.to_pylist()
    assert values == list(range(550))


def test_default_load_unchanged(tmp_path, monkeypatch, caplog):
    """Regression guard: the default call keeps the full validated behavior."""
    ds = _make_ds(tmp_path)
    full = _write_multi_rg_cache(ds)
    _block_download(monkeypatch)

    with caplog.at_level(logging.WARNING, logger=LOGGER_NAME):
        out = ds.load()

    assert out.shape == (TOTAL, 2)
    assert out["v"].to_list() == list(range(TOTAL))
    assert ds.load(return_as="pa").equals(full)
    assert [r for r in caplog.records if r.levelname == "WARNING"] == []
