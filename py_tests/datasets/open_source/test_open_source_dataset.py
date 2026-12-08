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

import hashlib
import inspect
import os
import re
from dataclasses import dataclass
from typing import ClassVar

import pyarrow as pa
import pyarrow.parquet as pq
import pytest
import trajdl.datasets.open_source as open_source_pkg
from trajdl.datasets.open_source.conf import (
    GowallaDataset,
    OpenSourceDataset,
    PortoDataset,
)
from trajdl.datasets.open_source.conf_worldtrace import PENDING_HARVEST
from trajdl.datasets.open_source.hub import HubFile
from trajdl.datasets.open_source.pek import PekDataset

CONTENT = b"trajdl-hub-test-content"
CONTENT_SHA256 = hashlib.sha256(CONTENT).hexdigest()

HEX40 = re.compile(r"^[0-9a-f]{40}$")
HEX64 = re.compile(r"^[0-9a-f]{64}$")
HEX32 = re.compile(r"^[0-9a-f]{32}$")


@dataclass
class _TinyDataset(OpenSourceDataset):
    """Minimal concrete dataset for testing the download flow without network."""

    TABLES: ClassVar[tuple[str, ...]] = ("data",)
    mmh3_tables: ClassVar[dict[str, str]] = {
        "data": "9f9a4e1ec374305fc5e9beb616b41dcd"  # digest_arrow_stable of the 3-row table below
    }
    dataset_name: str = "tiny"
    size: int = len(CONTENT)
    sha256_original: str = CONTENT_SHA256
    hf: HubFile = HubFile(repo_id="owner/tiny", filename="tiny.bin", revision="a" * 40)
    ms: HubFile = HubFile(repo_id="owner/tiny", filename="tiny.bin", revision="b" * 40)

    def cache(self) -> None:
        self._write_cache({"data": pa.table({"v": [1, 2, 3]})})


def _make_tiny(tmp_path) -> _TinyDataset:
    ds = _TinyDataset()
    ds._path = str(tmp_path / "tiny.bin")
    ds._cache_dir = str(tmp_path / "cache_tiny")
    return ds


def _fake_download_with(content: bytes, calls: dict):
    def fake_download(hub_file, source, target_path):
        calls["hub_file"] = hub_file
        calls["source"] = source
        with open(target_path, "wb") as f:
            f.write(content)
        return target_path

    return fake_download


@pytest.mark.integration
def test_original_dataset():
    """Whole-corpus load face: serves the real Gowalla / Porto tables from the
    live cache and content-validates them against their code pins.

    Integration tier: reading the shared live cache in the default face is
    what let a sibling tree's rebuild bounce this test; the controller runs
    it after the merge-tip cache rebuild.
    """
    ds = GowallaDataset().load(return_as="pl")
    assert ds.shape == (6442892, 5)
    assert ds.columns == ["user_id", "check_in_time", "lat", "lng", "loc_id"]

    ds = PortoDataset().load(return_as="pl")
    assert ds.shape == (1710670, 9)
    assert ds.columns == [
        "TRIP_ID",
        "CALL_TYPE",
        "ORIGIN_CALL",
        "ORIGIN_STAND",
        "TAXI_ID",
        "TIMESTAMP",
        "DAY_TYPE",
        "MISSING_DATA",
        "POLYLINE",
    ]


def test_download_default_source_is_hf(tmp_path, monkeypatch):
    monkeypatch.delenv("TRAJDL_DATASET_SOURCE", raising=False)
    ds = _make_tiny(tmp_path)
    calls = {}
    monkeypatch.setattr(
        "trajdl.datasets.open_source.conf_base.download_hub_file",
        _fake_download_with(CONTENT, calls),
    )

    assert ds.download() == ds._path
    assert calls["source"] == "huggingface"
    assert calls["hub_file"] == ds.hf
    assert ds.check_original_dataset(ds.path)


def test_download_source_param_overrides_env(tmp_path, monkeypatch):
    monkeypatch.setenv("TRAJDL_DATASET_SOURCE", "huggingface")
    ds = _make_tiny(tmp_path)
    calls = {}
    monkeypatch.setattr(
        "trajdl.datasets.open_source.conf_base.download_hub_file",
        _fake_download_with(CONTENT, calls),
    )

    ds.download(source="modelscope")
    assert calls["source"] == "modelscope"
    assert calls["hub_file"] == ds.ms


def test_download_env_selects_source(tmp_path, monkeypatch):
    monkeypatch.setenv("TRAJDL_DATASET_SOURCE", "modelscope")
    ds = _make_tiny(tmp_path)
    calls = {}
    monkeypatch.setattr(
        "trajdl.datasets.open_source.conf_base.download_hub_file",
        _fake_download_with(CONTENT, calls),
    )

    ds.download()
    assert calls["source"] == "modelscope"
    assert calls["hub_file"] == ds.ms


def test_download_invalid_source_raises(tmp_path):
    ds = _make_tiny(tmp_path)
    with pytest.raises(ValueError, match="Invalid dataset source"):
        ds.download(source="oss")


def test_download_sha256_mismatch_raises_and_cleans_up(tmp_path, monkeypatch):
    ds = _make_tiny(tmp_path)
    monkeypatch.setattr(
        "trajdl.datasets.open_source.conf_base.download_hub_file",
        _fake_download_with(b"corrupted-content", {}),
    )

    with pytest.raises(RuntimeError) as exc_info:
        ds.download(source="modelscope")

    msg = str(exc_info.value)
    assert "Dataset download failed from modelscope." in msg
    assert f"repo: owner/tiny@{'b' * 40}" in msg
    assert f"expected sha256: {CONTENT_SHA256}, got: " in msg
    assert f"got: {CONTENT_SHA256}" not in msg
    assert "TRAJDL_DATASET_SOURCE=modelscope" in msg
    assert not os.path.lexists(ds.path)


def test_download_sdk_error_wrapped_with_hint(tmp_path, monkeypatch):
    ds = _make_tiny(tmp_path)

    def boom(hub_file, source, target_path):
        raise ConnectionError("network down")

    monkeypatch.setattr("trajdl.datasets.open_source.conf_base.download_hub_file", boom)

    with pytest.raises(RuntimeError) as exc_info:
        ds.download()

    msg = str(exc_info.value)
    assert "unavailable (network down)" in msg
    assert "HF_ENDPOINT=https://hf-mirror.com" in msg
    assert not os.path.lexists(ds.path)


def test_load_cache_hit_skips_download(tmp_path, monkeypatch):
    ds = _make_tiny(tmp_path)
    table = pa.table({"v": [1, 2, 3]})
    os.makedirs(ds.cache_dir, exist_ok=True)
    pq.write_table(table, ds.table_path("data"))

    def fail_download(*args, **kwargs):
        raise AssertionError("download should not be called on cache hit")

    monkeypatch.setattr(
        "trajdl.datasets.open_source.conf_base.download_hub_file", fail_download
    )

    out = ds.load()
    assert out.shape[0] == 3


def test_sidecar_hash_is_never_trusted(tmp_path, monkeypatch):
    """sidecar 里的伪 hash 不能让被篡改的缓存通过校验（信任锚只在代码 pin）。"""
    ds = _make_tiny(tmp_path)
    os.makedirs(ds.cache_dir, exist_ok=True)
    pq.write_table(pa.table({"v": [1, 2, 3]}), ds.table_path("data"))
    # 篡改表内容 + 伪造 sidecar 声称合法
    tampered = pa.table({"v": [1, 2, 999]})
    pq.write_table(tampered, ds.table_path("data"))
    ds._write_sidecar({"data": tampered})

    def fail_download(*args, **kwargs):
        raise ConnectionError("rebuild reached the download path (cache was rejected)")

    monkeypatch.setattr(
        "trajdl.datasets.open_source.conf_base.download_hub_file", fail_download
    )

    # 篡改表 + 伪造 sidecar → 校验失败 → 进入重建路径（download 被调用并失败）
    with pytest.raises(RuntimeError, match="rebuild reached the download path"):
        ds.load()


def test_tampered_table_rejects_and_sidecar_ignored(tmp_path, monkeypatch):
    """合法表 + sidecar 缺失/伪造均按代码 pin 校验通过（sidecar 无安全职责）。"""
    ds = _make_tiny(tmp_path)
    os.makedirs(ds.cache_dir, exist_ok=True)
    table = pa.table({"v": [1, 2, 3]})
    pq.write_table(table, ds.table_path("data"))
    ds._write_sidecar({"data": pa.table({"v": ["bogus"]})})

    def fail_download(*args, **kwargs):
        raise AssertionError("valid table must pass without download")

    monkeypatch.setattr(
        "trajdl.datasets.open_source.conf_base.download_hub_file", fail_download
    )

    assert ds._validate_cache()
    out = ds.load()
    assert out.shape[0] == 3


def test_load_unknown_table_raises(tmp_path):
    ds = _TinyDataset()
    with pytest.raises(ValueError, match="unknown table"):
        ds.table_path("road_info")


def test_load_original_dataset_path_skips_download(tmp_path, monkeypatch):
    ds = _make_tiny(tmp_path)
    offline_file = tmp_path / "offline.bin"
    offline_file.write_bytes(CONTENT)

    def fail_download(*args, **kwargs):
        raise AssertionError("download should not be called for offline load")

    monkeypatch.setattr(
        "trajdl.datasets.open_source.conf_base.download_hub_file", fail_download
    )

    out = ds.load(original_dataset_path=str(offline_file))
    assert out.shape[0] == 3
    assert ds.path == str(offline_file)


# --------------------------------------------------------------------------
# rebar ① — cache-contract census
#
# __post_init__ 只在"类被构造"时校验 TABLES/mmh3 一致性：一个从不被构造的新
# hub 数据集类可以整体绕开缓存契约。本普查枚举产品包内全部具体子类，把缓存
# 契约（TABLES/mmh3 pin、hub pin、raw identity pin、dataset_name 唯一性）钉在
# 类级——新增类无法跳过。构造只走 __post_init__ 的路径拼接，绝不联网。
# --------------------------------------------------------------------------


def _subclasses_tree(cls):
    """递归展开 __subclasses__（导入即注册，import 一次后树是完整的）。"""
    for sub in cls.__subclasses__():
        yield sub
        yield from _subclasses_tree(sub)


# 私有中间基类（_TSMC2014Dataset / _UniteHDataset 等）带的是占位 pin，契约属于
# 其公开叶子类；测试本地 stub（本文件的 _TinyDataset、test_h5_frame 的
# _TinyUnite）不在 trajdl.* 模块内，不入册——棘轮只数产品面。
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


def test_dataset_census_covers_package_exports_and_includes_pek():
    # 普查非空转：公开包面 re-export 的每个数据集类都必须在普查内（新导出
    # 无需登记即自动入齿）；PekDataset 必须出现在普查里。
    exported = {
        obj
        for obj in vars(open_source_pkg).values()
        if isinstance(obj, type)
        and issubclass(obj, OpenSourceDataset)
        and obj is not OpenSourceDataset
    }
    assert exported, "public package face exports no dataset class"
    assert exported <= set(PRODUCT_DATASET_CLASSES), sorted(
        c.__name__ for c in exported - set(PRODUCT_DATASET_CLASSES)
    )
    assert PekDataset in PRODUCT_DATASET_CLASSES
    assert PekDataset in exported


# Closed-set disposition for unpinned cache digests (DR-1/TS-2 closed-list
# precedent): dataset classes whose cached-table mmh3 pins are not yet hex
# digests.  Row shape is {class name: reading justification}.  Admission
# means the census accepts the EXACT PENDING_HARVEST sentinel — imported
# from the product module, one definition site — for that class and nothing
# else; the paired closed-and-live tooth below keeps the list honest.
#
# Harvested 2026-12-03: WorldTraceDataset's whole-corpus pins were harvested
# from the real Parquet cache (worldtrace_harvest.py mmh3, ModelScope source,
# evidence in sdd-audit-fix-20261201/worldtrace-harvest-report.md) and its
# row dropped, which is the zeroing path the closed-and-live tooth documents
# ("the list provably empties as the pins land").  The list stays as the
# admission machinery for any future corpus-sized table.
MMH3_PENDING_DATASET_CLASSES: dict[str, str] = {}


@pytest.mark.parametrize("ds_cls", PRODUCT_DATASET_CLASSES, ids=lambda c: c.__name__)
def test_dataset_cache_contract_census(ds_cls):
    # 类级 pin（缓存契约的本体）
    assert ds_cls.TABLES, f"{ds_cls.__name__} must declare non-empty TABLES"
    assert set(ds_cls.mmh3_tables) == set(ds_cls.TABLES)
    admitted_pending = ds_cls.__name__ in MMH3_PENDING_DATASET_CLASSES
    for name, pin in ds_cls.mmh3_tables.items():
        if admitted_pending and pin == PENDING_HARVEST:
            continue  # closed-set admission, exact sentinel only — re-checked
            # (with list-liveness) by test_mmh3_pending_closed_list_is_closed_and_live
        assert HEX32.match(pin), (ds_cls.__name__, name, pin)
    # 构造只触发 __post_init__（pin 一致性 + 路径拼接），不触发任何下载
    d = ds_cls()
    assert d.size > 0
    assert HEX64.match(d.sha256_original)
    for hub in (d.hf, d.ms):
        assert hub.repo_id, ds_cls.__name__
        assert hub.filename, ds_cls.__name__
        assert HEX40.match(hub.revision), (ds_cls.__name__, hub.revision)


def test_mmh3_pending_closed_list_is_closed_and_live():
    """Closed list teeth for the PENDING_HARVEST disposition.

    Closed: a class smuggling the sentinel without an admitted row goes red
    (the census itself refuses non-HEX32 pins for unlisted classes).  Live:
    the set of sentinel carriers must equal the list exactly — a harvested
    class that forgot to drop its row goes red just as hard, so the list
    provably empties as the pins land.  The accepted string is pinned to the
    shipped product constant, which is pinned to the literal.
    """
    assert PENDING_HARVEST == "PENDING-HARVEST"
    live = {
        cls.__name__
        for cls in PRODUCT_DATASET_CLASSES
        if any(pin == PENDING_HARVEST for pin in cls.mmh3_tables.values())
    }
    assert live == set(MMH3_PENDING_DATASET_CLASSES), (
        "PENDING_HARVEST carriers and the closed list diverged: either a new "
        "class smuggled the sentinel in (admit with a written justification "
        "or ship real pins) or a harvested class forgot to drop its row "
        f"(the list must empty when the pins land) — live={sorted(live)}"
    )


def test_dataset_names_unique_across_census():
    names = [ds_cls().dataset_name for ds_cls in PRODUCT_DATASET_CLASSES]
    assert len(names) == len(set(names)), names


# --------------------------------------------------------------------------
# rebar ② — sidecar 完备性齿
#
# 既有齿钉的是"sidecar 永不参与校验"（安全面）；本齿补信息面：meta.json 必须
# 逐一记录 TABLES 的全部表，且 num_rows/num_columns 与落盘 parquet 一致——
# 记账失真即刻红。zip-source 数据集的真实缓存构建由 test_pek.py 的同名齿在
# fixture 侧覆盖（真 h5 → parquet 落盘链路）。
# --------------------------------------------------------------------------


@dataclass
class _TwoTableDataset(OpenSourceDataset):
    """多表 stub：sidecar 完备性只查记账，不校验 mmh3，pin 用占位字面。"""

    TABLES: ClassVar[tuple[str, ...]] = ("main", "aux")
    mmh3_tables: ClassVar[dict[str, str]] = {"main": "0" * 32, "aux": "0" * 32}
    dataset_name: str = "tiny_two"
    size: int = 1
    sha256_original: str = "0" * 64
    hf: HubFile = HubFile(
        repo_id="owner/tiny_two", filename="tiny_two.bin", revision="a" * 40
    )
    ms: HubFile = HubFile(
        repo_id="owner/tiny_two", filename="tiny_two.bin", revision="b" * 40
    )

    def cache(self) -> None:  # the tooth drives _write_cache directly
        raise NotImplementedError("test writes the cache via _write_cache")


def test_sidecar_records_every_table_with_disk_row_counts(tmp_path):
    ds = _TwoTableDataset()
    ds._cache_dir = str(tmp_path / "cache_tiny_two")
    tables = {
        "main": pa.table({"v": [1, 2, 3]}),
        "aux": pa.table({"k": ["a", "b"]}),
    }
    ds._write_cache(tables)

    meta = ds._read_sidecar()
    assert meta is not None
    assert meta["dataset_name"] == "tiny_two"
    assert set(meta["tables"]) == set(ds.TABLES)
    for name, record in meta["tables"].items():
        on_disk = pq.read_metadata(ds.table_path(name))
        assert record["num_rows"] == on_disk.num_rows, name
        assert record["num_columns"] == on_disk.num_columns, name
