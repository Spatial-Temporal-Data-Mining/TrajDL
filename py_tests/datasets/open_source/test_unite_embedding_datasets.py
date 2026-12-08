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

"""UniTE embedding 数据集（TransferTraj/TrajMamba 共用）的钉版与缓存机制测试。"""

import hashlib
import os
import re
from dataclasses import dataclass

import numpy as np
import pyarrow as pa
import pytest
from trajdl.datasets.open_source.conf import (
    UniteChengduEmbeddingDataset,
    UniteXianEmbeddingDataset,
)
from trajdl.datasets.open_source.hasher import Hasher
from trajdl.datasets.open_source.hub import HubFile
from trajdl.datasets.open_source.utils import remove_path

HEX40 = re.compile(r"^[0-9a-f]{40}$")
HEX64 = re.compile(r"^[0-9a-f]{64}$")
HEX32 = re.compile(r"^[0-9a-f]{32}$")


@pytest.mark.parametrize(
    "ds_cls", [UniteChengduEmbeddingDataset, UniteXianEmbeddingDataset]
)
def test_embedding_hub_pinning(ds_cls):
    d = ds_cls()
    repo = d.hf.repo_id
    assert repo == d.ms.repo_id and "embedding" in repo
    assert d.hf.revision == d.ms.revision or HEX40.match(d.hf.revision)
    assert HEX40.match(d.hf.revision) and HEX40.match(d.ms.revision)
    # 多文件数据集：raw pin 与 TABLES 一一对应
    assert set(d.raw_files) == set(d.TABLES) == {"road_embed", "poi_embed"}
    assert set(d.raw_sizes) == set(d.TABLES) and set(d.raw_sha256) == set(d.TABLES)
    for name in d.TABLES:
        assert d.raw_files[name].endswith(".npy")
        assert HEX64.match(d.raw_sha256[name]) and d.raw_sizes[name] > 0
        assert HEX32.match(d.mmh3_tables[name])
    assert d.mmh3_tables.keys() == {t for t in d.TABLES}
    assert d.primary_table == "road_embed"
    # 基类 size 字段 = 两 npy 字节数之和（仅展示用途）
    assert d.size == sum(d.raw_sizes.values())


def _write_synthetic_raw(root, n_road=7, n_poi=11, dim=64):
    """生成两枚 (n, 64) float64 npy，返回 (road_arr, poi_arr, 目录)。"""
    rng = np.random.default_rng(42)
    road = rng.normal(size=(n_road, dim))
    poi = rng.normal(size=(n_poi, dim))
    root.mkdir(parents=True, exist_ok=True)
    np.save(root / "small_test_road_embed.npy", road)
    np.save(root / "small_test_poi_embed.npy", poi)
    return road, poi


def _sha256_file(path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for b in iter(lambda: f.read(1 << 20), b""):
            h.update(b)
    return h.hexdigest()


@pytest.fixture
def tiny_embedding_cls():
    """用合成 npy 的真实指纹替换 raw/mmh3 pin，离线测试下载/缓存/校验机制。"""
    import tempfile
    from pathlib import Path

    tmp = Path(tempfile.mkdtemp())
    raw_dir = tmp / "raw"
    road, poi = _write_synthetic_raw(raw_dir)
    road_sha, poi_sha = (
        _sha256_file(raw_dir / "small_test_road_embed.npy"),
        _sha256_file(raw_dir / "small_test_poi_embed.npy"),
    )

    def to_table(arr):
        # exact schema of the vector-column cache face: id + one
        # non-nullable Array(float64, d) embed column
        n = arr.shape[0]
        import pyarrow as pa

        return pa.table(
            {
                "id": pa.array(range(n), type=pa.int64()),
                "embed": pa.FixedSizeListArray.from_arrays(
                    pa.array(arr.reshape(-1), type=pa.float64()), arr.shape[1]
                ),
            },
            schema=pa.schema(
                [
                    pa.field("id", pa.int64(), nullable=False),
                    pa.field(
                        "embed",
                        pa.list_(
                            pa.field("element", pa.float64(), nullable=False),
                            arr.shape[1],
                        ),
                        nullable=False,
                    ),
                ]
            ),
        )

    cls = dataclass(
        type(
            "TinyUniteEmbeddingDataset",
            (UniteChengduEmbeddingDataset,),
            {
                "TABLES": ("road_embed", "poi_embed"),
                "mmh3_tables": {
                    "road_embed": Hasher(hasher_type="mmh3").digest_arrow_stable(
                        to_table(road)
                    ),
                    "poi_embed": Hasher(hasher_type="mmh3").digest_arrow_stable(
                        to_table(poi)
                    ),
                },
                "raw_files": {
                    "road_embed": "small_test_road_embed.npy",
                    "poi_embed": "small_test_poi_embed.npy",
                },
                "raw_sizes": {
                    "road_embed": (raw_dir / "small_test_road_embed.npy")
                    .stat()
                    .st_size,
                    "poi_embed": (raw_dir / "small_test_poi_embed.npy").stat().st_size,
                },
                "raw_sha256": {"road_embed": road_sha, "poi_embed": poi_sha},
                "hf": HubFile(
                    repo_id="owner/unite_test_embedding",
                    filename="small_test_road_embed.npy",
                    revision="a" * 40,
                ),
                "ms": HubFile(
                    repo_id="owner/unite_test_embedding",
                    filename="small_test_road_embed.npy",
                    revision="b" * 40,
                ),
            },
        )
    )
    yield cls, raw_dir, road, poi


def test_load_via_original_dataset_path_builds_valid_cache(
    tiny_embedding_cls, tmp_path
):
    cls, raw_dir, road, poi = tiny_embedding_cls
    d = cls()
    d._path = str(tmp_path / "raw")
    d._cache_dir = str(tmp_path / "cache_unite_test_embedding")

    road_tbl = d.load(
        table="road_embed", original_dataset_path=str(raw_dir), return_as="pa"
    )
    assert road_tbl.num_rows == road.shape[0] and road_tbl.num_columns == 2
    assert road_tbl.column("id").to_pylist() == list(range(road.shape[0]))
    np.testing.assert_allclose(
        road_tbl.column("embed")
        .combine_chunks()
        .flatten()
        .to_numpy()
        .reshape(road_tbl.num_rows, -1),
        road,
        rtol=0,
        atol=0,
    )

    poi_tbl = d.load(
        table="poi_embed", original_dataset_path=str(raw_dir), return_as="pa"
    )
    assert poi_tbl.num_rows == poi.shape[0]
    # load() 缺省返回主表 road_embed
    primary = d.load(return_as="pa")
    assert primary.column("id").to_pylist() == list(range(road.shape[0]))


def test_tampered_cache_is_rebuilt_sidecar_never_trusted(tiny_embedding_cls, tmp_path):
    import pyarrow.parquet as pq

    cls, raw_dir, road, _ = tiny_embedding_cls
    d = cls()
    d._path = str(tmp_path / "raw")
    d._cache_dir = str(tmp_path / "cache_unite_test_embedding")
    d.load(table="road_embed", original_dataset_path=str(raw_dir), return_as="pa")

    # 篡改缓存表并同步伪造 sidecar（sidecar 不参与校验，pins 在代码里）
    tpath = d.table_path("road_embed")
    orig = pq.read_table(tpath)
    tampered = orig.set_column(
        orig.schema.get_field_index("embed"),
        "embed",
        pa.FixedSizeListArray.from_arrays(
            pa.array(np.zeros(road.shape[0] * 64), type=pa.float64()), 64
        ),
    )
    pq.write_table(tampered, tpath)

    rebuilt = d.load(table="road_embed", return_as="pa")
    np.testing.assert_allclose(
        rebuilt.column("embed")
        .combine_chunks()
        .flatten()
        .to_numpy()
        .reshape(rebuilt.num_rows, -1),
        road,
        rtol=0,
        atol=0,
    )


def test_download_per_file_validation(tiny_embedding_cls, tmp_path, monkeypatch):
    cls, raw_dir, _road, _poi = tiny_embedding_cls
    d = cls()
    d._path = str(tmp_path / "raw")
    d._cache_dir = str(tmp_path / "cache_unite_test_embedding")

    calls = []

    def fake_download(hub_file, source, target_path):
        calls.append((hub_file.filename, source))
        import shutil

        shutil.copy(raw_dir / hub_file.filename, target_path)
        return target_path

    monkeypatch.setattr(
        "trajdl.datasets.open_source.conf_unite.download_hub_file", fake_download
    )
    d.download(source="modelscope")
    # 每个 TABLE 都按自己的 raw_files pin 下载
    assert sorted(calls) == [
        ("small_test_poi_embed.npy", "modelscope"),
        ("small_test_road_embed.npy", "modelscope"),
    ]
    assert d.check_original_dataset(d.path)

    # 坏文件触发 sha256 校验失败并清理（先清 raw 目录，否则 download 直接短路返回）
    def bad_download(hub_file, source, target_path):
        with open(target_path, "wb") as f:
            f.write(b"corrupt")

    monkeypatch.setattr(
        "trajdl.datasets.open_source.conf_unite.download_hub_file", bad_download
    )
    remove_path(d.path)
    with pytest.raises(RuntimeError):
        d.download(source="modelscope")
    assert not os.path.exists(d.path)


def test_npy_to_embed_table_rejects_bad_input():
    import pyarrow as pa

    # 1D / 非 float64 拒绝；(n, d≠64) 的 2D float64 允许（转换器不锁维度，
    # 维度由 cache() 的 _embed_column_type cast 在写缓存时收紧）
    with pytest.raises(ValueError):
        UniteChengduEmbeddingDataset._npy_to_embed_table(np.zeros(4, dtype=np.float64))
    with pytest.raises(ValueError):
        UniteChengduEmbeddingDataset._npy_to_embed_table(
            np.zeros((4, 64), dtype=np.float32)
        )
    t = UniteChengduEmbeddingDataset._npy_to_embed_table(
        np.zeros((3, 4), dtype=np.float64)
    )
    assert t.num_columns == 2
    assert t.schema.field("embed").type == pa.list_(pa.float64(), 4)
