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

"""TransferTraj 资产物化（``trajdl.datasets.open_source.transfertraj_assets``）的合成数据单测。

四个 hub 数据集类被 monkeypatch 为返回小表的假类（``id`` 乱序），锁定：
embed 按 ``id`` 升序、去 ``id`` 列、float32；coors 经 GPS→UTM 变换后 float32；
``config.json`` 键值；行数断言保留；CLI 入口。
"""

import json
import logging
import runpy
import sys
import warnings

import numpy as np
import pyarrow as pa
import pytest
import trajdl.algorithms.transfertraj
import trajdl.utils.geo
from trajdl.datasets.open_source import transfertraj_assets as tta
from trajdl.utils.geo import coord_transform_GPS_UTM

EMBED_DIM = 3

POIS = pa.table(
    {
        "id": pa.array([0, 1, 2], type=pa.int64()),
        "lng": pa.array([104.01, 104.05, 104.09], type=pa.float64()),
        "lat": pa.array([30.62, 30.66, 30.70], type=pa.float64()),
    }
)
ROAD_INFO = pa.table(
    {
        "id": pa.array([0, 1], type=pa.int64()),
        "road_lng": pa.array([104.02, 104.08], type=pa.float64()),
        "road_lat": pa.array([30.63, 30.69], type=pa.float64()),
    }
)


def _embed_table(ids, offset):
    # 行值 = id * 10 + offset + 列号：排序后第 i 行应等于 i*10 + offset + [0, 1, 2]
    # Fixed-size vector column: one Array(float64, EMBED_DIM) column
    values = [[i * 10.0 + offset + j + 0.125 for j in range(EMBED_DIM)] for i in ids]
    return pa.table(
        {
            "id": pa.array(ids, type=pa.int64()),
            "embed": pa.array(values, type=pa.list_(pa.float64(), EMBED_DIM)),
        }
    )


POI_EMBED = _embed_table([2, 0, 1], offset=0.0)
ROAD_EMBED = _embed_table([1, 0], offset=0.5)


def _convert(table: pa.Table, return_as: str):
    if return_as == "pa":
        return table
    if return_as == "pl":
        import polars as pl

        return pl.from_arrow(table)
    if return_as == "pd":
        return table.to_pandas()
    raise ValueError(return_as)


def _fake_dataset(tables: dict):
    class _Fake:
        def load(self, return_as: str = "pl", table=None, **_kwargs):
            return _convert(tables[table], return_as)

    return _Fake


@pytest.fixture
def fake_hub(monkeypatch):
    city_tables = {"pois": POIS, "road_info": ROAD_INFO}
    embed_tables = {"poi_embed": POI_EMBED, "road_embed": ROAD_EMBED}
    for name in ("UniteChengduDataset", "UniteXianDataset"):
        monkeypatch.setattr(tta, name, _fake_dataset(city_tables))
    for name in ("UniteChengduEmbeddingDataset", "UniteXianEmbeddingDataset"):
        monkeypatch.setattr(tta, name, _fake_dataset(embed_tables))
    return city_tables, embed_tables


def test_utm_zones():
    assert tta.UTM_ZONES == {"chengdu": 48, "xian": 49}


@pytest.mark.parametrize("city,zone", [("chengdu", 48), ("xian", 49)])
def test_build_transfertraj_assets(fake_hub, tmp_path, city, zone):
    out = tmp_path / "assets"
    tta.build_transfertraj_assets(city, out)

    poi_embed = np.load(out / "poi_embed.npy")
    road_embed = np.load(out / "road_embed.npy")
    poi_coors = np.load(out / "poi_coors.npy")
    road_coors = np.load(out / "road_coors.npy")

    for arr in (poi_embed, road_embed, poi_coors, road_coors):
        assert arr.dtype == np.float32
    assert poi_embed.shape == (3, EMBED_DIM)
    assert road_embed.shape == (2, EMBED_DIM)
    assert poi_coors.shape == (3, 2)
    assert road_coors.shape == (2, 2)

    # embed 行按 id 升序、id 列已去掉
    cols = np.arange(EMBED_DIM)
    expected_poi = np.stack([i * 10.0 + 0.0 + cols + 0.125 for i in range(3)])
    expected_road = np.stack([i * 10.0 + 0.5 + cols + 0.125 for i in range(2)])
    np.testing.assert_array_equal(poi_embed, expected_poi.astype(np.float32))
    np.testing.assert_array_equal(road_embed, expected_road.astype(np.float32))

    # coors = GPS→UTM（float64 计算）后转 float32，逐位一致
    poi_gps = np.stack([POIS["lng"].to_numpy(), POIS["lat"].to_numpy()], axis=1).astype(
        np.float64
    )
    road_gps = np.stack(
        [ROAD_INFO["road_lng"].to_numpy(), ROAD_INFO["road_lat"].to_numpy()], axis=1
    ).astype(np.float64)
    np.testing.assert_array_equal(
        poi_coors, coord_transform_GPS_UTM(poi_gps.copy(), zone).astype(np.float32)
    )
    np.testing.assert_array_equal(
        road_coors, coord_transform_GPS_UTM(road_gps.copy(), zone).astype(np.float32)
    )

    cfg = json.loads((out / "config.json").read_text())
    assert cfg == {
        "city": city,
        "utm_zone": zone,
        "n_poi": 3,
        "n_road": 2,
        "embed_dim": EMBED_DIM,
    }


def test_row_count_mismatch_raises(monkeypatch, tmp_path):
    monkeypatch.setattr(
        tta,
        "UniteChengduDataset",
        _fake_dataset({"pois": POIS, "road_info": ROAD_INFO}),
    )
    monkeypatch.setattr(
        tta,
        "UniteChengduEmbeddingDataset",
        _fake_dataset({"poi_embed": POI_EMBED.slice(0, 2), "road_embed": ROAD_EMBED}),
    )
    with pytest.raises(AssertionError, match="poi embed/coords row count mismatch"):
        tta.build_transfertraj_assets("chengdu", tmp_path / "assets")


def test_main_cli(fake_hub, tmp_path, monkeypatch):
    out = tmp_path / "cli"
    monkeypatch.setattr(
        sys,
        "argv",
        ["transfertraj_assets", "--city", "xian", "--output-dir", str(out)],
    )
    tta.main()
    assert json.loads((out / "config.json").read_text())["utm_zone"] == 49
    assert (out / "poi_embed.npy").is_file()


def test_python_m_logs_under_trajdl_logger(tmp_path, monkeypatch):
    # ``python -m`` 下 ``__name__ == "__main__"``：完成日志须仍落在 ``trajdl`` logger 树下
    import trajdl.datasets.open_source.conf as conf

    city_tables = {"pois": POIS, "road_info": ROAD_INFO}
    embed_tables = {"poi_embed": POI_EMBED, "road_embed": ROAD_EMBED}
    monkeypatch.setattr(conf, "UniteXianDataset", _fake_dataset(city_tables))
    monkeypatch.setattr(conf, "UniteXianEmbeddingDataset", _fake_dataset(embed_tables))
    out = tmp_path / "pym"
    monkeypatch.setattr(
        sys,
        "argv",
        ["transfertraj_assets", "--city", "xian", "--output-dir", str(out)],
    )

    records = []

    class _Collect(logging.Handler):
        def emit(self, record):
            records.append(record)

    trajdl_logger = logging.getLogger("trajdl")
    handler = _Collect(level=logging.INFO)
    old_level = trajdl_logger.level
    trajdl_logger.addHandler(handler)
    trajdl_logger.setLevel(logging.INFO)
    try:
        with warnings.catch_warnings():
            warnings.simplefilter("ignore", RuntimeWarning)  # 模块已在 sys.modules
            runpy.run_module(tta.__name__, run_name="__main__")
    finally:
        trajdl_logger.removeHandler(handler)
        trajdl_logger.setLevel(old_level)

    assert (out / "config.json").is_file()
    done = [r for r in records if "[transfertraj-assets] done" in r.getMessage()]
    assert len(done) == 1
    assert done[0].name == "trajdl.datasets.open_source.transfertraj_assets"


def test_main_rejects_unknown_city(monkeypatch):
    monkeypatch.setattr(
        sys, "argv", ["transfertraj_assets", "--city", "porto", "--output-dir", "x"]
    )
    with pytest.raises(SystemExit):
        tta.main()


def test_coord_transform_reexport_is_same_object():
    assert (
        trajdl.algorithms.transfertraj.coord_transform_GPS_UTM
        is trajdl.utils.geo.coord_transform_GPS_UTM
    )
