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

"""Materialize TransferTraj's poi/road embedding assets (shared by pre-training and evaluation).

Outputs (under ``output_dir``):
- poi_embed.npy / road_embed.npy: float32 (same basis as the source's main.py ``.float()``)
- poi_coors.npy / road_coors.npy: float32 UTM coordinates (converted to float32
  after GPS->UTM, same basis as the source's ``torch.tensor(...).float()``)
- config.json: metadata needed on the evaluation side, such as utm_zone

The embedding tables are sorted by id ascending and aligned with the pois/road_info
row numbers (#194 semantics, consistent with the source's md5 verification).

Usage::

    python -m trajdl.datasets.open_source.transfertraj_assets \\
        --city chengdu --output-dir output/chengdu/transfertraj
"""

import argparse
import json
import logging
from pathlib import Path

import numpy as np

from ...utils.geo import coord_transform_GPS_UTM
from .conf import (
    UniteChengduDataset,
    UniteChengduEmbeddingDataset,
    UniteXianDataset,
    UniteXianEmbeddingDataset,
)

# Explicit name: under ``python -m`` ``__name__`` is ``"__main__"``, which would
# detach this logger from the ``trajdl`` hierarchy and silence the done line.
logger = logging.getLogger("trajdl.datasets.open_source.transfertraj_assets")

UTM_ZONES = {"chengdu": 48, "xian": 49}


def _sorted_embedding(embed_ds, table: str) -> np.ndarray:
    """Embedding table sorted by ``id`` ascending, ``id`` column dropped, float32.

    Reads the fixed-size vector column (``Array(float64, 64)``): the polars
    ``Array`` dtype converts straight to an (n, 64) block, replacing the
    retired 64-wide ``embed_0..63`` frame face.
    """
    return (
        embed_ds.load(table=table, return_as="pl")
        .sort("id")["embed"]
        .to_numpy()
        .astype(np.float32)
    )


def build_transfertraj_assets(city: str, output_dir: Path) -> None:
    """Write the four ``.npy`` assets and ``config.json`` for ``city`` under ``output_dir``.

    Parameters
    ----------
    city : str
        ``"chengdu"`` (UTM zone 48) or ``"xian"`` (UTM zone 49).
    output_dir : Path
        Target directory, created if absent.
    """
    if city not in UTM_ZONES:
        raise ValueError(f"city must be one of {sorted(UTM_ZONES)}, got {city!r}")
    city_ds = {"chengdu": UniteChengduDataset, "xian": UniteXianDataset}[city]()
    embed_ds = {
        "chengdu": UniteChengduEmbeddingDataset,
        "xian": UniteXianEmbeddingDataset,
    }[city]()

    pois = city_ds.load(table="pois", return_as="pl")
    road_info = city_ds.load(table="road_info", return_as="pl")
    poi_embed = _sorted_embedding(embed_ds, "poi_embed")
    road_embed = _sorted_embedding(embed_ds, "road_embed")
    assert len(poi_embed) == len(
        pois
    ), f"poi embed/coords row count mismatch: {len(poi_embed)} vs {len(pois)}"
    assert len(road_embed) == len(
        road_info
    ), f"road embed/coords row count mismatch: {len(road_embed)} vs {len(road_info)}"

    zone = UTM_ZONES[city]
    poi_coors = pois.select(["lng", "lat"]).to_numpy().astype(np.float64)
    poi_coors = coord_transform_GPS_UTM(poi_coors.copy(), zone).astype(np.float32)
    road_coors = (
        road_info.select(["road_lng", "road_lat"]).to_numpy().astype(np.float64)
    )
    road_coors = coord_transform_GPS_UTM(road_coors.copy(), zone).astype(np.float32)

    out = Path(output_dir)
    out.mkdir(parents=True, exist_ok=True)
    np.save(out / "poi_embed.npy", poi_embed)
    np.save(out / "poi_coors.npy", poi_coors)
    np.save(out / "road_embed.npy", road_embed)
    np.save(out / "road_coors.npy", road_coors)
    (out / "config.json").write_text(
        json.dumps(
            {
                "city": city,
                "utm_zone": zone,
                "n_poi": len(poi_coors),
                "n_road": len(road_coors),
                "embed_dim": int(poi_embed.shape[1]),
            },
            indent=2,
        )
    )
    logger.info(f"=== [transfertraj-assets] done -> {out} (zone={zone})")


def main() -> None:
    parser = argparse.ArgumentParser(description="TransferTraj assets materialization")
    parser.add_argument("--city", required=True, choices=sorted(UTM_ZONES))
    parser.add_argument("--output-dir", required=True)
    args = parser.parse_args()
    build_transfertraj_assets(args.city, Path(args.output_dir))


if __name__ == "__main__":
    main()
