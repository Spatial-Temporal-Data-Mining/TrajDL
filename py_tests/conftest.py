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

import os
import tempfile
from pathlib import Path
from typing import List

import polars as pl
import pytest
from trajdl import (
    Coordinate,
    CoordinateSystem,
    LocSeq,
    RectangleBoundary,
    SimpleGridSystem,
    Trajectory,
)
from trajdl.datasets import LocSeqDataset, TrajectoryDataset
from trajdl.tokenizers import LocSeqTokenizer, T2VECTokenizer, TrajCLTokenizer

# Scratch output directory for test artifacts (shared via imports from the
# files below); no longer a corpus staging area — the session fixtures read
# the committed excerpts instead.
FOLDER = Path(tempfile.gettempdir()) / "trajdl" / "output" / "tests"
os.makedirs(FOLDER, exist_ok=True)

# Committed cache excerpts (see py_tests/fixtures/README.md): the session
# fixtures below build on these pinned frames instead of the shared live
# cache directory (~/.cache/trajdl/dataset), so the default test face is
# hermetic — green on any machine with an empty cache dir, and it can never
# read a foreign process's mid-write or self-heal rebuild.
FIXTURES_DIR = Path(__file__).resolve().parent / "fixtures"
GOWALLA_AGG_FIXTURE = FIXTURES_DIR / "gowalla_agg_df.parquet"
PORTO_TRAJ_FIXTURE = FIXTURES_DIR / "traj_sample_df.parquet"


@pytest.fixture(scope="session", autouse=True)
def test_locseqs() -> List[LocSeq]:
    agg_df = pl.read_parquet(GOWALLA_AGG_FIXTURE)
    return [
        LocSeq.from_list(seq=loc_list, entity_id=user_id)
        for user_id, loc_list in agg_df.iter_rows()
    ]


@pytest.fixture(scope="session", autouse=True)
def test_locseq_dataset(test_locseqs: List[LocSeq]) -> LocSeqDataset:
    return LocSeqDataset.init_from_seqs(test_locseqs)


@pytest.fixture(scope="session", autouse=True)
def locseq_tokenizer(test_locseqs: List[LocSeq]) -> LocSeqTokenizer:
    """
    构建一个简单的LocSeqTokenizer
    """
    return LocSeqTokenizer.fit(splits=[test_locseqs], count_start_end_token=True)


@pytest.fixture(scope="session", autouse=True)
def traj_samples() -> List[Trajectory]:
    trajs = pl.read_parquet(PORTO_TRAJ_FIXTURE)["POLYLINE"]
    return [
        Trajectory.from_numpy(
            traj.to_numpy(),
            CoordinateSystem.Wgs84,
            entity_id=str(sample_idx),
        )
        for sample_idx, traj in enumerate(trajs)
    ]


@pytest.fixture(scope="session", autouse=True)
def test_trajectory_dataset(traj_samples: List[Trajectory]) -> TrajectoryDataset:
    return TrajectoryDataset.init_from_seqs(traj_samples)


@pytest.fixture(scope="session", autouse=True)
def t2vec_tokenizer(traj_samples: List[Trajectory]) -> T2VECTokenizer:
    gps_boundary = RectangleBoundary(
        min_point=Coordinate.Wgs84(-8.735152, 40.953673),
        max_point=Coordinate.Wgs84(-8.156309, 41.307945),
    )
    web_mercator_boundary = gps_boundary.to_web_mercator()
    web_grid = SimpleGridSystem(
        boundary=web_mercator_boundary, step_x=100.0, step_y=100.0
    )

    return T2VECTokenizer.fit(
        web_grid=web_grid,
        gps_boundary=gps_boundary,
        splits=[traj_samples],
        max_vocab_size=40000,
        min_freq=100,
        with_kd_tree=True,
    )


@pytest.fixture(scope="session", autouse=True)
def trajcl_tokenizer(traj_samples: List[Trajectory]) -> TrajCLTokenizer:
    """Create a TrajCLTokenizer for testing.

    TrajCL relies on Node2Vec / cell_embeddings.pt whose row order is
    column-major (``cell_id = i_x * num_y_grids + i_y``), so the grid is built
    with ``column_major=True`` to make tokenizer ids align with that row order.
    """
    gps_boundary = RectangleBoundary(
        min_point=Coordinate.Wgs84(-8.735152, 40.953673),
        max_point=Coordinate.Wgs84(-8.156309, 41.307945),
    )
    web_mercator_boundary = gps_boundary.to_web_mercator()
    web_grid = SimpleGridSystem(
        boundary=web_mercator_boundary,
        step_x=100.0,
        step_y=100.0,
        column_major=True,
    )

    # Note: ``traj_samples`` is intentionally unused — TrajCL's vocab is the
    # entire grid (see TrajCLTokenizer docstring), so fit only needs web_grid.
    _ = traj_samples
    return TrajCLTokenizer.fit(web_grid=web_grid)


# ---------------------------------------------------------------------------
# Keep-private test seams (underscore-discipline).
#
# The three objects below are deliberately underscore-private in the product
# (implementation caches / internal bases, not wire contract), but lock tests
# must touch them.  The underscore discipline forbids the tests from
# importing the private names
# directly, so they arrive through these plain-named fixtures; this file is
# the one closed-set whitelist entry of the underscore-discipline gate
# (py_tests/compliance/test_underscore_discipline.py).  Fixtures return
# the objects lazily so unrelated test sessions pay nothing.
# ---------------------------------------------------------------------------


@pytest.fixture
def deepmove_row_store():
    """Return the DeepMove ``_RowStore`` pre-encoded-view class (private)."""
    from trajdl.datasets.modules.deepmove import _RowStore

    return _RowStore


@pytest.fixture
def unite_h_dataset_base():
    """Return the UniTE h5 ``_UniteHDataset`` intermediate base (private)."""
    from trajdl.datasets.open_source.conf_unite import _UniteHDataset

    return _UniteHDataset


@pytest.fixture
def author_h5_loader():
    """Return a pandas anchor of the pek author-frame conversion.

    The product's author-frame ingestion reads through the shared
    ``h5_frame.read_fixed_frame_store``; this fixture keeps an
    independent pandas copy of the same conversion (read the fixed layout,
    coerce ``datetime`` to a timestamp, keep the authors' column names) so
    the pinned ``pek.h5`` digest checks stay honest — a regression on either
    side shows up as a disagreement.  The cache zero-debt rebuild wave's CTLE-
    PEK column rename retired the historical ``poi_id`` -> ``latlng`` alias,
    so the anchor keeps the true name too.
    """
    pytest.importorskip("pandas")
    import pandas as pd

    def load_from_hdf5(filename):
        raw = pd.read_hdf(filename, key="data")
        if not pd.api.types.is_datetime64_any_dtype(raw["datetime"]):
            raw["datetime"] = pd.to_datetime(raw["datetime"])
        labels = "poi_id" if "poi_id" in raw.columns else "latlng"
        return raw[["user_id", labels, "datetime"]]

    return load_from_hdf5
