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
"""WorldTrace bridge calibration: author pickle face ≡ hub face (bit-level).

Fixture contract (mirrors the ``TRAJDL_TEST_PEK_H5`` precedent):

- ``TRAJDL_TEST_WORLDTRACE_SAMPLE`` — path of the authors'
  ``worldtrace_sample.pkl`` (2000-trajectory sample, dev-zone asset, never
  committed).  The fixture rechecks its registered size + SHA-256; a drifted
  asset fails loudly instead of silently skipping.
- ``TRAJDL_TEST_WORLDTRACE_STAGED`` — directory holding the published hub
  window ``trajectory_sample.csv`` (``hf download OpenTrace/WorldTrace
  --repo-type dataset trajectory_sample.csv --local-dir DIR``).

Ladder legs (alignment strategy: hub digest pins -> sample-pickle bridge
calibration of the converter -> end-to-end parity):

1. author face pinned: pickle -> :func:`unitraj_convert.convert` L2 core
   table digests (row count / schema / per-column content digests);
2. hub face pinned: the published window CSV -> hub adapter -> single-row L2
   core digests; the window is byte-identical to corpus entry
   ``Trajectory.zip:data/yuanshao/OpenTrace/Trajectory/7635833.csv``
   (range-extraction evidence in the ingestion report), so this leg pins
   what the corpus face produces per trajectory;
3. bridge calibration: the first N author-sample rows re-emitted in corpus
   CSV shape must convert (frame face and zip face) to a **bit-identical**
   L2 core table — the hub path is calibrated against the replaced path;
4. end-to-end: the unitraj DataModule fed by the two L2 products emits
   identical per-sample tensors (CPU face; GPU pretrain legs run with the
   full corpus on the training cluster).

Honest gap (documented, not hidden): the authors publish no documented
subset correspondence between the 2000 sample rows and hub corpus files, so
a same-trajectory comparison against the live corpus cannot run here.  The
join key exists (the Meta archive's ``geometry`` field carries the same
6-decimal matched coordinates the pickle holds): harvesting it means
streaming Meta.zip / Trajectory.zip (~35 GB, corpus-sized build-machine
work) and pinning the
matched ids, after which
``convert_corpus_zip_to_l2(zip, ids=matched)`` extends leg 3 verbatim.
"""

import os
import re
import zipfile

import numpy as np
import polars as pl
import pyarrow.parquet as pq
import pytest
import torch
from trajdl.datasets import TrajectoryDataset
from trajdl.datasets.modules.unitraj import UnitrajDataModule
from trajdl.datasets.modules.unitraj_convert import (
    convert,
    frame_to_polars,
    load_pickle_frame,
    rows_to_trajs,
)
from trajdl.datasets.open_source import worldtrace as wt
from trajdl.datasets.open_source.hasher import Hasher

FIXTURE_ENV = "TRAJDL_TEST_WORLDTRACE_SAMPLE"
STAGED_ENV = "TRAJDL_TEST_WORLDTRACE_STAGED"
needs_sample = pytest.mark.skipif(
    not os.environ.get(FIXTURE_ENV),
    reason=(
        f"{FIXTURE_ENV} not set (dev-zone authors' worldtrace_sample.pkl; "
        "hermetic CI skips)"
    ),
)
needs_staged = pytest.mark.skipif(
    not os.environ.get(STAGED_ENV),
    reason=(
        f"{STAGED_ENV} not set (staged hub window trajectory_sample.csv; "
        "hermetic CI skips)"
    ),
)

TWIN_ROWS = 8

#: Coordinate statistics of the authors' sample corpus (corpus property; the
#: framework no longer carries a fallback pair).
NORM_MEAN = [5.3311563533497974e-05, -7.49477039789781e-05]
NORM_STD = [0.049923088401556015, 0.040688566863536835]

# Leg 1 pins: L2 core table of the authors' sample under the P1-gated
# converter (harvested 2026-12-02 from the digest-pinned pickle below).
AUTHOR_ROWS = 2000
AUTHOR_CORE_MMH3 = "3f1efefba3e0fd3d4782904c0f9e4fce"
AUTHOR_COL_MMH3 = {
    "seq": "2a382ea6308fa80e0cb0416fcb58ca21",
    "entity_id": "2432ae10abd0b893fc4f7564a6666a88",
    "start_ts": "2f02b60e9f83fd3c8e741b64ff2ddbdd",
    "ts_seq": "f8a4e1015bcb706a4e0789f5cdd396ab",
}
# Leg 2 pins: single-row L2 core built from the published hub window
# (trajectory_sample.csv, sha256-pinned in trajdl.datasets.open_source.worldtrace).
HUB_SAMPLE_CORE_MMH3 = "8b796e2d0f32d8383131614236db9239"
HUB_SAMPLE_COL_MMH3 = {
    "seq": "d7877f61dd8826e61a6dbb6bf7f1b70b",
    "entity_id": "0d75d58205b57c537e314fcc3f724d6e",
    "start_ts": "451f7cddb6c1f57c39b2f1c601f0812d",
    "ts_seq": "1a25ff330f9c7c0aebb2ccf11f954423",
}
# Leg 3 pin: L2 core table of the first TWIN_ROWS author-sample rows (both
# faces; the equality of the two conversions is the calibration, the digest
# additionally freezes the shared result on top of the pinned pickle).
TWIN_CORE_MMH3 = "74d5fbac1536bab49bf2dc6a28a7c89a"

HEX64 = re.compile(r"^[0-9a-f]{64}$")


@pytest.fixture
def sample_pkl():
    """Path of the authors' sample pickle, rechecked against its pins."""
    path = os.environ.get(FIXTURE_ENV)
    if not path:
        pytest.skip(f"{FIXTURE_ENV} not set")
    assert os.path.isfile(path), f"{FIXTURE_ENV} points to a missing file"
    assert os.path.getsize(path) == wt.WORLDTRACE_SAMPLE_PKL_SIZE
    digest = wt.register_sample_pickle(path, sha256=wt.WORLDTRACE_SAMPLE_PKL_SHA256)
    assert HEX64.match(digest)
    return path


@pytest.fixture
def staged_window_dir():
    path = os.environ.get(STAGED_ENV)
    if not path:
        pytest.skip(f"{STAGED_ENV} not set")
    return wt.hub_sample_csv_path(path)


def _core(out_dir) -> "pq.Table":
    return pq.read_table(os.path.join(str(out_dir), "core_table.parquet"))


def _digests(table) -> tuple:
    hasher = Hasher(hasher_type="mmh3")
    per_col = {
        c: hasher.digest_arrow_stable(table.select([c])) for c in table.schema.names
    }
    return hasher.digest_arrow_stable(table), per_col


@needs_sample
def test_sample_pickle_registration_matches_pin(sample_pkl):
    digest = wt.register_sample_pickle(
        sample_pkl, sha256=wt.WORLDTRACE_SAMPLE_PKL_SHA256
    )
    assert digest == wt.WORLDTRACE_SAMPLE_PKL_SHA256


@needs_sample
def test_author_face_digest_lock(sample_pkl, tmp_path):
    """Leg 1: the trust-gated converter on the author pickle, digests pinned."""
    with pytest.warns(RuntimeWarning, match="arbitrary code"):
        convert(sample_pkl, tmp_path / "l2_author", allow_third_party_pickle=True)
    core = _core(tmp_path / "l2_author")
    assert core.num_rows == AUTHOR_ROWS
    assert core.schema.names == ["seq", "entity_id", "start_ts", "ts_seq"]
    whole, per_col = _digests(core)
    assert whole == AUTHOR_CORE_MMH3
    assert per_col == AUTHOR_COL_MMH3


@needs_staged
def test_hub_sample_window_digest_lock(staged_window_dir, tmp_path):
    """Leg 2: hub window CSV -> hub adapter -> L2 single row, digests pinned."""
    frame = wt.csv_text_to_frame(
        "7635833", staged_window_dir.read_text(encoding="utf-8")
    )
    TrajectoryDataset.init_from_seqs(rows_to_trajs(frame)).save(tmp_path / "l2_hub")
    core = _core(tmp_path / "l2_hub")
    assert core.num_rows == 1
    whole, per_col = _digests(core)
    assert whole == HUB_SAMPLE_CORE_MMH3
    assert per_col == HUB_SAMPLE_COL_MMH3


@needs_sample
def test_bridge_roundtrip_l2_digest_equal(sample_pkl, tmp_path):
    """Leg 3: author rows re-emitted in corpus CSV shape convert bit-identically."""
    frame = frame_to_polars(
        load_pickle_frame(sample_pkl, allow_third_party_pickle=True)
    )
    twins = {
        str(i): wt.frame_row_to_csv_text(str(i), frame, i) for i in range(TWIN_ROWS)
    }
    author_core = _author_core(frame, tmp_path)
    twin_frame = pl.concat(
        [wt.csv_text_to_frame(name, text) for name, text in twins.items()]
    )
    hub_core = _l2_core(rows_to_trajs(twin_frame), tmp_path, "l2_hub_twin")
    # bit-equivalence first (full content), digest pin second (identity freeze)
    assert author_core.equals(hub_core)
    whole, _ = _digests(author_core)
    assert whole == TWIN_CORE_MMH3

    # the corpus ZIP face too: same twins packaged as Trajectory.zip entries
    zip_path = tmp_path / "Trajectory.zip"
    with zipfile.ZipFile(zip_path, "w") as zf:
        for name, text in twins.items():
            zf.writestr(f"{wt.ENTRY_PREFIX_TRAJECTORY}{name}.csv", text)
    wt.convert_corpus_zip_to_l2(zip_path, tmp_path / "l2_zip")
    assert author_core.equals(_core(tmp_path / "l2_zip"))


def _author_core(frame, tmp_path):
    rows = rows_to_trajs(frame.slice(0, TWIN_ROWS))
    return _l2_core(rows, tmp_path, "l2_author_twin")


def _l2_core(rows, tmp_path, name):
    TrajectoryDataset.init_from_seqs(rows).save(tmp_path / name)
    return _core(tmp_path / name)


@needs_sample
def test_datamodule_output_equivalence(sample_pkl, tmp_path):
    """Leg 4 (CPU): DataModule on both L2 products emits identical tensors."""
    import random

    frame = frame_to_polars(
        load_pickle_frame(sample_pkl, allow_third_party_pickle=True)
    )
    twins = {
        str(i): wt.frame_row_to_csv_text(str(i), frame, i) for i in range(TWIN_ROWS)
    }
    _author_core(frame, tmp_path)  # -> tmp_path/l2_author_twin
    zip_path = tmp_path / "Trajectory.zip"
    with zipfile.ZipFile(zip_path, "w") as zf:
        for name, text in twins.items():
            zf.writestr(f"data/yuanshao/OpenTrace/Trajectory/{name}.csv", text)
    wt.convert_corpus_zip_to_l2(zip_path, tmp_path / "l2_zip")

    def outputs(path):
        dm = UnitrajDataModule(
            data_path=str(path),
            batch_size=4,
            num_workers=0,
            norm_mean=NORM_MEAN,
            norm_std=NORM_STD,
        )
        dm.setup()
        torch.manual_seed(7)
        np.random.seed(7)
        random.seed(7)
        ds = dm._sample_dataset()
        return [ds[i] for i in range(len(ds))]

    a = outputs(tmp_path / "l2_author_twin")
    b = outputs(tmp_path / "l2_zip")
    assert len(a) == len(b) == TWIN_ROWS
    for sa, sb in zip(a, b):
        assert sa.keys() == sb.keys()
        for key in sa:
            va, vb = sa[key], sb[key]
            if isinstance(va, torch.Tensor):
                assert torch.equal(va, vb), key
            else:
                assert va == vb, key
