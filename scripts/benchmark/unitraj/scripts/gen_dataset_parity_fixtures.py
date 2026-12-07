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

"""Generate the UniTraj dataset-level parity fixtures (output snapshots of the old pickle implementation).

Run once before the Arrow rework to lock, under a fixed RNG seed, the complete
per-sample output of the old ``TrajectoryDataset`` (the pre-migration
implementation inside modules/unitraj.py; snapshot kept as the product-internal
module python/trajdl/datasets/modules/unitraj_legacy.py); the reworked L3
adapter (arrow/ext/unitraj.py) must reproduce it bit-for-bit.

The fixtures additionally embed the L2-form source data of the first
NUM_SAMPLES rows (flat seq [lon,lat] arrays + ts + offsets, through the same
unitraj_convert.rows_to_trajs conversion), so the parity tests can build the
L2 dataset themselves without depending on the original pickle.

Zero-binary ruling (2026-12): the shipped parity surface is the code-form
golden py_tests/algorithms/parity/gold_unitraj_dataset.py; the npz written
here is a scratch recapture artifact, never a committed blob.  Before
saving, every generated array is cross-checked (digest over its raw bytes)
against the digests pinned in that golden: a mismatch means the corpus or
the conversion face has drifted from the Step-1 capture — attribute the
drift first; re-baselining the golden is a deliberate follow-up flow, never
a silent refresh here.

Usage: uv run --no-sync scripts/benchmark/unitraj/scripts/gen_dataset_parity_fixtures.py \
        /tmp/worldtrace_sample.pkl --allow-third-party-pickle

The input is the authors' third-party pickle: like the conversion CLI, this
generator reads it only behind the explicit ``--allow-third-party-pickle``
trust opt-in (unpickling executes arbitrary code from the file).
"""

import argparse
import hashlib
import random
import sys
from pathlib import Path

import numpy as np
from trajdl.datasets.modules.unitraj_convert import (
    frame_to_polars,
    load_pickle_frame,
    rows_to_trajs,
)
from trajdl.datasets.modules.unitraj_legacy import LegacyUnitrajDataset, Normalize

REPO_ROOT = Path(__file__).resolve().parents[4]
FIXTURES = REPO_ROOT / "py_tests" / "algorithms" / "parity" / "fixtures" / "unitraj"

#: Coordinate statistics of the authors' sample corpus (their released pair).
#: The goldens were captured with this pair; it belongs to the fixture corpus,
#: not to the framework, and regenerating against another corpus means new
#: goldens end to end.
NORM_MEAN = [5.3311563533497974e-05, -7.49477039789781e-05]
NORM_STD = [0.049923088401556015, 0.040688566863536835]
SEEDS = [2029, 2030, 2031, 2032, 2033, 2035, 2069]
# 2029-2033 = benchmark seed 族；2035 首个 draw 落 rdp 掩码分支、2069 落 block
# 分支（逐样本 reseed 下每 seed 分支近固定，需专门补齐掩码分支覆盖）
NUM_SAMPLES = 60
DEFAULT_DATA = "/tmp/worldtrace_sample.pkl"


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Generate the UniTraj dataset-level parity fixtures"
    )
    parser.add_argument(
        "data_path",
        nargs="?",
        default=DEFAULT_DATA,
        help="path to the authors' worldtrace sample pickle",
    )
    parser.add_argument(
        "--allow-third-party-pickle",
        action="store_true",
        help="trust the input pickle: unpickling executes arbitrary code "
        "from the file, so reading a third-party pickle is refused "
        "unless this flag is set",
    )
    args = parser.parse_args()
    data = load_pickle_frame(
        args.data_path, allow_third_party_pickle=args.allow_third_party_pickle
    )
    ds = LegacyUnitrajDataset(data, transform=Normalize(mean=NORM_MEAN, std=NORM_STD))

    out = {"seeds": np.array(SEEDS), "indices": np.arange(NUM_SAMPLES)}
    for seed in SEEDS:
        trajs, intervals, masks, originals, mask_indices = [], [], [], [], []
        for idx in range(NUM_SAMPLES):
            random.seed(seed)
            np.random.seed(seed)
            item = ds[idx]
            trajs.append(item["trajectory"].numpy())
            intervals.append(item["intervals"].numpy())
            masks.append(item["attention_mask"].numpy())
            originals.append(item["original"].numpy())
            mask_indices.append(item["indices"].numpy())
        out[f"traj_{seed}"] = np.stack(trajs)
        out[f"interval_{seed}"] = np.stack(intervals)
        out[f"mask_{seed}"] = np.stack(masks)
        out[f"original_{seed}"] = np.stack(originals)
        out[f"indices_{seed}"] = np.stack(mask_indices)

    # L2 形式源数据（前 NUM_SAMPLES 行，与 outputs 的 idx 对齐）
    trajs = rows_to_trajs(frame_to_polars(data).head(NUM_SAMPLES))
    seq_flat, ts_flat, offsets = [], [], [0]
    for t in trajs:
        seq_flat.extend(t.seq)
        ts_flat.extend(t.ts_seq)
        offsets.append(len(seq_flat))
    out["src_seq_flat"] = np.asarray(seq_flat, dtype=np.float64)
    out["src_ts_flat"] = np.asarray(ts_flat, dtype=np.int64)
    out["src_offsets"] = np.asarray(offsets, dtype=np.int64)

    FIXTURES.mkdir(parents=True, exist_ok=True)
    cross_check_against_golden(out)
    np.savez_compressed(FIXTURES / "unitraj_dataset_parity.npz", **out)
    print(
        f"saved {len(SEEDS)} seeds x {NUM_SAMPLES} samples -> "
        f"{FIXTURES / 'unitraj_dataset_parity.npz'}"
    )


def cross_check_against_golden(out: dict) -> None:
    """Fail the recapture unless every member re-hashes to the shipped golden.

    Digest convention of py_tests/algorithms/parity/gold_unitraj_dataset.py
    (sha256 over the raw little-endian bytes).  The golden is the canonical
    Step-1 capture; drift here means the corpus or the conversion face
    changed, not that the golden may be refreshed in passing.
    """
    sys.path.insert(0, str(REPO_ROOT))
    from py_tests.algorithms.parity.gold_unitraj_dataset import DATASET_GOLD

    assert set(out) == set(DATASET_GOLD), (
        f"member set diverged from gold_unitraj_dataset: "
        f"extra={sorted(set(out) - set(DATASET_GOLD))}, "
        f"missing={sorted(set(DATASET_GOLD) - set(out))}"
    )
    for name, arr in out.items():
        want = DATASET_GOLD[name]["sha256"]
        got = hashlib.sha256(np.ascontiguousarray(arr).tobytes()).hexdigest()
        assert got == want, (
            f"{name} content digest drifted from the Step-1 capture pinned in "
            f"gold_unitraj_dataset (got {got[:12]}..., want {want[:12]}...): "
            f"attribute the corpus/conversion drift first; never re-baseline "
            f"the golden in passing"
        )


if __name__ == "__main__":
    main()
