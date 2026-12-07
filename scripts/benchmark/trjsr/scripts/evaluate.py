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

"""Compute TrjSR mean-rank metrics from pre-computed embeddings.

Strictly aligned with the official ``mutilprocess_test.py`` so that the
printed ``mean rank`` numbers are directly comparable to the official
paper / log output.

Official semantics (re-derived from the source):

- L1 (Manhattan) distance between query embedding and every db embedding.
- Ground-truth match for ``query[i]`` is ``db[i]`` (paired by row index;
  produced by the even/odd point split in ``generate_eval_data.py``).
- Rank is **0-indexed**: it is the position of the GT distance in the
  ascending-sorted ``dist`` array, with ties resolved by taking the
  **last** matching index (``np.where(np.sort(d) == gt)[0][-1]``).
  Equivalent closed form used here::

      rank = (count of d  < gt) + (count of d == gt) - 1

  In particular ``rank == 0`` means the GT is uniquely the closest db
  embedding; ``rank == k`` means there are ``k`` distractors that are
  at least as close as the GT.

- Two evaluation modes (matching the official run):

  1. **Per-transform** mean rank over all 13 ``<transform>_<rate>`` files,
     using the full DB (= 100_000 official records).
  2. **DB-size ablation** on ``downsample_0.0`` only, with ``amount`` ∈
     ``{0, 20k, 40k, 60k, 80k}``. The reported ``db_size`` follows the
     official log convention ``dbnum - amount`` where ``dbnum = 101_000``
     (i.e. it includes the 1000 query slots that lived alongside the db
     in the official ``traj_set`` file). The actual number of db rows
     ranked against is ``db_size - 1000``.

GPU is used opportunistically (``torch.cdist`` on cuda) for the
distance matrix; falls back to CPU otherwise.
"""

import argparse
from pathlib import Path
from typing import List, Optional, Tuple

import numpy as np
import torch
from trajdl.metrics.rank import mean_rank_trjsr

# ── Constants (mirror official mutilprocess_test.py) ─────────────────────────
ALL_TRANSFORM_NAMES: List[str] = [
    "downsample_0.0",
    "downsample_0.2",
    "downsample_0.3",
    "downsample_0.4",
    "downsample_0.5",
    "downsample_0.6",
    "downsample_0.7",
    "distort_0.2",
    "distort_0.3",
    "distort_0.4",
    "distort_0.5",
    "distort_0.6",
    "distort_0.7",
]
# Official log convention: db_size label = OFFICIAL_DBNUM - amount, where
# OFFICIAL_DBNUM = 1000 (query) + 100_000 (db) = 101_000 (the row count of
# the official ``traj_set`` tensor that mixes query and db together).
OFFICIAL_DBNUM = 101_000
DEFAULT_DB_SIZE_AMOUNTS: List[int] = [0, 20_000, 40_000, 60_000, 80_000]


# ── Embedding loading ────────────────────────────────────────────────────────
def _load_pair(emb_dir: Path, name: str) -> Optional[Tuple[np.ndarray, np.ndarray]]:
    q_path = emb_dir / f"{name}_query.npy"
    d_path = emb_dir / f"{name}_db.npy"
    if not (q_path.exists() and d_path.exists()):
        return None
    return np.load(q_path), np.load(d_path)


# ── Mean rank computation ────────────────────────────────────────────────────
# The mean-rank math lives in the public library since wave-6 batch-B Task 1
# (verbatim extraction, see trajdl.metrics.rank.mean_rank_trjsr): L1 distance,
# last-among-ties, 0-indexed, float64.  The float32 tie-drift guard comment
# travels with the extracted body.


# ── Reporting helpers ────────────────────────────────────────────────────────
def _eval_per_transform(
    emb_dir: Path,
    transforms: List[str],
    device: torch.device,
) -> None:
    print("\n=== Per-transform mean rank (full DB) ===")
    print(f"{'transform':<20s} {'num_query':>10s} {'num_db':>10s} {'mean_rank':>12s}")
    print("-" * 56)
    for name in transforms:
        pair = _load_pair(emb_dir, name)
        if pair is None:
            print(f"{name:<20s} {'-':>10s} {'-':>10s} {'(missing)':>12s}")
            continue
        q, d = pair
        mr = mean_rank_trjsr(q, d, device)
        print(f"{name:<20s} {q.shape[0]:>10d} {d.shape[0]:>10d} {mr:>12.4f}")
        print(f"mean_rank: {mr:.4f}")  # grep-friendly line (cloud job log)


def _eval_db_size_ablation(
    emb_dir: Path,
    base_name: str,
    db_size_amounts: List[int],
    device: torch.device,
) -> None:
    pair = _load_pair(emb_dir, base_name)
    if pair is None:
        print(f"\n[skip] db-size ablation: {base_name} embeddings not found")
        return

    q, d = pair
    full_db = d.shape[0]
    # Official log convention: label = OFFICIAL_DBNUM - amount = (1000 query +
    # 100_000 db) - amount. The actual ranked db count is label - 1000.
    print(
        f"\n=== DB-size ablation on {base_name} "
        f"(full DB = {full_db}, label = OFFICIAL_DBNUM - amount) ==="
    )
    print(f"{'db_size':>10s} {'amount':>10s} {'ranked_db':>10s} {'mean_rank':>12s}")
    print("-" * 46)
    for amount in db_size_amounts:
        ranked_db = full_db - amount
        if ranked_db < q.shape[0]:
            print(
                f"{OFFICIAL_DBNUM - amount:>10d} {amount:>10d} "
                f"{ranked_db:>10d} {'(too small)':>12s}"
            )
            continue
        mr = mean_rank_trjsr(q, d[:ranked_db], device)
        db_size_label = OFFICIAL_DBNUM - amount
        print(f"{db_size_label:>10d} {amount:>10d} {ranked_db:>10d} {mr:>12.4f}")
        print(f"mean_rank: {mr:.4f}")  # grep-friendly line (matches official log)


# ── Main ─────────────────────────────────────────────────────────────────────
def main() -> None:
    parser = argparse.ArgumentParser(description="Compute TrjSR mean-rank metrics")
    parser.add_argument(
        "--embeddings_dir",
        type=str,
        required=True,
        help="Directory with <transform>_<rate>_{query,db}.npy "
        "(produced by generate_embeddings.py).",
    )
    parser.add_argument(
        "--transforms",
        type=str,
        nargs="*",
        default=None,
        help="Subset of transforms to evaluate (default: all 13).",
    )
    parser.add_argument(
        "--ablation_base",
        type=str,
        default="downsample_0.0",
        help="Transform name for the DB-size ablation (default: downsample_0.0).",
    )
    parser.add_argument(
        "--ablation_amounts",
        type=int,
        nargs="*",
        default=DEFAULT_DB_SIZE_AMOUNTS,
        help="`amount` values for the DB-size ablation; db_size = full_db - amount. "
        "Default: [0, 20000, 40000, 60000, 80000] (matches official).",
    )
    parser.add_argument(
        "--no_ablation",
        action="store_true",
        help="Skip the DB-size ablation step.",
    )
    parser.add_argument(
        "--device",
        type=str,
        default="cuda" if torch.cuda.is_available() else "cpu",
    )
    args = parser.parse_args()

    emb_dir = Path(args.embeddings_dir)
    if not emb_dir.exists():
        raise FileNotFoundError(f"Embeddings dir not found: {emb_dir}")

    transforms = args.transforms or ALL_TRANSFORM_NAMES
    device = torch.device(args.device)
    print(f"Device: {device}")
    print(f"Embeddings dir: {emb_dir}")

    _eval_per_transform(emb_dir, transforms, device)

    if not args.no_ablation:
        _eval_db_size_ablation(
            emb_dir, args.ablation_base, args.ablation_amounts, device
        )


if __name__ == "__main__":
    main()
