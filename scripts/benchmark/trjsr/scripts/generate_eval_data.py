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

"""Generate TrjSR evaluation datasets (query / db × downsample / distort).

Strictly aligned with the official ``dataset.py::test_data`` +
``generate_data.py::readfile``:

1. Take ``NUM_EVAL`` (=101_000) trajectories from ``eval_trajs/`` and split
   each trajectory into the even-indexed points ``traj[::2]`` and the odd-indexed
   points ``traj[1::2]``.

   - The first ``NUM_QUERY`` (=1000) trajectories contribute their even
     points to ``query`` AND their odd points to ``db[0:1000]`` (these 1000
     odd-point records are the ground-truth match for each query).
   - The remaining ``NUM_EVAL - NUM_QUERY`` (=100_000 - 1000 = 99_000)
     trajectories contribute only their odd points, taking ``db`` slots
     ``[1000:100000)``.

   The resulting ``db`` therefore has exactly ``NUM_DB`` (=100_000) records,
   matching the official setup byte-for-byte (``dataset.py::test_data``
   loops ``for i in range(num - querynum) = range(100000)``).

2. Apply degradation transforms — strictly using **official numpy/random**
   logic (NOT our Rust ops, which use a different RNG) so the resulting
   evaluation datasets are bit-for-bit comparable to the official paper:

   - ``downsample(seq, rate)``: keep point if ``randint(0, 9) / 10 >= rate``,
     retry until length >= 10.
   - ``distort(seq, rate)``:    if ``randint(0, 9) / 10 < rate``, displace
     point by ``100 * np.random.normal()`` meters (Web Mercator).

3. Save each (query/db × rate × type) combination as a single
   ``TrajectoryDataset`` directory so downstream embedding generation can
   reuse the existing Arrow-based loader.

Outputs (under ``--output_dir``)::

    eval_pairs/
    ├── downsample_0.0/
    │   ├── query/   (TrajectoryDataset, NUM_QUERY=1000   records)
    │   └── db/      (TrajectoryDataset, NUM_DB  =100_000 records)
    ├── downsample_0.2/
    ├── ...
    ├── downsample_0.7/
    ├── distort_0.2/
    ├── ...
    └── distort_0.7/

Note that ``downsample_0.0`` is the un-degraded baseline; there is no
separate ``distort_0.0`` (it would be identical to ``downsample_0.0``).
"""

import argparse
import math
import random
from pathlib import Path
from typing import List

import numpy as np
from tqdm import tqdm
from trajdl import CoordinateSystem, Trajectory
from trajdl.datasets import TrajectoryDataset
from trajdl.trajdl_rust import TrajectoryView

# ── Constants (must match the official generate_data.py + samples.py) ────────
NUM_QUERY = 1000
NUM_EVAL = 101_000
NUM_DB = NUM_EVAL - NUM_QUERY  # = 100_000, matches official dataset.py::test_data
DOWNSAMPLE_RATES = [0.0, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7]
DISTORT_RATES = [0.2, 0.3, 0.4, 0.5, 0.6, 0.7]
DISTORT_SIGMA_METERS = 100.0
RANDOM_SEED = 3  # official: random.seed(3); np.random.seed(3)
MIN_DOWNSAMPLE_LEN = 10  # official: while len(sample_seq) < 10

# ── Spherical Web Mercator (matches official utils.lonlat2meters) ────────────
# We deliberately re-implement the conversion in Python to match the official
# code byte-for-byte (the official does NOT use our Rust to_web_mercator).
_SEMIMAJOR_AXIS = 6378137.0
_DEG_TO_RAD = 0.017453292519943295
_MERCATOR_K = 3189068.5


def _lonlat2meters(lon: float, lat: float) -> tuple[float, float]:
    east = lon * _DEG_TO_RAD
    north = lat * _DEG_TO_RAD
    t = math.sin(north)
    return _SEMIMAJOR_AXIS * east, _MERCATOR_K * math.log((1 + t) / (1 - t))


def _meters2lonlat(x: float, y: float) -> tuple[float, float]:
    lon = x / _SEMIMAJOR_AXIS / _DEG_TO_RAD
    t = math.exp(y / _MERCATOR_K)
    lat = math.asin((t - 1) / (t + 1)) / _DEG_TO_RAD
    return lon, lat


# ── Official degradation operators (numpy / random, bit-for-bit aligned) ─────
def _downsample(seq: np.ndarray, rate: float) -> np.ndarray:
    """Keep each point with probability ``1 - rate`` (using ``randint(0,9)/10``).

    Mirrors the official ``downsample`` in ``generate_data.py``: the loop
    re-rolls until the resulting trajectory has at least 10 points.
    """
    if rate <= 0.0:
        return seq
    sample: List[np.ndarray] = []
    while len(sample) < MIN_DOWNSAMPLE_LEN:
        sample = []
        for item in seq:
            if random.randint(0, 9) / 10 >= rate:
                sample.append(item)
    return np.asarray(sample, dtype=np.float64)


def _distort(seq: np.ndarray, rate: float) -> np.ndarray:
    """Displace each point with probability ``rate`` by ``100·N(0,1)`` meters.

    Mirrors the official ``distort`` in ``generate_data.py``: distortion is
    applied in Web Mercator space, then converted back to WGS84.
    """
    if rate <= 0.0:
        return seq
    out = []
    for item in seq:
        if random.randint(0, 9) / 10 < rate:
            x, y = _lonlat2meters(float(item[0]), float(item[1]))
            x = x + DISTORT_SIGMA_METERS * np.random.normal()
            y = y + DISTORT_SIGMA_METERS * np.random.normal()
            lon, lat = _meters2lonlat(x, y)
            out.append(np.array([lon, lat], dtype=np.float64))
        else:
            out.append(np.asarray(item, dtype=np.float64))
    return np.asarray(out, dtype=np.float64)


# ── Eval split ───────────────────────────────────────────────────────────────
def _split_query_db(
    eval_views: List["TrajectoryView"], num_query: int, num_db: int
) -> tuple[List[np.ndarray], List[np.ndarray]]:
    """Produce official (query, db) split: ``traj[::2]`` and ``traj[1::2]``.

    Mirrors official ``dataset.py::test_data``:

    - Iterate the first ``num_db`` (=100_000 by default) eval trajectories.
    - First ``num_query`` (=1000) trajectories contribute their even points
      to ``query`` AND their odd points to ``db[0:num_query]`` (these 1000
      records are the ground-truth match for each query, paired by index).
    - The remaining ``num_db - num_query`` trajectories contribute only
      their odd points to ``db[num_query:num_db]``.

    Result: ``len(query) == num_query`` and ``len(db) == num_db``.
    """
    if len(eval_views) < num_db:
        raise ValueError(
            f"need at least {num_db} eval trajectories, got {len(eval_views)}"
        )
    if num_db < num_query:
        raise ValueError(f"num_db ({num_db}) must be >= num_query ({num_query})")

    query: List[np.ndarray] = []
    db: List[np.ndarray] = []
    for i in tqdm(range(num_db), desc="Splitting eval trajs into query/db"):
        # ``view.seq`` is List[List[float]] in WGS84 — match the official
        # generate_data.py which works on np.ndarray of shape (N, 2).
        coords = np.asarray(eval_views[i].seq, dtype=np.float64)
        even = coords[::2]
        odd = coords[1::2]
        if i < num_query:
            query.append(even)
        db.append(odd)
    return query, db


def _save_pair(
    query_arrays: List[np.ndarray],
    db_arrays: List[np.ndarray],
    out_dir: Path,
) -> None:
    """Persist a (query, db) pair as two ``TrajectoryDataset`` directories."""
    out_dir.mkdir(parents=True, exist_ok=True)

    def to_trajectory_iter(arrays: List[np.ndarray]):
        for idx, coords in enumerate(arrays):
            yield Trajectory.from_numpy(
                coords, CoordinateSystem.Wgs84, entity_id=str(idx)
            )

    TrajectoryDataset.init_from_seqs(to_trajectory_iter(query_arrays)).save(
        out_dir / "query"
    )
    TrajectoryDataset.init_from_seqs(to_trajectory_iter(db_arrays)).save(out_dir / "db")


def _apply_and_save(
    query: List[np.ndarray],
    db: List[np.ndarray],
    transform: str,
    rate: float,
    out_root: Path,
) -> None:
    """Apply one degradation transform to (query, db) and save to disk."""
    sub_dir = out_root / f"{transform}_{rate}"
    if (sub_dir / "query").exists() and (sub_dir / "db").exists():
        print(f"  [skip] {sub_dir.name} already exists")
        return

    if transform == "downsample":
        q_out = [
            _downsample(seq, rate)
            for seq in tqdm(query, desc=f"  q {transform}_{rate}")
        ]
        d_out = [
            _downsample(seq, rate) for seq in tqdm(db, desc=f"  d {transform}_{rate}")
        ]
    elif transform == "distort":
        q_out = [
            _distort(seq, rate) for seq in tqdm(query, desc=f"  q {transform}_{rate}")
        ]
        d_out = [
            _distort(seq, rate) for seq in tqdm(db, desc=f"  d {transform}_{rate}")
        ]
    else:
        raise ValueError(f"unknown transform: {transform}")

    _save_pair(q_out, d_out, sub_dir)
    print(f"  [saved] {sub_dir.name}: query={len(q_out)} db={len(d_out)}")


# ── Main ─────────────────────────────────────────────────────────────────────
def main() -> None:
    parser = argparse.ArgumentParser(description="Generate TrjSR eval data")
    parser.add_argument(
        "--data_dir",
        type=str,
        required=True,
        help="Preprocessing output dir (must contain eval_trajs/).",
    )
    parser.add_argument(
        "--output_dir",
        type=str,
        default=None,
        help="Where to write eval_pairs/ (default: <data_dir>/eval_pairs).",
    )
    parser.add_argument(
        "--num_eval",
        type=int,
        default=NUM_EVAL,
        help="How many eval trajs to load (default: 101000, official setting). "
        "If eval_trajs/ has fewer records (e.g. small-dataset mode), the "
        "actual number is clamped down.",
    )
    parser.add_argument(
        "--num_query",
        type=int,
        default=NUM_QUERY,
        help="How many trajs contribute to the query set (default: 1000).",
    )
    parser.add_argument(
        "--num_db",
        type=int,
        default=NUM_DB,
        help="How many trajs contribute to the db set (default: 100000, "
        "matches official dataset.py::test_data). Must be >= num_query. "
        "The first num_query db slots are GT-paired with query; the "
        "remaining num_db - num_query slots are distractors.",
    )
    args = parser.parse_args()

    data_dir = Path(args.data_dir)
    eval_path = data_dir / "eval_trajs"
    if not eval_path.exists():
        raise FileNotFoundError(
            f"eval_trajs/ not found at {eval_path}. Run preprocessing.sh first."
        )

    output_dir = Path(args.output_dir) if args.output_dir else data_dir / "eval_pairs"
    output_dir.mkdir(parents=True, exist_ok=True)

    print(f"Loading eval trajectories from {eval_path}…")
    eval_dataset = TrajectoryDataset.load(str(eval_path))
    total = len(eval_dataset)
    use_n = min(args.num_eval, total)
    use_q = min(args.num_query, use_n)
    use_db = min(args.num_db, use_n)
    if use_db < use_q:
        use_db = use_q
    print(
        f"  total available: {total}, loading: {use_n} " f"(query={use_q}, db={use_db})"
    )

    # Use zero-copy views to access coordinate arrays for the numpy-based
    # degradation transforms.
    eval_views: List["TrajectoryView"] = [
        eval_dataset.get_view(i) for i in tqdm(range(use_n), desc="Loading eval trajs")
    ]

    print("Splitting into query / db (even / odd points)…")
    query, db = _split_query_db(eval_views, num_query=use_q, num_db=use_db)
    print(f"  query: {len(query)}, db: {len(db)}")

    # Reproducibility: official uses random.seed(3) & np.random.seed(3)
    print(f"Setting random seeds to {RANDOM_SEED} (official setting)…")
    random.seed(RANDOM_SEED)
    np.random.seed(RANDOM_SEED)

    print("\n=== Generating downsample variants ===")
    for rate in DOWNSAMPLE_RATES:
        _apply_and_save(query, db, "downsample", rate, output_dir)

    print("\n=== Generating distort variants ===")
    for rate in DISTORT_RATES:
        _apply_and_save(query, db, "distort", rate, output_dir)

    print(f"\nDone. Output: {output_dir}")


if __name__ == "__main__":
    main()
