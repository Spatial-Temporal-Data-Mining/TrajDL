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

"""Generate test datasets for TrajCL similarity retrieval evaluation.

This script generates multiple test datasets for evaluating the TrajCL model:
- raw: Original test set split by parity (even points as query, odd as db)
- downsampling: Test set with varying downsampling rates (0.1-0.5)
- distort: Test set with varying distortion rates (0.1-0.5)

The downsampling and distort augmentations call into the Rust implementations
``trajdl.ops.random_subsample`` and ``trajdl.ops.truncated_gaussian_distort``,
which are equivalent in semantics to the original TrajCL functions
``utils/preprocessing_porto.py::_downsample_dataset`` and ``::_distort_dataset``.

Note on randomness
------------------
The downsampling and distort augmentations call the Rust ops
``trajdl.ops.random_subsample`` and ``trajdl.ops.truncated_gaussian_distort``,
which draw from a shared Rust-side RNG. Passing ``--seed`` seeds the
Python-side RNGs AND the Rust-side shared RNG (via
``trajdl.ops.seed_augmentation_rng``), so the generated testsets are
bit-identical across runs. The raw dataset (parity split) involves no RNG
and is always deterministic.

For data randomness
isolation, canonical evaluation testsets must be generated ONCE with a
fixed seed and then shared by every run of every implementation. Omitting
``--seed`` is only appropriate for variance-quantification experiments.

Usage:
    python scripts/generate_test_data.py --output_folder /path/to/output --seed 42
"""

import argparse
import os
import random
from typing import List, Tuple

import numpy as np
import polars as pl
from trajdl import Trajectory, TrajectoryView
from trajdl.datasets import TrajectoryDataset
from trajdl.ops import (
    random_subsample,
    seed_augmentation_rng,
    split_trajectory_by_parity,
    truncated_gaussian_distort,
)


def generate_raw_dataset(
    trajs: List[TrajectoryView],
    n_query: int = 1000,
) -> Tuple[List[Trajectory], List[Trajectory]]:
    """Generate raw test dataset by splitting trajectories by parity.

    Even-indexed points -> query, Odd-indexed points -> db.
    Returns Trajectory objects to preserve coordinate system information.

    Parameters
    ----------
    trajs : List[TrajectoryView]
        List of trajectories
    n_query : int
        Number of query trajectories (default: 1000)

    Returns
    -------
    Tuple[List[Trajectory], List[Trajectory]]
        (query_list, db_list) - each is a list of Trajectory objects
    """
    query_list = []
    db_list = []

    for i, traj in enumerate(trajs):
        even_traj, odd_traj = split_trajectory_by_parity(traj)
        if i < n_query:
            query_list.append(even_traj)
        db_list.append(odd_traj)

    return query_list, db_list


def generate_downsampling_dataset(
    trajs,
    rate: float,
    n_query: int = 1000,
) -> Tuple[List[Trajectory], List[Trajectory]]:
    """Generate downsampled test dataset.

    Splits each trajectory by parity, then retains exactly
    ``ceil(N * (1-rate))`` points via :func:`trajdl.ops.random_subsample`.
    This matches the original TrajCL evaluation behavior:
    ``np.random.choice(N, ceil(N*(1-rate)), replace=False)``.

    Parameters
    ----------
    trajs : List[TrajectoryView]
        List of trajectories.
    rate : float
        Fraction of points to remove (0.0-1.0).
    n_query : int
        Number of query trajectories.

    Returns
    -------
    Tuple[List[Trajectory], List[Trajectory]]
        (query_list, db_list)
    """
    query_list = []
    db_list = []

    for i, traj in enumerate(trajs):
        even_traj, odd_traj = split_trajectory_by_parity(traj)

        if i < n_query:
            query_list.append(random_subsample(even_traj, rate))

        db_list.append(random_subsample(odd_traj, rate))

    return query_list, db_list


def generate_distort_dataset(
    trajs,
    rate: float,
    n_query: int = 1000,
    mu: float = 0.0,
    sigma: float = 0.5,
    factor: float = 100.0,
    bound: float = 100.0,
) -> Tuple[List[Trajectory], List[Trajectory]]:
    """Generate distorted test dataset with truncated Gaussian noise.

    Calls :func:`trajdl.ops.truncated_gaussian_distort`, which uses
    rejection sampling (``loop`` until the sample lies in ``[-bound, bound]``).
    This matches the original TrajCL ``utils/tool_funcs.truncated_rand``.

    Parameters
    ----------
    trajs : List[TrajectoryView]
        List of trajectories.
    rate : float
        Probability of distorting each point (0.0-1.0).
    n_query : int
        Number of query trajectories.
    mu : float
        Mean of Gaussian distribution (default: 0.0).
    sigma : float
        Standard deviation of Gaussian (default: 0.5).
    factor : float
        Scaling factor for random values (default: 100.0).
    bound : float
        Absolute bound for distortion (default: 100.0).

    Returns
    -------
    Tuple[List[Trajectory], List[Trajectory]]
        (query_list, db_list)
    """
    query_list = []
    db_list = []

    for i, traj in enumerate(trajs):
        even_traj, odd_traj = split_trajectory_by_parity(traj)

        if i < n_query:
            query_list.append(
                truncated_gaussian_distort(
                    even_traj,
                    mu=mu,
                    sigma=sigma,
                    factor=factor,
                    bound=bound,
                    rate=rate,
                )
            )

        db_list.append(
            truncated_gaussian_distort(
                odd_traj,
                mu=mu,
                sigma=sigma,
                factor=factor,
                bound=bound,
                rate=rate,
            )
        )

    return query_list, db_list


def save_dataset(
    query_list: List[Trajectory], db_list: List[Trajectory], filepath: str
) -> None:
    """Save dataset to an open-format parquet file.

    Long-form table with columns ``part`` ("query" / "db"), ``traj_id``
    (order-preserving index within its part), ``x`` / ``y`` (f64),
    ``coord_system`` (the enum name, per row) and ``entity_id`` (nullable str).
    This replaces the original pickle export: unpickling executes arbitrary
    code from the file, while parquet is parsed without executing object code.
    The reader side is ``generate_embeddings.load_test_data``. Timestamps are
    deliberately not carried: TrajCL's ``encode_traj`` symbolizes grid cells
    only and the embedding path never reads them (same basis as
    ``trajdl.evaluation.adapters.TrajclEncoder``, which rebuilds trajectories
    from coords alone).

    Parameters
    ----------
    query_list : List[Trajectory]
        List of query trajectories
    db_list : List[Trajectory]
        List of database trajectories
    filepath : str
        Output file path (``*.parquet``)
    """
    parts, traj_ids, xs, ys, coord_systems, entity_ids = [], [], [], [], [], []
    for part, trajs in (("query", query_list), ("db", db_list)):
        for i, traj in enumerate(trajs):
            arr = np.asarray(traj.seq, dtype=np.float64)
            n = arr.shape[0]
            parts.extend([part] * n)
            traj_ids.extend([i] * n)
            xs.append(arr[:, 0])
            ys.append(arr[:, 1])
            coord_systems.extend([str(traj.coord_system).split(".")[-1]] * n)
            entity_ids.extend(
                [None if traj.entity_id is None else str(traj.entity_id)] * n
            )
    table = pl.DataFrame(
        {
            "part": pl.Series(parts, dtype=pl.Utf8),
            "traj_id": pl.Series(traj_ids, dtype=pl.Int64),
            "x": pl.Series(np.concatenate(xs)),
            "y": pl.Series(np.concatenate(ys)),
            "coord_system": pl.Series(coord_systems, dtype=pl.Utf8),
            "entity_id": pl.Series(entity_ids, dtype=pl.Utf8),
        }
    )
    table.write_parquet(filepath)


def main():
    parser = argparse.ArgumentParser(description="Generate test datasets for TrajCL")
    parser.add_argument(
        "--output_folder",
        type=str,
        required=True,
        help="Output folder for test datasets",
    )
    parser.add_argument(
        "--db_path",
        type=str,
        default=None,
        help="Path to db_trajs.parquet (default: output_folder/db_trajs.parquet)",
    )
    parser.add_argument(
        "--n_query",
        type=int,
        default=1000,
        help="Number of query trajectories (default: 1000)",
    )
    parser.add_argument(
        "--n_db",
        type=int,
        default=100000,
        help="Number of database trajectories (default: 100000)",
    )
    parser.add_argument(
        "--seed",
        type=int,
        default=None,
        help=(
            "Random seed. When set, seeds Python RNGs (random / numpy) and "
            "the Rust-side shared augmentation RNG "
            "(trajdl.ops.seed_augmentation_rng), making the generated "
            "testsets bit-identical across runs. Default: None (each run "
            "produces a fresh testset; use only for variance-quantification "
            "experiments, NOT for canonical benchmarking, where one "
            "fixed-seed testset is shared by every run)."
        ),
    )
    args = parser.parse_args()

    if args.seed is not None:
        random.seed(args.seed)
        np.random.seed(args.seed)
        seed_augmentation_rng(args.seed)
        print(
            f"[seed] python and rust augmentation RNGs seeded to {args.seed}; "
            "testset generation is deterministic"
        )
    else:
        print("[seed] no seed set; testset will be different on every run")

    output_folder = args.output_folder
    os.makedirs(output_folder, exist_ok=True)

    # Load database trajectories
    db_path = args.db_path or os.path.join(output_folder, "db_trajs")
    print(f"Loading database trajectories from: {db_path}")

    if not os.path.exists(db_path):
        raise FileNotFoundError(f"path {db_path} not found.")

    db_dataset = TrajectoryDataset.load(db_path)
    trajs = list(db_dataset.iter_as_seqs())
    print(f"Loaded {len(trajs)} trajectories")

    # Limit to n_db
    if len(trajs) > args.n_db:
        trajs = trajs[: args.n_db]
        print(f"Limited to {args.n_db} trajectories")

    n_query = min(args.n_query, len(trajs))

    # Generate raw dataset
    print("\n[1/3] Generating raw dataset...")
    query_list, db_list = generate_raw_dataset(trajs, n_query)
    save_dataset(
        query_list, db_list, os.path.join(output_folder, "newsimi_raw.parquet")
    )
    print(
        f"  Saved: newsimi_raw.parquet (query: {len(query_list)}, db: {len(db_list)})"
    )

    # Generate downsampling datasets
    print("\n[2/3] Generating downsampling datasets...")
    for rate in [0.1, 0.2, 0.3, 0.4, 0.5]:
        query_list, db_list = generate_downsampling_dataset(trajs, rate, n_query)
        filepath = os.path.join(output_folder, f"newsimi_downsampling_{rate}.parquet")
        save_dataset(query_list, db_list, filepath)
        print(f"  Saved: newsimi_downsampling_{rate}.parquet")

    # Generate distort datasets
    print("\n[3/3] Generating distort datasets...")
    for rate in [0.1, 0.2, 0.3, 0.4, 0.5]:
        query_list, db_list = generate_distort_dataset(trajs, rate, n_query)
        filepath = os.path.join(output_folder, f"newsimi_distort_{rate}.parquet")
        save_dataset(query_list, db_list, filepath)
        print(f"  Saved: newsimi_distort_{rate}.parquet")

    print("\n=== Test data generation completed ===")
    print(f"Output folder: {output_folder}")
    print("Generated files:")
    print("  - newsimi_raw.parquet")
    for rate in [0.1, 0.2, 0.3, 0.4, 0.5]:
        print(f"  - newsimi_downsampling_{rate}.parquet")
        print(f"  - newsimi_distort_{rate}.parquet")


if __name__ == "__main__":
    main()
