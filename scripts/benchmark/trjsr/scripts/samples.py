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

"""
TrjSR Preprocessing: Porto CSV -> filtered TrajectoryDataset + LR Parquet

Replicates the original TrjSR preprocessing logic using TrajDL infrastructure:
1. Load Porto taxi dataset via TrajDL's PortoDataset
2. Filter: MISSING_DATA != True, trajectory length >= 60, within Porto boundary
3. Save as TrajectoryDataset (Arrow-based, zero-copy)  — HR trajectories
4. Pre-generate degraded (distort + downsample) trajectories — LR Parquet

Original TrjSR stores 6.4M .data image files on disk.
TrajDL stores only coordinates in Parquet; images are rendered on-the-fly during training.
"""

import argparse
import os
from pathlib import Path
from typing import List, Optional

import polars as pl
import pyarrow as pa
from joblib import Parallel, delayed
from tqdm.contrib import tenumerate
from trajdl import CoordinateSystem, RectangleBoundary, Trajectory, wgs84
from trajdl.datasets import TrajectoryDataset
from trajdl.datasets.open_source.conf import PortoDataset
from trajdl.ops import downsampling, gaussian_distort, seed_augmentation_rng

# --- TrjSR Porto boundary (same as hyper_parameters.json) ---
BOUNDARY = RectangleBoundary(
    min_point=wgs84(-8.7005, 41.1001),
    max_point=wgs84(-8.5192, 41.2086),
)

# Minimum trajectory length (number of GPS points), matching original TrjSR
MIN_TRAJ_LEN = 60

# Number of trajectories to use for training (original TrjSR uses 200,000)
NUM_TRAIN = 200000

# Train/val split ratio
TRAIN_RATIO = 0.8

# Evaluation: query + database sizes (matching original TrjSR generate_data.py)
NUM_QUERY = 1000
NUM_DB = 100000
NUM_EVAL = NUM_QUERY + NUM_DB  # 101,000 total for evaluation

# --- TrjSR degradation parameters (matching original paper) ---
DISTORT_RATES = [0.0, 0.2, 0.4, 0.6]
DOWNSAMPLE_RATES = [0.0, 0.2, 0.4, 0.6]
DISTORT_SIGMA = 100.0  # Gaussian noise std in meters (Web Mercator)


def is_within_boundary(traj: Trajectory) -> bool:
    """Check if all points of a trajectory fall within the Porto boundary."""
    for i in range(len(traj)):
        point = traj[i]  # returns [lon, lat]
        lon, lat = point[0], point[1]
        if not (
            BOUNDARY.min_x < lon < BOUNDARY.max_x
            and BOUNDARY.min_y < lat < BOUNDARY.max_y
        ):
            return False
    return True


def load_and_filter_trajectories(
    limit: Optional[int] = None,
) -> List[Trajectory]:
    """
    Load Porto dataset and apply TrjSR's filtering criteria.

    Filters:
    - MISSING_DATA != True
    - Trajectory length >= MIN_TRAJ_LEN (60)
    - All points within Porto boundary

    Returns filtered trajectories as a list.
    """
    print("Loading Porto dataset...")
    df = (
        PortoDataset()
        .load(return_as="pl")
        .filter(~pl.col("MISSING_DATA"))
        .sort("TIMESTAMP")
    )
    if limit is not None:
        df = df.limit(limit)

    polylines = df["POLYLINE"]
    print(f"Total trajectories (after MISSING_DATA filter): {len(polylines)}")

    filtered_trajs: List[Trajectory] = []
    for idx, traj_pl in tenumerate(polylines, desc="Filtering trajectories"):
        coords = traj_pl.to_numpy()
        if len(coords) < MIN_TRAJ_LEN:
            continue

        traj = Trajectory.from_numpy(coords, CoordinateSystem.Wgs84, entity_id=str(idx))
        if is_within_boundary(traj):
            filtered_trajs.append(traj)

    print(f"Filtered trajectories: {len(filtered_trajs)}")
    return filtered_trajs


def construct_dataset(
    output_folder: Path, small_n: Optional[int] = None, seed: int = 42
):
    """
    Build TrjSR datasets from Porto data.

    Produces:
    - train_trajs/: Training trajectories (80% of first NUM_TRAIN)
    - val_trajs/:   Validation trajectories (20% of first NUM_TRAIN)
    - eval_trajs/:  Evaluation trajectories (NUM_EVAL from remaining data)

    With small_n set, uses a reduced dataset for quick smoke testing.
    """
    if small_n is not None:
        # Smoke-test mode: pull enough Porto rows so that, after filtering, we
        # have headroom for both the train/val split and a non-empty eval set.
        # Empirically Porto's filter pass-rate is ~16%, so * 20 leaves margin.
        polars_limit = small_n * 20
    else:
        polars_limit = None
    all_trajs = load_and_filter_trajectories(limit=polars_limit)

    if small_n is not None:
        # Match official ratio between train and eval: NUM_TRAIN(200k) :
        # NUM_EVAL(101k) ≈ 2 : 1. Allocate ⅔ of small_n to train+val and ⅓
        # to eval; the eval side must still have at least num_query (1000)
        # items for the query/db split to be meaningful — but in tiny smoke
        # tests we just clamp to whatever's available.
        num_train_total = min(int(small_n * 2 / 3), len(all_trajs))
        num_eval = min(
            small_n - num_train_total,
            max(0, len(all_trajs) - num_train_total),
        )
    else:
        num_train_total = min(NUM_TRAIN, len(all_trajs))
        num_eval = min(NUM_EVAL, max(0, len(all_trajs) - num_train_total))

    # Split into train/val
    train_val_trajs = all_trajs[:num_train_total]
    split_idx = int(len(train_val_trajs) * TRAIN_RATIO)
    train_trajs = train_val_trajs[:split_idx]
    val_trajs = train_val_trajs[split_idx:]

    # Evaluation set from remaining trajectories
    eval_trajs = all_trajs[num_train_total : num_train_total + num_eval]

    print("\nDataset split:")
    print(f"  Train: {len(train_trajs)} trajectories")
    print(f"  Val:   {len(val_trajs)} trajectories")
    print(f"  Eval:  {len(eval_trajs)} trajectories")

    # Save datasets
    print("\nSaving train dataset...")
    TrajectoryDataset.init_from_seqs(train_trajs).save(output_folder / "train_trajs")

    print("Saving val dataset...")
    TrajectoryDataset.init_from_seqs(val_trajs).save(output_folder / "val_trajs")

    if len(eval_trajs) > 0:
        print("Saving eval dataset...")
        TrajectoryDataset.init_from_seqs(eval_trajs).save(output_folder / "eval_trajs")
    # Step 2: Pre-generate degraded (LR) trajectories as TrajectoryDataset
    print("\n--- Step 2: Generating LR (degraded) trajectories ---")
    generate_lr_dataset(train_trajs, output_folder / "lr_train_trajs", seed=seed)
    generate_lr_dataset(val_trajs, output_folder / "lr_val_trajs", seed=seed)

    print(f"\nPreprocessing complete! Output: {output_folder}")


def _generate_lr_for_one_traj(traj: Trajectory, aug_seed: int) -> List[Trajectory]:
    """Worker: produce all 16 degradation combinations for a single HR trajectory.

    Defined at module top-level so it is picklable by joblib's loky backend.
    Iteration order matches the original sequential implementation:
    outer loop over ``DISTORT_RATES``, inner loop over ``DOWNSAMPLE_RATES``.

    ``aug_seed`` is derived by the submitter as ``base_seed + hr_index`` (a
    per-input invariant), and ``AUG_RNG`` is re-seeded here — at task start,
    inside the worker process — because the shared Rust augmentation RNG is
    process-global **per process**: seeding only the parent's copy would leave
    every loky worker on OS entropy. Per-task seeding also makes each HR's
    degradations independent of worker count and scheduling order.
    """
    seed_augmentation_rng(aug_seed)
    out: List[Trajectory] = []
    for distort_rate in DISTORT_RATES:
        if distort_rate > 0.0:
            distorted = gaussian_distort(traj, rate=distort_rate, sigma=DISTORT_SIGMA)
        else:
            distorted = traj

        for downsample_rate in DOWNSAMPLE_RATES:
            if downsample_rate > 0.0:
                degraded = downsampling(
                    distorted,
                    rate=downsample_rate,
                    keep_endpoints=False,
                    allow_empty=True,
                )
            else:
                degraded = distorted

            out.append(degraded)
    return out


def generate_lr_dataset(
    hr_trajs: List[Trajectory],
    output_path: Path,
    seed: int = 42,
) -> None:
    """Pre-generate degraded trajectories as a TrajectoryDataset with feature table.

    For each HR trajectory, applies 4 distort_rates × 4 downsample_rates = 16
    degradation combinations using ``gaussian_distort`` + ``downsampling``.

    Seeding (asset layer)
    ---------------------
    The i-th submitted task receives ``aug_seed = seed + i`` and re-seeds the
    process-global Rust ``AUG_RNG`` at task start (inside the loky worker).
    Deriving the per-task seed from the submission index makes the LR assets
    a deterministic function of ``seed`` and the HR content alone — invariant
    to worker count (``JOBLIB_NJOBS``) and scheduling order.

    Parallelization & streaming
    ---------------------------
    Each HR trajectory's 16 degradations are computed as a single joblib task
    (one HR ↔ ``List[Trajectory]`` of length 16). Results stream back via
    ``Parallel(return_as="generator")``, which preserves submission order so
    ``traj_idx`` stays aligned with the input ``hr_trajs`` index. Workers are
    spawned by the default ``loky`` backend; ``Trajectory`` pickles to ~130 B
    per HR, keeping IPC overhead negligible.

    LR ``Trajectory`` objects are streamed directly into ``init_from_seqs``
    via a generator — no full materialization. Steady-state memory is
    bounded by the Rust builder's per-chunk buffer (``chunk_size`` items
    ≈ a few MB for typical trajectories) plus joblib's prefetch buffer,
    instead of the previous ~400 MB peak from materializing all LR
    trajectories at once. This is exactly the workload the unified
    list-or-generator fast path under
    ``trajdl.datasets.arrow.builder`` was designed for.

    Environment variables
    ---------------------
    ``JOBLIB_NJOBS`` : int, optional
        Number of joblib workers (project-wide convention). Defaults to ``-1``
        (use all CPU cores). Set to ``1`` to fall back to in-process
        execution (useful for debugging / deterministic profiling).

    The result is saved as a ``TrajectoryDataset`` directory with:
    - **core_table**: degraded trajectory coordinates (WGS84)
    - **feature_table**: ``traj_idx`` (int64) mapping each LR record to its HR index

    Parameters
    ----------
    hr_trajs : List[Trajectory]
        The original HR trajectories.
    output_path : Path
        Directory to save the LR TrajectoryDataset.
    seed : int, optional
        Base augmentation seed (asset layer). Default 42.
    """
    n_jobs = int(os.environ.get("JOBLIB_NJOBS", "-1"))

    # Parallel(return_as="generator") yields task results in submission order,
    # so the i-th yielded list corresponds to hr_trajs[i] — required for the
    # traj_idx ↔ hr_trajs alignment used downstream by TrjSRDataset.
    parallel = Parallel(n_jobs=n_jobs, return_as="generator", backend="loky")
    lr_lists_iter = parallel(
        delayed(_generate_lr_for_one_traj)(traj, seed + traj_idx)
        for traj_idx, traj in enumerate(hr_trajs)
    )

    # ``traj_idx_list`` is the only state that must outlive the streaming
    # phase (we need it to build the feature_table after the dataset is
    # constructed). At 200 k HR × 16 LR = 3.2 M ints ≈ 25 MB it's
    # negligible compared to what we used to allocate. Populate it as a
    # side effect of yielding LR trajectories one by one — this keeps the
    # generator pipeline truly streaming end-to-end.
    traj_idx_list: List[int] = []

    def _stream_lr_trajs():
        for traj_idx, lr_trajs in tenumerate(
            lr_lists_iter,
            total=len(hr_trajs),
            desc=f"Generating LR → {output_path.name} (n_jobs={n_jobs})",
        ):
            traj_idx_list.extend([traj_idx] * len(lr_trajs))
            yield from lr_trajs

    lr_dataset = TrajectoryDataset.init_from_seqs(_stream_lr_trajs())

    feature_table = pa.table({"traj_idx": pa.array(traj_idx_list, type=pa.int64())})
    lr_dataset.with_feature_table(feature_table)

    lr_dataset.save(output_path)
    print(f"  Saved {len(lr_dataset)} LR records to {output_path}")


def main():
    parser = argparse.ArgumentParser(description="TrjSR data preprocessing")
    parser.add_argument(
        "--output_folder",
        type=str,
        required=True,
        help="Output directory for processed datasets",
    )
    parser.add_argument(
        "--seed",
        type=int,
        default=int(os.environ.get("ASSET_SEED", "42")),
        help="Seed for the shared Rust augmentation RNG (asset layer; "
        "default: ASSET_SEED env or 42)",
    )
    args = parser.parse_args()

    # LR 退化轨迹（gaussian_distort/downsampling）是训练消费的预处理产物，
    # 属数据集资产。播种点在任务侧：_generate_lr_for_one_traj 在每个 loky
    # worker 内以 seed+traj_idx 重新播种 AUG_RNG（进程级全局 RNG，父进程
    # 播种穿不透进程边界）；这里对父进程播种只覆盖 JOBLIB_NJOBS=1 的
    # in-process 回退路径。
    seed_augmentation_rng(args.seed)

    output_folder = Path(args.output_folder)
    output_folder.mkdir(parents=True, exist_ok=True)

    small_n = os.environ.get("USE_SMALL_DATASET")
    if small_n is not None:
        small_n = int(small_n)
        print(f"[Small Dataset Mode] Using {small_n} trajectories")

    construct_dataset(output_folder, small_n=small_n, seed=args.seed)


if __name__ == "__main__":
    main()
