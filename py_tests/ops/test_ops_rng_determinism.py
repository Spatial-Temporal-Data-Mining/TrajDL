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

"""RNG determinism contract tests for the t2vec/TrjSR augment ops.

Contract: the randomness of
``distort`` / ``downsampling`` / ``gaussian_distort`` belongs to the
ASSET/EVAL layer and is governed by ``seed_augmentation_rng(seed)`` —
the same seed must reproduce bitwise-identical outputs, and distinct
seeds must produce distinct outputs.
"""

import numpy as np
import torch
from trajdl import CoordinateSystem, Trajectory, distort
from trajdl.ops import (
    batch_downsample_and_distort,
    distort_split_traj,
    downsample_split_traj,
    downsampling,
    gaussian_distort,
    seed_augmentation_rng,
)


def _fixed_trajectory() -> Trajectory:
    """Deterministic fixed trajectory (no external data dependency).

    50 points along a diagonal near Porto, built with the same
    ``Trajectory.from_numpy`` constructor style as the sibling
    ``test_trajcl_aug.py``.
    """
    lng = np.linspace(113.544, 113.564, 50)
    lat = np.linspace(22.184, 22.204, 50)
    coords = np.stack([lng, lat], axis=1)
    return Trajectory.from_numpy(coords, CoordinateSystem.Wgs84)


def _coords_tensor(traj: Trajectory) -> torch.Tensor:
    arr, _cs = traj.to_numpy()
    return torch.tensor(arr, dtype=torch.float64, device="cpu")


def _run_all_ops(traj: Trajectory) -> dict:
    """Run each of the three ops once (each call consumes the shared RNG)."""
    return {
        "distort": _coords_tensor(distort(traj, 0.5, 50.0)),
        "downsampling": _coords_tensor(downsampling(traj, 0.3, True, False)),
        "gaussian_distort": _coords_tensor(gaussian_distort(traj, 0.5, 100.0)),
    }


def test_same_seed_bitwise_equal():
    """Same seed → each op's output must be bitwise identical across calls."""
    traj = _fixed_trajectory()

    seed_augmentation_rng(42)
    first = _run_all_ops(traj)
    seed_augmentation_rng(42)
    second = _run_all_ops(traj)

    for name in first:
        assert first[name].shape == second[name].shape, (
            f"{name}: shape differs under the same seed "
            f"({tuple(first[name].shape)} vs {tuple(second[name].shape)})"
        )
        assert torch.equal(
            first[name], second[name]
        ), f"{name}: outputs not bitwise equal under seed_augmentation_rng(42)"


def test_different_seed_differs():
    """Distinct seeds must produce distinct outputs (single loud attempt)."""
    traj = _fixed_trajectory()

    seed_augmentation_rng(42)
    first = _run_all_ops(traj)
    seed_augmentation_rng(43)
    second = _run_all_ops(traj)

    # Both seeds are re-armed identically on the same fixed trajectory, so a
    # repeat attempt would be byte-identical — retrying was deterministic
    # theater.  Identical outputs under 42 vs 43 can only mean the seed is not
    # reaching the draws: fail loudly as an RNG-plumbing regression.
    differs = all(not torch.equal(first[name], second[name]) for name in first)
    assert differs, (
        "seeds 42 vs 43 produced identical outputs for all three ops — with "
        "re-armed seeds on a fixed trajectory this is deterministic, so it is "
        "an RNG-plumbing regression (the seed is not reaching the draws), not "
        "a coincidence — investigate seed_augmentation_rng wiring"
    )


def _coords_list(trajs) -> list:
    return [
        torch.tensor(t.to_numpy()[0], dtype=torch.float64, device="cpu") for t in trajs
    ]


def _run_consumer_ops(traj: Trajectory) -> dict:
    """Run the op chains actually consumed by benchmark preprocessing/eval entries.

    Mirrors the call sites wired to ``seed_augmentation_rng`` by WS1 Task 3:
    - ``batch_downsample_and_distort`` — t2vec ``scripts/samples.py`` (preprocess)
    - ``downsample_split_traj`` / ``distort_split_traj`` — t2vec ``scripts/split_traj.py`` (eval set)
    - ``gaussian_distort`` → ``downsampling`` chain — trjsr op-level call pattern
      (the parallel joblib assembly is covered separately by
      ``test_trjsr_lr_dataset_parallel_same_seed_bitwise_equal``)
    """
    out = {}
    out["batch_downsample_and_distort"] = _coords_list(
        batch_downsample_and_distort(
            seq=traj,
            downsample_rate_list=[0.0, 0.2, 0.4],
            keep_endpoints=True,
            allow_empty=False,
            distort_rate_list=[0.0, 0.2, 0.4],
            distort_radius=50.0,
        )
    )
    even, odd = downsample_split_traj(traj, 0.3)
    out["downsample_split_traj"] = _coords_list([even, odd])
    even, odd = distort_split_traj(traj, 0.3, 50.0)
    out["distort_split_traj"] = _coords_list([even, odd])
    degraded = downsampling(gaussian_distort(traj, 0.4, 100.0), 0.3, True, False)
    out["trjsr_lr_chain"] = _coords_list([degraded])
    return out


def test_consumer_chains_same_seed_bitwise_equal():
    """One same-seed double-call assertion per benchmark-consumed op chain."""
    traj = _fixed_trajectory()

    seed_augmentation_rng(42)
    first = _run_consumer_ops(traj)
    seed_augmentation_rng(42)
    second = _run_consumer_ops(traj)

    for name in first:
        assert len(first[name]) == len(second[name]), f"{name}: length mismatch"
        for i, (u, v) in enumerate(zip(first[name], second[name])):
            assert torch.equal(u, v), (
                f"{name}[{i}]: outputs not bitwise equal under "
                "seed_augmentation_rng(42) double call"
            )


# ─────────────────────────────────────────────────────────────────────────────
# Benchmark-script asset chains (WS1 review round): the carrier that actually
# reaches the process-global AUG_RNG / np.random inside worker functions.
# ─────────────────────────────────────────────────────────────────────────────

import importlib.util  # noqa: E402
from pathlib import Path  # noqa: E402

_REPO_ROOT = Path(__file__).resolve().parents[2]


def _load_script_module(name: str, relative_path: str):
    """Load a benchmark preprocessing script as a module (no package install)."""
    spec = importlib.util.spec_from_file_location(name, _REPO_ROOT / relative_path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def _offset_trajectory(offset_deg: float) -> Trajectory:
    lng = np.linspace(113.544 + offset_deg, 113.564 + offset_deg, 30)
    lat = np.linspace(22.184, 22.204, 30)
    coords = np.stack([lng, lat], axis=1)
    return Trajectory.from_numpy(coords, CoordinateSystem.Wgs84)


def test_trjsr_lr_dataset_parallel_same_seed_bitwise_equal(tmp_path, monkeypatch):
    """trjsr LR assets: same-seed double call THROUGH the joblib/loky assembly.

    ``generate_lr_dataset`` fans each HR trajectory out to a loky task; AUG_RNG
    is process-global per worker process, so determinism requires the seed to
    travel into every task (worker-side ``seed_augmentation_rng``). Runs with
    ``JOBLIB_NJOBS=2`` on a tiny input so results must be invariant to worker
    count and scheduling order.
    """
    trjsr_samples = _load_script_module(
        "trjsr_samples_under_test",
        "scripts/benchmark/trjsr/scripts/samples.py",
    )
    monkeypatch.setenv("JOBLIB_NJOBS", "2")

    hr_trajs = [
        _offset_trajectory(0.0),
        _offset_trajectory(0.01),
        _offset_trajectory(0.02),
    ]

    from trajdl.datasets import TrajectoryDataset

    trjsr_samples.generate_lr_dataset(hr_trajs, tmp_path / "lr_a", seed=42)
    trjsr_samples.generate_lr_dataset(hr_trajs, tmp_path / "lr_b", seed=42)

    core_a, feat_a = (
        TrajectoryDataset.load(tmp_path / "lr_a").core_table,
        TrajectoryDataset.load(tmp_path / "lr_a").feature_table,
    )
    core_b, feat_b = (
        TrajectoryDataset.load(tmp_path / "lr_b").core_table,
        TrajectoryDataset.load(tmp_path / "lr_b").feature_table,
    )

    assert core_a.equals(core_b), (
        "trjsr LR dataset not bitwise reproducible under seed=42 double call "
        "through the loky parallel path — the seed is not reaching the workers"
    )
    assert feat_a.equals(feat_b)


def test_gmvsae_outlier_perturbation_same_seed_equal(tmp_path):
    """gmvsae asset chain: ``perturb_train_outliers`` double call under seed=42.

    Covers the exact segment Task 3 pinned — global ``np.random`` outlier
    selection + ``_perturb_point``/``perturb_locseq`` displacement — via the
    extracted importable function, comparing both artifacts (perturbed
    dataset and outlier index file).
    """
    gmvsae_samples = _load_script_module(
        "gmvsae_samples_under_test",
        "scripts/benchmark/gmvsae/scripts/samples.py",
    )
    from trajdl import GridCoord, LocSeq, RectangleBoundary, SimpleGridSystem, wgs84
    from trajdl.datasets import LocSeqDataset

    grid = SimpleGridSystem(
        RectangleBoundary(
            min_point=wgs84(-8.690261, 41.140092),
            max_point=wgs84(-8.549155, 41.185969),
        ),
        step_x=gmvsae_samples.width2lng(0.1),
        step_y=gmvsae_samples.height2lat(0.1),
    )

    def _make_seqs(n: int) -> list:
        seqs = []
        for i in range(n):
            locs = [
                str(grid.locate_by_grid_coordinate(GridCoord((i + k) % 10, k % 5)))
                for k in range(8)
            ]
            seqs.append(LocSeq.from_list(seq=locs))
        return seqs

    base = _make_seqs(12)
    run_a = list(base)
    run_b = list(base)

    gmvsae_samples.perturb_train_outliers(
        run_a, grid, tmp_path / "a", seed=42, ratio=0.5
    )
    gmvsae_samples.perturb_train_outliers(
        run_b, grid, tmp_path / "b", seed=42, ratio=0.5
    )

    idx_a = np.load(tmp_path / "a" / "train_outlier_idx.npy")
    idx_b = np.load(tmp_path / "b" / "train_outlier_idx.npy")
    assert np.array_equal(idx_a, idx_b), "outlier selection not seed-reproducible"

    core_a = LocSeqDataset.load(tmp_path / "a" / "train_outliers_perturb").core_table
    core_b = LocSeqDataset.load(tmp_path / "b" / "train_outliers_perturb").core_table
    assert core_a.equals(core_b), (
        "gmvsae perturbed asset not bitwise reproducible under seed=42 double "
        "call — global np.random is not pinned inside the perturb segment"
    )
