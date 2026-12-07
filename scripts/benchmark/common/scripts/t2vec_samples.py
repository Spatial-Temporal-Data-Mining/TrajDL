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

"""Pre-training data preparation for UniTE x original t2vec (adapter-side preprocessing owned by the unite benchmark).

Protocol decision (2026-09-15): TrajDL's T2VEC competes as the **original
author implementation** (anchor = boathit/t2vec, accepted on porto via two-sided
5-seed alignment), not following the re-implementation inside the UniTE
framework (rnn_encoder/decoder + autoreg, consuming unite tokens, no trjsnr).
The input pipeline therefore uses the original natural protocol:

- Grid: ``SimpleGridSystem`` 100m step (same as the t2vec benchmark porto branch);
  the boundary is this dataset's full train/valid/test GPS envelope expanded by
  0.005° (data-driven, deterministic)
- tokenizer: fit only on the train split's GPS trajectories (avoiding test
  leakage), with_kd_tree
- Reuses the protocol core of ``scripts/benchmark/t2vec/scripts/samples.py``:
  degradation views (5 downsamplings x 4 distortions = 20 combinations) +
  src/trg pairing + trjsnr knn
- Trajectory universe = the unite conversion artifacts (after the 6..120 point
  filter), the porto branch's 20..100 filter is **not stacked on top** — keeping
  the trajectory universe consistent across adapters (Declared deviation)

Artifacts (``--output-folder``): tokenizer.json / knn_{indices,distances}.npy /
{train,val}_{src,trg}_ds.parquet
"""

import argparse
import importlib.util
from pathlib import Path

import numpy as np
from trajdl import (
    Coordinate,
    CoordinateSystem,
    RectangleBoundary,
    SimpleGridSystem,
    Trajectory,
)
from trajdl.datasets import TrajectoryDataset
from trajdl.tokenizers.t2vec import T2VECTokenizer

_BOUNDARY_PAD_DEG = 0.005
_GRID_STEP_M = 100.0


def _load_t2vec_samples_module():
    spec = importlib.util.spec_from_file_location(
        "t2vec_samples",
        Path(__file__).resolve().parents[2] / "t2vec" / "scripts" / "samples.py",
    )
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def load_split(split_dir: Path) -> tuple:
    """Conversion artifact trajectory.parquet -> (list of Trajectory, list of coordinate arrays).

    Row order is the row-alignment basis; the coordinate arrays are kept as a
    separate copy for boundary/statistics computation (avoiding dependence on
    Trajectory's internal coordinate-access API).
    """
    ds = TrajectoryDataset.load(str(split_dir / "trajectory.parquet"))
    trajs, coords = [], []
    for i in range(len(ds)):
        arr = (
            ds.seq[i]
            .values.flatten()
            .to_numpy(zero_copy_only=False)
            .astype(np.float64)
            .reshape(-1, 2)
        )
        coords.append(arr)
        trajs.append(
            Trajectory.from_numpy(arr, CoordinateSystem.Wgs84, entity_id=str(i))
        )
    return trajs, coords


def fit_tokenizer(train_coords: list) -> T2VECTokenizer:
    pts = np.concatenate(train_coords, axis=0)
    min_lng, min_lat = pts.min(axis=0) - _BOUNDARY_PAD_DEG
    max_lng, max_lat = pts.max(axis=0) + _BOUNDARY_PAD_DEG
    boundary = RectangleBoundary(
        Coordinate.Wgs84(min_lng, min_lat), Coordinate.Wgs84(max_lng, max_lat)
    )
    grid = SimpleGridSystem(
        boundary=boundary.to_web_mercator(), step_x=_GRID_STEP_M, step_y=_GRID_STEP_M
    )
    traj_list = [
        Trajectory.from_numpy(c, CoordinateSystem.Wgs84, entity_id=str(i))
        for i, c in enumerate(train_coords)
    ]
    # 诊断探针（外部调度容器首跑 panic types.rs:199，本地无法复现）：先以同参直接调
    # Rust count 定位失败元素，再交给 fit；探针通过但 fit 仍 panic 则看
    # RUST_BACKTRACE 输出
    from trajdl.trajdl_rust import count_locations_for_t2vec as _rust_count

    try:
        _rust_count(traj_list, grid, boundary)
        print(f"[t2vec-probe] rust count OK on all {len(traj_list)} elements")
    except BaseException as exc:
        print(
            f"[t2vec-probe] full-list rust count failed: {type(exc).__name__}: {str(exc)[:150]}"
        )
        for i, t in enumerate(traj_list):
            try:
                _rust_count([t], grid, boundary)
            except BaseException:
                c = train_coords[i]
                print(
                    f"[t2vec-probe] failing element idx={i} pytype={type(t)} pyrepr={repr(t)[:200]}"
                )
                print(
                    f"[t2vec-probe] coords[{i}] type={type(c)} shape={getattr(c, 'shape', None)} "
                    f"dtype={getattr(c, 'dtype', None)} head={np.asarray(c).reshape(-1)[:4] if hasattr(c, 'shape') else c}"
                )
                raise
        raise
    return T2VECTokenizer.fit(
        web_grid=grid,
        gps_boundary=boundary,
        splits=[traj_list],
        max_vocab_size=40000,
        min_freq=1,
        with_kd_tree=True,
    )


def main() -> None:
    parser = argparse.ArgumentParser(
        description="UniTE x original t2vec pre-training data processing"
    )
    parser.add_argument(
        "--converted-dir",
        required=True,
        help="root of the unite conversion artifacts (contains {train,valid,test})",
    )
    parser.add_argument("--output-folder", required=True)
    args = parser.parse_args()

    mod = _load_t2vec_samples_module()
    converted = Path(args.converted_dir)
    out = Path(args.output_folder)
    out.mkdir(parents=True, exist_ok=True)

    train_trajs, train_coords = load_split(converted / "train")
    val_trajs, _ = load_split(converted / "valid")
    test_trajs, _ = load_split(converted / "test")
    print(
        f"trajs: train {len(train_trajs)} / valid {len(val_trajs)} / test {len(test_trajs)}"
    )

    tokenizer = fit_tokenizer(train_coords)
    print(f"t2vec vocab: {len(tokenizer)}")
    tokenizer.save_pretrained(out / "tokenizer.json")

    mod.train_knn(out, tokenizer)
    mod.construct_traj_pair_dataset(out, "train", train_trajs, tokenizer)
    mod.construct_traj_pair_dataset(out, "val", val_trajs, tokenizer)
    print(f"t2vec pretrain inputs ready at {out}")


if __name__ == "__main__":
    main()
