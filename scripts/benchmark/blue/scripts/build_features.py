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

"""BLUE pre-training feature materialization: one-shot build of the base storage + retrieval-trio caches.

Equivalent to the anchor-side preprocess.py stage (per-point geometric
features + multi-scale patches + pkl persisted to disk); the artifacts are
${DATA_DIR}/.blue_cache/*.npz, shared by the pretrain/classification/similarity
stages.
"""

import argparse

from trajdl.datasets.modules.blue import BlueDataModule

PORTO_MBR = dict(min_lon=-8.69, min_lat=41.13, max_lon=-8.55, max_lat=41.19)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--data_dir",
        type=str,
        required=True,
        help="data directory containing *_arrow/ (L2 directories, "
        "produced by convert_to_arrow.py) + index.npy",
    )
    parser.add_argument("--num_workers", type=int, default=8)
    args = parser.parse_args()

    dm = BlueDataModule(
        data_dir=args.data_dir, mbr=PORTO_MBR, num_workers=args.num_workers
    )

    print("=== [blue] building base feature store (traj_arrow L2) ===", flush=True)
    store = dm._base_store()
    print(f"base store: {len(store)} trajectories", flush=True)

    for name, limit in [
        ("database_traj", None),
        ("query_sim_traj", 1000),
        ("query_traj", 1000),
    ]:
        print(f"=== [blue] building similarity store: {name} ===", flush=True)
        s = dm._similarity_loader(name, limit).dataset.store
        print(f"{name}: {len(s)} trajectories", flush=True)

    print("=== [blue] feature caches ready ===", flush=True)


if __name__ == "__main__":
    main()
