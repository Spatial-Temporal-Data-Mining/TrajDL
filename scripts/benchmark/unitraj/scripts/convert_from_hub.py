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

"""WorldTrace hub corpus -> L2 TrajectoryDataset (Arrow) — CLI thin shell.

The hub-first ingestion face of the unitraj benchmark: download of the
digest-pinned corpus (trajdl.datasets.open_source.WorldTraceDataset, HF/MS
OpenTrace/WorldTrace) plus the conversion (trajdl.datasets.open_source.
worldtrace.convert_corpus_zip_to_l2, same L2 conventions as the authors'-
pickle face in trajdl.datasets.modules.unitraj_convert).  No pickle is read
on this path at any point.

Usage: uv run --no-sync python scripts/benchmark/unitraj/scripts/convert_from_hub.py \
        <out_dir> [--max-rows N] [--source huggingface|modelscope]

The download is the full corpus archives (~35 GB total, SHA-256 validated
per file against the pins in the dataset class); the conversion itself
streams the trajectory archive entry by entry, so memory stays bounded even
without --max-rows.  TRAJDL_DATASET_SOURCE selects the hub by default
(same convention as every other open_source dataset).
"""

import os

from trajdl.datasets.open_source import WorldTraceDataset
from trajdl.datasets.open_source.worldtrace import convert_corpus_zip_to_l2


def main() -> None:
    import argparse

    parser = argparse.ArgumentParser(
        description="WorldTrace corpus (hub face) -> L2 converter"
    )
    parser.add_argument("out_dir")
    parser.add_argument(
        "--max-rows",
        type=int,
        default=None,
        help="cap number of trajectories (USE_SMALL_DATASET smoke)",
    )
    parser.add_argument(
        "--source",
        choices=("huggingface", "modelscope"),
        default=None,
        help="hub to download from (default: TRAJDL_DATASET_SOURCE env, "
        "then huggingface)",
    )
    args = parser.parse_args()
    # 直连 CLI 边界的 fail-fast（与 convert_to_arrow.py 同判据）：负数经 argparse int
    # 后 rows[:-N] 静默变成「截尾≈全量」、0 产出空数据集；契约只定义正整数。
    if args.max_rows is not None and args.max_rows < 1:
        parser.error(
            f"--max-rows must be a positive integer, got {args.max_rows} "
            "(negative silently drops the last N rows ≈ full corpus, 0 yields an "
            "empty dataset)"
        )
    ds = WorldTraceDataset()
    raw_dir = ds.download(source=args.source)
    zip_path = os.path.join(raw_dir, WorldTraceDataset.raw_files["trajectory"])
    out = convert_corpus_zip_to_l2(zip_path, args.out_dir, max_rows=args.max_rows)
    print(f"converted {len(out)} trajectories -> {args.out_dir}")


if __name__ == "__main__":
    main()
