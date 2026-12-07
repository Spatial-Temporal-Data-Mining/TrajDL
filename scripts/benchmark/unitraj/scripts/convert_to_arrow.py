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

"""UniTraj authors' pickle -> L2 TrajectoryDataset (Arrow) — CLI thin shell.

The conversion logic lives in the product module
python/trajdl/datasets/modules/unitraj_convert.py; this shell
keeps only the benchmark's argparse surface (positional <in.pkl> <out_dir> +
--max-rows + --allow-third-party-pickle) and delegates. Conversion conventions
(ts_seq / [lon, lat] / entity_id) are documented in the product module's
docstring.

Usage: uv run --no-sync python scripts/benchmark/unitraj/scripts/convert_to_arrow.py \
        <in.pkl> <out_dir> --allow-third-party-pickle
"""

from trajdl.datasets.modules.unitraj_convert import convert


def main() -> None:
    import argparse

    parser = argparse.ArgumentParser(description="UniTraj pickle -> L2 converter")
    parser.add_argument("pickle_path")
    parser.add_argument("out_dir")
    parser.add_argument(
        "--max-rows",
        type=int,
        default=None,
        help="cap number of trajectories (USE_SMALL_DATASET smoke)",
    )
    parser.add_argument(
        "--allow-third-party-pickle",
        action="store_true",
        help="trust the input pickle: unpickling executes arbitrary code "
        "from the file, so conversion of a third-party pickle is refused "
        "unless this flag is set",
    )
    args = parser.parse_args()
    # 直连 CLI 边界的 fail-fast：stage_lib small_dataset_args 包装件
    # 正整数守卫只挡 run.sh 链路，绕过该包装件直连本 CLI 时负数经 argparse int 后
    # rows[:-N] 静默变成「截尾≈全量」、0 产出空数据集——本 knob 只定义正整数，
    # CLI 边界与包装件同判据收口。超长正整数（>int64）不做长度预检：原样放行给
    # python 消费方（既有契约，py_tests/benchmark/test_stage_lib.py 钉死）。
    if args.max_rows is not None and args.max_rows < 1:
        parser.error(
            f"--max-rows must be a positive integer, got {args.max_rows} "
            "(negative silently drops the last N rows ≈ full corpus, 0 yields an "
            "empty dataset)"
        )
    ds = convert(
        args.pickle_path,
        args.out_dir,
        max_rows=args.max_rows,
        allow_third_party_pickle=args.allow_third_party_pickle,
    )
    print(f"converted {len(ds)} trajectories -> {args.out_dir}")


if __name__ == "__main__":
    main()
