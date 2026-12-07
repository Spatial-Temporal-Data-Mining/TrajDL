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

"""Evaluate TrajCL model on similarity retrieval task.

This script computes the mean rank metrics using pre-computed embeddings.
It uses L1 (Manhattan) distance and exact label matching to align with t2vec evaluation mode.

The mean-rank math itself is a library call since wave-6 batch-B Task 1
(``trajdl.metrics.rank.mean_rank_trajcl``); this script keeps only the
evaluation orchestration (file loading, db-size loop, stdout formatting).
"""

import argparse
import os
from typing import Union

import numpy as np
import torch
from trajdl.metrics.rank import mean_rank_trajcl


def load_vec_and_label(
    eval_dir: str, test_type: str, rate: Union[str, float, None], prefix: str
):
    rate_str = str(rate) if rate is not None else "None"
    vec = np.load(os.path.join(eval_dir, f"{test_type}_{rate_str}_{prefix}_vec.npy"))
    labels = np.load(
        os.path.join(eval_dir, f"{test_type}_{rate_str}_{prefix}_label.npy")
    )
    return vec, labels


def main():
    parser = argparse.ArgumentParser(description="Calculate mean rank for TrajCL")
    parser.add_argument(
        "--output_folder",
        type=str,
        required=True,
        help="Output folder containing eval directory",
    )
    parser.add_argument(
        "--test_type",
        type=str,
        choices=["raw", "downsampling", "distort"],
        default="raw",
    )
    parser.add_argument(
        "--rate",
        type=float,
        nargs="*",
        default=None,
        help="Rates for downsampling/distort datasets",
    )
    parser.add_argument(
        "--db_sizes",
        type=int,
        nargs="*",
        default=None,
        help="Database sizes to evaluate (default: all)",
    )
    parser.add_argument(
        "--device",
        type=str,
        default="cuda" if torch.cuda.is_available() else "cpu",
        help="Device for distance computation (default: cuda if available)",
    )
    args = parser.parse_args()

    rate_list = args.rate
    if rate_list is None or len(rate_list) == 0:
        if args.test_type == "raw":
            rate_list = [None]
        else:
            raise ValueError(f"--rate is required for test type {args.test_type}")

    eval_dir = os.path.join(args.output_folder, "eval")

    for rate in rate_list:
        try:
            # Load vectors and labels
            vec_in_query, labels_in_query = load_vec_and_label(
                eval_dir, args.test_type, rate, "query"
            )
            vec_in_db, labels_in_db = load_vec_and_label(
                eval_dir, args.test_type, rate, "db"
            )
        except FileNotFoundError as e:
            print(
                f"Warning: Files for test_type={args.test_type}, rate={rate} not found, skipping. ({e})"
            )
            continue

        if args.db_sizes is None:
            db_sizes = [len(vec_in_db)]
        else:
            db_sizes = args.db_sizes

        device = torch.device(args.device)

        for db_size in db_sizes:
            if db_size > len(vec_in_db):
                print(
                    f"Warning: db_size {db_size} > actual db size {len(vec_in_db)}, skipping"
                )
                continue

            # Mean rank lives in the public library since wave-6 batch-B Task 1
            # (verbatim extraction, see trajdl.metrics.rank.mean_rank_trajcl):
            # L1 cdist, pessimistic '<=' counting, 1-indexed.
            mean_rank = mean_rank_trajcl(
                vec_in_query, labels_in_query, vec_in_db, labels_in_db, db_size, device
            )
            rate_str = str(rate) if rate is not None else "None"
            print(
                f"test_type: {args.test_type}, rate: {rate_str}, db_size: {db_size}, mean_rank: {mean_rank:.2f}"
            )


if __name__ == "__main__":
    main()
