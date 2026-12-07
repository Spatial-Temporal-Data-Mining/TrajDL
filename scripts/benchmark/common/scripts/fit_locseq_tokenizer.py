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
# Cross-reference: this dir is the UniTE matrix ledger; the TransferTraj
# reproduction ledger (`scripts/benchmark/transfertraj/preprocessing.sh` and
# `pretrain.sh`) calls this file directly, so changes here affect both pipelines.
"""Fit the LocSeqTokenizer on all three splits' location sets and save the JSON.

The vocab is fitted transductively over train+valid+test (location tokens
only, labels are never read), matching the author's embedding table over the
whole location space. BOS/EOS are not counted, so all special tokens sit at
the tail of the vocab.
"""

import argparse
from pathlib import Path

from trajdl.datasets import LocSeqDataset
from trajdl.tokenizers import LocSeqTokenizer

SPLITS = ("train", "valid", "test")


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--converted-dir", required=True)
    parser.add_argument("--branch", default="grid", choices=["road", "grid"])
    parser.add_argument("--output", required=True)
    args = parser.parse_args()

    name = "locseq.parquet" if args.branch == "road" else "locseq_grid.parquet"
    datasets = [
        LocSeqDataset.load(str(Path(args.converted_dir) / split / name))
        for split in SPLITS
    ]
    tokenizer = LocSeqTokenizer.fit_datasets(
        datasets, count_start_end_token=False, min_count=0
    )
    tokenizer.save_pretrained(args.output)
    print(f"tokenizer vocab_size={len(tokenizer)} -> {args.output}")


if __name__ == "__main__":
    main()
