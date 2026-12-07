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

import argparse
from pathlib import Path

from tqdm import tqdm
from trajdl.algorithms.embeddings.tale import SliceHuffmanForest
from trajdl.datasets import LocSeqDataset
from trajdl.tokenizers.locseq import LocSeqTokenizer

if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--output_folder",
        type=Path,
        required=False,
        default=Path("output") / "foursquare_nyc",
        help="directory for managing the data",
    )
    parser.add_argument(
        "--train_ds_name",
        type=str,
        default="train_ds",
        help="pre-training corpus directory name (foursquare_nyc uses pretrain_train_ds)",
    )
    parser.add_argument(
        "--slice_len",
        type=int,
        default=240,
        help="time-slot length in minutes, aligned with tale_slice in the authors' run.py",
    )
    parser.add_argument(
        "--influ_len",
        type=int,
        default=0,
        help="influence span in minutes, aligned with tale_influ in the authors' run.py",
    )
    parser.add_argument(
        "--tokenizer",
        type=Path,
        required=False,
        default=None,
        help="LocSeqTokenizer path (defaults to output_folder/tokenizer.pkl; "
        "after the UniTE fork it is tokenizer_grid.pkl / tokenizer_road.pkl)",
    )
    args = parser.parse_args()

    output_folder = args.output_folder
    ds = LocSeqDataset.load(str(output_folder / args.train_ds_name))
    tokenizer_path = args.tokenizer or (output_folder / "tokenizer.pkl")
    tokenizer = LocSeqTokenizer.load_pretrained(str(tokenizer_path))

    sentences, timestamps = [], []
    for idx in tqdm(range(len(ds)), desc="encoding train ds"):
        sentences.append(tokenizer.encode_locseq(ds.seq[idx], return_as="py"))
        timestamps.append(ds.ts_seq[idx].as_py())

    forest = SliceHuffmanForest(
        sentences,
        timestamps,
        slice_len=args.slice_len,
        influ_len=args.influ_len,
    )
    print(f"num slots: {forest.num_slots}, num inner nodes: {forest.num_inner_nodes}")

    forest.save(output_folder / "forest.npz")
