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

"""BLUE downstream similarity retrieval evaluation (aligned with the source's downstream/similarity.py).

Loads the pre-trained encoder -> three forward_encoder embedding passes over
database/label/query -> query @ [label; database] dot product -> MR (mean
rank) + HR@1/5/10. The printed keywords match the benchmark run.sh summary
(`MR: ` / `HR: `).
"""

import argparse
from dataclasses import fields

import numpy as np
import torch
from tqdm import tqdm
from trajdl.algorithms.blue import BLUESelfSupervised
from trajdl.common.samples import BluePretrainSample
from trajdl.datasets.modules.blue import BlueDataModule
from trajdl.metrics.rank import hit_ratio, mr_blue

PORTO_MBR = dict(min_lon=-8.69, min_lat=41.13, max_lon=-8.55, max_lat=41.19)

_BATCH_FIELDS = tuple(f.name for f in fields(BluePretrainSample))


# mr / hit_ratio live in the public library since wave-6 batch-B Task 1
# (verbatim extraction, see trajdl.metrics.rank.mr_blue and
# trajdl.metrics.rank.hit_ratio); the descending-score argsort below stays
# in this script as dispatch plumbing.


@torch.no_grad()
def inference(model, loader, desc: str, device: torch.device) -> np.ndarray:
    model.eval()
    embeddings = []
    for batch in tqdm(loader, ncols=100, desc=desc):
        batch = BluePretrainSample(
            **{
                k: getattr(batch, k).to(device, non_blocking=True)
                for k in _BATCH_FIELDS
            }
        )
        emb = model(batch)
        embeddings.append(emb.detach().cpu().numpy())
    return np.vstack(embeddings)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--ckpt",
        type=str,
        required=True,
        help="BLUESelfSupervised Lightning checkpoint",
    )
    parser.add_argument("--data_dir", type=str, required=True)
    parser.add_argument("--batch_size", type=int, default=256)
    parser.add_argument("--num_workers", type=int, default=8)
    args = parser.parse_args()

    model = BLUESelfSupervised.load_from_checkpoint(args.ckpt, map_location="cpu")
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model.to(device)

    dm = BlueDataModule(
        data_dir=args.data_dir,
        mbr=PORTO_MBR,
        batch_size=args.batch_size,
        num_workers=args.num_workers,
    )
    database_loader, label_loader, query_loader = dm.similarity_dataloaders()

    database_emb = inference(model, database_loader, "Database", device)
    label_emb = inference(model, label_loader, "Label   ", device)
    query_emb = inference(model, query_loader, "Query   ", device)

    full_database_emb = np.vstack([label_emb, database_emb])
    dists = query_emb @ full_database_emb.T
    scores = np.argsort(dists, axis=-1)[:, ::-1][:, :10]
    truth = list(range(database_emb.shape[0]))

    print(f"MR: {mr_blue(dists)}", flush=True)
    print(f"HR: {hit_ratio(truth, scores, [1, 5, 10])}", flush=True)


if __name__ == "__main__":
    main()
