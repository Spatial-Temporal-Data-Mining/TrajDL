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

"""BLUE downstream classification test (aligned with the source's downstream/classification.py::test_fn).

Loads the best ckpt -> log_softmax predictions on the test set -> Mi-F1 / Ma-F1.
The printed keyword matches the benchmark run.sh summary (`Test  results:`).
"""

import argparse

import torch
import torch.nn.functional as F
from tqdm import tqdm
from trajdl.algorithms.blue import BLUEClassifier
from trajdl.datasets.modules.blue import BlueDataModule
from trajdl.metrics.classification import multi_cls_evaluation

PORTO_MBR = dict(min_lon=-8.69, min_lat=41.13, max_lon=-8.55, max_lat=41.19)


@torch.no_grad()
def main():
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--ckpt", type=str, required=True, help="best BLUEClassifier checkpoint"
    )
    parser.add_argument("--data_dir", type=str, required=True)
    parser.add_argument("--batch_size", type=int, default=256)
    parser.add_argument("--num_workers", type=int, default=8)
    args = parser.parse_args()

    # hparams 里的 pretrained_ckpt_path 是训练机路径，测试时置空
    # （权重由 ckpt 本身的 state_dict 提供）
    model = BLUEClassifier.load_from_checkpoint(
        args.ckpt, pretrained_ckpt_path=None, map_location="cpu"
    )
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model.to(device)

    dm = BlueDataModule(
        data_dir=args.data_dir,
        mbr=PORTO_MBR,
        batch_size=args.batch_size,
        num_workers=args.num_workers,
        with_label=True,
    )
    test_loader = dm.test_dataloader()

    model.eval()
    preds, labels_all = [], []
    for data, labels in tqdm(test_loader, ncols=100, desc="Test"):
        data = {k: v.to(device, non_blocking=True) for k, v in data.items()}
        logits = model(data)
        preds.append(F.log_softmax(logits, dim=-1).detach().cpu().numpy())
        labels_all.append(labels.detach().cpu().numpy())

    print(f"Test  results: {multi_cls_evaluation(preds, labels_all, 3)}", flush=True)


if __name__ == "__main__":
    main()
