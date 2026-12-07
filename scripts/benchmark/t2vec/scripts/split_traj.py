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
import os
from typing import Callable, Optional, Tuple, Union

import lightning as L
import numpy as np
from torch.nn.utils.rnn import pad_sequence
from torch.utils.data import DataLoader
from tqdm import tqdm
from trajdl import Trajectory
from trajdl.algorithms.t2vec import T2VEC
from trajdl.common.samples import T2VECSample
from trajdl.datasets import TrajectoryDataset
from trajdl.ops import (
    distort_split_traj,
    downsample_split_traj,
    seed_augmentation_rng,
    split_trajectory_by_parity,
)
from trajdl.tokenizers.t2vec import T2VECTokenizer
from trajdl.trajdl_rust import TrajectoryView
from trajdl.utils import get_num_cpus

L.seed_everything(42, workers=True)
# 评估集构造是数据集资产：exp2/exp3 的退化轨迹由 Rust
# downsample/distort_split_traj 从共享 AUG_RNG 取随机，须与上面的 Python
# 播种一样钉死（ASSET_SEED 恒 42），否则 mean_rank 逐 run 抖动不可复现。
seed_augmentation_rng(int(os.environ.get("ASSET_SEED", "42")))

parser = argparse.ArgumentParser()
parser.add_argument("--folder", type=str, required=True)
parser.add_argument("--exp", choices=["exp1", "exp2", "exp3"])
parser.add_argument("--batch_size", type=int, default=2)
parser.add_argument("--ckpt_path", type=str, required=True)
parser.add_argument("--rate", nargs="*", type=float)
parser.add_argument(
    "--run_dir",
    type=str,
    default=None,
    help="Base directory for resolving relative paths in checkpoint hparams",
)
args = parser.parse_args()


def load_a_trained_model(checkpoint_path: str, run_dir: Optional[str] = None):
    if run_dir is not None:
        from pathlib import Path

        import torch

        run_dir_path = Path(run_dir)
        ckpt = torch.load(checkpoint_path, map_location="cpu", weights_only=False)
        hp = ckpt.get("hyper_parameters", {})

        # 修复所有相对路径字段
        path_keys = ["knn_indices_path", "knn_distances_path", "embedding_path"]
        for key in path_keys:
            val = hp.get(key)
            if isinstance(val, str) and not Path(val).is_absolute():
                hp[key] = str(run_dir_path / val)

        # tokenizer 可能是 dict（class_path+init_args）或字符串
        tok = hp.get("tokenizer")
        if isinstance(tok, dict) and "init_args" in tok:
            p = Path(tok["init_args"].get("path", ""))
            if p and not p.is_absolute():
                hp["tokenizer"] = str(run_dir_path / p)
        elif isinstance(tok, str) and not Path(tok).is_absolute():
            hp["tokenizer"] = str(run_dir_path / tok)

        torch.save(ckpt, checkpoint_path)
    return T2VEC.load_from_checkpoint(checkpoint_path).eval()


def uniformsplit(
    traj: TrajectoryView, func: Union[Callable, None] = None
) -> Tuple[Trajectory, Trajectory]:
    entity_id = traj.entity_id

    r1, r2 = func(traj)
    r1.entity_id = entity_id
    r2.entity_id = entity_id
    return r1, r2


def collate_fn(batch, tokenizer: T2VECTokenizer) -> T2VECSample:
    samples = []
    lengths = []
    for traj in batch:
        samples.append(tokenizer.encode_traj(traj, return_as="pt"))
        lengths.append(len(samples[-1]))
    # (B, T), List[int]
    return T2VECSample(
        src=pad_sequence(samples, batch_first=True, padding_value=tokenizer.pad),
        lengths=lengths,
    )


if __name__ == "__main__":
    folder = args.folder
    output_folder = os.path.join(folder, "eval")
    if not os.path.exists(output_folder):
        os.makedirs(output_folder, exist_ok=True)

    query_size = 1000
    ckpt_path = args.ckpt_path
    output_prefix = args.exp
    rate_list = args.rate
    if rate_list is None:
        rate_list = [None]

    def get_split_func(exp_name: str, rate: Optional[float]):
        if exp_name == "exp1":
            return lambda x: split_trajectory_by_parity(x)
        elif exp_name == "exp2":
            if rate is None:
                raise ValueError("rate cannot be None")
            return lambda x: downsample_split_traj(x, rate)
        elif exp_name == "exp3":
            if rate is None:
                raise ValueError("rate cannot be None")
            return lambda x: distort_split_traj(x, rate, 50.0)
        else:
            raise ValueError("exp should be {'exp1', 'exp2', 'exp3'}")

    tokenizer_path = os.path.join(folder, "tokenizer.json")
    tokenizer: T2VECTokenizer = T2VECTokenizer.load_pretrained(tokenizer_path)
    model = load_a_trained_model(ckpt_path, run_dir=args.run_dir)

    trajs = list(
        TrajectoryDataset.load(os.path.join(folder, "test_ds.parquet")).iter_as_seqs()
    )
    trainer = L.Trainer(logger=False, enable_checkpointing=False)

    for rate in rate_list:

        def tmp_func(traj: TrajectoryView) -> Tuple[Trajectory, Trajectory]:
            return uniformsplit(traj, func=get_split_func(output_prefix, rate))

        traj_list = (
            tmp_func(traj)
            for traj in tqdm(
                trajs, desc=f"construct dataset for {output_prefix}, rate: {rate}"
            )
        )

        query_list = []
        db_list = []
        for idx, (traj1, traj2) in enumerate(traj_list):
            if idx < query_size:
                query_list.append(traj1)
            db_list.append(traj2)
        print(f"size of query set: {len(query_list)}, size of db: {len(db_list)}")

        for dataset_name, dataset in (("query", query_list), ("db", db_list)):
            dataloader = DataLoader(
                dataset,
                batch_size=args.batch_size,
                collate_fn=lambda x: collate_fn(x, tokenizer),
                pin_memory=True,
                num_workers=get_num_cpus(),
            )

            output = []
            for emb in trainer.predict(model, dataloaders=[dataloader]):
                output.extend(i.detach().cpu().numpy() for i in emb)

            np.save(
                os.path.join(
                    output_folder, f"{output_prefix}-{dataset_name}-{rate}-vec.npy"
                ),
                output,
            )
            np.save(
                os.path.join(
                    output_folder, f"{output_prefix}-{dataset_name}-{rate}-label.npy"
                ),
                [int(traj.entity_id) for traj in dataset],
            )
