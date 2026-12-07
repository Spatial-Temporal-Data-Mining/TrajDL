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

import numpy as np
import torch
from tqdm import tqdm
from trajdl.algorithms.ctle import CTLETrainingFramework
from trajdl.algorithms.loc_pred.erpp import ErppNextLocPredictor
from trajdl.common.samples import NextLocPredSample
from trajdl.datasets.modules.loc_pred import NextLocPredDataModule
from trajdl.metrics.loc_pred import macro_classify_metrics, next_loc_metrics
from trajdl.utils import find_best_checkpoint, load_tokenizer

TOP_N = (1, 5)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--ckpt_folder",
        type=Path,
        required=True,
        help="checkpoint directory of the finetune stage",
    )
    parser.add_argument(
        "--data_folder",
        type=Path,
        required=True,
        help="output directory of samples.py (contains test_ds / tokenizer.json)",
    )
    # finetune ModelCheckpoint 监控 val_acc1（mode=max），
    # 因此 ckpt 按文件名中 val_acc1 最大者为最优，固定 is_maximizing=True
    parser.add_argument("--embedding_dim", type=int, default=128)
    parser.add_argument("--lstm_hidden_size", type=int, default=512)
    parser.add_argument("--fc_hidden_size", type=int, default=512)
    parser.add_argument("--hidden_size", type=int, default=512, help="CTLE FFN width")
    parser.add_argument("--max_len", type=int, default=100)
    parser.add_argument("--num_layers", type=int, default=4)
    parser.add_argument("--n_heads", type=int, default=8)
    parser.add_argument("--batch_size", type=int, default=256)
    parser.add_argument("--pre_len", type=int, default=3)
    parser.add_argument(
        "--device",
        choices=["auto", "cpu", "cuda"],
        default="auto",
        help="evaluation device: auto detects automatically (uses a GPU when one exists)",
    )
    args = parser.parse_args()

    tokenizer_path = str(args.data_folder / "tokenizer.json")
    ckpt_path = args.ckpt_folder / find_best_checkpoint(
        str(args.ckpt_folder), is_maximizing=True
    )
    print(f"loading checkpoint from {ckpt_path}")

    # 不用 load_from_checkpoint：hparams 里存的是训练机器上的绝对路径，
    # 跨机器反序列化不可复现，这里显式重建并灌入 state_dict
    tokenizer = load_tokenizer(tokenizer=tokenizer_path)
    predictor = ErppNextLocPredictor(
        embedding_layer=None,  # 由 framework 注入 ctle_emb（作者协议）
        embedding_dim=args.embedding_dim,
        lstm_hidden_size=args.lstm_hidden_size,
        fc_hidden_size=args.fc_hidden_size,
        tokenizer=tokenizer_path,
    )
    framework = CTLETrainingFramework(
        embedding_type="tp",
        embedding_dim=args.embedding_dim,
        max_len=args.max_len,
        num_layers=args.num_layers,
        n_heads=args.n_heads,
        tokenizer=tokenizer_path,
        hidden_size=args.hidden_size,
        mode="train",
        predictor=predictor,
    ).eval()

    checkpoint = torch.load(ckpt_path, map_location="cpu", weights_only=False)
    framework.load_state_dict(checkpoint["state_dict"])

    if args.device == "auto":
        device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    else:
        device = torch.device(args.device)
        if device.type == "cuda" and not torch.cuda.is_available():
            raise RuntimeError(
                "--device cuda was requested but no usable GPU is available in this container"
            )
    framework.to(device)
    print(f"checkpoint loaded, evaluating on {device}")

    dm = NextLocPredDataModule(
        tokenizer=tokenizer_path,
        test_ds_path=str(args.data_folder / "test_ds"),
        val_batch_size=args.batch_size,
        num_cpus=-1,
        pre_len=args.pre_len,
    )
    dm.setup("test")
    loader = dm.test_dataloader()

    totals = {f"acc{n}": 0.0 for n in TOP_N}
    totals["mrr"] = 0.0
    n_total = 0
    pred_chunks, label_chunks = [], []
    with torch.inference_mode():
        for batch in tqdm(loader, desc="evaluating"):
            batch_gpu = NextLocPredSample(
                full_seq=batch.full_seq.to(device),
                valid_len=batch.valid_len.to(device),
                trg_seq=batch.trg_seq,
                ts_src=batch.ts_src.to(device),
                pre_len=batch.pre_len,
            )
            logits = framework.downstream_logits(batch_gpu).cpu()
            metrics = next_loc_metrics(logits, batch.trg_seq, top_n=TOP_N)
            metrics.pop("macro_f1")
            bs = batch.full_seq.shape[0]
            for key, value in metrics.items():
                totals[key] += value * bs
            n_total += bs
            pred_chunks.append(logits.argmax(dim=-1).reshape(-1).cpu().numpy())
            label_chunks.append(batch.trg_seq.reshape(-1).cpu().numpy())

    results = {key: totals[key] / n_total for key in totals}
    # macro 三项在全量 test 上全局计算，对齐 baseline 口径
    results.update(
        macro_classify_metrics(
            np.concatenate(label_chunks), np.concatenate(pred_chunks)
        )
    )
    # grep 友好输出，供外部调度器入口脚本回填结果
    for key, value in results.items():
        print(f"{key}: {value:.6f}")
