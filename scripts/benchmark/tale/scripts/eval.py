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
from trajdl.algorithms.embeddings.base import SimpleEmbedding, Word2VecEmbedding
from trajdl.algorithms.loc_pred.erpp import ErppNextLocPredictor
from trajdl.algorithms.loc_pred.gru import GruLocPredictor
from trajdl.algorithms.tale import TaleTrainingFramework
from trajdl.datasets.modules.loc_pred import NextLocPredDataModule
from trajdl.metrics.loc_pred import macro_classify_metrics, next_loc_metrics
from trajdl.utils import find_best_checkpoint, load_tokenizer

# 对齐作者 downstream/next_loc.py 的 CLASSIFY_TOP_N_LIST
TOP_N = (1, 2, 3, 4, 5, 10, 20)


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
        default=Path("output") / "foursquare_nyc",
        help="output directory of samples.py (contains test_ds / tokenizer.pkl / forest.npz)",
    )
    parser.add_argument("--embedding_dim", type=int, default=128)
    parser.add_argument("--lstm_hidden_size", type=int, default=512)
    parser.add_argument("--fc_hidden_size", type=int, default=512)
    parser.add_argument(
        "--hidden_size",
        type=int,
        default=256,
        help="hidden size of GruLocPredictor (effective with --predictor gru)",
    )
    parser.add_argument(
        "--predictor",
        choices=["erpp", "gru"],
        default="erpp",
        help="erpp: ERPP predictor (default protocol); gru: author-protocol single-layer GRU head",
    )
    parser.add_argument(
        "--is_maximizing",
        action="store_true",
        help="the metric in checkpoint file names selects the best by maximum (e.g. val_acc1); "
        "by default the minimum val_loss wins",
    )
    parser.add_argument("--batch_size", type=int, default=256)
    parser.add_argument("--pre_len", type=int, default=1)
    parser.add_argument(
        "--device",
        choices=["auto", "cpu", "cuda"],
        default="auto",
        help="evaluation device: auto detects automatically (uses a GPU when one exists). "
        "Historical recorded values are on a pure-CPU basis; mind floating-point tail "
        "differences when comparing across bases",
    )
    parser.add_argument(
        "--predictor_embedding",
        choices=["tale", "simple", "w2v"],
        default="tale",
        help="tale: pretrained TaleEmbedding (TALE main experiment); "
        "simple: randomly initialized SimpleEmbedding (random baseline experiment); "
        "w2v: gensim Word2VecEmbedding (ns/hs baseline, requires --word2vec_model_path, "
        "embedding_dim automatically takes the model's vector_size)",
    )
    parser.add_argument(
        "--word2vec_model_path",
        type=Path,
        default=None,
        help="gensim model path for --predictor_embedding w2v "
        "(e.g. output/foursquare_nyc/word2vec_ns.model)",
    )
    parser.add_argument(
        "--allow_gensim_pickle",
        action="store_true",
        help="explicit opt-in for reading --word2vec_model_path through gensim's "
        "pickle-based loader, which executes arbitrary code embedded in the file; "
        "without it the w2v embedding arm refuses the model path",
    )
    args = parser.parse_args()

    if args.predictor_embedding == "w2v" and args.word2vec_model_path is None:
        parser.error(
            "--predictor_embedding w2v requires an explicit --word2vec_model_path"
        )

    tokenizer_path = str(args.data_folder / "tokenizer.pkl")
    forest_path = str(args.data_folder / "forest.npz")

    ckpt_path = args.ckpt_folder / find_best_checkpoint(
        str(args.ckpt_folder), is_maximizing=args.is_maximizing
    )
    print(f"loading checkpoint from {ckpt_path}")

    # 不用 load_from_checkpoint：hparams 里存的是训练机器上的绝对路径，
    # 跨机器反序列化不可复现，这里显式重建并灌入 state_dict
    tokenizer = load_tokenizer(tokenizer=tokenizer_path)
    embedding_layer = None
    if args.predictor_embedding == "simple":
        embedding_layer = SimpleEmbedding(
            tokenizer=tokenizer, embedding_dim=args.embedding_dim
        )
    if args.predictor_embedding == "w2v":
        embedding_layer = Word2VecEmbedding(
            tokenizer=tokenizer,
            model_path=str(args.word2vec_model_path),
            allow_gensim_pickle=args.allow_gensim_pickle,
        )
        # predictor 的 RNN 尺寸必须与 gensim 模型 vector_size 一致
        args.embedding_dim = embedding_layer.embedding_dim
        print(f"word2vec vector_size={args.embedding_dim}")
    if args.predictor == "gru":
        predictor = GruLocPredictor(
            embedding_layer=embedding_layer,
            embedding_dim=args.embedding_dim,
            hidden_size=args.hidden_size,
            tokenizer=tokenizer_path,
        )
    else:
        predictor = ErppNextLocPredictor(
            embedding_layer=embedding_layer,
            embedding_dim=args.embedding_dim,
            lstm_hidden_size=args.lstm_hidden_size,
            fc_hidden_size=args.fc_hidden_size,
            tokenizer=tokenizer_path,
        )
    framework = TaleTrainingFramework(
        tokenizer=tokenizer_path,
        embedding_dim=args.embedding_dim,
        forest_path=forest_path,
        mode="train",
        predictor=predictor,
    ).eval()

    checkpoint = torch.load(ckpt_path, map_location="cpu", weights_only=False)
    state_dict = checkpoint["state_dict"]
    # 兼容旧 finetune ckpt：inner_emb/slot_emb 是预训练专用辅助参数，
    # 下游模型（train 模式不加载 forest）已不包含这些键
    state_dict = {
        key: value
        for key, value in state_dict.items()
        if not key.startswith(("tale_emb.inner_emb.", "tale_emb.slot_emb."))
    }
    framework.load_state_dict(state_dict)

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
            logits = framework.predictor(
                batch.full_seq.to(device),
                batch.valid_len.to(device),
                batch.pre_len,
                batch.ts_src.to(device),
            ).cpu()
            metrics = next_loc_metrics(logits, batch.trg_seq, top_n=TOP_N)
            metrics.pop("macro_f1")
            bs = batch.full_seq.shape[0]
            for key, value in metrics.items():
                totals[key] += value * bs
            n_total += bs
            pred_chunks.append(logits.argmax(dim=-1).reshape(-1).cpu().numpy())
            label_chunks.append(batch.trg_seq.reshape(-1).cpu().numpy())

    results = {key: totals[key] / n_total for key in totals}
    # macro 三项在全量 test 上全局计算，对齐作者 cal_classify_metric 口径
    results.update(
        macro_classify_metrics(
            np.concatenate(label_chunks), np.concatenate(pred_chunks)
        )
    )
    # grep 友好输出，供外部调度器入口脚本回填结果
    for key, value in results.items():
        print(f"{key}: {value:.6f}")
