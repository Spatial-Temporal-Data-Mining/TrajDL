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
import logging
import os
import random
import re
from pathlib import Path

import numpy as np
import orjson
import torch
from torch_geometric.nn import Node2Vec
from tqdm import tqdm
from trajdl.utils import try_gpu

logging.basicConfig(
    level=logging.INFO,
    format="[%(asctime)s] [%(levelname)s] %(message)s",
)
logger = logging.getLogger(__name__)


def resolve_seed(raw) -> int:
    """Parse a seed-knob value into a non-negative integer, exiting with an error immediately on an illegal value.

    Numeric-validation fail-fast: the error surface
    must be a clear message naming ``ASSET_SEED``; a bare ``ValueError``
    bubbling up is forbidden, and so is silently falling back to the default
    (a silent fallback equals a broken chain -- a 5-seed batch would degrade
    into repeated runs with the same seed).
    """
    text = "" if raw is None else str(raw)
    if not re.fullmatch(r"[0-9]+", text):
        raise SystemExit(
            f"Invalid seed {raw!r}: ASSET_SEED / --seed must be a non-negative "
            "integer (numeric fail-fast)."
        )
    seed = int(text)
    if seed > 2**32 - 1:
        # numpy legacy RandomState 种子区间上界——不拦则 np.random.seed 裸 ValueError
        raise SystemExit(
            f"Invalid seed {raw!r}: ASSET_SEED / --seed must be <= 2**32-1 "
            "(numpy seed range; numeric fail-fast)."
        )
    return seed


def load_edges(edges_file: Path, device: torch.device) -> torch.Tensor:
    """Load the edge table and convert it to Tensor[2, num_edges] format."""
    with open(edges_file, "rb") as f:
        edges = orjson.loads(f.read())
    edges = torch.tensor(edges, dtype=torch.long, device=device).T
    logger.info(f"Loaded edges: shape {edges.shape}")
    return edges


def train_node2vec(
    edge_index: torch.Tensor,
    embedding_dim: int = 256,
    walk_length: int = 50,
    context_size: int = 10,
    walks_per_node: int = 10,
    num_negative_samples: int = 10,
    p: float = 1.0,
    q: float = 1.0,
    batch_size: int = 32,
    lr: float = 0.001,
    num_epochs: int = 20,
    patience: int = 10,
    num_workers: int = 4,
    device: torch.device = None,
) -> torch.Tensor:
    """Train the node2vec model.

    Parameters
    ----------
    edge_index : torch.Tensor
        edge table, shape [2, num_edges], node IDs are cell_id
    embedding_dim : int
        embedding dimensionality
    walk_length : int
        random-walk length
    context_size : int
        context window size
    walks_per_node : int
        number of walks per node
    num_negative_samples : int
        number of negative samples
    p : float
        Return parameter
    q : float
        In-out parameter
    batch_size : int
        batch size
    lr : float
        learning rate
    num_epochs : int
        number of training epochs
    patience : int
        early-stopping patience
    num_workers : int
        number of data-loading threads
    device : torch.device
        training device

    Returns
    -------
    torch.Tensor
        learned embedding, shape [num_nodes, embedding_dim]
    """
    if device is None:
        device = try_gpu()

    num_nodes = edge_index.max().item() + 1
    logger.info(
        f"Training node2vec: num_nodes={num_nodes}, num_edges={edge_index.shape[1]}"
    )
    logger.info(
        f"Parameters: embedding_dim={embedding_dim}, walk_length={walk_length}, "
        f"context_size={context_size}, walks_per_node={walks_per_node}, "
        f"num_epochs={num_epochs}"
    )

    model = Node2Vec(
        edge_index,
        embedding_dim=embedding_dim,
        walk_length=walk_length,
        context_size=context_size,
        walks_per_node=walks_per_node,
        num_negative_samples=num_negative_samples,
        p=p,
        q=q,
        sparse=True,
    ).to(device)

    loader = model.loader(batch_size=batch_size, shuffle=True, num_workers=num_workers)
    optimizer = torch.optim.SparseAdam(model.parameters(), lr=lr)

    best_loss = float("inf")
    best_epoch = 0
    worse_count = 0
    best_state = None

    for epoch in range(num_epochs):
        model.train()
        total_loss = 0.0
        for pos_rw, neg_rw in tqdm(loader, desc=f"Epoch {epoch}", leave=False):
            optimizer.zero_grad()
            loss = model.loss(pos_rw.to(device), neg_rw.to(device))
            loss.backward()
            optimizer.step()
            total_loss += loss.item()

        avg_loss = total_loss / len(loader)
        logger.info(f"Epoch {epoch:03d}: loss={avg_loss:.4f}")

        if avg_loss < best_loss:
            best_loss = avg_loss
            best_epoch = epoch
            worse_count = 0
            best_state = {k: v.clone() for k, v in model.state_dict().items()}
        else:
            worse_count += 1
            if worse_count >= patience:
                logger.info(f"Early stopping at epoch {epoch}")
                break

    # 加载最佳状态
    model.load_state_dict(best_state)
    embeddings = model().detach().cpu()
    logger.info(
        f"Training complete: best_epoch={best_epoch}, best_loss={best_loss:.4f}"
    )

    return embeddings


def get_lightweight_params() -> dict:
    """Return the reduced parameters for a fast smoke test."""
    return {
        "walk_length": 10,
        "context_size": 5,
        "walks_per_node": 5,
        "num_negative_samples": 5,
        "batch_size": 16,
        "lr": 0.01,
        "num_epochs": 5,
        "patience": 3,
        "num_workers": 0,
    }


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Train node2vec for TrajCL")
    parser.add_argument(
        "--output_folder",
        type=Path,
        required=False,
        default=Path("output") / "porto",
        help="output directory",
    )
    parser.add_argument(
        "--seed",
        type=str,
        default=None,
        help="asset-layer random seed (ASSET_SEED, always 42): "
        "the seeding value for node2vec random walks / shuffling / negative sampling. "
        "Defaults to the ASSET_SEED environment variable, or 42 when unset.",
    )
    args = parser.parse_args()

    # 种子解析（数值 fail-fast）：显式 --seed > 环境变量 ASSET_SEED > 默认 42
    seed_raw = (
        args.seed if args.seed is not None else os.environ.get("ASSET_SEED", "42")
    )
    seed = resolve_seed(seed_raw)

    # 数据集资产播种：必须在 Node2Vec 模型构建与随机
    # 游走 DataLoader 创建之前完成；torch.manual_seed 同时播种 CPU 与所有 CUDA 设备。
    torch.manual_seed(seed)
    random.seed(seed)
    np.random.seed(seed)
    logger.info(
        f"[Asset Layer] Seeded torch/random/numpy with seed={seed} (ASSET_SEED knob)"
    )

    output_folder: Path = args.output_folder

    # 环境变量支持
    use_small = os.environ.get("USE_SMALL_DATASET") is not None
    device = try_gpu()

    # 加载边表
    edges_file = output_folder / "edges.txt"
    edge_index = load_edges(edges_file, device)

    # 训练参数：完整训练 or 快速冒烟测试
    if use_small:
        logger.info("USE_SMALL_DATASET mode: using lightweight parameters")
        train_params = get_lightweight_params()
    else:
        train_params = {}

    # MAX_EPOCHS override (for smoke testing)
    max_epochs_override = os.environ.get("MAX_EPOCHS")
    if max_epochs_override is not None:
        train_params["num_epochs"] = int(max_epochs_override)
        logger.info(f"MAX_EPOCHS override: num_epochs={max_epochs_override}")

    # 训练 node2vec（使用同一套代码）
    embeddings = train_node2vec(edge_index, device=device, **train_params)

    # 保存 cell embeddings
    cell_emb_file = output_folder / "cell_embeddings.pt"
    torch.save(embeddings, cell_emb_file)
    logger.info(f"Saved cell embeddings to {cell_emb_file}, shape={embeddings.shape}")
