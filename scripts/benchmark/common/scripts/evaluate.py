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
# 单实现 runner（WS2 合流）：消费方为
# scripts/benchmark/transfertraj/eval.sh（硬钉 --adapter transfertraj
# 复用本脚本）；统一矩阵退役后矩阵侧消费方同步退役。
"""UniTE downstream evaluation runner (wo_finetune strategy: frozen encoder + probe head).

Protocol (the UniTE reference-implementation protocol): classification/destination use the
FCPredictor-basis probe (hidden=256, 10 epochs, batch 256, lr 1e-3), tte uses
an isomorphic regression head, and search is L2 hit ratio (each side's own
positives + shared negatives). stdout prints the grep keyword
``[UNIT-EVAL]``.

Layering (closed interface, open data): task materialization
(``trajdl.evaluation.tasks``) produces row-aligned task samples ->
``EmbeddingBatch`` carriers -> adapters in the registry structurally implement
the ``EmbeddingSource`` protocol for encoding -> numpy exit -> the library's
heads/metrics. The runner is fully agnostic of concrete algorithms (onboarding
a new algorithm = one adapter class with the registration decorator).

Usage::

    python scripts/benchmark/common/scripts/evaluate.py \
        --adapter ctle --ckpt <best.ckpt> \
        --converted-dir output/chengdu --branch grid \
        --task classification --output-json output/chengdu/eval_cls.json

transfertraj consumer: ``scripts/benchmark/transfertraj/eval.sh`` invokes this
script with ``--adapter transfertraj`` + ``--assets-dir`` (EVAL_MODES x 4-task loop).
"""

import argparse
import json
from pathlib import Path

import numpy as np

# 全部算法 adapter 随 `import trajdl.evaluation` 注册（产品内置 trajdl.evaluation.adapters）；
# 任务物化已上收 trajdl.evaluation.tasks（原本地副本 downstream_tasks.py 已删）
from trajdl.evaluation import (
    EMBEDDING_SOURCES,
    DegenerateCorpusError,
    FinetuneHead,
    ProbingHead,
    RetrievalHead,
    classification_metrics,
    regression_metrics,
)
from trajdl.evaluation import tasks as _tasks
from trajdl.evaluation.encoders import to_numpy

# UniTE 下游 config（downstreams/*.json）：num_epoch=10 / batch=256 / lr=1e-3 / fc-h256
PROBE_KWARGS = {"hidden_size": 256, "max_epochs": 10, "lr": 1e-3, "batch_size": 256}


def encode_samples(adapter, samples, batch_size: int = 256) -> np.ndarray:
    """Task samples -> ``(N, D)`` float32 embeddings (the protocol exit converts to numpy uniformly)."""
    batch = _tasks.samples_to_embedding_batch(samples)
    return to_numpy(adapter.encode_batched(batch, batch_size=batch_size))


def _prepare_labels(task: str, train, test):
    """Unified exit for classification/regression labels: returns (y_train, y_test, num_classes)."""
    if task == "destination":
        return _tasks.factorize_label_symbols(train.label_symbols, test.label_symbols)
    y_train, y_test = train.labels, test.labels
    return y_train, y_test, int(max(y_train.max(), y_test.max())) + 1


def run_probe_task(adapter, task: str, converted_dir: Path, branch: str, device: str):
    train = _tasks.build_task_samples(task, converted_dir / "train", branch=branch)
    test = _tasks.build_task_samples(task, converted_dir / "test", branch=branch)
    x_train = encode_samples(adapter, train)
    x_test = encode_samples(adapter, test)

    if task == "tte":
        head = ProbingHead("regression", device=device, **PROBE_KWARGS)
        head.fit(x_train, train.labels)
        return regression_metrics(test.labels, head.scores(x_test))

    y_train, y_test, num_classes = _prepare_labels(task, train, test)
    head = ProbingHead(
        "classification", num_classes=num_classes, device=device, **PROBE_KWARGS
    )
    head.fit(x_train, y_train)
    scores = head.scores(x_test)
    return classification_metrics(y_test, scores, ks=(1, 5, 10))


def run_finetune_task(
    adapter, task: str, converted_dir: Path, branch: str, device: str, max_epochs: int
):
    """L3 finetune tier (run_mode=full): carriers in, joint training of head+encoder."""
    train = _tasks.build_task_samples(task, converted_dir / "train", branch=branch)
    test = _tasks.build_task_samples(task, converted_dir / "test", branch=branch)

    if task == "tte":
        head = FinetuneHead(
            adapter,
            task="regression",
            device=device,
            hidden_size=256,
            max_epochs=max_epochs,
            lr=1e-3,
            batch_size=256,
        )
        head.fit(_tasks.samples_to_embedding_batch(train), train.labels)
        return regression_metrics(
            test.labels, head.scores(_tasks.samples_to_embedding_batch(test))
        )

    y_train, y_test, num_classes = _prepare_labels(task, train, test)
    head = FinetuneHead(
        adapter,
        task="classification",
        num_classes=num_classes,
        device=device,
        hidden_size=256,
        max_epochs=max_epochs,
        lr=1e-3,
        batch_size=256,
    )
    head.fit(_tasks.samples_to_embedding_batch(train), y_train)
    scores = head.scores(_tasks.samples_to_embedding_batch(test))
    return classification_metrics(y_test, scores, ks=(1, 5, 10))


def run_search_task(adapter, converted_dir: Path, branch: str):
    try:
        batch, qry_idx, tgt_idx, neg_idx = _tasks.build_search_inputs(
            converted_dir / "test",
            stat_split_dir=converted_dir / "train",
            branch=branch,
        )
    except DegenerateCorpusError as exc:
        # USE_SMALL_DATASET 冒烟小 N 档位：锚点窗口内无足量轨迹 → ksegsimidx 退化
        # （tasks.py 边界错误）。声明式跳过 + nan 指标，不中断链路；正式全量运行
        # 出题非退化，本分支零触发（矩阵数字零影响）。
        print(f"[UNIT-EVAL] task=search SKIPPED (degenerate small corpus): {exc}")
        return {"hit@1": float("nan")}
    emb = to_numpy(adapter.encode_batched(batch))
    # UniTE cal_pres_and_labels：候选 = [各自正样本, 共享负样本]，gt = 第 0 列
    db = np.concatenate([emb[tgt_idx], emb[neg_idx]], axis=0)
    gt = np.arange(len(qry_idx))
    return RetrievalHead().evaluate(emb[qry_idx], db, gt, ks=(1,), metric="l2")


def main():
    parser = argparse.ArgumentParser(
        description="UniTE downstream evaluation (wo_finetune)"
    )
    parser.add_argument("--adapter", required=True, choices=sorted(EMBEDDING_SOURCES))
    parser.add_argument(
        "--ckpt",
        required=True,
        help="unitraj accepts a *.ckpt/.pt path, or random (randomly-initialized control)",
    )
    parser.add_argument(
        "--tokenizer", default=None, help="tokenizer.json for tale/trajcl"
    )
    parser.add_argument(
        "--cell-embeddings", default=None, help="cell_embeddings.pt for trajcl"
    )
    parser.add_argument(
        "--assets-dir",
        default=None,
        help="poi/road embedding asset directory for transfertraj",
    )
    parser.add_argument(
        "--allow-legacy-checkpoint",
        action="store_true",
        help="explicit opt-in for transfertraj checkpoints whose hyper_parameters "
        "require torch's legacy pickle protocol (weights_only=True cannot read "
        "them; loading executes arbitrary code from the file); refused by default",
    )
    parser.add_argument(
        "--embedding-dim", type=int, default=None, help="embedding dimension for tale"
    )
    parser.add_argument(
        "--norm-mean",
        type=float,
        nargs=2,
        default=None,
        metavar=("LON", "LAT"),
        help="coordinate mean for unitraj normalization: per-corpus statistics "
        "the checkpoint was trained under (required by --adapter unitraj)",
    )
    parser.add_argument(
        "--norm-std",
        type=float,
        nargs=2,
        default=None,
        metavar=("LON", "LAT"),
        help="coordinate std for unitraj normalization: per-corpus statistics "
        "the checkpoint was trained under (required by --adapter unitraj)",
    )
    parser.add_argument(
        "--converted-dir",
        required=True,
        help="samples.py artifact root (contains {train,valid,test})",
    )
    parser.add_argument("--branch", default="grid", choices=["road", "grid"])
    parser.add_argument(
        "--task",
        required=True,
        choices=["classification", "destination", "tte", "search"],
    )
    parser.add_argument(
        "--run-mode",
        default="wo_finetune",
        choices=["wo_finetune", "full"],
        help="wo_finetune=frozen encoder + probe (default); full=L3 joint fine-tuning (search has no training semantics, the two modes are equivalent)",
    )
    parser.add_argument(
        "--finetune-epochs",
        type=int,
        default=10,
        help="joint fine-tuning epochs for run-mode=full (defaults to 10, same as the UniTE probe protocol)",
    )
    parser.add_argument(
        "--device",
        default=None,
        help="defaults to auto-detection: cuda (GPU pod) / cpu; passing cpu explicitly forces run-to-run determinism",
    )
    parser.add_argument("--output-json", default=None)
    parser.add_argument(
        "--seed",
        type=int,
        default=None,
        help="when set, pins the torch global RNG (torch.manual_seed) so the randn routing noise during evaluation is bit-for-bit reproducible; default None keeps the existing behavior",
    )
    args = parser.parse_args()

    if args.seed is not None:
        # Opt-in determinism harness: pins the global torch RNG so SCMoE's
        # randn routing noise and head initialization replay identically.
        import torch

        torch.manual_seed(args.seed)

    adapter = EMBEDDING_SOURCES[args.adapter].from_args(args)
    converted_dir = Path(args.converted_dir)
    if args.task == "search":
        metrics = run_search_task(adapter, converted_dir, args.branch)
    elif args.run_mode == "full":
        metrics = run_finetune_task(
            adapter,
            args.task,
            converted_dir,
            args.branch,
            args.device,
            max_epochs=args.finetune_epochs,
        )
    else:
        metrics = run_probe_task(
            adapter, args.task, converted_dir, args.branch, args.device
        )

    metrics = {k: round(float(v), 6) for k, v in metrics.items()}
    print(
        f"[UNIT-EVAL] adapter={args.adapter} task={args.task} branch={args.branch} mode={args.run_mode}"
    )
    for k, v in metrics.items():
        print(f"[UNIT-EVAL] {k}: {v}")
    if args.output_json:
        Path(args.output_json).write_text(json.dumps(metrics, indent=2))


if __name__ == "__main__":
    main()
