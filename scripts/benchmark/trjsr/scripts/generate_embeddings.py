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

"""Generate TrjSR embeddings for evaluation.

Strictly aligned with the official ``data_for_trjsr`` pipeline
(``generate_data.py`` L186-204):

    for traj in data:               # data = query (1000) + db (100k)
        test_img = ToTensor()(draw_lr(traj2cell_test_lr(traj)))
        sr_img = netG(test_img.unsqueeze(0).cuda())
        vec    = netD(sr_img)
        traj_vec.append(vec)
    torch.save(stack(traj_vec), "vec/<transform>_<rate>_<modeltag>")

For each ``eval_pairs/<transform>_<rate>/{query,db}`` directory produced by
``generate_eval_data.py``, this script renders LR images via the same
``traj_to_image`` Rust function used at training time, runs ``G(LR) → SR``
followed by ``D(SR) → embedding``, and saves the resulting embedding tensor
as a ``.npy`` file under ``--output_dir``.

Outputs::

    embeddings/
    ├── downsample_0.0_query.npy   shape (NUM_QUERY, embedding_dim)
    ├── downsample_0.0_db.npy      shape (NUM_DB,    embedding_dim)
    ├── downsample_0.2_query.npy
    ├── downsample_0.2_db.npy
    ├── ...
    ├── distort_0.7_query.npy
    └── distort_0.7_db.npy
"""

import argparse
from pathlib import Path
from typing import List, Tuple

import numpy as np
import torch
from torch.utils.data import DataLoader, Dataset
from tqdm import tqdm
from trajdl import RectangleBoundary, TrajectoryView, traj_to_image, wgs84
from trajdl.algorithms.trjsr import TrjSRLightning
from trajdl.datasets import TrajectoryDataset


# ── LR-only dataset wrapper (no HR pairing required during evaluation) ───────
class _LROnlyDataset(Dataset):
    """Yields LR ``TrajectoryView`` objects from a TrajectoryDataset.

    Evaluation does not need HR pairing — we only render the LR image and
    push it through the trained ``G + D`` pipeline.
    """

    def __init__(self, dataset: TrajectoryDataset):
        self._dataset = dataset

    def __len__(self) -> int:
        return len(self._dataset)

    def __getitem__(self, idx: int) -> TrajectoryView:
        return self._dataset.get_view(idx)

    def __getitems__(self, indices) -> List[TrajectoryView]:
        return [self[i] for i in indices]


def _make_collate_fn(
    boundary_web: RectangleBoundary,
    lr_width: int,
    lr_height: int,
    pixel_per_cell: int,
):
    """Return a collate_fn that renders LR ``TrajectoryView`` → ``(B,1,H,W)``."""

    def collate(batch: List[TrajectoryView]) -> torch.Tensor:
        imgs = []
        for view in batch:
            traj_wm = view.to_web_mercator()
            img = traj_to_image(
                traj_wm,
                boundary_web,
                lr_width,
                lr_height,
                pixel_per_cell,
            )
            # ToTensor: H×W uint8 → 1×H×W float32 in [0, 1]
            imgs.append(torch.from_numpy(img.astype(np.float32) / 255.0).unsqueeze(0))
        return torch.stack(imgs)

    return collate


# ── Embedding extraction loop ────────────────────────────────────────────────
@torch.no_grad()
def _embed_dataset(
    model: TrjSRLightning,
    dataset_dir: Path,
    boundary_web: RectangleBoundary,
    lr_width: int,
    lr_height: int,
    pixel_per_cell: int,
    batch_size: int,
    num_workers: int,
    device: torch.device,
    desc: str,
) -> np.ndarray:
    """Render every trajectory in ``dataset_dir`` and return its embedding."""
    traj_dataset = TrajectoryDataset.load(str(dataset_dir))
    loader = DataLoader(
        _LROnlyDataset(traj_dataset),
        batch_size=batch_size,
        shuffle=False,
        num_workers=num_workers,
        collate_fn=_make_collate_fn(boundary_web, lr_width, lr_height, pixel_per_cell),
        pin_memory=False,
    )

    all_vecs: List[np.ndarray] = []
    for lr_imgs in tqdm(loader, desc=desc):
        lr_imgs = lr_imgs.to(device, non_blocking=False)
        sr_imgs = model.generator(lr_imgs)
        vecs = model.discriminator(sr_imgs)
        all_vecs.append(vecs.detach().cpu().numpy())
    return np.concatenate(all_vecs, axis=0)


# ── Pair discovery ───────────────────────────────────────────────────────────
def _discover_pairs(eval_pairs_dir: Path) -> List[Tuple[str, Path]]:
    """List every ``<transform>_<rate>`` subdir that has both query/ and db/."""
    pairs: List[Tuple[str, Path]] = []
    for sub in sorted(eval_pairs_dir.iterdir()):
        if not sub.is_dir():
            continue
        if (sub / "query").exists() and (sub / "db").exists():
            pairs.append((sub.name, sub))
    return pairs


# ── Main ─────────────────────────────────────────────────────────────────────
def main() -> None:
    parser = argparse.ArgumentParser(description="Generate TrjSR embeddings")
    parser.add_argument(
        "--eval_pairs_dir",
        type=str,
        required=True,
        help="Directory containing <transform>_<rate>/{query,db} subdirs "
        "(produced by generate_eval_data.py).",
    )
    parser.add_argument(
        "--ckpt_path",
        type=str,
        required=True,
        help="Path to a TrjSRLightning checkpoint (.ckpt) from pretrain.py.",
    )
    parser.add_argument(
        "--output_dir",
        type=str,
        required=True,
        help="Where to write <name>_query.npy / <name>_db.npy.",
    )
    parser.add_argument("--batch_size", type=int, default=128)
    parser.add_argument("--num_workers", type=int, default=4)
    parser.add_argument(
        "--device",
        type=str,
        default="cuda" if torch.cuda.is_available() else "cpu",
    )
    # Image rendering geometry must match training (default = TrjSR LR config).
    parser.add_argument("--lr_width", type=int, default=162)
    parser.add_argument("--lr_height", type=int, default=128)
    parser.add_argument("--pixel_per_cell", type=int, default=2)
    # Porto boundary (matches samples.py); override only if dataset differs.
    parser.add_argument("--min_lon", type=float, default=-8.7005)
    parser.add_argument("--min_lat", type=float, default=41.1001)
    parser.add_argument("--max_lon", type=float, default=-8.5192)
    parser.add_argument("--max_lat", type=float, default=41.2086)
    args = parser.parse_args()

    eval_pairs_dir = Path(args.eval_pairs_dir)
    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    # Load model
    print(f"Loading checkpoint: {args.ckpt_path}")
    model = TrjSRLightning.load_from_checkpoint(args.ckpt_path, map_location="cpu")
    model.eval()
    device = torch.device(args.device)
    model.to(device)

    # Boundary → Web Mercator (rendering precondition)
    boundary_wgs = RectangleBoundary(
        min_point=wgs84(args.min_lon, args.min_lat),
        max_point=wgs84(args.max_lon, args.max_lat),
    )
    boundary_web = boundary_wgs.to_web_mercator()

    pairs = _discover_pairs(eval_pairs_dir)
    if not pairs:
        raise RuntimeError(
            f"No <transform>_<rate>/{{query,db}} subdirs found under {eval_pairs_dir}"
        )
    print(f"Found {len(pairs)} eval pairs: {[name for name, _ in pairs]}")

    for name, sub in pairs:
        for split in ("query", "db"):
            out_path = output_dir / f"{name}_{split}.npy"
            if out_path.exists():
                print(f"  [skip] {out_path.name} already exists")
                continue
            vecs = _embed_dataset(
                model=model,
                dataset_dir=sub / split,
                boundary_web=boundary_web,
                lr_width=args.lr_width,
                lr_height=args.lr_height,
                pixel_per_cell=args.pixel_per_cell,
                batch_size=args.batch_size,
                num_workers=args.num_workers,
                device=device,
                desc=f"{name}/{split}",
            )
            np.save(out_path, vecs)
            print(f"  [saved] {out_path.name}: shape={vecs.shape}")

    print(f"\nDone. Output: {output_dir}")


if __name__ == "__main__":
    main()
