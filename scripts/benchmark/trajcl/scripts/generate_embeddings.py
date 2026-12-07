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

"""Generate embeddings for TrajCL model on similarity retrieval task.

This script separates the model inference step from evaluation.
It loads the pretrained model, computes embeddings for test datasets,
and saves them along with labels as numpy arrays for later evaluation.
"""

import argparse
import os
import pickle
import re
import sys
import warnings
from typing import List, Tuple, Union

import numpy as np
import polars as pl
import torch
from torch.nn.utils.rnn import pad_sequence
from tqdm import tqdm
from trajdl import (
    CoordinateSystem,
    Trajectory,
    TrajectoryView,
    generate_spatial_features,
)
from trajdl.algorithms.trajcl.model import TrajCLLightning
from trajdl.tokenizers.trajcl import TrajCLTokenizer


def _trajs_from_table(df, part: str):
    """Rebuild one part's Trajectory list from the open-format testset table."""
    sub = df.filter(pl.col("part") == part)
    trajs = []
    for group in sub.partition_by("traj_id", maintain_order=True, include_key=True):
        coords = np.stack([group["x"].to_numpy(), group["y"].to_numpy()], axis=1)
        coord_system = getattr(CoordinateSystem, group["coord_system"][0])
        entity_id = group["entity_id"][0]
        trajs.append(Trajectory.from_numpy(coords, coord_system, entity_id=entity_id))
    return trajs


def load_test_data(
    filepath: str,
    trust_pickle: bool = False,
) -> Tuple[List[Trajectory], List[Trajectory]]:
    """Load test data from the open-format parquet or the legacy pickle.

    ``*.parquet`` (written by ``generate_test_data.save_dataset``) is parsed
    without executing object code: (query_list, db_list) are rebuilt from the
    long-form table, each a list of Trajectory objects with the coordinate
    system preserved.

    ``*.pkl`` (the legacy export of raw Trajectory objects) goes through
    pickle, which executes arbitrary code embedded in the file; the trust gate
    below refuses it BEFORE any read, so without ``trust_pickle``
    (CLI: ``--i-trust-this-pickle``) nothing is ever unpickled. When granted, a
    :class:`RuntimeWarning` is emitted.
    """
    if filepath.endswith(".parquet"):
        df = pl.read_parquet(filepath)
        return _trajs_from_table(df, "query"), _trajs_from_table(df, "db")
    if not trust_pickle:
        raise ValueError(
            f"{filepath}: the similarity test data is a legacy pickle of "
            "Trajectory objects; unpickling it executes arbitrary code "
            "embedded in the file. Re-generate the testset with "
            "generate_test_data.py to get the open-format *.parquet export, "
            "or pass --i-trust-this-pickle for a pickle you trust"
        )
    warnings.warn(
        f"unpickling {filepath} executes arbitrary code embedded in the file "
        "(--i-trust-this-pickle granted)",
        RuntimeWarning,
        stacklevel=2,
    )
    with open(filepath, "rb") as f:
        query_list, db_list = pickle.load(f)
    return query_list, db_list


def trajectory_to_model_input(
    traj: Union[Trajectory, TrajectoryView],
    tokenizer: TrajCLTokenizer,
) -> Tuple[torch.Tensor, torch.Tensor, int]:
    """Convert a Trajectory to model input tensors.

    The Trajectory object carries its own coordinate system, so the tokenizer
    can correctly handle the conversion without any manual coord_system specification.
    """
    result = tokenizer.encode_traj(traj, return_as="pt", return_coords=True)

    boundary = tokenizer.web_grid.boundary
    step_x = tokenizer.web_grid.step_x
    # Match original TrajCL: ref_length = cell_size * 11 / sqrt(2)
    ref_length = step_x * 11 / 1.414

    spatial_features = generate_spatial_features(
        result.coords,
        boundary.min_x,
        boundary.max_x,
        boundary.min_y,
        boundary.max_y,
        ref_length,
    )
    spatial_tensor = torch.tensor(spatial_features, dtype=torch.float32)

    return result.token_ids, spatial_tensor, len(result.token_ids)


@torch.no_grad()
def compute_embeddings(
    model: TrajCLLightning,
    tokenizer: TrajCLTokenizer,
    traj_list: List[Union[Trajectory, TrajectoryView]],
    batch_size: int = 256,
    device: str = "cuda",
) -> np.ndarray:
    model.eval()
    model.to(device)

    all_embeddings = []

    for i in tqdm(range(0, len(traj_list), batch_size), desc="Computing embeddings"):
        batch_trajs = traj_list[i : i + batch_size]

        tokens_list = []
        spatial_list = []
        lengths_list = []

        for traj in batch_trajs:
            tokens, spatial, length = trajectory_to_model_input(traj, tokenizer)
            tokens_list.append(tokens)
            spatial_list.append(spatial)
            lengths_list.append(length)

        cell_seq = pad_sequence(
            tokens_list, batch_first=True, padding_value=tokenizer.pad
        )

        max_len = cell_seq.shape[1]
        spatial_feat = torch.zeros(len(spatial_list), max_len, 4)
        for j, feat in enumerate(spatial_list):
            spatial_feat[j, : feat.shape[0], :] = feat

        cell_seq = cell_seq.to(device)
        spatial_feat = spatial_feat.to(device)

        from trajdl.common.samples import TrajCLSample

        sample = TrajCLSample(
            view1_cell_seq=cell_seq,
            view1_spatial_feat=spatial_feat,
            view1_lengths=lengths_list,
            view2_cell_seq=cell_seq,
            view2_spatial_feat=spatial_feat,
            view2_lengths=lengths_list,
        )

        embeddings = model(sample)
        all_embeddings.append(embeddings.cpu().numpy())

    return np.vstack(all_embeddings)


def main():
    parser = argparse.ArgumentParser(description="Generate embeddings for TrajCL")
    parser.add_argument(
        "--output_folder",
        type=str,
        required=True,
        help="Output folder containing model and test data",
    )
    parser.add_argument(
        "--test_type",
        type=str,
        nargs="+",
        choices=["raw", "downsampling", "distort"],
        default=["raw"],
        help="Test types to generate embeddings for (can specify multiple)",
    )
    parser.add_argument(
        "--rate",
        type=float,
        nargs="*",
        default=None,
        help="Rates for downsampling/distort datasets",
    )
    parser.add_argument(
        "--batch_size",
        type=int,
        default=1024,
        help="Batch size for inference",
    )
    parser.add_argument(
        "--device",
        type=str,
        default="cuda",
        help="Device for inference",
    )
    parser.add_argument(
        "--i-trust-this-pickle",
        action="store_true",
        help="allow unpickling the similarity test data (executes arbitrary "
        "code from the file); refused without this flag",
    )
    args = parser.parse_args()

    # Build list of (test_type, rate) pairs to process
    test_type_rate_pairs = []
    for test_type in args.test_type:
        if test_type == "raw":
            test_type_rate_pairs.append((test_type, None))
        else:
            rate_list = args.rate
            if rate_list is None or len(rate_list) == 0:
                raise ValueError(f"--rate is required for test type {test_type}")
            for rate in rate_list:
                test_type_rate_pairs.append((test_type, rate))

    lightning_dir = os.path.join(args.output_folder, "lightning_logs")
    version_dirs = sorted(
        [d for d in os.listdir(lightning_dir) if d.startswith("version_")],
        key=lambda x: int(x.split("_")[1]),
    )
    checkpoint_dir = os.path.join(lightning_dir, version_dirs[-1], "checkpoints")
    ckpt_files = [f for f in os.listdir(checkpoint_dir) if f.endswith(".ckpt")]
    if not ckpt_files:
        raise FileNotFoundError(f"No .ckpt file found in {checkpoint_dir}")

    # Select checkpoint by lowest train_loss (parsed from filename
    # "trajcl-epoch=NNN-train_loss=X.XXXXXX.ckpt"). Fallback to "last.ckpt"
    # if present and no train_loss can be parsed.
    train_loss_pattern = re.compile(r"train_loss=([0-9]+\.[0-9]+)")
    parsed_with_loss = []
    for name in ckpt_files:
        match = train_loss_pattern.search(name)
        if match is not None:
            parsed_with_loss.append((name, float(match.group(1))))

    if parsed_with_loss:
        ckpt_file = min(parsed_with_loss, key=lambda item: item[1])[0]
    else:
        # Fallback: prefer explicit "last.ckpt", else lexicographic last.
        # LOUD by design: a ModelCheckpoint filename
        # template change must never downgrade checkpoint selection silently.
        ckpt_file = next((f for f in ckpt_files if "last" in f), sorted(ckpt_files)[-1])
        print(
            f"WARNING: no checkpoint filename matched train_loss=<float>; "
            f"falling back to {ckpt_file!r} — verify the ModelCheckpoint "
            f"filename template before trusting these embeddings",
            file=sys.stderr,
        )

    checkpoint_path = os.path.join(checkpoint_dir, ckpt_file)

    print(f"Loading checkpoint: {checkpoint_path}")

    tokenizer_path = os.path.join(args.output_folder, "tokenizer.json")
    from typing import cast

    tokenizer = cast(TrajCLTokenizer, TrajCLTokenizer.load_pretrained(tokenizer_path))

    cell_embeddings_path = os.path.join(args.output_folder, "cell_embeddings.pt")
    cell_embeddings = torch.load(cell_embeddings_path, weights_only=True)

    model = TrajCLLightning.load_from_checkpoint(
        checkpoint_path,
        tokenizer=tokenizer,
        cell_embeddings=cell_embeddings,
        cell_embeddings_path=None,
        map_location=args.device,
    )
    print("Model loaded successfully")

    # Save to eval directory
    eval_dir = os.path.join(args.output_folder, "eval")
    os.makedirs(eval_dir, exist_ok=True)

    for test_type, rate in test_type_rate_pairs:
        # Determine test data file (open-format parquet; the legacy .pkl of
        # older output folders remains readable behind --i-trust-this-pickle)
        if test_type == "raw":
            base = "newsimi_raw"
        elif test_type == "downsampling":
            base = f"newsimi_downsampling_{rate}"
        elif test_type == "distort":
            base = f"newsimi_distort_{rate}"
        else:
            raise ValueError(f"Unknown test type {test_type}")
        rate_str = "None" if test_type == "raw" else str(rate)

        print(f"\nProcessing {test_type} dataset with rate: {rate_str}")
        test_file = os.path.join(args.output_folder, f"{base}.parquet")
        if not os.path.exists(test_file):
            legacy_pkl = os.path.join(args.output_folder, f"{base}.pkl")
            if os.path.exists(legacy_pkl):
                test_file = legacy_pkl
            else:
                print(f"Error: Test data not found at {test_file}")
                continue

        print(f"Loading test data: {test_file}")
        query_list, db_list = load_test_data(
            test_file, trust_pickle=args.i_trust_this_pickle
        )

        # Generate labels (implicit index alignment in original TrajCL dataset)
        query_labels = np.arange(len(query_list))
        db_labels = np.arange(len(db_list))

        print("Computing query embeddings...")
        query_embeddings = compute_embeddings(
            model, tokenizer, query_list, batch_size=args.batch_size, device=args.device
        )

        print("Computing database embeddings...")
        db_embeddings = compute_embeddings(
            model, tokenizer, db_list, batch_size=args.batch_size, device=args.device
        )

        # Save vectors and labels
        np.save(
            os.path.join(eval_dir, f"{test_type}_{rate_str}_query_vec.npy"),
            query_embeddings,
        )
        np.save(
            os.path.join(eval_dir, f"{test_type}_{rate_str}_query_label.npy"),
            query_labels,
        )
        np.save(
            os.path.join(eval_dir, f"{test_type}_{rate_str}_db_vec.npy"),
            db_embeddings,
        )
        np.save(
            os.path.join(eval_dir, f"{test_type}_{rate_str}_db_label.npy"),
            db_labels,
        )

        print(
            f"Successfully saved embeddings and labels for {test_type} rate={rate_str}"
        )


if __name__ == "__main__":
    main()
