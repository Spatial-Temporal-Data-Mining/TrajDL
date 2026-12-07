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
"""Built-in encoder adapters for UniTE downstream evaluation (P4.3, structurally implementing the library protocol).

This module ships the 7 product adapter classes; the registry and the adapter
base class live in :mod:`trajdl.evaluation.encoders`. ``import trajdl.evaluation``
imports this module, so every adapter below is registered in
:data:`~trajdl.evaluation.EMBEDDING_SOURCES` under its ``--adapter`` name.
Users extend the registry with :func:`~trajdl.evaluation.register_embedding_source`.

Each adapter = loads one algorithm's pre-trained checkpoint + tokenizer and
batch-encodes a :class:`~trajdl.evaluation.EmbeddingBatch` carrier into
trip-level ``(N, D)`` float32 embeddings (**structurally implementing**
:class:`~trajdl.evaluation.EmbeddingSource`: matching signature, assertable
via isinstance).

Closed interface, open data: ragged carriers in (padding / vocab mapping are
the adapter's responsibility), Tensor out (the numpy conversion is unified at
the evaluation exit :func:`~trajdl.evaluation.encoders.to_numpy`).

``input_kind`` declares the payload family each adapter consumes:

- ``"tokens"``: ctle / gmvsae / tale (symbol sequences + optional timestamps)
- ``"coords"``: t2vec / trajcl (GPS trajectories, discretized internally with
  each algorithm's own grid — both are algorithms whose original version ships
  its own input pipeline)

Pooling basis (aligned with the UniTE baselines):

- t2vec: last-layer GRU last hidden (same basis as UniTE's ``RnnEncoder``)
- ctle: full-length transformer output ``mean(dim=1)`` (same basis as UniTE's
  ``MLMTransformer`` with ``pool_type="mean"``, pad-position outputs included;
  TrajDL has no out_linear)
- trajcl: DualSTB masked mean (built into the model forward)
- gmvsae: ``mean_z`` (deterministic, replacing the sampled z)
- tale: token-embedding table lookup + masked mean (UniTE has no tale baseline; self-defined basis)
"""

import json
import warnings
from pathlib import Path
from typing import ClassVar

import numpy as np
import torch
from einops import rearrange
from torch.nn.utils.rnn import pad_sequence

from .. import CoordinateSystem, Trajectory, generate_spatial_features
from ..algorithms.ctle import CTLETrainingFramework
from ..algorithms.embeddings.tale import TaleEmbedding
from ..algorithms.gmvsae import GMVSAE
from ..algorithms.t2vec import T2VEC
from ..algorithms.trajcl.model import TrajCLLightning
from ..algorithms.transfertraj import TransferTraj, use_math_sdp
from ..algorithms.transfertraj.point_state import PointState
from ..algorithms.unitraj import UniTraj
from ..common.samples import T2VECSample, TrajCLSample
from ..datasets.arrow.ext.unitraj import Normalize
from ..tokenizers.trajcl import TrajCLTokenizer
from ..utils import load_tokenizer
from ..utils.geo import coord_transform_GPS_UTM
from .downstream import EmbeddingBatch
from .encoders import (
    UniTEEncoderAdapter,
    register_embedding_source,
    resolve_device,
)

__all__ = [
    "CtleEncoder",
    "GmvsaeEncoder",
    "T2vecEncoder",
    "TaleEncoder",
    "TrajclEncoder",
    "TransferTrajEncoder",
    "UnitrajEncoder",
]


@register_embedding_source("t2vec")
class T2vecEncoder(UniTEEncoderAdapter):
    """t2vec (original protocol): ``T2VEC.load_from_checkpoint`` -> forward (GRU last hidden).

    The original t2vec's input is **its own grid** discretization (GPS ->
    web-grid cell -> KD-tree hotspot remapping), a different implementation origin from the
    re-implementation inside the UniTE framework (consumes unite tokens, no
    trjsnr); therefore this adapter consumes coords payloads like trajcl's and
    discretizes internally with the ``T2VECTokenizer`` fit during
    pre-training — neither the training side (``_tokenize_to_locseq``) nor the
    evaluation side adds BOS/EOS, keeping the input basis consistent.
    """

    input_kind = "coords"

    def __init__(self, ckpt_path: str | Path, device: str | None = None):
        self.device = resolve_device(device)
        self.model = T2VEC.load_from_checkpoint(
            str(ckpt_path), map_location=self.device, weights_only=False
        )
        self.model.eval()
        self.model.to(self.device)
        self.tokenizer = load_tokenizer(tokenizer=self.model.hparams["tokenizer"])
        self.dim = self.model.hparams["hidden_size"]

    @classmethod
    def from_args(cls, args) -> "T2vecEncoder":
        return cls(args.ckpt, device=args.device)

    @torch.no_grad()
    def encode(self, batch: EmbeddingBatch) -> torch.Tensor:
        if batch.coords is None:
            raise ValueError("T2vecEncoder requires a coords payload")
        id_list = []
        for coord in batch.coords:
            traj = Trajectory.from_numpy(coord, CoordinateSystem.Wgs84)
            symbols = self.tokenizer.traj_to_loc_seq(traj, add_bos=False, add_eos=False)
            id_list.append(
                self.tokenizer.encode_locseq(loc_seq=symbols, return_as="pt")
            )
        # pack_padded_sequence 要求 lengths 留在 CPU（torch 硬约束），src 可在 GPU
        lengths = torch.LongTensor([len(ids) for ids in id_list])
        src = pad_sequence(
            id_list, batch_first=True, padding_value=self.tokenizer.pad
        ).to(self.device)
        return self.model(T2VECSample(src=src, lengths=lengths))


@register_embedding_source("ctle")
class CtleEncoder(UniTEEncoderAdapter):
    """ctle: ``ctle_emb(loc, ts)`` (B,T,C) -> full-length ``mean(dim=1)`` (UniTE basis).

    The timestamps payload is mandatory (time encoding is part of CTLE's input).
    """

    input_kind = "tokens"

    def __init__(self, ckpt_path: str | Path, device: str | None = None):
        self.device = resolve_device(device)
        framework = CTLETrainingFramework.load_from_checkpoint(
            str(ckpt_path), map_location=self.device, weights_only=False
        )
        framework.eval()
        self.emb = framework.ctle_emb.to(self.device)
        self.tokenizer = load_tokenizer(tokenizer=framework.hparams["tokenizer"])
        self.dim = framework.hparams["embedding_dim"]

    @classmethod
    def from_args(cls, args) -> "CtleEncoder":
        return cls(args.ckpt, device=args.device)

    @torch.no_grad()
    def encode(self, batch: EmbeddingBatch) -> torch.Tensor:
        if batch.tokens is None or batch.timestamps is None:
            raise ValueError("CtleEncoder requires tokens + timestamps payloads")
        id_list = [
            self.tokenizer.encode_locseq(loc_seq=seq, return_as="pt")
            for seq in batch.tokens
        ]
        ts_list = [torch.LongTensor(ts) for ts in batch.timestamps]
        loc_src = pad_sequence(
            id_list, batch_first=True, padding_value=self.tokenizer.pad
        ).to(self.device)
        ts_src = pad_sequence(ts_list, batch_first=True, padding_value=0).to(
            self.device
        )
        out = self.emb(loc_src, ts_src, None)  # (B, T, C)
        return out.mean(dim=1)


@register_embedding_source("gmvsae")
class GmvsaeEncoder(UniTEEncoderAdapter):
    """gmvsae: encoder last hidden -> ``latent.mean_linear`` (deterministic mean_z).

    Does not go through ``generate_z`` (reparameterized sampling introduces randomness); takes only the Gaussian mean component.
    """

    input_kind = "tokens"

    def __init__(self, ckpt_path: str | Path, device: str | None = None):
        self.device = resolve_device(device)
        self.model = GMVSAE.load_from_checkpoint(
            str(ckpt_path), map_location=self.device, weights_only=False
        )
        self.model.eval()
        self.model.to(self.device)
        self.tokenizer = load_tokenizer(tokenizer=self.model.hparams["tokenizer"])
        self.dim = self.model.hparams["hidden_size"]

    @classmethod
    def from_args(cls, args) -> "GmvsaeEncoder":
        return cls(args.ckpt, device=args.device)

    @torch.no_grad()
    def encode(self, batch: EmbeddingBatch) -> torch.Tensor:
        if batch.tokens is None:
            raise ValueError("GmvsaeEncoder requires a tokens payload")
        id_list = [
            self.tokenizer.encode_locseq(loc_seq=seq, return_as="pt")
            for seq in batch.tokens
        ]
        lengths = [len(ids) for ids in id_list]
        src = pad_sequence(
            id_list, batch_first=True, padding_value=self.tokenizer.pad
        ).to(self.device)
        # (num_layers, B, H) → (B, num_layers*H) → mean_linear → (B, H)
        encoder_state = self.model.encoder(src, lengths)
        batch_size = encoder_state.shape[1]
        state = encoder_state.swapaxes(0, 1).reshape(batch_size, -1)
        return self.model.latent.mean_linear(state)


@register_embedding_source("tale")
class TaleEncoder(UniTEEncoderAdapter):
    """tale: pre-trained token_emb table lookup + masked mean (self-defined basis, UniTE has no tale baseline).

    Loads only the weights under the ``tale_emb.token_emb.`` prefix (the same path used downstream in this repo); no forest.pkl needed.
    """

    input_kind = "tokens"

    def __init__(
        self,
        ckpt_path: str | Path,
        tokenizer_path: str | Path,
        embedding_dim: int,
        device: str | None = None,
    ):
        self.device = resolve_device(device)
        self.tokenizer = load_tokenizer(tokenizer=tokenizer_path)
        self.emb = TaleEmbedding(self.tokenizer, embedding_dim, forest=None).to(
            self.device
        )
        sd = torch.load(str(ckpt_path), map_location=self.device, weights_only=True)[
            "state_dict"
        ]
        prefix = "tale_emb.token_emb."
        token_weights = {
            k[len(prefix) :]: v for k, v in sd.items() if k.startswith(prefix)
        }
        self.emb.token_emb.load_state_dict(token_weights)
        self.emb.eval()
        self.dim = embedding_dim

    @classmethod
    def from_args(cls, args) -> "TaleEncoder":
        if args.tokenizer is None or args.embedding_dim is None:
            raise ValueError("tale requires --tokenizer and --embedding-dim")
        return cls(args.ckpt, args.tokenizer, args.embedding_dim, device=args.device)

    @torch.no_grad()
    def encode(self, batch: EmbeddingBatch) -> torch.Tensor:
        if batch.tokens is None:
            raise ValueError("TaleEncoder requires a tokens payload")
        id_list = [
            self.tokenizer.encode_locseq(loc_seq=seq, return_as="pt")
            for seq in batch.tokens
        ]
        src = pad_sequence(
            id_list, batch_first=True, padding_value=self.tokenizer.pad
        ).to(self.device)
        mask = src != self.tokenizer.pad
        out = self.emb.token_emb(src)  # (B, T, D)
        summed = (out * mask.unsqueeze(-1)).sum(dim=1)
        return summed / mask.sum(dim=1, keepdim=True).clamp(min=1)


@register_embedding_source("trajcl")
class TrajclEncoder(UniTEEncoderAdapter):
    """trajcl: DualSTB masked mean (built into forward); coords payload -> internal web-grid tokenization.

    Replicates benchmark/trajcl's ``generate_embeddings.py`` input protocol:
    ``encode_traj(return_coords=True)`` -> ``generate_spatial_features`` ->
    ``TrajCLSample(view1=view2)``.
    """

    input_kind = "coords"

    def __init__(
        self,
        ckpt_path: str | Path,
        tokenizer_path: str | Path,
        cell_embeddings_path: str | Path,
        device: str | None = None,
    ):
        self.device = resolve_device(device)
        tokenizer = TrajCLTokenizer.load_pretrained(str(tokenizer_path))
        cell_embeddings = torch.load(str(cell_embeddings_path), weights_only=True)
        self.model = TrajCLLightning.load_from_checkpoint(
            str(ckpt_path),
            tokenizer=tokenizer,
            cell_embeddings=cell_embeddings,
            cell_embeddings_path=None,
            map_location=self.device,
            weights_only=False,
        )
        self.model.eval()
        self.model.to(self.device)
        self.tokenizer = tokenizer
        self.dim = self.model.hparams["embedding_dim"]

    @classmethod
    def from_args(cls, args) -> "TrajclEncoder":
        if args.tokenizer is None or args.cell_embeddings is None:
            raise ValueError("trajcl requires --tokenizer and --cell-embeddings")
        return cls(args.ckpt, args.tokenizer, args.cell_embeddings, device=args.device)

    def _batch_inputs(self, trajs: list[Trajectory]):
        tokens_list, spatial_list, lengths_list = [], [], []
        web_grid = self.tokenizer.web_grid
        ref_length = web_grid.step_x * 11 / 1.414
        boundary = web_grid.boundary

        for traj in trajs:
            result = self.tokenizer.encode_traj(
                traj, return_as="pt", return_coords=True
            )
            spatial = generate_spatial_features(
                result.coords,
                boundary.min_x,
                boundary.max_x,
                boundary.min_y,
                boundary.max_y,
                ref_length,
            )
            tokens_list.append(result.token_ids)
            spatial_list.append(torch.tensor(spatial, dtype=torch.float32))
            lengths_list.append(len(result.token_ids))

        cell_seq = pad_sequence(
            tokens_list, batch_first=True, padding_value=self.tokenizer.pad
        )
        max_len = cell_seq.shape[1]
        spatial_feat = torch.zeros(len(spatial_list), max_len, 4)
        for j, feat in enumerate(spatial_list):
            spatial_feat[j, : feat.shape[0], :] = feat
        return cell_seq, spatial_feat, lengths_list

    @torch.no_grad()
    def encode(self, batch: EmbeddingBatch) -> torch.Tensor:
        if batch.coords is None:
            raise ValueError("TrajclEncoder requires a coords payload")
        trajs = [
            Trajectory.from_numpy(coord, CoordinateSystem.Wgs84, entity_id=str(i))
            for i, coord in enumerate(batch.coords)
        ]
        cell_seq, spatial_feat, lengths = self._batch_inputs(trajs)
        sample = TrajCLSample(
            view1_cell_seq=cell_seq.to(self.device),
            view1_spatial_feat=spatial_feat.to(self.device),
            view1_lengths=lengths,
            view2_cell_seq=cell_seq.to(self.device),
            view2_spatial_feat=spatial_feat.to(self.device),
            view2_lengths=lengths,
        )
        return self.model(sample)


@register_embedding_source("transfertraj")
class TransferTrajEncoder(UniTEEncoderAdapter):
    """transfertraj: RTTE causal encoder last-valid-hidden (causal -> the last position sees the whole sequence).

    coords + timestamps payloads in; GPS->UTM (pyproj zone 48/49), coordinates
    relative to the first point, and delta_t construction all happen
    internally (same semantics as the source's TransferTrajDataset.__getitem__).
    The checkpoint is a TransferTrajLightning Lightning ckpt; the poi/road
    embeddings and UTM coordinates come from the assets directory materialized
    by ``trajdl.datasets.open_source.transfertraj_assets`` (config.json carries utm_zone).

    Basis declaration:

    - Pooling = mem_seq at each sample's last valid position (the encoder is
      causal, so the last hidden covers the whole trajectory; padding rows hold
      finite garbage values and are not gathered).
    - The SCMoE router's ``randn_like`` noise remains active under eval
      (inherent to the source); encoding output depends on the caller's seed;
      determinism is locked by the test seed.
    - ``encode_batched`` defaults to chunks of 64: the dominant GPU memory is
      the (B, T, N_poi) distance/weight matrices (64×120×12439×4B ≈ 380MB×2);
      poi/road embedding aggregation uses a weighted matmul (statistically
      equivalent to the source's materialize, locked by parity unit tests); the
      base-class default of 256 would reach 1.5GB×2, hence 64.
    """

    input_kind = "coords"
    chunk_size: ClassVar[int] = 64

    def __init__(
        self,
        ckpt_path: str | Path,
        assets_dir: str | Path,
        device=None,
        allow_legacy_checkpoint: bool = False,
    ):
        self.device = resolve_device(device)
        use_math_sdp()

        try:
            ckpt = torch.load(str(ckpt_path), map_location="cpu", weights_only=True)
        except Exception as exc:
            if not allow_legacy_checkpoint:
                raise ValueError(
                    f"{ckpt_path}: torch.load(weights_only=True) cannot read this "
                    f"checkpoint ({exc}). A Lightning ckpt whose 'hyper_parameters' "
                    "store python objects can only be read through the legacy "
                    "pickle protocol, which executes arbitrary code embedded in "
                    "the file. Pass allow_legacy_checkpoint=True (the evaluation "
                    "CLI exposes it as --allow-legacy-checkpoint; from_args "
                    "forwards args.allow_legacy_checkpoint) only for checkpoints "
                    "you trust."
                ) from exc
            warnings.warn(
                f"loading {ckpt_path} with weights_only=False executes arbitrary "
                "code embedded in the pickle file (allow_legacy_checkpoint=True)",
                RuntimeWarning,
                stacklevel=2,
            )
            ckpt = torch.load(str(ckpt_path), map_location="cpu", weights_only=False)
        hp = ckpt["hyper_parameters"]
        assets = Path(assets_dir)
        cfg = json.loads((assets / "config.json").read_text())
        self.model = TransferTraj(
            embed_size=hp["embed_size"],
            d_model=hp["d_model"],
            rafee_layer=hp["rafee_layer"],
            poi_dist=hp["poi_dist"],
            rn_dist=hp["rn_dist"],
            poi_embed=np.load(assets / "poi_embed.npy"),
            poi_coors=np.load(assets / "poi_coors.npy"),
            road_embed=np.load(assets / "road_embed.npy"),
            road_coors=np.load(assets / "road_coors.npy"),
        )
        state_dict = {
            k[len("model.") :]: v
            for k, v in ckpt["state_dict"].items()
            if k.startswith("model.")
        }
        self.model.load_state_dict(state_dict)
        self.model.eval()
        self.model.to(self.device)
        self.utm_zone = int(cfg["utm_zone"])
        self.dim = int(hp["d_model"])

    @classmethod
    def from_args(cls, args) -> "TransferTrajEncoder":
        if args.assets_dir is None:
            raise ValueError("transfertraj requires --assets-dir")
        return cls(
            args.ckpt,
            args.assets_dir,
            device=args.device,
            allow_legacy_checkpoint=getattr(args, "allow_legacy_checkpoint", False),
        )

    def _to_samples(self, batch: EmbeddingBatch):
        samples = []
        for coord, ts in zip(batch.coords, batch.timestamps):
            utm = np.asarray(coord, dtype=np.float64)
            ts_arr = np.asarray(ts, dtype=np.float64)
            samples.append((coord_transform_GPS_UTM(utm.copy(), self.utm_zone), ts_arr))
        return samples

    @torch.no_grad()
    def encode(self, batch: EmbeddingBatch) -> torch.Tensor:
        if batch.coords is None or batch.timestamps is None:
            raise ValueError(
                "TransferTrajEncoder requires coords + timestamps payloads"
            )
        samples = self._to_samples(batch)

        lengths = [utm.shape[0] for utm, _ in samples]
        B, L = len(samples), max(lengths)
        inp = np.zeros((B, L, 4, 2), dtype=np.float64)
        inp[:, :, :, 1] = PointState.PAD
        for i, (utm, ts) in enumerate(samples):
            length = utm.shape[0]
            rel = utm - utm[0:1]
            inp[i, :length, 0, 0] = rel[:, 0]
            inp[i, :length, 1, 0] = rel[:, 1]
            inp[i, :length, 2, 0] = ts
            inp[i, :length, 3, 0] = ts - ts[0]
            inp[i, :length, :, 1] = PointState.KNOWN
        input_seq = torch.from_numpy(inp).float().to(self.device)
        # positions 需要等长 (B, L)：arange 后右侧 pad 0（与 pad_batch_2d 语义一致）
        pos_padded = torch.zeros(B, L, dtype=torch.long)
        for i, length in enumerate(lengths):
            pos_padded[i, :length] = torch.arange(length)
        positions = pos_padded.to(self.device)
        first_point = (
            torch.from_numpy(np.stack([utm[0] for utm, _ in samples]))
            .float()
            .to(self.device)
        )

        _, mem_seq = self.model(input_seq, positions, first_point)
        idx = torch.arange(B, device=mem_seq.device)
        lengths_t = torch.tensor(lengths, device=mem_seq.device, dtype=torch.long)
        return mem_seq[idx, lengths_t - 1]

    def encode_batched(
        self, batch: EmbeddingBatch, batch_size: int | None = None
    ) -> torch.Tensor:
        bs = batch_size or self.chunk_size
        outs = [self.encode(batch[i : i + bs]) for i in range(0, len(batch), bs)]
        return torch.cat(outs, dim=0)


#: Provenance registration of the authors' released UniTraj pretrained
#: weights ``model.pt`` (official channel: Yasoz/UniTraj repository, consumed
#: via ``--ckpt`` by :class:`UnitrajEncoder` below; the released variant of
#: the retired three-variant quick-eval — dest acc@1 0.113, README historical
#: 留档).  The read is ``torch.load(..., weights_only=True)`` (no unpickler),
#: so this is digest *registration* for provenance parity with the
#: hub-pinned families, not a runtime gate: ``--ckpt`` stays a closed-arg
#: face.  Digest observed 2026-12-03 from the controller's local copy of the
#: authors' snapshot (9 567 243 bytes).
UNITRAJ_MODEL_PT_SHA256 = (
    "0573caf8a259f2d992a2c36b1a0ec9650ffd72a723c7b0130d053e97f80904cc"
)
UNITRAJ_MODEL_PT_SIZE = 9567243


@register_embedding_source("unitraj")
class UnitrajEncoder(UniTEEncoderAdapter):
    """unitraj: MAE encoder cls-position output (constant order + full visibility, self-defined evaluation basis).

    coords + timestamps payloads in: first-point centering + Normalize with
    explicitly supplied corpus statistics + interval second-differences (same
    semantics as the training-side TrajectoryDataset); sequences over 200
    points are downsampled uniformly via
    ``np.linspace`` (deterministic). The evaluation path neither shuffles nor
    masks: the source's PatchShuffle permutes with np.random and RoPE positions
    bind to the permuted order, so shuffling would make embeddings
    non-reproducible; full visibility is the standard MAE inference basis, and
    the released/ours/random variants share the same basis.

    ckpt semantics (--ckpt): ``*.ckpt`` = UnitrajLightning Lightning ckpt
    (stripping the ``model.`` prefix); other suffixes (the authors' released
    model.pt) = plain state_dict loaded strict; ``random`` = wo_pretrain random
    initialization control. Per-sample encoding (no padding): UniTraj has no pad
    token semantics, and zero padding would pollute the cls output through
    attention.

    norm_mean/norm_std are the coordinate statistics the checkpoint was
    trained under (evaluation must normalize exactly like training): required
    from the CLI as --norm-mean/--norm-std, forwarded by from_args.
    """

    input_kind = "coords"

    def __init__(
        self,
        ckpt_path: str | Path = "random",
        max_len: int = 200,
        device: str | None = None,
        norm_mean: list[float] | None = None,
        norm_std: list[float] | None = None,
    ):
        self.device = resolve_device(device)
        self.max_len = max_len
        self.model = UniTraj(
            trajectory_length=max_len,
            patch_size=1,
            embedding_dim=128,
            encoder_layers=8,
            encoder_heads=4,
            decoder_layers=4,
            decoder_heads=4,
            mask_ratio=0.0,
        )
        if str(ckpt_path) != "random":
            ckpt = torch.load(str(ckpt_path), map_location="cpu", weights_only=True)
            sd = ckpt.get("state_dict", ckpt)
            if any(k.startswith("model.") for k in sd):
                sd = {
                    k[len("model.") :]: v
                    for k, v in sd.items()
                    if k.startswith("model.")
                }
            self.model.load_state_dict(sd, strict=True)
        self.model.eval()
        self.model.to(self.device)
        self.normalize = Normalize(mean=norm_mean, std=norm_std)
        self.dim = 128

    @classmethod
    def from_args(cls, args) -> "UnitrajEncoder":
        return cls(
            args.ckpt,
            device=args.device,
            norm_mean=args.norm_mean,
            norm_std=args.norm_std,
        )

    def _prep(self, coord: np.ndarray, ts) -> tuple[torch.Tensor, torch.Tensor]:
        coord = np.asarray(coord, dtype=np.float64)
        ts = np.asarray(ts, dtype=np.float64)
        if len(coord) > self.max_len:
            idx = np.linspace(0, len(coord) - 1, self.max_len).round().astype(np.int64)
            coord, ts = coord[idx], ts[idx]
        x = torch.from_numpy((coord - coord[:1]).astype(np.float32))
        x = self.normalize(x).transpose(0, 1)  # (2, L)
        interval = torch.from_numpy(
            np.concatenate([[0.0], np.diff(ts)]).astype(np.float32)
        )
        return x, interval

    def _encode_one(self, x: torch.Tensor, interval: torch.Tensor) -> torch.Tensor:
        enc = self.model.encoder
        tokens = enc.tokenizer(x.unsqueeze(0))  # (1, C, T)
        tokens = rearrange(tokens, "b c l -> l b c")
        interval_emb = self.model.interval_embedding(
            interval.unsqueeze(0).unsqueeze(-1)
        )
        tokens = tokens + rearrange(interval_emb, "b l c -> l b c")
        tokens = torch.cat([enc.cls_token.expand(-1, 1, -1), tokens], dim=0)
        tokens = rearrange(tokens, "t b c -> b t c")
        feats = enc.layer_norm(enc.transformer(tokens))
        return rearrange(feats, "b t c -> t b c")[0, 0]  # cls 位

    @torch.no_grad()
    def encode(self, batch: EmbeddingBatch) -> torch.Tensor:
        if batch.coords is None or batch.timestamps is None:
            raise ValueError("UnitrajEncoder requires coords + timestamps payloads")
        embs = []
        for coord, ts in zip(batch.coords, batch.timestamps):
            x, interval = self._prep(coord, ts)
            embs.append(self._encode_one(x.to(self.device), interval.to(self.device)))
        return torch.stack(embs, dim=0)
