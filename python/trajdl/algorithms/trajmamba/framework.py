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

"""Lightning frameworks for the TrajMamba pipeline.

Three stage frameworks share a common base (meta loading + the device-sync
``_apply`` adapter): :class:`TrajClipPretrainFramework` (stage-1 teacher CLIP
pretrain), :class:`TrajMambaDistillFramework` (stage-2 student MEC
distillation) and :class:`TrajMambaFinetuneFramework` (stage-3 destination
finetune).

Frameworks are reached lazily (YAML ``class_path`` / package ``__getattr__``);
importing this module pulls in ``mamba_ssm`` via :class:`TrajClip`, so it must
never be eager-imported from ``scripts/main.py`` or ``trajdl`` itself.
"""

import json
import zipfile
from pathlib import Path
from typing import ClassVar

import numpy as np
import torch

from ...metrics.classification import classification_metrics
from ..abstract import BaseLightningModel
from .predictor import MlpPredictor
from .trajclip import TrajClip
from .trajectory_mamba import MEC, Trajectory_Mamba

_ROAD_NEIGHBORS_KEYS = (
    "road_neighbors_sets",
    "road_neighbors_num",
    "road_neighbors_weight",
)


def _npz_has_object_member(path) -> list[str]:
    """Cheap magic-sniff: names of npz members stored as numpy object arrays.

    Reads only the leading bytes of each member's .npy header (the dtype
    descriptor precedes any payload) inside the zip container — nothing is
    unpickled, so this is safe to run on unaudited files.
    """
    object_members = []
    with zipfile.ZipFile(path) as zf:
        for name in zf.namelist():
            header = zf.read(name, 128)
            # numpy object arrays serialize with the "|O" dtype descr
            if b"'|O'" in header or b'"|O"' in header:
                object_members.append(name.removesuffix(".npy"))
    return object_members


def load_road_neighbors(path) -> dict:
    """Load the road-neighbour ``.npz`` asset (pickle-free face, welded shut).

    The asset has an in-repo writer: ``preprocessing.py`` rebuilds it from the
    hub ``road_info`` table + the train corpus
    (:func:`preprocessing.build_road_neighbors`, the vectorized equivalent of
    the authors' ``construct_road_neighbor_sets``) and its ``np.savez`` emits
    PLAIN arrays — padded int64 ``road_neighbors_sets`` plus int64 counts and
    float64 weights. The read is therefore welded to ``np.load(...,
    allow_pickle=False)``: the P2 interim ``trust_external_assets`` gate and
    the author-npz copyfile shortcut are both removed, so a legacy asset with
    an object-dtype member (author-handback layout, unpicklable only by
    executing its embedded code) is refused with a regeneration instruction.

    The payload is validated before it is returned: all three members must
    exist, ``road_neighbors_sets`` must be a 2-D integer matrix,
    ``road_neighbors_num`` a 1-D integer array and ``road_neighbors_weight`` a
    3-D numeric array, and the three first axes must agree on the road count.

    Parameters
    ----------
    path : str or os.PathLike
        Path to the ``.npz`` asset.

    Returns
    -------
    dict
        ``{name: ndarray}`` for the three members, keyed by member name.
    """
    object_members = _npz_has_object_member(path)
    if object_members:
        raise ValueError(
            f"road-neighbour asset {str(path)!r}: legacy object-dtype member(s) "
            f"{object_members}; they can only be read with numpy allow_pickle=True, "
            "which executes arbitrary code embedded in the file and is refused "
            "here unconditionally. Regenerate the asset with the in-repo builder: "
            "python scripts/benchmark/trajmamba/scripts/preprocessing.py "
            "--city <city> --author-processed-dir <handback> --out-dir <DATA_DIR>"
        )
    npz = np.load(path, allow_pickle=False)
    missing = [key for key in _ROAD_NEIGHBORS_KEYS if key not in npz.files]
    if missing:
        raise ValueError(
            f"road-neighbour asset {str(path)!r}: missing member(s) {missing}; "
            f"expected the members to include {list(_ROAD_NEIGHBORS_KEYS)}"
        )

    sets = npz["road_neighbors_sets"]
    if np.issubdtype(sets.dtype, np.integer) and sets.ndim == 2:
        num_roads = sets.shape[0]
    else:
        raise ValueError(
            f"road-neighbour asset {str(path)!r}: 'road_neighbors_sets' must "
            f"be a 2-D integer matrix (the regenerated plain layout), got "
            f"dtype={sets.dtype} ndim={sets.ndim}; for a legacy author asset "
            "rerun preprocessing.py (see its module docstring)"
        )

    num = npz["road_neighbors_num"]
    if not np.issubdtype(num.dtype, np.integer) or num.ndim != 1:
        raise ValueError(
            f"road-neighbour asset {str(path)!r}: 'road_neighbors_num' must be "
            f"a 1-D integer array, got dtype={num.dtype} ndim={num.ndim}"
        )
    weight = npz["road_neighbors_weight"]
    if not np.issubdtype(weight.dtype, np.number) or weight.ndim != 3:
        raise ValueError(
            f"road-neighbour asset {str(path)!r}: 'road_neighbors_weight' must "
            f"be a 3-D numeric array, got dtype={weight.dtype} ndim={weight.ndim}"
        )
    if not (num.shape[0] == weight.shape[0] == num_roads):
        raise ValueError(
            f"road-neighbour asset {str(path)!r}: first-axis road counts "
            f"disagree — sets {num_roads}, num {num.shape[0]}, weight "
            f"{weight.shape[0]}"
        )
    return {key: npz[key] for key in _ROAD_NEIGHBORS_KEYS}


class _TrajMambaFrameworkBase(BaseLightningModel):
    """Shared base of the TrajMamba Lightning frameworks.

    Provides meta loading and a device-sync adapter: some inner modules
    (``Trajectory_Mamba`` and its ``mask_generator``) cache a plain ``.device``
    attribute at construction time, which Lightning's parameter move does not
    update. After every placement move (``_apply``), the stale attributes are
    re-synced to ``self.device`` — but only where they actually exist
    (``hasattr``-guarded): ``TrajClip`` stores no ``.device`` (it uses
    ``input.device`` at runtime), so the teacher branch is a no-op.
    """

    def _load_meta(self, meta_path) -> dict:
        """Load the ``trajmamba_meta`` JSON sidecar produced at data stage."""
        return json.loads(Path(meta_path).read_text())

    def _apply(self, fn):
        out = super()._apply(fn)
        for attr in ("student", "teacher"):
            mod = getattr(self, attr, None)
            if mod is None:
                continue
            if hasattr(mod, "device"):
                mod.device = self.device
            if hasattr(mod, "mask_generator"):
                mod.mask_generator.device = self.device
        return out


class TrajClipPretrainFramework(_TrajMambaFrameworkBase):
    """Stage-1 framework: CLIP-style pretraining of the :class:`TrajClip` teacher.

    Loads the meta sidecar and the frozen assets (road/POI embeddings, POI
    coordinates, road-neighbour structures) from disk, constructs the teacher
    on CPU (Lightning moves it later via ``_apply``) and optimizes only the
    teacher's parameters. Checkpoint keys are prefixed with ``teacher.``;
    legacy bare-module state dicts are intentionally rejected (clean break).

    Parameters
    ----------
    meta_path : str
        Path to the ``trajmamba_meta`` JSON (borders / num_road / num_trips).
    road_embed_path, poi_embed_path, poi_coors_path : str
        Paths to the ``.npy`` asset files.
    road_neighbors_path : str
        Path to the ``.npz`` holding the road-neighbour structures. Reading
        it goes through :func:`load_road_neighbors` (welded ``allow_pickle=False``
        + payload validation; regenerate legacy author assets with the
        benchmark ``preprocessing.py``).
    embed_size, d_model, n_layer, d_state, headdim, d_inner, add_bcdt_item,
    road_weight, poi_weight, pois_dist_thres, poi_max_neighbors,
    road_transW_lambda, poi_distW_lambda
        Forwarded verbatim to :class:`TrajClip` (see its docstring).
    learning_rate : float, optional
        Adam learning rate. Default is 1e-3.
    """

    path_params: ClassVar[tuple[str, ...]] = (
        "meta_path",
        "road_embed_path",
        "poi_embed_path",
        "poi_coors_path",
        "road_neighbors_path",
    )

    def __init__(
        self,
        meta_path,
        road_embed_path,
        poi_embed_path,
        poi_coors_path,
        road_neighbors_path,
        embed_size,
        d_model,
        n_layer=4,
        d_state=128,
        headdim=64,
        d_inner=0,
        add_bcdt_item=False,
        road_weight=1,
        poi_weight=1,
        pois_dist_thres=300,
        poi_max_neighbors=10,
        road_transW_lambda=1.0,
        poi_distW_lambda=0.5,
        learning_rate=1e-3,
    ):
        super().__init__(learning_rate=learning_rate)
        self.save_hyperparameters()
        meta = self._load_meta(meta_path)

        # frozen assets, loaded exactly as in the author's pretrain setup
        road_embed = np.load(road_embed_path)
        poi_embed = np.load(poi_embed_path)
        poi_coors = np.load(poi_coors_path)
        road_neighbors = load_road_neighbors(road_neighbors_path)

        # construct on CPU; Lightning moves the module later via _apply
        self.teacher = TrajClip(
            road_embed=road_embed,
            road_neighbors=road_neighbors,
            poi_embed=poi_embed,
            poi_coors=poi_coors,
            spatial_border=meta["spatial_border"],
            high_order_feature_border=meta["high_order_feature_border"],
            device=torch.device("cpu"),
            embed_size=embed_size,
            d_model=d_model,
            n_layer=n_layer,
            d_state=d_state,
            headdim=headdim,
            d_inner=d_inner,
            add_bcdt_item=add_bcdt_item,
            road_weight=road_weight,
            poi_weight=poi_weight,
            pois_dist_thres=pois_dist_thres,
            poi_max_neighbors=poi_max_neighbors,
            road_transW_lambda=road_transW_lambda,
            poi_distW_lambda=poi_distW_lambda,
        )

    def training_step(self, batch, batch_idx):
        points, valid_lens = batch
        loss, _ = self.teacher.loss(points, valid_lens)
        self.log("train_loss", loss, batch_size=points.size(0))
        return loss

    def configure_optimizers(self):
        # only the teacher is trained in stage 1 (frozen asset parameters
        # carry requires_grad=False and are skipped by Adam)
        return torch.optim.Adam(self.teacher.parameters(), lr=self.learning_rate)


class TrajMambaDistillFramework(_TrajMambaFrameworkBase):
    """Stage-2 framework: MEC distillation of the :class:`Trajectory_Mamba` student.

    The student's ``traj_view`` is initialised from the stage-1 teacher
    checkpoint (keys prefixed ``teacher.traj_view.``; loaded strictly), then
    trained with the mask loss plus the MEC distillation term against frozen
    teacher embeddings. The MEC schedule index ``it`` is Lightning's
    ``self.global_step``, which equals the author's ``num_iter*epoch + batch_i``
    when ``accumulate_grad_batches=1`` (invariant I6).

    Parameters
    ----------
    meta_path : str
        Path to the ``trajmamba_meta`` JSON (borders / num_road / num_trips).
    embed_size, d_model, n_layer, d_state, headdim, d_inner, add_bcdt_item
        Forwarded verbatim to :class:`Trajectory_Mamba` (see its docstring).
    teacher_ckpt_path : str
        Path to the stage-1 Lightning checkpoint (``state_dict`` keys prefixed
        with ``teacher.``).
    mec_weight : float, optional
        Weight of the MEC distillation term; 0 disables MEC. Default is 0.5.
    mec_hidden_size, mec_n, mec_warmup_epoch, mec_eps
        Forwarded to :class:`MEC` (hidden width, log-det series order, warmup
        epochs, temperature epsilon).
    num_epoch, batch_size, num_iter
        Schedule horizon inputs of :class:`MEC`: the lamda schedule has exactly
        ``num_epoch * num_iter`` entries and ``batch_size`` sets its temperature.
    learning_rate : float, optional
        Adam learning rate. Default is 1e-4.
    """

    path_params: ClassVar[tuple[str, ...]] = ("meta_path", "teacher_ckpt_path")

    def __init__(
        self,
        meta_path,
        embed_size,
        d_model,
        n_layer=4,
        d_state=128,
        headdim=64,
        d_inner=0,
        add_bcdt_item=False,
        *,
        teacher_ckpt_path,
        mec_weight=0.5,
        mec_hidden_size=256,
        mec_n=5,
        mec_warmup_epoch=5,
        mec_eps=512,
        num_epoch=5,
        batch_size=16,
        num_iter,
        learning_rate=1e-4,
    ):
        super().__init__(learning_rate=learning_rate)
        self.save_hyperparameters()
        meta = self._load_meta(meta_path)
        self.mec_weight = mec_weight

        # construct on CPU; Lightning moves the module later via _apply, which
        # also re-syncs student.device / student.mask_generator.device
        self.student = Trajectory_Mamba(
            num_road=meta["num_road"],
            spatial_border=meta["spatial_border"],
            high_order_feature_border=meta["high_order_feature_border"],
            temporal_border=meta["temporal_border"],
            device=torch.device("cpu"),
            embed_size=embed_size,
            d_model=d_model,
            n_layer=n_layer,
            d_state=d_state,
            headdim=headdim,
            d_inner=d_inner,
            add_bcdt_item=add_bcdt_item,
        )
        self.init_from_pretrained_ckpt(teacher_ckpt_path)

        if mec_weight > 0:
            self.mec = MEC(
                self.student.output_size,
                num_epoch,
                num_iter,
                batch_size,
                hidden_size=mec_hidden_size,
                n=mec_n,
                eps=mec_eps,
                warmup_epoch=mec_warmup_epoch,
            )
        else:
            self.mec = None

    def init_from_pretrained_ckpt(self, teacher_ckpt_path):
        """Transfer the teacher's ``traj_view`` weights into the student (strict).

        The stage-1 checkpoint stores Lightning keys prefixed ``teacher.``;
        the ``teacher.traj_view.`` subset maps exactly onto ``student.traj_view``.
        """
        ckpt = torch.load(teacher_ckpt_path, map_location="cpu", weights_only=False)
        prefix = "teacher.traj_view."
        subset = {
            k[len(prefix) :]: v
            for k, v in ckpt["state_dict"].items()
            if k.startswith(prefix)
        }
        self.student.traj_view.load_state_dict(subset)

    def training_step(self, batch, batch_idx):
        (points, valid_lens), teacher_h = batch
        # global_step == num_iter*epoch + batch_i with accumulate_grad_batches=1
        it = self.global_step
        loss, kept_lens, _ = self.student.loss(
            points, valid_lens, teacher_h, self.mec_weight, self.mec, it
        )
        self.log("train_loss", loss, batch_size=points.size(0))
        return loss

    def configure_optimizers(self):
        # stage 2 trains the student plus the MEC predictor (when enabled),
        # matching the author's optimizer over model + mec_loss parameters
        params = list(self.student.parameters()) + (
            list(self.mec.parameters()) if self.mec is not None else []
        )
        return torch.optim.Adam(params, lr=self.learning_rate)


class TrajMambaFinetuneFramework(_TrajMambaFrameworkBase):
    """Stage-3 framework: destination-classification finetune of the student.

    The whole student is initialised from the stage-2 checkpoint (keys
    prefixed ``student.``; loaded strictly), a fresh :class:`MlpPredictor`
    head is trained on top, and validation/test aggregate per-batch scores
    into the author's ``classification_metrics`` dict (acc@1 / acc@5 / acc@10 /
    macro_f1; ``test_step`` overrides the base compute_loss default — the
    destination test reports classification metrics, not a loss).
    ``val_acc1`` is the early-stop / best-checkpoint monitor
    (author ``eval_metric = -acc@1``); the best-state restore itself is the
    Lightning ``ModelCheckpoint(monitor="val_acc1", mode="max")`` concern of
    the run config, not of this module.

    ``ft_encoder=False`` freezes the encoder's training dynamics: the student
    is re-set to ``eval()`` at every train-epoch start (mirroring the author's
    ``model.eval()`` branch, incl. GateMask noise / BN behaviour) and the
    optimizer covers the head parameters only.

    Parameters
    ----------
    meta_path : str
        Path to the ``trajmamba_meta`` JSON (borders / num_road / num_trips).
    embed_size, d_model, n_layer, d_state, headdim, d_inner, add_bcdt_item
        Forwarded verbatim to :class:`Trajectory_Mamba` (see its docstring).
    pretrained_ckpt_path : str
        Path to the stage-2 Lightning checkpoint (``state_dict`` keys
        prefixed with ``student.``).
    pred_input_size, pred_hidden_size, pred_output_size, pred_dropout, pred_type
        Forwarded to :class:`MlpPredictor` (``pred_input_size`` must equal
        ``d_model``; ``pred_output_size`` is the destination class count).
    ft_encoder : bool, optional
        Whether the encoder is finetuned alongside the head. Default True.
    learning_rate : float, optional
        Adam learning rate. Default is 1e-3.
    weight_decay : float, optional
        Adam weight decay. Default is 0.0.
    """

    path_params: ClassVar[tuple[str, ...]] = ("meta_path", "pretrained_ckpt_path")

    def __init__(
        self,
        meta_path,
        embed_size,
        d_model,
        n_layer=4,
        d_state=128,
        headdim=64,
        d_inner=0,
        add_bcdt_item=False,
        *,
        pretrained_ckpt_path,
        pred_input_size=256,
        pred_hidden_size=256,
        pred_output_size=4315,
        pred_dropout=0.3,
        pred_type="classification",
        ft_encoder=True,
        learning_rate=1e-3,
        weight_decay=0.0,
    ):
        super().__init__(learning_rate=learning_rate)
        self.save_hyperparameters()
        meta = self._load_meta(meta_path)
        self.ft_encoder = ft_encoder
        self.weight_decay = weight_decay
        self._val_preds = []
        self._val_targets = []
        self._test_preds = []
        self._test_targets = []

        # construct on CPU; Lightning moves the module later via _apply, which
        # also re-syncs student.device / student.mask_generator.device
        self.student = Trajectory_Mamba(
            num_road=meta["num_road"],
            spatial_border=meta["spatial_border"],
            high_order_feature_border=meta["high_order_feature_border"],
            temporal_border=meta["temporal_border"],
            device=torch.device("cpu"),
            embed_size=embed_size,
            d_model=d_model,
            n_layer=n_layer,
            d_state=d_state,
            headdim=headdim,
            d_inner=d_inner,
            add_bcdt_item=add_bcdt_item,
        )
        self.head = MlpPredictor(
            input_size=pred_input_size,
            hidden_size=pred_hidden_size,
            output_size=pred_output_size,
            pred_type=pred_type,
            spatial_border=meta["spatial_border"],
            dropout=pred_dropout,
        )
        self.init_from_pretrained_ckpt(pretrained_ckpt_path)

    def init_from_pretrained_ckpt(self, pretrained_ckpt_path):
        """Load the whole student from the stage-2 checkpoint (strict).

        The stage-2 checkpoint stores Lightning keys prefixed ``student.``;
        the subset maps exactly onto the student module. The head stays
        freshly initialised (the author finetune starts a new pred_head).
        """
        ckpt = torch.load(pretrained_ckpt_path, map_location="cpu", weights_only=False)
        prefix = "student."
        subset = {
            k[len(prefix) :]: v
            for k, v in ckpt["state_dict"].items()
            if k.startswith(prefix)
        }
        self.student.load_state_dict(subset)

    def training_step(self, batch, batch_idx):
        points, valid_lens, label = batch
        traj_h = self.student(points, valid_lens)
        loss = self.head.loss(traj_h, label)
        self.log("train_loss", loss, batch_size=points.size(0))
        return loss

    def validation_step(self, batch, batch_idx):
        points, valid_lens, label = batch
        traj_h = self.student(points, valid_lens)
        preds = self.head(traj_h)
        self._val_preds.append(preds.detach().cpu().numpy())
        self._val_targets.append(label.detach().cpu().numpy())

    def on_validation_epoch_end(self):
        preds = np.concatenate(self._val_preds, 0)
        targets = np.concatenate(self._val_targets, 0)
        labels = targets.squeeze(-1).astype(int)
        metrics = classification_metrics(labels, preds)
        self.log("val_acc1", metrics["acc@1"])
        self.log("val_acc5", metrics["acc@5"])
        self.log("val_acc10", metrics["acc@10"])
        self.log("val_macro_f1", metrics["macro_f1"])
        self._val_preds.clear()
        self._val_targets.clear()
        # preserve the base epoch-log line (epoch/train_loss/val_loss/val_acc1)
        super().on_validation_epoch_end()

    def on_train_epoch_start(self):
        # author finetune: with ft_encoder=False the encoder stays in eval
        # mode for the whole run (GateMask noise off, BN frozen); Lightning
        # re-enters train() every epoch, so re-apply eval() at epoch start
        if not self.ft_encoder:
            self.student.eval()

    def test_step(self, batch, batch_idx):
        """Destination test reports classification metrics, not a loss.

        Overrides ``BaseLightningModel.test_step`` (compute_loss → test_loss):
        the same eval forward + head as ``validation_step`` / ``predict_step``,
        collecting preds/targets for ``on_test_epoch_end``.
        """
        points, valid_lens, label = batch
        traj_h = self.student(points, valid_lens)
        preds = self.head(traj_h)
        self._test_preds.append(preds.detach().cpu().numpy())
        self._test_targets.append(label.detach().cpu().numpy())

    def on_test_epoch_end(self):
        preds = np.concatenate(self._test_preds, 0)
        targets = np.concatenate(self._test_targets, 0)
        labels = targets.squeeze(-1).astype(int)
        metrics = classification_metrics(labels, preds)
        self.log("test_acc1", metrics["acc@1"])
        self.log("test_acc5", metrics["acc@5"])
        self.log("test_acc10", metrics["acc@10"])
        self.log("test_macro_f1", metrics["macro_f1"])
        self._test_preds.clear()
        self._test_targets.clear()

    def configure_optimizers(self):
        params = (
            list(self.student.parameters()) + list(self.head.parameters())
            if self.ft_encoder
            else list(self.head.parameters())
        )
        return torch.optim.Adam(
            params, lr=self.learning_rate, weight_decay=self.weight_decay
        )

    def predict_step(self, batch, batch_idx):
        points, valid_lens, label = batch
        traj_h = self.student(points, valid_lens)
        return (
            self.head(traj_h).detach().cpu().numpy(),
            label.detach().cpu().numpy(),
        )
