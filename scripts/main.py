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

import os
from pathlib import Path
from typing import Any

import torch
from lightning.pytorch.cli import LightningCLI
from trajdl.algorithms.blue import BLUEClassifier, BLUESelfSupervised  # noqa: F401
from trajdl.algorithms.ctle import CTLETrainingFramework  # noqa: F401
from trajdl.algorithms.deepmove import DeepMoveTrainingFramework  # noqa: F401
from trajdl.algorithms.gmvsae import GMVSAE  # noqa: F401
from trajdl.algorithms.loc_pred.stlstm import STLSTMModule  # noqa: F401
from trajdl.algorithms.t2vec import T2VEC  # noqa: F401
from trajdl.algorithms.tale import TaleTrainingFramework  # noqa: F401
from trajdl.algorithms.trajcl import TrajCLLightning  # noqa: F401
from trajdl.algorithms.trajcl.trajsimi import TrajSimiLightning  # noqa: F401
from trajdl.algorithms.transfertraj import TransferTrajLightning  # noqa: F401
from trajdl.algorithms.trjsr import TrjSRLightning  # noqa: F401
from trajdl.algorithms.tuler import TULER  # noqa: F401
from trajdl.algorithms.unitraj import UnitrajLightning  # noqa: F401
from trajdl.algorithms.w2v import W2VTrainingFramework  # noqa: F401
from trajdl.datasets.modules.blue import BlueDataModule  # noqa: F401
from trajdl.datasets.modules.ctle import CTLEDataModule  # noqa: F401
from trajdl.datasets.modules.deepmove import DeepMoveDataModule  # noqa: F401
from trajdl.datasets.modules.gmvsae import GMVSAEDataModule  # noqa: F401
from trajdl.datasets.modules.loc_pred import NextLocPredDataModule  # noqa: F401
from trajdl.datasets.modules.stlstm import STLSTMDataModule  # noqa: F401
from trajdl.datasets.modules.t2vec import T2VECDataModule  # noqa: F401
from trajdl.datasets.modules.tale import TaleDataModule  # noqa: F401
from trajdl.datasets.modules.trajcl import TrajCLDataModule  # noqa: F401
from trajdl.datasets.modules.trajsimi import TrajSimiDataModule  # noqa: F401
from trajdl.datasets.modules.transfertraj import TransferTrajDataModule  # noqa: F401
from trajdl.datasets.modules.trjsr import TrjSRDataModule  # noqa: F401
from trajdl.datasets.modules.tuler import TULERDataModule  # noqa: F401
from trajdl.datasets.modules.unitraj import UnitrajDataModule  # noqa: F401
from trajdl.datasets.modules.w2v import W2VDataModule  # noqa: F401
from trajdl.utils.path_params import resolve_declared_paths


def resolve_path(run_dir: Path, value: Any) -> Any:
    """
    Resolve a path relative to run_dir.
    If value is not a string/Path or is already absolute, return as-is.
    """
    if value is None:
        return None
    if not isinstance(value, (str, Path)):
        return value

    p = Path(value)
    if p.is_absolute():
        return str(p)
    return str(run_dir / p)


def resolve_nested_path(run_dir: Path, config: Any, key: str = "path") -> None:
    """
    Resolve path in nested config structure.
    Supports both direct path string and {init_args: {path: ...}} format.
    Works with both dict and Namespace objects.
    """
    if config is None:
        return

    # Get the actual dict to modify (handle Namespace objects)
    if hasattr(config, "__dict__"):
        config_dict = config.__dict__
    elif isinstance(config, dict):
        config_dict = config
    else:
        return

    # Case 1: Direct path string (e.g., GMVSAE model.tokenizer)
    if key in config_dict and isinstance(config_dict[key], str):
        config_dict[key] = resolve_path(run_dir, config_dict[key])

    # Case 2: Nested init_args.path (e.g., TULER/T2VEC/STLSTM)
    if "init_args" in config_dict:
        init_args = config_dict["init_args"]
        if hasattr(init_args, "__dict__"):
            init_args_dict = init_args.__dict__
        elif isinstance(init_args, dict):
            init_args_dict = init_args
        else:
            return
        if key in init_args_dict and isinstance(init_args_dict[key], str):
            init_args_dict[key] = resolve_path(run_dir, init_args_dict[key])


class TrajDLCLI(LightningCLI):
    """
    Unified CLI for all TrajDL benchmarks with run_dir support.
    """

    def add_arguments_to_parser(self, parser):
        parser.add_argument(
            "--run_dir",
            type=str,
            default=None,
            help="Base directory for all input/output paths. "
            "Relative paths in config will be resolved against this directory.",
        )

    def _get_config_dict(self, config: Any) -> dict:
        """Get the underlying dict from a Namespace or dict, modifying it in-place."""
        if hasattr(config, "__dict__"):
            return config.__dict__
        return config

    def _resolve_config_paths(self, run_dir: Path, prefix: str = "") -> None:
        """Resolve paths in config with optional prefix for subcommands."""

        def get_key(key: str) -> str:
            return f"{prefix}.{key}" if prefix else key

        # ========== Model paths ==========
        model_key = get_key("model")
        if model_key in self.config:
            model_cfg = self._get_config_dict(self.config[model_key])

            # Handle init_args wrapper (common in LightningCLI configs)
            if "init_args" in model_cfg:
                init_args = self._get_config_dict(model_cfg["init_args"])
            else:
                init_args = model_cfg

            # 1. Tokenizer (all algorithms)
            # Check both init_args.tokenizer and model_cfg.tokenizer
            for cfg in [init_args, model_cfg]:
                if "tokenizer" in cfg:
                    if isinstance(cfg["tokenizer"], str):
                        cfg["tokenizer"] = resolve_path(run_dir, cfg["tokenizer"])
                    else:
                        resolve_nested_path(run_dir, cfg["tokenizer"])

            # 2. Embedding / Word2Vec model path / TALE forest & ckpt folder
            for key in [
                "embedding_path",
                "model_path",
                "forest_path",
                "pretrained_ckpt_folder",
            ]:
                for cfg in [init_args, model_cfg]:
                    if key in cfg:
                        cfg[key] = resolve_path(run_dir, cfg[key])

            # 3. T2VEC specific: knn indices/distances
            for key in ["knn_indices_path", "knn_distances_path"]:
                for cfg in [init_args, model_cfg]:
                    if key in cfg:
                        cfg[key] = resolve_path(run_dir, cfg[key])

            # 4. STLSTM specific: bucketizers
            # #230 sweep 后 yaml 契约位是纯路径字符串；dict（旧嵌套 class_path）兼容
            for key in ["ts_bucketizer", "loc_bucketizer"]:
                for cfg in [init_args, model_cfg]:
                    if key in cfg:
                        if isinstance(cfg[key], str):
                            cfg[key] = resolve_path(run_dir, cfg[key])
                        else:
                            resolve_nested_path(run_dir, cfg[key])

            # 5. STLSTM specific: nested loc_emb_layer
            for cfg in [init_args, model_cfg]:
                if "loc_emb_layer" in cfg:
                    emb_cfg = self._get_config_dict(cfg["loc_emb_layer"])
                    if "init_args" in emb_cfg:
                        emb_args = self._get_config_dict(emb_cfg["init_args"])
                        if "tokenizer" in emb_args:
                            resolve_nested_path(run_dir, emb_args["tokenizer"])
                        if "model_path" in emb_args:
                            emb_args["model_path"] = resolve_path(
                                run_dir, emb_args["model_path"]
                            )

            # 6. GMVSAE specific: init_mu_c_pretrained_path
            for cfg in [init_args, model_cfg]:
                if "init_mu_c_pretrained_path" in cfg:
                    cfg["init_mu_c_pretrained_path"] = resolve_path(
                        run_dir, cfg["init_mu_c_pretrained_path"]
                    )

            # 7. TrajCL specific: cell_embeddings path
            for cfg in [init_args, model_cfg]:
                if "cell_embeddings_path" in cfg:
                    cfg["cell_embeddings_path"] = resolve_path(
                        run_dir, cfg["cell_embeddings_path"]
                    )

            # 8. TrajSimi specific: tokenizer_path and pretrained_ckpt_path
            for key in ["tokenizer_path", "pretrained_ckpt_path"]:
                for cfg in [init_args, model_cfg]:
                    if key in cfg:
                        cfg[key] = resolve_path(run_dir, cfg[key])

            # 9. TALE specific: nested predictor's tokenizer path
            for cfg in [init_args, model_cfg]:
                # jsonargparse fills unset fields with None (e.g. pretrain
                # mode has no predictor), so a None guard is required.
                if "predictor" in cfg and cfg["predictor"] is not None:
                    pred_cfg = self._get_config_dict(cfg["predictor"])
                    if "init_args" in pred_cfg:
                        pred_args = self._get_config_dict(pred_cfg["init_args"])
                        if "tokenizer" in pred_args and isinstance(
                            pred_args["tokenizer"], str
                        ):
                            pred_args["tokenizer"] = resolve_path(
                                run_dir, pred_args["tokenizer"]
                            )
                        # random baseline: SimpleEmbedding nested in the
                        # predictor carries its own tokenizer class_path
                        if (
                            "embedding_layer" in pred_args
                            and pred_args["embedding_layer"] is not None
                        ):
                            emb_cfg = self._get_config_dict(
                                pred_args["embedding_layer"]
                            )
                            if "init_args" in emb_cfg:
                                emb_args = self._get_config_dict(emb_cfg["init_args"])
                                if "tokenizer" in emb_args:
                                    resolve_nested_path(run_dir, emb_args["tokenizer"])
                                # ns/hs baseline: Word2VecEmbedding 的 gensim
                                # 模型路径同样相对 run_dir 解析
                                if "model_path" in emb_args:
                                    emb_args["model_path"] = resolve_path(
                                        run_dir, emb_args["model_path"]
                                    )

        # ========== Data paths ==========
        data_key = get_key("data")
        if data_key in self.config:
            data_cfg = self._get_config_dict(self.config[data_key])

            # Handle init_args wrapper
            if "init_args" in data_cfg:
                data_init_args = self._get_config_dict(data_cfg["init_args"])
            else:
                data_init_args = data_cfg

            # 1. Tokenizer (all algorithms)
            for cfg in [data_init_args, data_cfg]:
                if "tokenizer" in cfg:
                    if isinstance(cfg["tokenizer"], str):
                        cfg["tokenizer"] = resolve_path(run_dir, cfg["tokenizer"])
                    else:
                        resolve_nested_path(run_dir, cfg["tokenizer"])

            # 2. Dataset paths (all algorithms)
            for key in [
                "train_ds_path",
                "val_ds_path",
                "test_ds_path",
                "ds_path",
                "data_dir",
                "data_path",
                "forest_path",
            ]:
                for cfg in [data_init_args, data_cfg]:
                    if key in cfg:
                        cfg[key] = resolve_path(run_dir, cfg[key])

            # 3. T2VEC specific: src/trg paths
            for key in [
                "train_src_path",
                "train_trg_path",
                "val_src_path",
                "val_trg_path",
            ]:
                for cfg in [data_init_args, data_cfg]:
                    if key in cfg:
                        cfg[key] = resolve_path(run_dir, cfg[key])

            # 4. TULER specific: user_map
            for cfg in [data_init_args, data_cfg]:
                if "user_map" in cfg:
                    cfg["user_map"] = resolve_path(run_dir, cfg["user_map"])

            # 5. STLSTM specific: bucketizers（同 model 段：#230 后为纯字符串）
            for key in ["ts_bucketizer", "loc_bucketizer"]:
                for cfg in [data_init_args, data_cfg]:
                    if key in cfg:
                        if isinstance(cfg[key], str):
                            cfg[key] = resolve_path(run_dir, cfg[key])
                        else:
                            resolve_nested_path(run_dir, cfg[key])

        # ========== Trainer paths ==========
        trainer_key = get_key("trainer")
        if trainer_key in self.config:
            trainer_cfg = self._get_config_dict(self.config[trainer_key])

            # Handle init_args wrapper
            if "init_args" in trainer_cfg:
                trainer_init_args = self._get_config_dict(trainer_cfg["init_args"])
            else:
                trainer_init_args = trainer_cfg

            for cfg in [trainer_init_args, trainer_cfg]:
                if isinstance(cfg, dict) and "default_root_dir" in cfg:
                    cfg["default_root_dir"] = resolve_path(
                        run_dir, cfg["default_root_dir"]
                    )
                if isinstance(cfg, dict) and isinstance(cfg.get("callbacks"), list):
                    # ModelCheckpoint 等 callback 的 dirpath（相对 run_dir 解析）。
                    # LightningCLI 的 self.config 里 callbacks 元素与 init_args
                    # 均是 Namespace（非 dict），经 __dict__ 原地改写传导。
                    for cb in cfg["callbacks"]:
                        if hasattr(cb, "__dict__"):
                            cb_dict = cb.__dict__
                        elif isinstance(cb, dict):
                            cb_dict = cb
                        else:
                            continue
                        cb_args = cb_dict.get("init_args")
                        if hasattr(cb_args, "__dict__"):
                            cb_args = cb_args.__dict__
                        if isinstance(cb_args, dict) and isinstance(
                            cb_args.get("dirpath"), str
                        ):
                            cb_args["dirpath"] = resolve_path(
                                run_dir, cb_args["dirpath"]
                            )

    @staticmethod
    def _resolve_declared_paths(cfg: dict, run_dir: Path) -> None:
        """Class-self-described path_params resolution (convention: see trajdl.utils.path_params)."""
        resolve_declared_paths(cfg, run_dir)

    def before_instantiate_classes(self):
        # Get run_dir from subcommand config (e.g., fit.run_dir)
        subcommand = self.config.get("subcommand")
        if subcommand:
            run_dir = self.config.get(f"{subcommand}.run_dir")
        else:
            run_dir = self.config.get("run_dir")

        if run_dir is None:
            return

        run_dir = Path(run_dir)

        # Resolve paths with subcommand prefix if present
        self._resolve_config_paths(run_dir, prefix=subcommand)

        # 类自描述 path_params（新约定）：
        # model/data 两个子配置各按其 class_path 的声明解析
        for section in ("model", "data"):
            key = f"{subcommand}.{section}" if subcommand else section
            section_cfg = self.config.get(key)
            if section_cfg is None:
                continue
            self._resolve_declared_paths(section_cfg, run_dir)


def apply_cudnn_determinism() -> None:
    """
    Opt-in cuDNN determinism for exact-alignment experiments.

    When the env var CUDNN_DETERMINISTIC is set to a truthy value
    ("1"/"true"/"yes"), enable ``cudnn.deterministic`` and disable
    ``cudnn.benchmark``, mirroring the original TrajCL author's
    ``utils/config.py::set_seed``. LightningCLI's ``seed_everything``
    already covers the Python / NumPy / torch CPU+CUDA seeds.
    """
    if os.environ.get("CUDNN_DETERMINISTIC", "").lower() in ("1", "true", "yes"):
        torch.backends.cudnn.deterministic = True
        torch.backends.cudnn.benchmark = False
        print(
            "[trajdl] CUDNN_DETERMINISTIC=1: cudnn.deterministic=True, "
            "cudnn.benchmark=False"
        )


def cli_main():
    apply_cudnn_determinism()
    TrajDLCLI(save_config_kwargs={"overwrite": True})


if __name__ == "__main__":
    cli_main()
