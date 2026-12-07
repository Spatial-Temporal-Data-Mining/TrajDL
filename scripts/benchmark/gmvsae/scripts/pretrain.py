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

import sys
from pathlib import Path

import numpy as np
import torch
from lightning.pytorch.cli import LightningCLI
from sklearn.cluster import KMeans
from trajdl.algorithms.gmvsae import GMVSAE
from trajdl.datasets.modules.gmvsae import GMVSAEDataModule

# Add scripts directory to path to import from main.py
# Path structure: scripts/benchmark/gmvsae/scripts/pretrain.py -> need to go up 4 levels to get scripts/
scripts_dir = Path(__file__).parent.parent.parent.parent
sys.path.insert(0, str(scripts_dir))
from main import resolve_nested_path, resolve_path


class GMVSAEPretrainLightningCLI(LightningCLI):
    def add_arguments_to_parser(self, parser):
        parser.add_argument(
            "--run_dir",
            type=str,
            default=None,
            help="Base directory for all input/output paths. "
            "Relative paths in config will be resolved against this directory.",
        )
        parser.add_argument(
            "--pretrained_mu_c_path", default="output/gmvsae/pretrained_init_mu_c.npy"
        )

    def _get_config_dict(self, config):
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

            if "init_args" in model_cfg:
                init_args = self._get_config_dict(model_cfg["init_args"])
            else:
                init_args = model_cfg

            # Tokenizer path
            for cfg in [init_args, model_cfg]:
                if "tokenizer" in cfg:
                    if isinstance(cfg["tokenizer"], str):
                        cfg["tokenizer"] = resolve_path(run_dir, cfg["tokenizer"])
                    else:
                        resolve_nested_path(run_dir, cfg["tokenizer"])

        # ========== Data paths ==========
        data_key = get_key("data")
        if data_key in self.config:
            data_cfg = self._get_config_dict(self.config[data_key])

            if "init_args" in data_cfg:
                data_init_args = self._get_config_dict(data_cfg["init_args"])
            else:
                data_init_args = data_cfg

            # Tokenizer
            for cfg in [data_init_args, data_cfg]:
                if "tokenizer" in cfg:
                    if isinstance(cfg["tokenizer"], str):
                        cfg["tokenizer"] = resolve_path(run_dir, cfg["tokenizer"])
                    else:
                        resolve_nested_path(run_dir, cfg["tokenizer"])

            # Dataset paths
            for key in ["train_ds_path", "val_ds_path"]:
                for cfg in [data_init_args, data_cfg]:
                    if key in cfg:
                        cfg[key] = resolve_path(run_dir, cfg[key])

        # ========== Trainer paths ==========
        trainer_key = get_key("trainer")
        if trainer_key in self.config:
            trainer_cfg = self._get_config_dict(self.config[trainer_key])

            if "init_args" in trainer_cfg:
                trainer_init_args = self._get_config_dict(trainer_cfg["init_args"])
            else:
                trainer_init_args = trainer_cfg

            for cfg in [trainer_init_args, trainer_cfg]:
                if isinstance(cfg, dict) and "default_root_dir" in cfg:
                    cfg["default_root_dir"] = resolve_path(
                        run_dir, cfg["default_root_dir"]
                    )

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
        self._resolve_config_paths(run_dir, prefix=subcommand)

        # Also resolve pretrained_mu_c_path relative to run_dir
        if subcommand:
            mu_c_path = self.config.get(f"{subcommand}.pretrained_mu_c_path")
        else:
            mu_c_path = self.config.get("pretrained_mu_c_path")
        if mu_c_path:
            mu_c_path = resolve_path(run_dir, mu_c_path)
            # Update the config value
            self.config[
                (
                    f"{subcommand}.pretrained_mu_c_path"
                    if subcommand
                    else "pretrained_mu_c_path"
                )
            ] = mu_c_path

    def after_fit(self):
        # Get pretrained_mu_c_path from config
        subcommand = self.config.get("subcommand")
        if subcommand:
            mu_c_path = self.config.get(f"{subcommand}.pretrained_mu_c_path")
        else:
            mu_c_path = self.config.get("pretrained_mu_c_path")

        dataloader = self.datamodule.val_dataloader()
        with torch.inference_mode():
            z_list = self.trainer.predict(
                model=None, dataloaders=dataloader, ckpt_path="best"
            )
        z_list = np.concatenate([i.detach().cpu().numpy() for i in z_list])

        kmeans = KMeans(n_clusters=self.config.fit.model.mem_num, verbose=1)
        kmeans.fit(z_list)
        init_mu_c = kmeans.cluster_centers_

        # Create parent directory if it doesn't exist
        mu_c_path = Path(mu_c_path)
        mu_c_path.parent.mkdir(parents=True, exist_ok=True)

        np.save(mu_c_path, init_mu_c)


def pretrain():
    GMVSAEPretrainLightningCLI(model_class=GMVSAE, datamodule_class=GMVSAEDataModule)


if __name__ == "__main__":
    pretrain()
