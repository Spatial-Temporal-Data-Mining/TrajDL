---
jupytext:
  text_representation:
    extension: .md
    format_name: myst
    format_version: 0.13
    jupytext_version: 1.16.6
kernelspec:
  display_name: Python 3 (ipykernel)
  language: python
  name: python3
---

# LightningCLI

```{attention}

Before the 1.0.0 release, this documentation is subject to change.

```

`TrajDL` is an algorithm toolkit built on `PyTorch Lightning`, so every model it designs supports `LightningCLI`, and its `BaseSeqDataModule` is built on `LightningModule`; its subclasses support the features of `LightningModule` and fully adapt to `LightningCLI`. Users can quickly launch training jobs from configuration files, which is useful in batch model-training scenarios—especially in experimental and production environments.


```{seealso}
Users can consult the official [LightningCLI](https://lightning.ai/docs/pytorch/stable/cli/lightning_cli.html#lightning-cli) documentation to learn the configuration-file syntax.
```

## Unified Entry Point `scripts/main.py`

`TrajDL` provides the unified CLI entry point `scripts/main.py` (a thin wrapper around LightningCLI), supporting the LightningCLI subcommands `fit` / `validate` / `test`:

```bash
python scripts/main.py fit --config <config.yaml> --run_dir /path/to/run
```

`--run_dir` is this entry point's core extension: **all relative paths in the configuration file are resolved relative to `run_dir` (each is prefixed with it)** (absolute paths and `None` are kept as-is), and artifacts (checkpoints, logs) also land under `run_dir`. This means the same configuration file can be reused by simply pointing `run_dir` at a different directory, with no need to change paths for each experiment.

It also supports the `CUDNN_DETERMINISTIC=1` environment variable to enable cuDNN determinism (for bit-for-bit alignment experiments), complementing `--seed_everything`.

## Where the Configuration Files Live

For each SOTA algorithm, `TrajDL` provides YAML configuration files **aligned with the original authors' protocol**, placed uniformly under `scripts/benchmark/<algo>/configs/` (with comments noting the protocol source), for example:

```yaml
model:
  class_path: trajdl.algorithms.tale.TaleTrainingFramework
  init_args:
    embedding_dim: 128          # Aligned with the authors' run.py: embed_size=128
    forest_path: output/foursquare_nyc/forest.npz   # Relative path, resolved against run_dir
    mode: pretrain

data:
  class_path: trajdl.datasets.modules.tale.TaleDataModule
  init_args:
    train_ds_path: output/foursquare_nyc/pretrain_train_ds
    train_batch_size: 64        # Aligned with the author protocol batch_size=64
```

Relative paths in the configuration (such as `output/foursquare_nyc/forest.npz`) are resolved against `--run_dir` at runtime, so the configuration file itself is decoupled from the run directory.

## Path Parameter Convention (path_params)

The path-resolution mechanism is **self-declared by the class**: the DataModule and model classes declare which `init_args` are paths via `path_params: ClassVar[tuple[str, ...]]` (e.g. `("tokenizer", "train_ds_path")`), and the CLI resolves them automatically per the declarations before instantiation; the base class `BaseSeqDataModule` already declares `tokenizer` and `train/val/test_ds_path` uniformly, so subclasses inheriting from it only need to declare their own keys. Undeclared keys are not resolved and fall back to a built-in whitelist (see `trajdl.utils.path_params`).

For the full convention when onboarding a new algorithm, see the new-algorithm onboarding checklist in `scripts/benchmark/README.md`.

## Relationship with the One-Shot Reproduction Scripts

`scripts/benchmark/<algo>/run.sh` is the orchestration entry point for **full reproduction** (preprocessing → training → evaluation, with resource monitoring and artifact handback conventions) and internally also calls `scripts/main.py`. Using `scripts/main.py` directly suits single-stage experiments and development debugging; for full reproduction use the one-shot script (run conventions in the benchmark README).

+++

```{code-cell} ipython3

```
