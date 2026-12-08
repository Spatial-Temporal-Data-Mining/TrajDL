# Training

This chapter explains the concepts and components you will encounter during training, mainly covering:
1. `collate_function`: operating on `BaseArrowDataset` inside a `DataLoader`.
2. `BaseSeqDataModule`: in the `Lightning` ecosystem, training with the `Lightning Trainer` requires the user to write a `LightningDataModule`; `TrajDL` provides a packaged `BaseSeqDataModule`.
3. `LightningCLI`: `TrajDL` supports model training and validation via `LightningCLI`.

```{toctree}
:maxdepth: 1

collate_function
lightning_data_module
lightning_cli

```
