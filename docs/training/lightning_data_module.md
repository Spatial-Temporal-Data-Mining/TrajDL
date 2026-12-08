---
jupytext:
  formats: md:myst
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

# Lightning DataModule

```{attention}

Before the 1.0.0 release, this documentation is subject to change.

```

`LightningDataModule` is an important component of `Lightning`. When training with the `Lightning` framework, you define a `LightningDataModule` to manage the data.

```{seealso}
Users can consult the official [`LightningDataModule`](https://lightning.ai/docs/pytorch/stable/data/datamodule.html) documentation to understand what a `LightningDataModule` does.
```

`TrajDL` provides the abstract subclass `BaseSeqDataModule`, adapted to **sequence data** and **trajectory data**. This `LightningDataModule` already packages basic functionality for `TrajDL`'s `BaseArrowDataset`, offering `BaseLocSeqDataModule` for **sequence data** and `BaseTrajectoryDataModule` for **trajectory data**. Users can quickly build their `LightningDataModule`s on top of these two subclasses.

In short, the concrete usage flow is:
1. Decide from the task whether you need **location sequences** or **trajectory sequences**.
1. Quickly build the training, validation, and test sets from the dataset; these datasets are stored as `BaseArrowDataset`.
2. Write the `collate_function` for the task.
3. Pick a `BaseSeqDataModule` and write your own `LightningDataModule` on top of it—usually implementing only the abstract method `collate_function` suffices.

+++

We take `TULER` as an example to quickly implement a `LightningDataModule`; the steps are:
1. Determine the data type: we use the `Gowalla` dataset, which uses **location sequences**.
2. Quickly build the training, validation, and test sets based on `Polars`, and build the Tokenizer
4. Write the `collate_function`.
5. Write `TULERDataModuleExample` based on `BaseLocSeqDataModule`.

+++

## Building the Training, Validation, and Test Sets and the Tokenizer

```{code-cell} ipython3
from tqdm.notebook import tqdm
import polars as pl
import numpy as np

from trajdl.datasets.open_source import GowallaDataset

# Download and load the Gowalla dataset
df = GowallaDataset().load(return_as="pl")

# Keep the data of users with id < 20; for the demo we also bound the sequence length
df = (
    df
    .filter(pl.col("user_id").cast(pl.Int64) < 20)
    .with_columns(pl.col("check_in_time").dt.strftime("%Y%m%d").alias("ds"))
    .group_by("user_id", "ds")
    .agg(pl.col("loc_id").sort_by(pl.col("check_in_time")).alias("loc_seq"))
    .filter((pl.col("loc_seq").list.len() >= 5) & (pl.col("loc_seq").list.len() < 10))
    .select("user_id", "ds", "loc_seq")
)
df.head()
```

```{code-cell} ipython3
# Build a user_map: the key is the user's id (string type), the value is the converted index of the user id (int type)
user_map = {
    user_id: idx for idx, user_id in enumerate(df.select(pl.col("user_id").unique())["user_id"])
}
user_map
```

```{code-cell} ipython3
# Add a column called sample_idx: the rank of the current sequence's date among all sequences of this user
add_sample_idx = df.with_columns(sample_idx=pl.int_range(pl.len()).over("user_id", order_by="ds"))

# Count the number of location sequences per user
num_locseqs_by_user = df.group_by("user_id").agg(pl.len().alias("num_locseqs"))

# Use join to attach each user's sequence count to the first DataFrame
tmp_df = add_sample_idx.join(num_locseqs_by_user, how="left", on=["user_id"])

tmp_df.head()
```

```{code-cell} ipython3
# For each user, split the training, validation, and test sets by ds at a 6: 2: 2 ratio
train_df = tmp_df.filter(pl.col("sample_idx") < pl.col("num_locseqs") * 0.6).select("user_id", "loc_seq")
val_df = tmp_df.filter((pl.col("sample_idx") >= pl.col("num_locseqs") * 0.6) & (pl.col("sample_idx") < pl.col("num_locseqs") * 0.8)).select("user_id", "loc_seq")
test_df = tmp_df.filter(pl.col("sample_idx") >= pl.col("num_locseqs") * 0.8).select("user_id", "loc_seq")

# Print the sample counts of the training, validation, and test sets; one row is one sample
train_df.shape, val_df.shape, test_df.shape
```

```{code-cell} ipython3
# Load the three datasets with LocSeqDataset and build the Tokenizer
from trajdl import LocSeq
from trajdl.datasets import LocSeqDataset
from trajdl.tokenizers import LocSeqTokenizer


def transform_dataframe_into_dataset(df: pl.DataFrame) -> LocSeqDataset:
    """
    Convert a Polars DataFrame into a LocSeqDataset
    """
    locseqs = [LocSeq.from_list(seq=loc_seq, entity_id=user_id) for user_id, loc_seq in df.iter_rows()]
    return LocSeqDataset.init_from_seqs(locseqs)


# Build the three datasets
train_ds = transform_dataframe_into_dataset(train_df)
val_ds = transform_dataframe_into_dataset(val_df)
test_ds = transform_dataframe_into_dataset(test_df)

print("datasets:", train_ds, val_ds, test_ds)

# The iter_as_seqs method turns a BaseArrowDataset into an iterator over individual sequences
tokenizer = LocSeqTokenizer.fit(splits=[list(train_ds.iter_as_seqs())])
```

## Writing the collate_function

```{code-cell} ipython3
import torch
from typing import List, Optional, Dict
from dataclasses import dataclass
from torch.nn.utils.rnn import pad_sequence
from trajdl.common.samples import TULERSample


def collate_function(batch: LocSeqDataset, user_map: Dict[str, int], tokenizer: LocSeqTokenizer) -> TULERSample:
    """
    Convert a LocSeqDataset into the sample TULER needs
    - Sequences (with padding)
    - Sequence lengths
    - Labels (user id)
    """
    seqs: List[torch.LongTensor] = []
    lengths: List[int] = []
    labels: List[int] = []

    # Take the two columns we need
    seq_col = batch.seq
    entity_id_col = batch.entity_id

    # Iterate over the batch row by row
    for line_idx in range(len(batch)):
        # Encode the location sequence with the tokenizer, returned as a torch.LongTensor
        seqs.append(tokenizer.encode_locseq(seq_col[line_idx], return_as="pt"))
        # Record the length of the sequence
        lengths.append(seqs[-1].shape[0])
        # Add the label; here user_map converts the user's id into an idx
        labels.append(user_map[entity_id_col[line_idx].as_py()])

    # Return the sample
    return TULERSample(
        # Pad the sequences, using the .pad attribute maintained by the tokenizer as the padding value
        src=pad_sequence(seqs, batch_first=True, padding_value=tokenizer.pad),
        seq_len=lengths,
        labels=torch.LongTensor(labels),
    )
```

## Writing the LightningDataModule

Since we use **location sequences**, we pick `BaseLocSeqDataModule` as our base.

`BaseLocSeqDataModule` already defines some parameters.

```{code-cell} ipython3
from trajdl.datasets.modules.abstract import BaseLocSeqDataModule

help(BaseLocSeqDataModule.__init__)
```

- tokenizer: the `Tokenizer`, passed in directly
- train_ds_path, val_ds_path, test_ds_path: optional parameters; these are dataset directory paths. `BaseArrowDataset` has a `save` method that stores the dataset to a directory containing `core_table.parquet` and an optional `feature_table.parquet`.
- train_table, val_table, test_table: optional parameters: these are dataset instances—i.e. `BaseSeqDataModule` supports configuring datasets either by file path or by passing `BaseArrowDataset` instances directly.
- train_batch_size, val_batch_size: the batch_size for the training and validation sets; the test set's batch_size uses `val_batch_size`.
- train_sampler, val_sampler: optional parameters: whether to pass in a `Sampler`; the test set does not use a `Sampler`.
- num_cpus: optional parameter; the `DataLoader` uses as many worker processes as there are CPUs.

We build our `TULERDataModuleExample` on this base class, only adding an extra `user_map` parameter, because the labels are constructed in the collate_function.

```{code-cell} ipython3
@dataclass
class TULERDataModuleExample(BaseLocSeqDataModule):
    user_map: Optional[Dict[str, int]] = None

    def __post_init__(self):
        # Call the parent's post-processing first: this step is needed because we use a dataclass
        super().__post_init__()

        # Check the type of the user_map parameter
        if not isinstance(self.user_map, dict):
            raise ValueError(
                "`user_map` should be a Dict[str, int] instance."
            )

    # This collate_function is an abstract method that subclasses must implement
    def collate_function(self, batch: LocSeqDataset) -> TULERSample:
        # The parent class already stores the tokenizer, so we access it via self.tokenizer
        return collate_function(batch, self.user_map, self.tokenizer)
```

That completes the `TULERDataModuleExample`—very simple: it just adds a `user_map` parameter and implements a `collate_function`. Next we test it, setting the training set's batch_size to 2 and the validation set's to 3.

```{code-cell} ipython3
datamodule = TULERDataModuleExample(
    tokenizer=tokenizer,
    train_table=train_ds,
    val_table=val_ds,
    test_table=test_ds,
    train_batch_size=2,
    val_batch_size=3,
    user_map=user_map)

datamodule.setup("fit")
train_loader = datamodule.train_dataloader()
val_loader = datamodule.val_dataloader()
test_loader = datamodule.test_dataloader()
```

```{code-cell} ipython3
next(iter(train_loader))
```

```{code-cell} ipython3
next(iter(val_loader))
```

```{code-cell} ipython3
next(iter(test_loader))
```

`BaseSeqDataModule` abstracts the data pipeline of `TrajDL` across training, validation, and testing:
- It provides a unified loading scheme for the training, validation, and test sets: after processing the data into a `BaseArrowDataset`, the user can put it directly into the `BaseSeqDataModule`, or persist it and let the `BaseSeqDataModule` load it automatically
- It provides batch_size configuration for the training, validation, and test sets, support for a `Sampler`, and management of the `Tokenizer`
- It automatically loads `BaseArrowDataset`s and builds the `DataLoader`s
- When inheriting from its subclasses (`BaseLocSeqDataModule`, `BaseTrajectoryDataModule`), the user only needs to add a few parameters and a custom `collate_function`.

```{tip}

The `LightningDataModule` is not mandatory, since it is just a `DataLoader` management tool. Users can define their own training flow as they prefer—for example, using `Pytorch`'s native training loop or `Lightning Fabric`; either way they define their own `DataLoader` and are unconstrained by `TrajDL`.

```

```{code-cell} ipython3

```
