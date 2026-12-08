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

# Collate Function

```{attention}

Before the 1.0.0 release, this documentation is subject to change.

```

Because `TrajDL` is built on `PyTorch Lightning`, it fundamentally relies on the basic tooling of `PyTorch`. Therefore, when training a model, the user needs to define the `Dataset` and the `DataLoader`, and sometimes a `Sampler` as well. The **batch data** we discussed in earlier chapters — that is, `BaseArrowDataset` — is a subclass of `Dataset`. After building one, the user needs to know how to operate on it inside a `DataLoader`.

All `BaseArrowDataset`s currently provided by `TrajDL` are [Map-style Datasets](https://pytorch.org/docs/stable/data.html#map-style-datasets). This kind of `Dataset` reads data directly by index. Such datasets are therefore usually kept moderate in size, since a larger one would not fit in memory.

```{tip}
All public datasets currently supported by `TrajDL` can be implemented as `Map-style Dataset`s, so in the future `TrajDL` will try to support [Iterable-style datasets](https://pytorch.org/docs/stable/data.html#iterable-style-datasets), which is very necessary when the dataset is very large.
```

Next, the relationship between `DataLoader` and `Dataset`:
1. Without a specified `Sampler`, when generating a batch the `DataLoader` first generates a group of indices, then uses this group of indices to fetch data from the `Dataset`. For example, when we set `batch_size` to 3 and `shuffle` to `False`, the indices of the first batch are `[0, 1, 2]`, so the `DataLoader` internally uses these indices to fetch data from the `Dataset`. Then, when the fetched samples happen to share a shape, the `DataLoader` stacks them into a single batched `torch.Tensor`.
2. But in `TrajDL` scenarios we usually load raw **location sequences** or **trajectory sequences**, whose lengths are not the same, and we may also need extra operations such as cropping or perturbation — this is where the concept of `collate_function` in the `DataLoader` comes in handy. The `collate_function` is invoked after the data has been fetched from the `Dataset` with indices `[0, 1, 2]` and before the final batch is generated, and its return value is exactly the batch data the user gets through the `DataLoader`.

Based on the above, we can see that `TrajDL` has already implemented the `Dataset`, and the core of the work inside a `DataLoader` is the `collate_function`. So when developing new algorithms with `TrajDL`, an important task is often how to generate batch data from a `BaseArrowDataset`, i.e. how to write the `collate_function`.

```{note}

For a **Map-style Dataset**, how does `PyTorch` load the data given indices `[0, 1, 2]`?

Per the official documentation: [torch.utils.data.Dataset](https://pytorch.org/docs/2.5/data.html#torch.utils.data.Dataset), every subclass of `Dataset` must implement the `__getitem__` method — a built-in Python magic method that enables data indexing with `[idx]`. The documentation also mentions a `__getitems__` method, which is not a Python magic method itself but a method defined by `Pytorch`; it is not mandatory, and its purpose is to **accelerate batch data loading**.

We can look at the `DataLoader` source code to see how it loads data for given indices: [fetch.py](https://github.com/pytorch/pytorch/blob/v2.5.0/torch/utils/data/_utils/fetch.py#L46). The source shows that `Pytorch` prefers the `Dataset`'s `__getitems__` method for data loading and only then falls back to `__getitem__`; the fetched data is then passed to the `collate_fn` method.

There is a detail here:
- With `__getitems__`, the argument passed to `collate_fn` is `self.dataset.__getitems__(possibly_batched_index)`
- With `__getitem__`, the argument passed to `collate_fn` is `[self.dataset[idx] for idx in possibly_batched_index]`

From the earlier `TrajDL` documentation we know that indexing a `BaseArrowDataset` with `[idx]` still returns a `BaseArrowDataset` — that is, the return type of `__getitem__` is `BaseArrowDataset`. `BaseArrowDataset` also implements `__getitems__`, whose return type is likewise `BaseArrowDataset`. The two differ only in size. Therefore, for the `BaseArrowDataset`s provided by `TrajDL`, the `DataLoader` uses `__getitems__` by default, so the argument passed into `collate_fn` is always a single `BaseArrowDataset`, not a `List[BaseArrowDataset]`.

```

+++

Next we use the `TULER` algorithm as an example to demonstrate how to write a `collate_function` for a `DataLoader`.

When training, the `TULER` model needs three things:
1. A batch of location sequences, of type `torch.LongTensor` with shape `(batch_size, num_timesteps)`
2. A `List[int]` giving the length of each sequence, of size `batch_size`
3. A batch of labels, of type `torch.LongTensor` with shape `(batch_size,)`, where each entry is the actual label of the corresponding sequence.

This is in effect a three-element tuple.

So the `collate_function` we need to define is simple: it just **takes one batch of input and returns a three-element tuple**.

Since `BaseArrowDataset` implements `__getitems__` and returns a `BaseArrowDataset`, this batch input is a `BaseArrowDataset` whose size equals `batch_size`.

```{code-cell} ipython3
import polars as pl
from tqdm.notebook import tqdm
import torch
from torch.utils.data import DataLoader
from torch.nn.utils.rnn import pad_sequence

from trajdl import LocSeq
from trajdl.datasets.open_source import GowallaDataset
from trajdl.datasets import LocSeqDataset
from trajdl.tokenizers import LocSeqTokenizer

# Keep the data of users with id < 5
df = (
    GowallaDataset().load(return_as="pl")
    .filter(pl.col("user_id").cast(pl.Int64) < 5)
    .with_columns(pl.col("check_in_time").dt.strftime("%Y%m%d").alias("ds"))
    .group_by("user_id", "ds")
    .agg(pl.col("loc_id").sort_by(pl.col("check_in_time")).alias("loc_seq"))
    .filter(pl.col("loc_seq").list.len() >= 5)
    .select(pl.col("user_id").alias("id"), "loc_seq")
)
print(df.shape)
df.head()
```

```{code-cell} ipython3
# Store the user id in the entity_id field
loc_seqs = [LocSeq.from_list(seq=loc_seq, entity_id=user_id) for user_id, loc_seq in df.iter_rows()]

# Build the tokenizer
tokenizer = LocSeqTokenizer.fit(splits=[loc_seqs])

# Build a BaseArrowDataset
train_ds = LocSeqDataset.init_from_seqs(loc_seqs)

# You can see there are 56 sequences
train_ds
```

```{code-cell} ipython3
def collate_function(batch: LocSeqDataset, tokenizer: LocSeqTokenizer):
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
        # Add the label
        labels.append(int(entity_id_col[line_idx].as_py()))

    # Return the three-element tuple
    return (
        # Pad the sequences, using the .pad attribute maintained by the tokenizer as the padding value
        pad_sequence(seqs, batch_first=True, padding_value=tokenizer.pad),
        lengths,
        torch.LongTensor(labels),
    )
```

```{code-cell} ipython3
# Define the DataLoader
train_loader = DataLoader(train_ds, batch_size=2, collate_fn=lambda x: collate_function(x, tokenizer))

# Read one batch to take a look
iterator = iter(train_loader)
next(iterator)
```

Of course, we can also wrap the three-element tuple above:

```{code-cell} ipython3
from typing import List, Optional
from dataclasses import dataclass

@dataclass
class TULERSampleExample:
    seqs: torch.LongTensor
    lengths: List[int]
    labels: Optional[torch.LongTensor] = None

    @property
    def batch_size(self) -> int:
        return len(self.lengths)


def collate_function_v2(batch: LocSeqDataset, tokenizer: LocSeqTokenizer):
    """
    Wrap the three-element tuple returned by collate_function into a TULERSampleExample
    """
    seqs, lengths, labels = collate_function(batch, tokenizer)
    
    # Return a TULERSampleExample
    return TULERSampleExample(
        # Pad the sequences, using the .pad attribute maintained by the tokenizer as the padding value
        seqs=seqs,
        lengths=lengths,
        labels=labels,
    )
```

```{code-cell} ipython3
# Define the DataLoader
train_loader = DataLoader(train_ds, batch_size=2, collate_fn=lambda x: collate_function_v2(x, tokenizer))

# Read one batch to take a look
iterator = iter(train_loader)
batch = next(iterator)
batch
```

```{code-cell} ipython3
batch.batch_size
```

```{code-cell} ipython3
type(batch.seqs)
```

```{code-cell} ipython3
type(batch.lengths)
```

```{code-cell} ipython3
type(batch.labels)
```

```{tip}

All algorithms currently supported inside `TrajDL` already provide sample classes like the `TULERSampleExample` above, under the `trajdl.common.samples` package.

Some algorithms need many inputs, e.g. 5 or 6 parameters; managing them with a sample class like the one above is much clearer.

```

```{code-cell} ipython3

```
