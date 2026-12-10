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

# Quick Start

+++

`TrajDL` is a Python toolkit for deep learning on spatiotemporal sequence data. Its goal is to give researchers, enterprise engineers, and the open-source community an easy-to-use, high-performance toolkit. Anyone can use it to quickly run experiments and develop applications on spatiotemporal sequence data.

We will use the classic `TULER` algorithm as an example to show how to use `TrajDL` to quickly start an experiment.

+++

First we load the `Gowalla` dataset. `TrajDL` checks whether a cache of the dataset exists and, if not, downloads the raw dataset.

```{note}
Public datasets are downloaded only from the HuggingFace / ModelScope dual hubs (**hub-only distribution**). The default download source is `huggingface`, which requires the `hf` extra: install with `pip install 'trajdl[hf]'` (public PyPI version); for a source install use `uv sync --extra hf` or `pip install -e '.[hf]'`. If it is not installed, loading a dataset raises an `ImportError` whose message contains the install commands above. If your network cannot reach HuggingFace directly, you can `export TRAJDL_DATASET_SOURCE=modelscope` to switch to the reachable ModelScope-CN (in that case install the `ms` extra: `pip install 'trajdl[ms]'`); see [Open Source Datasets](../data/open_source_dataset.md) for details.
```

```{code-cell} ipython3
from tqdm.notebook import tqdm

from trajdl.datasets.open_source import GowallaDataset

# Download and load the Gowalla dataset
df = GowallaDataset().load(return_as="pl")

df.head()
```

Here we use a short piece of code to split the dataset into a training set and a validation set

```{code-cell} ipython3
import polars as pl
import numpy as np

# Keep the data of users with id < 200
df = (
    df
    .filter(pl.col("user_id").cast(pl.Int64) < 200)
    .with_columns(pl.col("check_in_time").dt.strftime("%Y%m%d").alias("ds"))
    .group_by("user_id", "ds")
    .agg(pl.col("loc_id").sort_by(pl.col("check_in_time")).alias("loc_seq"))
    .filter(pl.col("loc_seq").list.len() >= 5)
    .select(pl.col("user_id").alias("id"), "loc_seq")
)

# Build a user_map: the key is the user's id (string type), the value is the converted index of the user id (int type)
user_map = {
    user_id: idx for idx, user_id in enumerate(df.select(pl.col("id").unique())["id"])
}

# Randomly take 80% of the samples for training and 20% for validation
df = df.with_columns(pl.lit(np.random.uniform(size=(df.height,))).alias("random"))
train_df = df.filter(pl.col("random") <= 0.8).select("id", "loc_seq")
val_df = df.filter(pl.col("random") > 0.8).select("id", "loc_seq")

# Print the sample counts of the training and validation sets; one row is one sample
train_df.shape, val_df.shape
```

Since the dataset consists of location sequences, we need to build a `Tokenizer` from the data to convert location ids into indices.

```{code-cell} ipython3
from trajdl import LocSeq
from trajdl.tokenizers import LocSeqTokenizer

# Convert the training and validation dataframes to List[LocSeq], then build the tokenizer from the training-set samples
train_locseqs = [
    LocSeq.from_list(seq=loc_seq, entity_id=user_id) for user_id, loc_seq in train_df.iter_rows()
]
val_locseqs = [
    LocSeq.from_list(seq=loc_seq, entity_id=user_id) for user_id, loc_seq in val_df.iter_rows()
]

tokenizer = LocSeqTokenizer.fit(splits=[train_locseqs])
```

Then we build a data module. A data module holds the training, validation, and test sets and provides efficient data loading.

```{code-cell} ipython3
from trajdl.datasets import LocSeqDataset
from trajdl.datasets.modules.tuler import TULERDataModule

# Here we need to convert List[LocSeq] into the training-specific batch dataset LocSeqDataset
train_ds = LocSeqDataset.init_from_seqs(train_locseqs)
val_ds = LocSeqDataset.init_from_seqs(val_locseqs)

# Build the data module, which provides fast loading of model training samples
data_module = TULERDataModule(
    tokenizer=tokenizer,
    train_table=train_ds,
    val_table=val_ds,
    train_batch_size=32,
    val_batch_size=256,
    user_map=user_map,
    num_cpus=-1,
)
```

Next, build a `TULER` model.

```{code-cell} ipython3
from trajdl.algorithms.tuler import TULER

# Build the model with the default parameters; users can also change the model type per the documentation, e.g. use GRU, LSTM, or other encoders
model = TULER(
    tokenizer=tokenizer, num_users=len(user_map), embedding_dim=32, hidden_dim=32
)
```

Finally we train with `Lightning`; for the demo, the maximum number of training epochs is set to 3.

One setting deserves attention before CPU training inside a quota-limited environment (a Docker/Kubernetes container, a shared cluster job): PyTorch picks its intra-op thread count from the visible CPU count, which inside containers usually means the host's cores rather than the quota. Running compute-parallel operators with far more threads than the quota causes heavy contention and large slowdowns (measured: about 20x slower on a 4-vCPU quota with the default 96 threads). The line below clamps the thread count to the container-aware CPU count; on a machine without quotas it is a no-op.

```{code-cell} ipython3
import lightning as L
import torch
from trajdl.utils import get_num_cpus

# Clamp PyTorch intra-op threads to the CPUs this process may actually use
# (host-visible core count overshoots cgroup CPU quotas in containers)
torch.set_num_threads(get_num_cpus())

# Train the model with a maximum of 3 epochs—stop at 3; for the demo we disable lightning's own logger and checkpointing
# The progress bar is disabled because its rich rendering breaks inside the docs-build notebook capture
trainer = L.Trainer(max_epochs=3, logger=False, enable_checkpointing=False, enable_progress_bar=False)
trainer.fit(model, data_module)
```

Because we only set the maximum number of epochs to 3 here and did not pre-train the locations, the accuracy is a bit lower; this is only a demonstration of how to quickly train a `TULER`.

+++

Next we demonstrate how to run inference on a sample; we take the first sequence of the validation set as the sample to infer.

```{code-cell} ipython3
import torch
from trajdl.common.samples import TULERSample

# Take the first sequence of the validation set to demonstrate inference
test_seq = val_locseqs[0]

# After trainer.fit the model lives on the device Lightning selected (CPU or GPU);
# inference tensors must be moved to that same device, or the forward pass fails
# with "Expected all tensors to be on the same device". On a CPU-only machine the
# line below is a no-op.
device = next(model.parameters()).device

# Encode the sequence with the tokenizer, returned as a torch.LongTensor
src = tokenizer.encode_locseq(test_seq, return_as="pt").unsqueeze(dim=0).to(device)
print(f"src: {src}")

# Get the length of the sequence
lengths = [src.shape[1]]
print(f"lengths: {lengths}")

# Here we use the Sample type provided by TrajDL to assemble the sample
sample = TULERSample(src=src, seq_len=lengths)

with torch.inference_mode():
    # This actually calls the model's forward method; see the documentation for forward's parameters and return values
    output = model.eval()(sample)

    # Take the index of the highest-scoring entry
    prediction_idx = torch.argmax(output, dim=-1).item()

    # Reverse user_map: the key is the index, the value is the user_id
    user_map_reversed = {idx: user_id for user_id, idx in user_map.items()}

    # Get the predicted user_id
    prediction = user_map_reversed[prediction_idx]

    # The actual user_id of the sequence
    ground_truth = test_seq.entity_id

    print(f"pred user id: {prediction}, ground_truth: {ground_truth}")
```

That is the quick `TULER` implementation based on `TrajDL`. For better results, you can try enlarging the sample size, training for more epochs, using pre-trained location embeddings, and so on.

## Running with Configuration Files (LightningCLI)

Besides the Python API, `TrajDL` also supports launching training from configuration files, which suits batch-experiment scenarios:

```bash
python scripts/main.py fit --config <config.yaml> --run_dir /path/to/run
```

All relative paths in the configuration are resolved against `--run_dir`, so the same configuration file can be reused in any directory without modification. The YAML configs that align each SOTA algorithm with the original authors' protocol live under `scripts/benchmark/<algo>/configs/`; see the [LightningCLI](../training/lightning_cli.md) tutorial for details.

## One-Shot SOTA Experiment Reproduction

To reproduce the paper results directly, use each algorithm's one-shot benchmark script (automates the full preprocessing → training → evaluation pipeline, with resource monitoring):

```bash
# TALE as the example (the other algorithms work the same way)
bash scripts/benchmark/tale/run.sh

# Smoke test (covers the epoch counts of all training stages)
MAX_EPOCHS=2 bash scripts/benchmark/tale/run.sh
```

13 algorithms are currently supported: `blue` `ctle` `deepmove` `gmvsae` `stlstm` `t2vec` `tale` `trajcl` `trajmamba` `transfertraj` `trjsr` `tuler` `unitraj`, under `scripts/benchmark/<algo>/`; the run convention is documented in `scripts/benchmark/README.md` in the source repository. Each algorithm's principles, reproduction status, and caveats are covered in the Algorithms chapter and [Benchmarking](../supplementary/benchmarking.md).

```{code-cell} ipython3

```
