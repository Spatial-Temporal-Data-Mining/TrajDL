---
jupytext:
  text_representation:
    extension: .md
    format_name: myst
    format_version: 0.13
    jupytext_version: 1.16.4
kernelspec:
  display_name: Python 3 (ipykernel)
  language: python
  name: python3
---

# Data Manipulation

+++

TrajDL abstracts its data types and supports datasets of both location sequences and trajectory sequences. By provenance, datasets fall into private datasets and public datasets.

TrajDL provides two types: the location sequence `LocSeq` and the trajectory `Trajectory`. Users either convert their own data into a list of these two types and build a dataset with `init_from_seqs`, or hand their data over as a table — a `pyarrow.Table`, the only table form the dataset entry points accept (dataframes from other table libraries enter through their Arrow export, e.g. `df.to_arrow()`) — directly to `LocSeqDataset.init_from_table` or `TrajectoryDataset.init_from_table` to manage and use the data.

+++

## Public dataset management

The public dataset interfaces help manage public datasets such as Gowalla and Porto. Through these interfaces, users can quickly download the raw datasets and easily build caches, improving dataset load efficiency.

We use Gowalla as an example to show how to use the public dataset interfaces.

```{code-cell} ipython3
from trajdl.datasets.open_source import GowallaDataset

# Load the Gowalla dataset's metadata and print it
gowalla = GowallaDataset()
print(gowalla)
```

Running the command above shows the information TrajDL defines for the public dataset, including the dataset name, the data size, the SHA-256 hash, and the repository locations on the two hubs (HuggingFace / ModelScope-CN) (datasets are distributed hub-only: only hub downloads are offered, and direct raw-URL links have been deprecated).

```{code-cell} ipython3
# Load the data as a polars DataFrame
df = gowalla.load(return_as="pl")
df.head()
```

The `load` interface of the public-dataset (ingest) face returns one of two
table forms: `polars.DataFrame` (the default, shown above) or `pyarrow.Table`
(`return_as="pa"`, shown below). This face is preprocessing territory: once
the raw data has been shaped, it enters the training-side dataset surface only
as a `pyarrow.Table` — either by loading with `return_as="pa"` directly or by
exporting the polars frame with `df.to_arrow()`.

```{code-cell} ipython3
# Return as a pyarrow.Table
table = gowalla.load(return_as="pa")
table.schema
```

The format of a public dataset matches the definition published by its official source; users can process the data themselves through the interfaces above.

+++

### Download source selection (HuggingFace / ModelScope-CN)

TrajDL downloads public datasets only from the two hubs HuggingFace and ModelScope-CN (hub-only distribution), and guarantees integrity through SHA-256 verification. Using the Gowalla dataset as an example, we describe several common usage patterns below.

#### Method 1: switch the download source via an environment variable

The download source defaults to `huggingface`. In environments that cannot connect to HuggingFace directly (e.g. an internal corporate network), you can switch to ModelScope:

```bash
export TRAJDL_DATASET_SOURCE=modelscope
```

You can also configure a HuggingFace mirror site:

```bash
export HF_ENDPOINT=https://hf-mirror.com
```

Then run your TrajDL code as usual, for example

```python
from trajdl.datasets.open_source.conf import GowallaDataset

ds = GowallaDataset()
ds.load(return_as="pl").head()
```

#### Method 2: specify the download source explicitly in code

The `source` parameter has higher priority than the `TRAJDL_DATASET_SOURCE` environment variable and supports only the two values `huggingface` and `modelscope`.

```python
from trajdl.datasets.open_source.conf import GowallaDataset

ds = GowallaDataset()
ds.load(return_as="pl", source="modelscope").head()
```

#### Method 3: offline loading after downloading the dataset yourself

First download the dataset to any directory, e.g. `datasets/loc-gowalla_totalCheckins.txt.gz`, and then you can load the data with the code below.

```python
from trajdl.datasets.open_source.conf import GowallaDataset

original_dataset_path = "datasets/loc-gowalla_totalCheckins.txt.gz"

ds = GowallaDataset()
ds.load(return_as="pl", original_dataset_path=original_dataset_path).head()
```

#### Remarks

Datasets are cached under `~/.cache/trajdl/dataset/`, and the hub SDKs' download caches are redirected to `~/.cache/trajdl/hub/`. After a download completes, the file size and SHA-256 are verified; if verification fails, the corrupted file is deleted and an error is raised.

```{code-cell} ipython3

```
