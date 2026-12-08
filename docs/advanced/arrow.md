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
# BaseArrowDataSet

```{attention}
Before the 1.0.0 release, the content of this document may change.
```

`BaseArrowDataset` is the dataset class that `TrajDL` mainly uses for model training. Its underlying data is stored entirely as `pyarrow.Table`s. `pyarrow.Table` is the interchange currency of the `Arrow` ecosystem, so any `Arrow`-aware framework — `Polars` and `Spark` among them — can exchange data with `BaseArrowDataset` simply by exporting, or accepting, an `Arrow` table. TrajDL's own table surface is deliberately narrow: `pyarrow.Table` is the only table form any TrajDL dataset entry point accepts (see `init_from_table` below); dataframes from other table libraries enter through their Arrow export (for `Polars`, `df.to_arrow()`) — the shipped training runtime itself runs without `Polars`.

+++

## init_from_table

`BaseArrowDataset` has an `init_from_table` method that loads data directly from a `pyarrow.Table` into a `BaseArrowDataset`. This method requires the user to know the schema of `BaseArrowDataset` clearly. For location-sequence datasets that do not need a coordinate system (`LocSeqDataset`), simply pass `None` for the `coord_system` parameter; for trajectory sequences (`TrajectoryDataset`), pass the corresponding `CoordinateSystem`.

We will walk through the explanation with `LocSeqDataset`. First, we can obtain the schema of its `pyarrow.Table` via the `.schema()` method.

```{code-cell} ipython3
from trajdl.datasets import LocSeqDataset
```

```{code-cell} ipython3
LocSeqDataset.schema()
```

As you can see, there are four columns, each with a type that is already set. So if we have a `pyarrow.Table` that matches this schema, we can build a `LocSeqDataset` directly. We will demonstrate this with `Polars`.

```{code-cell} ipython3
import polars as pl

# Build a DataFrame with only 2 columns
df = pl.DataFrame({
    "seq": [
        ["a", "b", "c"],
        ["b"],
        ["c", "d"],
    ],
    "entity_id": ["1", "2", "3"],
})
df.head()
```

```{code-cell} ipython3
# Convert to a pyarrow.Table and take a look
df.to_arrow()
```

```{code-cell} ipython3
# init_from_arrow loads it directly (location sequences need no coordinate system, so pass None for coord_system)
ds = LocSeqDataset.init_from_arrow(df.to_arrow(), coord_system=None)
ds
```

```{code-cell} ipython3
ds.schema()
```

```{code-cell} ipython3
ds.seq
```

```{code-cell} ipython3
ds.entity_id
```

As you can see, we used `Polars` to build a simple `polars.DataFrame` containing just 3 sequences with only 2 attributes, and both attributes match what `LocSeqDataset` defines. The `Arrow Table` underlying `Polars` can be imported into the `LocSeqDataset` quickly; because `Arrow` is used, no data copy happens underneath, so this conversion is extremely fast.

`init_from_arrow` takes the `pyarrow.Table` directly — the form every `Arrow`-aware framework can export.

```{code-cell} ipython3
import pyarrow as pa

# Load from polars via Arrow
arrow_table = df.to_arrow()
LocSeqDataset.init_from_arrow(arrow_table, coord_system=None)
```

For convenience, `TrajDL` funnels every table input through the `init_from_table` method, the single table funnel of the dataset surface, which accepts the one coherent form: `pyarrow.Table`.

```{code-cell} ipython3
help(LocSeqDataset.init_from_table)
```

```{code-cell} ipython3
LocSeqDataset.init_from_table(df.to_arrow(), coord_system=None)
```

The accepted set is closed: anything that is not a `pyarrow.Table` — for instance a plain list of row dicts, or a dataframe from another table library that was not exported to Arrow first — is rejected up front with a `ValueError` naming the accepted shape, instead of being half-parsed into a broken dataset.

```{code-cell} ipython3
try:
    LocSeqDataset.init_from_table(
        [{"seq": ["a", "b", "c"], "entity_id": "1"}], coord_system=None
    )
except ValueError as err:
    print(err)
```

```{tip}
`TrajDL` recommends `Polars` as the preprocessing companion on a single machine: it delivers strong performance, offers diverse data types, and interacts with `Arrow` in a very clear way — and its `df.to_arrow()` export is exactly the door into the dataset surface.
```

+++

Next, let's try the same thing with `TrajectoryDataset`.

```{code-cell} ipython3
from trajdl.datasets.open_source.conf import PortoDataset

# Take only the first two rows for the demo
df = PortoDataset().load().head(2)
df.head()
```

```{code-cell} ipython3
from trajdl import CoordinateSystem
from trajdl.datasets import TrajectoryDataset

TrajectoryDataset.schema()
```

```{code-cell} ipython3
import polars as pl

# Extract the trajectories, using TAXI_ID as entity_id
new_df = df.select(pl.col("POLYLINE").alias("seq"), pl.col("TAXI_ID").cast(pl.String).alias("entity_id"))
new_df.head()
```

```{code-cell} ipython3
ds = TrajectoryDataset.init_from_table(new_df.to_arrow(), coord_system=CoordinateSystem.Wgs84)
ds
```

```{code-cell} ipython3
ds.seq
```

```{code-cell} ipython3
ds.entity_id
```

```{tip}

This section explained how `BaseArrowDataset` interacts with `Arrow`-aware frameworks through the Arrow interchange form. This style of interaction bypasses the single-sequence `BaseSeq` and loads directly from the table data of `Arrow`-aware frameworks, avoiding data copies and greatly speeding up dataset construction. In addition, `Arrow`-based datasets significantly reduce memory usage when used with `PyTorch`'s multi-process `DataLoader`.

```

+++

# About shared memory

`BaseArrowDataset` provides the context manager `share`, which writes the data into shared memory: entering the `share` context yields a `shm_handle`, which records where the dataset lives in shared memory (a dict from table names to shared-memory file paths); these files are cleaned up automatically when the context exits.

The user can then rebuild the dataset via `load_from_shm` (zero-copy).

```{code-cell} ipython3
# Write the data to shared memory and rebuild the dataset on it
with ds.share() as shm_handle:
    # shm_handle points to the dataset's location in shared memory
    print(shm_handle)

    # Rebuild the dataset
    TrajectoryDataset.load_from_shm(shm_handle)
```

This approach is useful for single-machine parallel processing:

```{code-cell} ipython3
from joblib import Parallel, delayed

def process_traj(shm_handle: dict, traj_idx: int) -> int:
    # Load the dataset from shared memory, get the traj_idx-th trajectory, read its length and return it
    return len(TrajectoryDataset.load_from_shm(shm_handle).get_view(traj_idx))


with ds.share() as shm_handle:
    Parallel(n_jobs=-1)(
        delayed(process_traj)(shm_handle, traj_idx)
        for traj_idx in range(len(ds))
    )
```

```{code-cell} ipython3

```
