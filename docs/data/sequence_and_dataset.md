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

# Sequence and Dataset

```{attention}

Before the 1.0.0 release, the content of this document may change.

```

`TrajDL` mainly handles deep-learning tasks on spatio-temporal sequence data, so it abstracts spatio-temporal sequence data into two kinds: the **location sequence** and the **trajectory sequence**.

Both represent the movement trajectory of one entity; the former is a sequence of location ids, while the latter is a sequence of trajectory points.

For these two kinds of data, `TrajDL` defines the concepts of a **sequence** and a **dataset**, at the granularity of a single sequence and of multiple sequences:
- A **sequence** denotes a single sequence; users can process their own datasets into multiple such sequences.
- A collection of multiple sequences is called a **dataset**.

+++

```{figure} ../_static/images/sequence_and_dataset.svg
:alt: Diagram of the relationship between sequences and datasets
:align: center

Sequences have one abstract base class, `BaseSeq`, and datasets have one abstract base class, `BaseArrowDataset`. Both are subdivided along the **location sequence** / **trajectory sequence** split.

```

```{tip}
In the future `TrajDL` may consider merging the APIs of the two sequence types completely; for now most of the interfaces are the same.
```

+++

## Sequence

For a single sequence, `TrajDL` provides two base sequence types that represent **location sequences** and **trajectory sequences**, namely `LocSeq` and `Trajectory`.

An example: suppose `A`, `B`, `C`, and `D` are 4 distinct locations and a person visits these four locations in succession; the location sequence this person passes through can be written as `[A, B, C, D]`.

`TrajDL` provides a simple type, `LocSeq`, that can carry such a location sequence:

```{code-cell} ipython3
:caption: LocSeq Example
:lineno-start: 1

from trajdl import LocSeq

locseq = LocSeq.from_list(["A", "B", "C", "D"])
print(locseq)
```

For trajectory data, suppose we have a set of longitude/latitude points representing a person's real-time GPS readings:
```python
[-8.608833, 41.147586]
[-8.608707, 41.147685]
[-8.608473, 41.14773]
[-8.608284, 41.148054]
[-8.607708, 41.148999]
[-8.60742, 41.149719]
```

We can use the `Trajectory` type to represent this data

```{code-cell} ipython3
:caption: Trajectory Example
:lineno-start: 1

from trajdl import CoordinateSystem, Trajectory

traj = Trajectory.from_list(
    [
        [-8.608833, 41.147586],
        [-8.608707, 41.147685],
        [-8.608473, 41.14773],
        [-8.608284, 41.148054],
        [-8.607708, 41.148999],
        [-8.60742, 41.149719],
    ],
    CoordinateSystem.Wgs84,
)
print(traj)
```

````{note}
`Trajectory` can also be created from `numpy`:

```{code-block} python

import numpy as np
from trajdl import CoordinateSystem, Trajectory

seq = np.array([
    [-8.608833, 41.147586],
    [-8.608707, 41.147685],
    [-8.608473, 41.14773],
    [-8.608284, 41.148054],
    [-8.607708, 41.148999],
    [-8.60742, 41.149719]
])

traj = Trajectory.from_numpy(seq, CoordinateSystem.Wgs84)
print(traj)
```

The effect is the same, but the numpy-based version performs better.
````

+++

Apart from the input sequence (one is a location sequence, the other a trajectory-point sequence), these two data types have exactly the same attributes and methods. You can get the sequence's length, its id, and other information

```{code-cell} ipython3
:caption: Sequence Example
:lineno-start: 1

print(len(locseq))
print(len(traj))

print(locseq.entity_id)
print(traj.entity_id)
```

Both types above hold a single sequence and can represent one location sequence or one trajectory sequence. Their advantage is clarity and simplicity; they mainly give users a data-management tool.

These two sequence types currently have 4 attributes:

| Attribute   | Type                           | Description |
|-------------|--------------------------------|-------------|
| `seq`       | `List[str]` or `List[List[float]]` | This column holds the location information of the sequence. For `LocSeq` it is a `List[str]`, the location sequence; for `Trajectory` it is a `List[List[float]]`, the longitude/latitude sequence, where each item is a List of length 2 whose first element is the longitude and second element is the latitude.  |
| `entity_id` | `Optional[str]`                          | The id column, which users can set as they wish — either the sequence's id or the entity's id.                                                     |
| `ts_seq`    | `Optional[List[int]]`                    | This column holds the timestamp of each location, which may be an arrival or a departure timestamp (not distinguished for now). Timestamps are of int type, and the concrete unit is up to the user. |
| `start_ts`  | `Optional[int]`                          | The starting timestamp of this sequence; the concrete unit is up to the user.                                                                         |

Only the first column is required from the user; all the others are optional and can be accessed directly through attributes like `.entity_id`. In addition, `Trajectory` has a `coord_system` attribute giving the coordinate system the trajectory lives in (`CoordinateSystem.Wgs84` or `CoordinateSystem.WebMercator`).

```{note}
This sequence format cannot yet carry flexibly user-defined extra features, such as continuous or discrete features; such features can be carried by the dataset's `feature_table` (see below). Still, `Trajectory` recommends obtaining its longitude/latitude sequence through the `to_numpy()` method (which returns a `(coordinates array, coordinate system)` tuple), because it performs better.
```

+++

## Dataset

For multiple sequences, `TrajDL` provides `Arrow`-based data management, called `BaseArrowDataset`, subdivided into `LocSeqDataset` and `TrajectoryDataset`.

These two datasets exist to manage multiple sequences. Their main characteristics are:

High performance
: The column-oriented `Arrow` data types deliver efficient storage and query performance.

Zero-copy
: `Arrow`-based datasets avoid data copies when reading data, and they also avoid copies when the `Pytorch dataloader` runs in multi-process mode.

Highly extensible
: `Arrow`-based datasets interchange seamlessly with mature tools like `Polars`, `Pandas`, and `Numpy` through the `pyarrow.Table` form with negligible overhead. Users can process data quickly with, say, `Polars` and import the result into a `BaseArrowDataset` via its Arrow export (`df.to_arrow()`), and a `BaseArrowDataset` hands its `pyarrow.Table`s out for any Arrow-aware tool to consume. Moreover, `Arrow` interacts very simply with `Parquet` and extends naturally to the distributed computing framework `Spark`, making it possible to import datasets processed on big-data platforms into `TrajDL` seamlessly.

+++

### LocSeqDataset

`LocSeqDataset` corresponds one-to-one with `LocSeq`: whatever attributes a `LocSeq` has, the `LocSeqDataset` has the same attributes. The example below shows how to build a `LocSeqDataset` quickly.

```{code-cell} ipython3
from trajdl.datasets import LocSeqDataset

seq1 = LocSeq.from_list(["A", "B", "C"])
seq2 = LocSeq.from_list(["C", "D"])

ds = LocSeqDataset.init_from_seqs([seq1, seq2])
print(ds)
print(len(ds))
```

The dataset's underlying `pyarrow.Table`s are the interchange form handed to any `Arrow`-aware tool: `core_table` is the core table, `feature_table` (when present) the aligned feature table.

```{code-cell} ipython3
# The core table as a pyarrow.Table; this dataset has no feature table
ds.core_table
```

```{code-cell} ipython3
import polars as pl

# Count how many distinct locations there are in total, via the Arrow interchange
df = pl.from_arrow(ds.core_table)
df.select(pl.col("seq").explode().unique()).count().item()
```

Since `LocSeqDataset` uses `Arrow` data structures underneath, it can also be operated on directly at the `Arrow` level.

```{code-cell} ipython3
ds.seq
```

```{code-cell} ipython3
import pyarrow as pa

# Compute the length of each sequence
pa.compute.list_value_length(ds.seq).to_numpy()
```

Let's look at the schema of `LocSeqDataset`

```{code-cell} ipython3
ds.schema()
```

For indexing, `LocSeqDataset` is designed to return a view of itself rather than copying the data out. Moreover, the result of an indexing operation is still a `LocSeqDataset`.

```{note}
Why is the result of indexing still a `LocSeqDataset`?

Because `LocSeqDataset` and `TrajectoryDataset` are built on the `PyArrow.Table` type, and the column-oriented nature of `Arrow` data means there is only the concept of columns and no concept of rows, a by-row read actually traverses all the columns and picks values by the row index. Data obtained this way cannot reasonably be represented as a `tuple` or `list`, but it can be reorganized under the original schema — and thanks to the zero-copy property, this comes at no real cost.

The same property applies to `TrajectoryDataset`, because the property is provided by the abstract base class `BaseArrowDataset`.
```

```{code-cell} ipython3
ds[0], ds[1]
```

```{code-cell} ipython3
ds[0].seq, ds[1].seq
```

### TrajectoryDataset

`TrajectoryDataset` is essentially the same as `LocSeqDataset`, the only difference being the type of `seq`. Let's create a `TrajectoryDataset` and see.

```{code-cell} ipython3
import numpy as np
from trajdl import CoordinateSystem, Trajectory
from trajdl.datasets import TrajectoryDataset

rng = np.random.default_rng(seed=42)
traj1 = Trajectory.from_numpy(rng.uniform(size=(10, 2)), CoordinateSystem.Wgs84)
traj2 = Trajectory.from_numpy(rng.uniform(size=(15, 2)), CoordinateSystem.Wgs84)
traj3 = Trajectory.from_numpy(rng.uniform(size=(5, 2)), CoordinateSystem.Wgs84)

ds = TrajectoryDataset.init_from_seqs([traj1, traj2, traj3])
print(ds)
```

```{code-cell} ipython3
# Take a look at the schema
print(ds.schema())
```

As you can see, the type of `seq` differs from the type of `seq` in `LocSeqDataset`.

A comparison of the two schemas:

| Attribute   | LocSeqDataset                      | TrajectoryDataset                          |
|-------------|------------------------------------|--------------------------------------------|
| `seq`       | `pa.large_list(pa.large_string())` | `pa.large_list(pa.list_(pa.float64(), 2))` |
| `entity_id` | `pa.large_string()`                | `pa.large_string()`                        |
| `ts_seq`    | `pa.large_list(pa.int64())`        | `pa.large_list(pa.int64())`                |
| `start_ts`  | `pa.int64()`                       | `pa.int64()`                               |

Only the type of the `seq` field differs.

+++

### Persisting datasets

`BaseArrowDataset` supports **saving** and **loading**, through the `save` method and the `load` method.

Calling `save` stores the dataset on disk in `parquet` format.

Calling `load` reloads the dataset from the `parquet` directory.

```{code-cell} ipython3
help(LocSeqDataset.save)
```

```{code-cell} ipython3
help(LocSeqDataset.load)
```

Let's demonstrate how data is saved and loaded:

```{code-cell} ipython3
import os
import tempfile

with tempfile.TemporaryDirectory() as tmp_folder:
    path = os.path.join(tmp_folder, "test_ds.parquet")
    print("dataset will be saved as:", path)

    ds.save(path)

    new_ds = TrajectoryDataset.load(path)
    print(new_ds)
```

Once the dataset is ready, storing it with `BaseArrowDataset` helps a lot for the subsequent training runs; how to use `BaseArrowDataset` during training is covered in later documents.

+++

```{tip}

This section mainly covered the concepts of **sequence** and **dataset** in `TrajDL`: the former represents a single sequence, the latter represents multiple sequences.

A large part of `TrajDL`'s operations revolve around these sequences and datasets, such as trajectory splitting, data perturbation, and tokenization.

**Datasets** play a major role in model training in `TrajDL`.

The `Arrow`-based `BaseArrowDataset` has many more uses, which will be expanded upon in the later **advanced documentation**.

```
