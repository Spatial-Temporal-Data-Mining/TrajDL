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

# Tokenizer

```{attention}
Before the 1.0.0 release, the content of this document may still change.
```

When working with sequence data, `TrajDL` provides a tool called `Tokenizer`. A `Tokenizer` converts a location sequence `LocSeq` or trajectory sequence data `Trajectory` into a `List[int]`. For a large number of trajectory-mining models, the bottom layer of the model is an embedding layer (`EmbeddingLayer`), and an embedding layer needs discrete inputs; moreover, in `PyTorch` the inputs must be prepared in advance as integer indices starting from `0`. `Tokenizer` provides exactly this capability: it manages a `vocabulary` that records the integer index of every **location**.

+++

## Location sequences

The following example illustrates how the `Tokenizer` maps a **location** to its **index** for a location sequence `LocSeq`.

```{code-cell} ipython3
from tqdm.notebook import tqdm

from trajdl import LocSeq
from trajdl.tokenizers import LocSeqTokenizer

# Build a few simple location sequences
locseqs = [
    LocSeq.from_list(["A", "B", "C", "D"]),
    LocSeq.from_list(["A", "D", "E"])
]

# Build the tokenizer
tokenizer = LocSeqTokenizer.fit(splits=[locseqs])
```

In its implementation, the `Tokenizer` took inspiration from NLP tokenizers and is likewise built on a vocabulary, the `vocabulary`. The size of the vocab can be obtained with the `len` function

```{code-cell} ipython3
# Get the size of the vocab
len(tokenizer)
```

```{note}

Why is the tokenizer's vocabulary size 10 above?

Because when building the `Tokenizer`, some **SPECIAL TOKENS** are put into the vocab, such as `[BOS]`, `[EOS]`, etc.

They can be obtained directly through the following attributes:
- `.bos`: the beginning token, which some scenarios add to the start of a sequence
- `.eos`: the ending token, which some scenarios add to the end of a sequence
- `.unk`: unknown, the token a built `Tokenizer` uses when converting a location it has never seen
- `.pad`: pad, used when padding a sequence
- `.mask`: mask, used when masking

```

```{code-cell} ipython3
# Get the index of [BOS]
tokenizer.bos
```

```{code-cell} ipython3
# The index of [PAD]
tokenizer.pad
```

Besides these, the `token_to_id` method directly gets the index of a given location.

```{code-cell} ipython3
# Get the index of A
tokenizer.token_to_id("A")
```

```{code-cell} ipython3
# Get the index of F; this location does not appear in the location sequences built above, so it should return the index of [UNK]
tokenizer.token_to_id("F")
```

```{code-cell} ipython3
assert tokenizer.token_to_id("F") == tokenizer.unk
```

As we can see, given a built `Tokenizer`, converting a location it has never seen yields `[UNK]` instead.

+++

Below are examples of the `Tokenizer` encoding location sequences:

```{code-cell} ipython3
# Encode the first location sequence
tokenizer.encode_locseq(locseqs[0])
```

```{code-cell} ipython3
# Encode the second sequence, adding the BOS and EOS tokens at the head and tail respectively; the returned sequence is of type numpy.ndarray
tokenizer.encode_locseq(locseqs[1], add_bos=True, add_eos=True, return_as="np")
```

```{code-cell} ipython3
# Encode the second sequence, without BOS, with EOS, returned as torch.LongTensor
tokenizer.encode_locseq(locseqs[1], add_bos=False, add_eos=True, return_as="pt")
```

As we can see, the `Tokenizer` supports three return types: `List[int]`, `numpy.ndarray`, and `torch.LongTensor`, and supports optionally adding the `[BOS]` or `[EOS]` tokens.

+++

## Trajectory sequences

A location sequence is already a sequence of locations, whereas a trajectory sequence's raw data is a set of trajectory points; so for a trajectory sequence to also become a `List[int]`, the grid system `GridSystem` must be brought in. A grid system converts lng/lat points into grid ids to represent locations, so both location sequences and trajectory sequences can be expressed as location sequences and then converted by the `Tokenizer` into model inputs, i.e. `List[int]`.

```{note}

Then for all trajectory data, could I just define the grid system up front and convert everything into location sequences—in other words, convert the `TrajectoryDataset` into a `LocSeqDataset` with the grid system `GridSystem` in advance?

This works in some scenarios, but some scenarios need to perturb the raw trajectory data as training proceeds, i.e. to operate directly on the raw lng/lat values; if the conversion is done in advance, that perturbation step becomes hard. Therefore `TrajDL` designed a dedicated `Tokenizer` for trajectory data: training reads the raw trajectory data, the raw trajectory data can be operated on at any time, and only then does the `Tokenizer` convert the trajectory data into `List[int]`.
```

For trajectory data we use a grid system to convert its lng/lat values into locations. First, let's load a few trajectories.

```{code-cell} ipython3
from trajdl import CoordinateSystem, Trajectory
from trajdl.tokenizers import T2VECTokenizer

from trajdl.datasets.open_source.conf import PortoDataset
```

```{code-cell} ipython3
# Load the Porto dataset and take out the trajectory column
polylines = PortoDataset().load().head()[["POLYLINE"]]
print(polylines)
```

```{code-cell} ipython3
# Convert the polylines into `Trajectory`
trajs = [
    Trajectory.from_numpy(polyline.to_numpy(), CoordinateSystem.Wgs84, entity_id=str(idx))
    for idx, polyline in enumerate(polylines["POLYLINE"])
]
```

```{code-cell} ipython3
trajs[:2]
```

So far `TrajDL` provides the `T2VECTokenizer`. In **T2VEC**, the author used raw coordinates (the WGS84 coordinate system) to define a region, and only coordinates inside this region are used in the experiments; but when converting coordinates into locations, all lng/lat values were converted into the Web Mercator coordinate system. Therefore the `T2VECTokenizer` wrapped by `TrajDL` requires the user to specify both at construction: a `Boundary` based on the WGS84 coordinate system, and a `GridSystem` based on the Web Mercator coordinate system.

```{code-cell} ipython3
import polars as pl

# Get the min and max lng/lat values
lng = polylines.explode("POLYLINE").select(pl.col("POLYLINE").arr.first())
min_lng, max_lng = lng.min().item(), lng.max().item()

lat = polylines.explode("POLYLINE").select(pl.col("POLYLINE").arr.last())
min_lat, max_lat = lat.min().item(), lat.max().item()
print(min_lng, max_lng, min_lat, max_lat)
```

```{code-cell} ipython3
from trajdl import wgs84, RectangleBoundary, SimpleGridSystem

# Build the Boundary from the min and max lng/lat values
wgs_boundary = RectangleBoundary(
    min_point=wgs84(min_lng, min_lat),
    max_point=wgs84(max_lng, max_lat),
)

# Convert the Boundary into the Web Mercator coordinate system before building the grid system, so the grid partitioning happens in the Web Mercator coordinate system
grid = SimpleGridSystem(boundary=wgs_boundary.to_web_mercator(), step_x=100.0, step_y=100.0)

# The reason the raw-coordinate-system Boundary is also passed in is that the T2VEC algorithm still wants the raw coordinate system to bound the data's usage range
tokenizer = T2VECTokenizer.fit(
    web_grid=grid,
    gps_boundary=wgs_boundary,
    splits=[trajs],
    max_vocab_size=10000,
    min_freq=1,
)

# Print the number of grids and the size of the tokenizer's vocab
print(len(grid), len(tokenizer))
```

As we can see, the grid system contains 7680 cells and the tokenizer's vocabulary size is 136; the latter's 136 also includes the **SPECIAL TOKENS** such as `[BOS]`, `[EOS]`, etc.

```{code-cell} ipython3
print(trajs[0])

# Encode the first trajectory
tokenizer.encode_traj(trajs[0])
```

For the `T2VECTokenizer`, if two consecutive lng/lat coordinates belong to the same grid, only 1 of the grid ids converted from them is kept; hence an encoded `T2VECTokenizer` sequence never contains two identical consecutive locations, and its length is therefore less than or equal to the length of the original trajectory sequence.

+++

```{tip}

This section introduced the `Tokenizer`, which encodes **location sequences** or **trajectory sequences** into `List[int]` as model input samples. Like the `LocSeqTokenizer`, its implementation also sorts **locations** by their occurrence frequency in descending order, thereby supporting loss functions such as `SampledSoftmax`. In addition, the `Tokenizer` manages the **SPECIAL TOKENS**, so users need not manage these special tokens by hand.

```

```{code-cell} ipython3

```
