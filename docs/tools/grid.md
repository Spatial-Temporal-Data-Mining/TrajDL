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

# Grid System

```{attention}

Before the 1.0.0 release, the content of this document may still change.

```

In spatiotemporal data-mining tasks, partitioning the geographic space is an important step: it helps us split a complex geographic area into smaller, easier-to-manage pieces.

When partitioning geographic space, some approaches are commonly used:
- Regular partitioning: split a city into blocks (polygons) of the same (or similar) size
- Cluster similar blocks together based on the characteristics of neighboring areas
- Use a Graph to represent relations such as transport and social relations

In the data-preprocessing part of a typical machine-learning task, once we have a trajectory point sequence we use a grid system to convert the trajectory points into grid ids. There are several reasons:
1. Trajectory point coordinates are continuous numbers with granularity that is too fine; placed into space they are extremely sparse. A change in the coordinates' digits beyond the 7th decimal place barely moves the location in space, so such points can be placed into 1 grid to mitigate the problems caused by data sparsity.
2. Machine-learning tasks need statistical features built from locations; statistics only become meaningful after abstracting to the grid granularity and collecting many points, since statistics over a single lng/lat point are nearly meaningless due to sparsity.
3. In deep-learning tasks, most algorithms represent locations through an `EmbeddingLayer` rather than representing the lng/lat points themselves.

`TrajDL` provides a grid module that can partition a region into multiple grids and convert lng/lat coordinates into grid ids.

Two core concepts in `TrajDL` relate to the grid system: `Boundary` and `GridSystem`. The former represents the boundary of a region and can tell whether one or more `Point`s lie inside the region; the latter is a grid-system tool that partitions a region into grids and converts `Point`s into `Location`s.

+++

# Coordinate

A Coordinate represents a coordinate point. `TrajDL` supports two kinds, `Coordinate.Wgs84` and `Coordinate.WebMercator`; coordinates can be created with the code below.

```{code-cell} ipython3
from trajdl import Coordinate

coord = Coordinate.Wgs84(lng=121.234522, lat=34.124342)
coord
```

```{code-cell} ipython3
web_coord = Coordinate.WebMercator(x=0.234234, y=0.23423)
web_coord
```

```{code-cell} ipython3
# The two can be converted into each other via to_web_mercator and to_wgs84; note that these two methods create new Coordinates
coord.to_web_mercator(), web_coord.to_wgs84()
```

But creating coordinates this way is cumbersome, so `TrajDL` provides the `wgs84` function for quick creation.

```{code-cell} ipython3
from trajdl import wgs84

wgs84(121.234522, 34.124342)
```

## Boundary

```{code-cell} ipython3
from trajdl import RectangleBoundary

boundary = RectangleBoundary(min_point=wgs84(0, 0), max_point=wgs84(10, 10))
print(boundary)
```

This `Boundary` is a rectangle-like boundary: specifying the minimum and maximum x and y values determines a rectangular extent.

```{note}

It is "rectangle-like" rather than a rectangle because, if `x` is longitude and `y` is latitude, this rectangle is actually a small patch of the Earth's spherical surface, whose edges are arcs, not straight lines.

```

With such a `Boundary`, we can test whether an arbitrary `(x, y)` lies inside the region.

```{code-cell} ipython3
boundary.in_boundary(wgs84(0, 0))
```

```{code-cell} ipython3
boundary.in_boundary(wgs84(0, 10))
```

```{code-cell} ipython3
import numpy as np
from trajdl import CoordinateSystem, Trajectory

rng = np.random.default_rng(seed=42)

# Here the first dimension of the np.ndarray is x and the second dimension is y
coords = rng.uniform(low=-5, high=15, size=(100, 2))
traj = Trajectory.from_numpy(coords, CoordinateSystem.Wgs84)
boundary.in_boundary_seq(traj)[:5]
```

```{code-cell} ipython3
boundary.to_list()
```

```{code-cell} ipython3
RectangleBoundary.from_list([0.0, 0.0, 10.0, 10.0])
```

`Boundary` also provides `to_web_mercator` and `to_wgs84` methods similar to `Coordinate`'s for quick conversion; these two methods quickly create a new `Boundary`.

```{code-cell} ipython3
boundary.to_web_mercator()
```

```{code-cell} ipython3
boundary.to_wgs84()
```

## GridSystem

With a `Boundary` in hand, `TrajDL` can build a grid system on top of it; below is a `SimpleGridSystem` example.

```{code-cell} ipython3
from trajdl import RectangleBoundary, SimpleGridSystem

boundary = RectangleBoundary(min_point=wgs84(0, 0), max_point=wgs84(10, 10))
grid = SimpleGridSystem(boundary=boundary, step_x=100.0, step_y=100.0)
print(grid)
```

This `SimpleGridSystem` takes a `RectangleBoundary` as its boundary and partitions the region using `step_x` and `step_y` as the step sizes in the two directions.

```{code-cell} ipython3
len(grid)
```

As we can see, the grid system above contains only 1 grid, because the step sizes are too large.

```{code-cell} ipython3
grid = SimpleGridSystem(boundary=boundary, step_x=1.0, step_y=1.0)
print(len(grid))
print(grid.num_x_grids)
print(grid.num_y_grids)
```

We can see that the new grid system above now has 10 × 10 grids. Let's now try locating a few coordinates.

```{code-cell} ipython3
grid.locate_in_grid(wgs84(0.1, 0.1))
```

```{code-cell} ipython3
grid.locate_in_grid(wgs84(1, 1))
```

```{code-cell} ipython3
grid.locate_in_grid(wgs84(10, 10))
```

Note that locating the maximum corner `(10, 10)` does not raise: because the region is right-open at its maximum edge (see the rule below), a point exactly on that edge resolves to the virtual cell just past the last grid and yields an id just past the last cell id. When it matters whether a point lies **inside** the region, `in_boundary` (shown below) is the membership filter to use.

````{attention}

Both `Boundary` and `GridSystem` follow the left-closed / right-open rule: a **point** belongs to a `Boundary` or to a grid only if it satisfies the following.

```{math}
min_x \leq x \lt max_x \\

min_y \leq y \lt max_y 
```

````

```{code-cell} ipython3
grid.locate_in_grid(wgs84(9.9, 9.9))
```

```{code-cell} ipython3
# A grid system can also tell whether a point lies inside a region
grid.in_boundary(wgs84(9.9, 10))
```

Of course, the grid system also supports vectorized operations

```{code-cell} ipython3
coords = rng.uniform(low=-5, high=15, size=(10, 2))
traj = Trajectory.from_numpy(coords, CoordinateSystem.Wgs84)
grid.in_boundary_seq(traj)
```

```{tip}

This section introduced the `GridSystem`; in `TrajDL` the grid system mainly converts trajectory data into locations, which is very common in spatiotemporal data-mining tasks.

```

```{code-cell} ipython3

```
