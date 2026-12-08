# Data

`TrajDL` provides a set of tools for representing location sequences and trajectory sequences, helping users get experiments and application development up and running quickly.

Simply put, `TrajDL` offers data at two granularities: **single sequences** and **multiple sequences**. The former covers **location sequences** and **trajectory sequences**; the latter covers **location-sequence datasets** and **trajectory-sequence datasets**.

In addition, `TrajDL` ships with public dataset management tools, so users can quickly download public datasets and start experiments.

The core purpose of this whole family of data-management tools in `TrajDL` is to **speed up the entire experiment**: from data preprocessing to model training and validation, efficient data management makes the whole machine-learning pipeline faster.

![Sequence And Dataset](../_static/images/sequence_and_dataset.svg)

```{toctree}
:maxdepth: 1

sequence_and_dataset
open_source_dataset
data_manipulation


```
