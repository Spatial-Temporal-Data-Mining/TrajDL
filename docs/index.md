---
jupytext:
  formats: md:myst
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

# TrajDL - A Deep Learning Toolkit for Trajectory Sequences

```{attention}

Before the 1.0.0 release, this documentation is subject to change.

```

+++

`TrajDL` implements multiple SOTA deep learning models from the trajectory data mining field, giving researchers and engineers an easy-to-use, efficient, and reliable development tool for rapidly running experiments and application development.

Built on Arrow, PyTorch, and Lightning
: `TrajDL` builds its data layer on `Arrow`, its models on `PyTorch`, and its training and validation flows on `Lightning`, fully combining the strengths of each framework.

Efficient tools
: `TrajDL` provides efficient tools such as `Dataset`, `Tokenizer`, and `GridSystem`. Zero-copy support significantly reduces data processing time and memory use. The efficient `Tokenizer` and `GridSystem` can convert data at any time, with no pre-processing required.

Extensibility
: `TrajDL` is highly modular and does not constrain user code — users can extract exactly the tools they need from `TrajDL`, whenever they need them. `TrajDL` also interoperates with `Polars`, `Pandas`, and `PyArrow`, so data processed with common scientific-computing tools imports easily into `TrajDL`'s data system. `TrajDL` also supports both APIs and configuration files for experiments and development, improving the user experience.

Reproduction scripts for SOTA models
: `TrajDL` provides reproduction scripts for SOTA models, so users can reproduce the experimental results reported in the papers; in some scenarios `TrajDL` outperforms the results reported in the original papers.

---

+++

::::{grid} 3

:::{grid-item-card} {octicon}`rocket;1.5em;sd-mr-1` Efficient data management
:link: data/index
:link-type: doc

`TrajDL` provides management tools for **public datasets**, so users can easily download public datasets to run their own experiments, and the built-in caching markedly speeds up experiments.

At the same time, `TrajDL` offers **efficient data management** tools built on `Arrow`, helping users manage sequence data at different granularities; its **excellent extensibility** lets users directly import data processed by `Polars`, `Pandas`, and `PyArrow`, and training does not duplicate data across worker processes, **saving memory significantly**.

+++

[Learn more »](data/index)
:::

:::{grid-item-card} {octicon}`tools;1.5em;sd-mr-1` Easy-to-use tokenizers and grid system
:link: tools/index
:link-type: doc

`TrajDL` provides the efficient `Tokenizer` and the grid system `GridSystem`. The `Tokenizer` quickly completes **vocabulary construction**, **special-token management**, and **fast position mapping**. The `GridSystem` can partition a region into grids and convert latitude/longitude into position IDs. Both the `Tokenizer` and the `GridSystem` come in **multiple types** to choose from.

+++

[Learn more »](tools/index)
:::

:::{grid-item-card} {octicon}`graph;1.5em;sd-mr-1` Efficient and simple training/validation pipeline
:link: training/index
:link-type: doc

Built on `Lightning`, `TrajDL` lets users **quickly run** deep learning experiments on trajectory sequence data, and users can **choose freely** between `Lightning Trainer` and `Lightning Fabric`, controlling model training and evaluation through APIs. `LightningCLI` lets training and validation start straight from a configuration file. With the packaged `DataModule`s and SOTA models provided by `TrajDL`, **a few lines of code** are enough to get an experiment running.

+++

[Learn more »](training/index)
:::

::::

+++

```{toctree}
:caption: 🚀 Quick Start
:hidden: true
:maxdepth: 2
:name: Quick Start

getting_started/installation
getting_started/quick_start
```

```{toctree}
:caption: 📚 Tutorials
:hidden: true
:maxdepth: 2
:name: Tutorials

data/index
tools/index
training/index
evaluation/index
evaluation/rank_metrics
evaluation/classification_metrics
evaluation/metric_semantic_algebra
advanced/index
```

```{toctree}
:caption: 📜 Algorithms
:hidden: true
:maxdepth: 2
:name: Algorithms

available_algorithms/index
examples/index
```

```{toctree}
:caption: 📔 Supplementary
:hidden: true
:maxdepth: 2
:name: Supplementary

supplementary/benchmarking
supplementary/changelog
supplementary/references
```

```{toctree}
:caption: 📏 API Docs
:hidden: true
:maxdepth: 2
:name: API Docs

api/trajdl/trajdl
```
