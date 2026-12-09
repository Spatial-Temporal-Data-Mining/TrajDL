# Installation

## Environment Setup

The current version of `TrajDL` **only supports Linux (x86_64)**; other operating systems are not yet supported.

`TrajDL` supports `Python 3.10, 3.11, 3.12`.

The `cpu`/`cu118`/`cu124` extras install `PyTorch` for the matching hardware, and each extra pins `torch==2.6.0` exactly (`cu118`/`cu124` correspond to CUDA 11.8/12.4 respectively). If you skip the extras and install `PyTorch` yourself, the version must match `torch==2.6.0`; whether to use the CPU or GPU build is up to you. You can install `PyTorch` from the [PyTorch Installation Guide](https://pytorch.org/get-started/locally/).

## Installation Methods

General users can simply install with `pip`.

```bash
pip install trajdl
```

```{note}

The public release state has three faces: `0.1.0` is the public stable release on PyPI, and `pip install trajdl` installs that version; `0.2.0a1` is published on PyPI beside it as a preview pre-release, installable only by exact pin (`pip install trajdl==0.2.0a1` — pip does not resolve pre-releases unless the pin asks for one); and the `0.2.0` GA is still unreleased — this repository's current source is exactly the `0.2.0a1` lineage, so to install anything past the published preview, follow the "Local Build of This Repository's Development Version" section of the README to build and install locally. `0.2.0` dataset downloads go through the HuggingFace / ModelScope dual hubs (hub-only distribution); install the `hf` or `ms` extra as needed (e.g. `pip install 'trajdl[hf]'`).

```

## Verifying the Checkout

Anyone who cloned the repository can re-run its contract gates on their own machine with `bash verify.sh` from the repository root; the README's Reproducibility section lists the gates it executes and how to read the summary.
