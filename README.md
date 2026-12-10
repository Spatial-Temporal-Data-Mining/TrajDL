<div align="center">
  <img src="./docs/_static/images/wide-logo.svg" width=300>
  <h3><b> A python toolkit for Trajectory Deep Learning. </b></h3>
</div>

---

<div align="center">

[![License](https://img.shields.io/badge/License-Apache_License_2.0-purple)](./LICENSE)
[![Docs](https://img.shields.io/badge/Docs-TrajDL-blue)](https://trajdl.readthedocs.io/en/latest/)
[![Python](https://img.shields.io/badge/Python-3.10--3.12-green)](https://www.python.org/)
[![PyTorch](https://img.shields.io/badge/Pytorch-2.6.0-green)](https://pytorch.org/)
[![Lightning](https://img.shields.io/badge/Lightning-2.3.3+-green)](https://lightning.ai/docs/pytorch/stable/)


</div>

`TrajDL` implements multiple SOTA deep learning models from the trajectory data mining field, giving researchers and engineers an easy-to-use, efficient, and reliable development tool for rapidly running experiments and application development. `TrajDL` has several key features:

- **Built on Arrow, PyTorch, and Lightning**

  `TrajDL` builds its data layer on `Arrow`, its models on `PyTorch`, and its training and validation flows on `Lightning`, fully combining the strengths of each framework.

- **Efficient tools**

  `TrajDL` provides efficient tools such as `Dataset`, `Tokenizer`, and `GridSystem`. Zero-copy support significantly reduces data processing time and memory use. The efficient `Tokenizer` and `GridSystem` can convert data at any time, with no pre-processing required.

- **Extensibility**

  `TrajDL` is highly modular and does not constrain user code — users can extract exactly the tools they need from `TrajDL`, whenever they need them. `TrajDL` also interoperates with `Polars`, `Pandas`, and `PyArrow`, so data processed with common scientific-computing tools imports easily into `TrajDL`'s data system. `TrajDL` also supports both APIs and configuration files for experiments and development, improving the user experience.

- **Reproduction scripts for SOTA models**

  `TrajDL` provides reproduction scripts for SOTA models, so users can reproduce the experimental results reported in the papers; in some scenarios `TrajDL` outperforms the results reported in the original papers.


# Documentation 📕

The Simplified Chinese documentation is available at: [Simplified Chinese documentation](https://trajdl.readthedocs.io/en/latest/)

# Benchmark 🚀

The [`scripts/benchmark`](scripts/benchmark) directory stores the benchmark reproduction scripts `TrajDL` provides, reproducing the experiments of each paper with `TrajDL`.

# License
This project is licensed under **Apache License 2.0**; see [LICENSE](LICENSE). Redistributed third-party source files are attributed in [NOTICE](NOTICE) per Apache-2.0 §4(d) (full license texts in [THIRD-PARTY-LICENSES](THIRD-PARTY-LICENSES)); byte-level overlap with upstream sources is guarded by a versioned copy-detection gate (baseline scan) maintained in the contributor layer of the source repository.

# Building a Local Environment

Installation takes one of two routes: install a **PyPI public release** (for general users), or build and install **this repository's development version** locally. The release state: `0.2.0` is the public stable release on PyPI — plain `pip install trajdl` / `uv add trajdl` resolves to it; the previous stable `0.1.0` and the `0.2.0` line's preview pre-release `0.2.0a1` remain on PyPI for exact-pin installs (`pip install trajdl==0.1.0`, `pip install trajdl==0.2.0a1` — pip does not resolve pre-releases unless the pin asks for one).

Two boundaries of the published packages are worth knowing up front: the published wheels are built for linux x86_64 on CPython 3.10–3.12 only (other platforms go through the sdist or a local build), and the `trajdl[mamba]` extra pulls `mamba-ssm` / `causal-conv1d` from PyPI sdists — neither ships prebuilt wheels for any platform, so installing that extra needs a local CUDA toolchain (`nvcc`) with a compatible torch already present. A scope note for people running the repository's own test suite: the bitwise gold-sample tests pin AVX512F-class CPU behavior and may fail on other hardware — that is the tests' declared scope, not a packaging defect; they live in the `slow` tier (`pytest -m slow`) and never run on the default test face. `torch` must be installed from the official PyTorch index for your hardware (`.../whl/cpu` for CPU, `.../whl/cu124` for CUDA 12.4); `pyg_lib` and `torch_spline_conv` are installed from the official PyG wheel page, and the suffix must match the installed torch variant (`+cpu` for the CPU build, `+cu124` for the GPU build). `torch_geometric` and the three PyG wheel packages are **only needed by TrajCL's node2vec pre-training script** (`scripts/benchmark/trajcl/scripts/train_node2vec.py`, driven by `scripts/benchmark/trajcl/pretrain.sh`, plus its embedding consumer `scripts/benchmark/common/scripts/trajcl_samples.py`); the TrajDL core library does not depend on them.

## Installing the PyPI Public Release

Choose one of the two paths according to your hardware; the full CPU and GPU paths are below and **must not be mixed**: the PyTorch index variant (`.../whl/cpu` vs `.../whl/cu124`) must match your hardware, and if you also add the optional PyG stack at the end of this section, its wheel-page suffix must match the installed torch variant (CPU corresponds to `torch-2.6.0+cpu.html`, CUDA 12.4 to `torch-2.6.0+cu124.html`).

Within each path, **install torch before `trajdl`** and keep that order. `trajdl` depends on `lightning[extra]`, which requires `torch>=2.1,<4.0`; if torch is not installed yet, the resolver satisfies that requirement from PyPI — pulling the latest torch (a ~555 MB CUDA build on linux x86_64) as an intermediate that the next command immediately discards. Installing torch first satisfies the requirement directly and skips the wasted download.

**CPU path (uv)**

```bash
uv venv --python 3.12 .venv
uv init                       # skip if a pyproject.toml already exists
uv add torch==2.6.0 --index https://download.pytorch.org/whl/cpu --index-strategy unsafe-best-match
uv add trajdl                 # PyPI public release (0.2.0 stable)
```

`--index-strategy unsafe-best-match` must not be dropped from the torch line and must be carried by every subsequent command that resolves (verified hands-on on uv 0.11): the official PyTorch index also mirrors some ancient versions of common dependencies (e.g. `requests==2.28.1`), and uv's default first-index strategy would pin same-named packages to the PyTorch index, leaving `trajdl`'s dependencies (e.g. `requests>=2.31`) unsatisfiable and failing resolution outright; this strategy lets candidate versions from all indexes take part in resolution. `uv add` does **not** persist this strategy into pyproject.toml, so every subsequent command that resolves must carry it.

**CPU path (pip equivalent commands)**

```bash
pip install torch==2.6.0 --index-url https://download.pytorch.org/whl/cpu
pip install trajdl
```

**GPU path (CUDA 12.4, uv)**

```bash
uv venv --python 3.12 .venv
uv init                       # skip if a pyproject.toml already exists
uv add torch==2.6.0 --index https://download.pytorch.org/whl/cu124 --index-strategy unsafe-best-match
uv add trajdl                 # PyPI public release (0.2.0 stable)
```

The `--index-strategy unsafe-best-match` requirement is the same as explained for the CPU path.

**GPU path (CUDA 12.4, pip equivalent commands)**

```bash
pip install torch==2.6.0 --index-url https://download.pytorch.org/whl/cu124
pip install trajdl
```

**Optional: PyG stack (TrajCL reproduction only)**

Everything above is the complete install for the quick start and 13 of the 14 algorithms. Only TrajCL's node2vec pre-training step (`scripts/benchmark/trajcl/scripts/train_node2vec.py`, with its embedding consumer `scripts/benchmark/common/scripts/trajcl_samples.py`) additionally needs `torch_geometric`, `pyg_lib` and `torch_spline_conv`; the core library never imports them. Add them to the same environment only if you are reproducing TrajCL:

```bash
# uv, in a CPU venv (for a cu124 venv: swap +pt26cpu → +pt26cu124 and +cpu.html → +cu124.html)
uv add torch_geometric --index-strategy unsafe-best-match
uv add pyg_lib==0.5.0+pt26cpu torch_spline_conv==1.2.2+pt26cpu -f https://data.pyg.org/whl/torch-2.6.0+cpu.html --index-strategy unsafe-best-match
uv lock -f https://data.pyg.org/whl/torch-2.6.0+cpu.html --index-strategy unsafe-best-match
```

```bash
# pip equivalent (for a cu124 torch: use .../torch-2.6.0+cu124.html)
pip install torch_geometric
pip install pyg_lib torch_spline_conv -f https://data.pyg.org/whl/torch-2.6.0+cpu.html
```

Two uv details specific to this optional stack, both verified hands-on on uv 0.11:

- Pin `pyg_lib`/`torch_spline_conv` to the `+pt26cpu` local versions: only source distributions exist for them on PyPI, and building from source fails because the torch build dependency is not declared, so if the resolver selects the source distribution, the build will fail; pinning the local versions guarantees that only prebuilt wheels are taken from the wheel page.
- The final `uv lock -f ...` line: the `-f` (find-links) wheel page is **not** recorded into pyproject.toml by `uv add`, so when re-running `uv lock` on its own to verify resolution you must pass the same wheel page again; otherwise `pyg_lib` is reported as "package not found".

The full TrajCL reproduction flow, including the complete PyG wheel list, is documented in [`scripts/benchmark/trajcl/README.md`](scripts/benchmark/trajcl/README.md).

## Local Build of This Repository's Development Version

This repository's development version sits on top of the published `0.2.0` stable release and continues toward `0.3.0`; build the wheel locally and install it when you need the repository source rather than a published wheel — contributions, or a platform without a published wheel (the build includes a Rust extension and therefore requires the Rust toolchain):

```bash
uv venv --python 3.12 .venv   # create the virtual environment first (any of 3.10-3.12 works), otherwise uv pip install fails with "No virtual environment found"
uv build --wheel              # artifacts are written to dist/, the filenames carry the actual version and platform ABI tags
uv pip install dist/*.whl     # install via the wildcard to avoid hard-coding the version and tags
```

## Optional Acceleration (Mainland China Networks)

The following mirrors only accelerate downloads within mainland China networks and are optional. The mirrors are not part of this project's supply chain: dependency resolution and versions follow the declarations in `pyproject.toml` and `uv.lock` (locked against the PyPI and PyTorch official indexes) — the official indexes are always the sole upstream basis, and the mirrors only change the download channel, never the version basis. When installing through the mirror indexes, the PyG wheel page suffix must likewise match the chosen torch variant. Rewrite the corresponding commands above as (the example uses CUDA 12.4, so the PyG page is `+cu124.html`):

```bash
uv add --default-index https://mirrors.aliyun.com/pypi/simple trajdl
uv add "torch==2.6.0+cu124" -f https://mirrors.aliyun.com/pytorch-wheels/cu124
uv add torch_geometric -f https://mirrors.aliyun.com/pytorch-wheels/cu124
uv add pyg_lib==0.5.0+pt26cu124 torch_spline_conv==1.2.2+pt26cu124 -f https://mirrors.aliyun.com/pytorch-wheels/cu124 -f https://data.pyg.org/whl/torch-2.6.0+cu124.html
uv lock -f https://mirrors.aliyun.com/pytorch-wheels/cu124 -f https://data.pyg.org/whl/torch-2.6.0+cu124.html
```

Three differences from the official-path commands (verified on uv 0.11): `--default-index` has already rewritten the sole index to the Aliyun PyPI mirror, so there is no dual-index shadowing and `--index-strategy` is no longer needed; Aliyun's pytorch-wheels is a flat wheel page rather than a PEP 503 index, so `--index` would 404 — you must use `-f` and pin the `+cu124` local version (to keep resolution from falling onto the same-named package on PyPI, which cannot be built); neither `-f` wheel page is written into pyproject.toml, so a final standalone `uv lock` check must pass them again verbatim.

# Reproducibility — One-Click Verification ✅

Don't want to take the project's word for its quality gates? `verify.sh` in the repository root lets anyone re-run them on their own machine:

```bash
bash verify.sh
```

The script needs a working environment for this repository (see **Building a Local Environment** above — it discovers `$VIRTUAL_ENV`, then a `.venv`/`venv` directory in the repository root, and refuses to run on a bare system interpreter). It then executes the repository's contract gates in sequence — an orchestration layer over the existing gate scripts that adds no checks of its own:

| Gate | What it checks |
| ---- | -------------- |
| `compliance` | the compliance pytest gates, shipped and contributor-zone directories together — the machine-checked contract suite (public-language, license, ratchet and registry gates) |
| `matrix` | the full machine compliance matrix: thousands of decision points per algorithm and rule dimension, tallied `PASS/FAIL/WARN/SKIP/NA/ERR`; the binding rule is FAIL = 0 and ERR = 0, and the run prints the authoritative counts itself (they currently stand at zero of both) |
| `ast-lock` | the AST semantic lock over the comment/docstring-normalized code face |
| `verbatim` | the versioned copy-detection license gate mentioned under **License**; on a plain clone the upstream baseline snapshots are absent, and the gate reports its own documented degrade-to-green SKIP instead of pretending to have checked |
| `rust` | the Rust unit and integration tests (`cargo test`; reported SKIP when the Rust toolchain is not installed) |
| `ruff` | the pinned ruff lint — advisory surface only: the current tip carries a small registered set of pre-existing findings, printed verbatim so you can compare; ruff never decides the overall verdict here |

The run closes with a summary table (`PASS`/`FAIL`/`SKIP` per gate, each SKIP carrying its reason) and a single exit code: non-zero if and only if a substantive gate failed. Expect a few minutes for the Python gates; the Rust gate additionally needs a cargo build and is slower on a cold cache. The full functional test suite is deliberately out of scope for this entry point — it belongs to the development workflow.

A single gate can be run on its own, e.g. `VERIFY_ONLY=matrix bash verify.sh` (valid names: the six gate rows above, comma-separated lists allowed). To pin the interpreter explicitly, set `VERIFY_PY=/path/to/python`.
