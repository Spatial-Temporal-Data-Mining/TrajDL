# Hands-On Examples

This chapter walks through hands-on practice with each algorithm based on `TrajDL`: every algorithm marked as released in [Available Algorithms](../available_algorithms/index.md) has an executable example page here. The pages are grouped by the common tasks of the trajectory domain:

* **User-Trajectory Linking**: [Quick Start](../getting_started/quick_start.md) (`BLUE`) and [TULER](tuler_example.md);
* **Trajectory Representation Learning**: [T2VEC](t2vec_example.md), [GM-VSAE](gmvsae_example.md), [TrajCL](trajcl_example.md), [UniTraj](unitraj_example.md), [TrajMamba](trajmamba_example.md) and [TransferTraj](transfertraj_example.md);
* **Trajectory Sequence Anomaly Detection**: [HST-LSTM](stlstm_example.md);
* **Next Location Prediction**: [CTLE](ctle_example.md), [DeepMove](deepmove_example.md) and [TALE](tale_example.md);
* **Trajectory Similarity Computation**: [TrjSR](trjsr_example.md).

Every code cell of these pages runs end to end during the documentation build, so the outputs shown were really produced by the code they display; each page states the reduced data scale it runs at, and points to its `scripts/benchmark` entry for the full paper-reproduction protocol.

```{toctree}
:maxdepth: 1

t2vec_example
gmvsae_example
stlstm_example
ctle_example
tuler_example
deepmove_example
tale_example
trajcl_example
trjsr_example
unitraj_example
trajmamba_example
transfertraj_example

```
