# Algorithms

The algorithms currently supported by `TrajDL` are listed below, and this chapter introduces the principles of each algorithm. The Progress column reflects the reproduction status recorded in `docs/supplementary/benchmarking.md`: algorithms whose reproduction against the authors' reference implementation is complete are marked Released; TrajCL is marked Released (corrected implementation) because an audit found a bug in the authors' baseline that artificially inflated its reported numbers and TrajDL ships a corrected version (see the TrajCL section there); UniTraj's reproduction scope is pre-training because the authors released pre-training code only (see the UniTraJ section there); algorithms without benchmark evidence keep the most conservative existing wording in the table, Ongoing.

| Model  | Paper | Source Code | Progress |
|------- |-------|-------------|----------|
| TULER  | [Identifying Human Mobility via Trajectory Embeddings](https://www.ijcai.org/proceedings/2017/0234.pdf) | [gcooq/TUL](https://github.com/gcooq/TUL) | Released |
| t2vec  | Deep representation learning for trajectory similarity computation (ICDE 2018, the original paper PDF link is no longer valid) | [boathit/t2vec](https://github.com/boathit/t2vec) | Released |
| GMVSAE | Online anomalous trajectory detection with deep generative sequence modeling (ICDE 2020, the original paper PDF link is no longer valid) | [liuyiding1993/ICDE2020_GMVSAE](https://github.com/liuyiding1993/ICDE2020_GMVSAE) | Released |
| BLUE   | *Blurred Encoding for Trajectory Representation Learning* (KDD 2025) | — | Released |
| CTLE   | *Pre-training Context and Time Aware Location Embeddings from Spatial-Temporal Trajectories for User Next Location Prediction* (AAAI 2021) | — | Released |
| DeepMove | *DeepMove: Predicting Human Mobility with Attentional Recurrent Networks* (WWW 2018) | — | Released |
| STLSTM | — | — | Released |
| TALE   | *Pre-Training Time-Aware Location Embeddings from Spatial-Temporal Trajectories* (TKDE 2021) | [Logan-Lin/TALE](https://github.com/Logan-Lin/TALE) | Released |
| TrajCL | [Contrastive Trajectory Similarity Learning with Dual-Feature Attention](https://arxiv.org/abs/2210.05155) | — | Released (corrected implementation) |
| TrajMamba | *TrajMamba: An Efficient and Semantic-rich Vehicle Trajectory Pre-training Model* (NeurIPS 2025) | — | Released |
| TransferTraj | *TransferTraj: A Vehicle Trajectory Learning Model for Region and Task Transferability* ([arXiv:2505.12672](https://arxiv.org/abs/2505.12672)) | — | Released |
| TrjSR  | [*On Accurate Computation of Trajectory Similarity via Single Image Super-Resolution*](https://ieeexplore.ieee.org/document/9533802) (IJCNN'21) | — | Released |
| UniTE  | *UniTE: A Survey and Unified Pipeline for Pre-training Spatiotemporal Trajectory Embeddings* (TKDE 2025) | — | Ongoing, see the [evaluation chapter](../evaluation/index.md) |
| UniTraj | *UniTraj: Learning a Universal Trajectory Foundation Model from Billion-Scale Worldwide Traces* (NeurIPS 2025) | — | Released (pre-training scope) |

```{toctree}
:maxdepth: 1

tuler
t2vec
gmvsae
blue
ctle
deepmove
stlstm
tale
trajcl
trajmamba
transfertraj
trjsr
unitraj

```
