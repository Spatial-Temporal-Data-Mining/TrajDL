# TransferTraj

[[NeurIPS'25] TransferTraj: A Vehicle Trajectory Learning Model for Region and Task Transferability](https://arxiv.org/pdf/2505.12672)


## Summary

Vehicle GPS trajectories underpin generative downstream tasks such as trajectory prediction, trajectory recovery, and origin–destination (OD) travel-time estimation. Training a dedicated model for each "region × task" combination is expensive both to train and to store, and data-sparse regions tend to underfit. The paper pursues an ideal in which the model is pre-trained once on one region and then transfers to other regions and other tasks **without retraining**. Existing approaches (representation learning that learns embeddings for trajectories) do not meet this goal, and the paper attributes the failure to two causes:

  1. **Region non-transferability**: geographic scales and the distributions of spatial context (POIs, road networks) differ across regions; spatial-feature standardization such as normalization or grid discretization produces inconsistent spatial scales when moving between regions, and driving-movement patterns (turning, accelerating, direction preferences) vary markedly with the context distribution, so patterns learned in one region do not carry directly to another;
  2. **Task non-transferability**: the input-output structures and the learned correlations differ substantially across tasks (trajectory prediction learns sequential point-to-point correlations, travel time estimation learns OD-pair-and-time correlations), so embedding-based methods still require a separately trained prediction module per task.

To this end, the authors propose **TransferTraj** — a vehicle trajectory learning model that is transferable along both the region-transfer and task-transfer axes. The paper's three contributions:

  1. **RTTE** (Region-Transferable Trajectory Encoder): each trajectory point is represented in four modalities — spatial, temporal, POI, and road-network — and two core modules are designed: **TRIE** (Trajectory Relative Information Extraction) models the relative spatial relation between trajectory points with learnable spatial-temporal rotation matrices (borrowing the rotation idea from RoFormer), and **SC-MoE** (Spatial Context Mixture-of-Experts) dynamically selects movement-pattern expert networks through a gating network based on the local spatial context;
  2. **A task-transferable input-output scheme**: the input-output structures of different generative tasks are unified into "mask modalities and trajectory points and restore them"; combined with the pre-training mechanism, this scheme lets the model handle multiple tasks zero-shot after a single pre-training run, with no retraining;
  3. Comprehensive SOTA gains on the Chengdu, Xi'an, and Porto real-world datasets under task-transfer, zero-shot region-transfer, and few-shot region-transfer settings: with pre-training only, it beats the strongest baselines by 20.18%, 17.87%, and 7.94% on average on the three tasks (the baselines compared are START, MM-STGED, and DOT); zero-shot and few-shot region transfer improve trajectory prediction by 83.70% and 33.68% respectively.


## Preliminaries

**Vehicle trajectories and problem definition**. A vehicle trajectory is a sequence of trajectory points $T = \langle p_1, p_2, \dots, p_n \rangle$, where each point $p_i = (lng_i, lat_i, t_i)$ consists of a longitude, a latitude, and a timestamp. A POI (point of interest) is denoted $l = (lng, lat, desc_l)$ and a road segment $r = (lng, lat, desc_r)$; the textual descriptions of both are encoded into fixed-dimension vectors by a pre-trained text embedding model. Region- and task-transferable trajectory learning aims to learn a model $f_\theta$ that, once pre-trained, produces the generative output required by each task on trajectory data from different regions without retraining the parameters $\theta$.

**The four-modality representation of a trajectory point**. RTTE represents the point $p_i$ as a quadruple of spatial, temporal, POI, and road-network modalities; the POI modality $P_i$ and the road-network modality $R_i$ are the distance-neighborhood sets centered at the trajectory point with radii $\varphi^{poi}_{dist}$ and $\varphi^{road}_{dist}$:

$$
p_i = \bigl((lng_i, lat_i),\; t_i,\; P_i,\; R_i\bigr), \qquad
P_i = \{\, l \mid \mathrm{dis}(l, p_i) \le \varphi^{poi}_{dist} \,\}, \qquad
R_i = \{\, r \mid \mathrm{dis}(r, p_i) \le \varphi^{road}_{dist} \,\}
$$ (transfertraj_point_def)

The spatial and temporal modalities are learned as embeddings inside the model; the POI and road-network modalities encode $desc_l$ and $desc_r$ with a pre-trained text embedding model and then mean-pool and linearly transform them, thereby carrying region-agnostic semantic information — the source of cross-region semantic transfer.


## The TransferTraj algorithm

The overall framework of TransferTraj is shown in [Figure 1](#transfertraj-arch): the learnable part is RTTE — first the Trajectory Modality Mixing layer fuses the four modalities of each point into one embedding, then $L$ stacked TRIE blocks and SC-MoE blocks extract trajectory features; the encoder output feeds the Trajectory Modality Predictor, which restores the masked modalities and trajectory points. The task-transferable input-output scheme decides what is masked on the input side and what is restored on the output side, mapping the different tasks onto the same mask-and-restore machinery.

```{figure} ../_static/images/transfertraj_architecture.jpg
:alt: The TransferTraj model framework
:align: center
:width: 660px
:name: transfertraj-arch

Figure 1. The TransferTraj framework: on the left, the four-modality representation of a trajectory point and its spatial context; in the middle, RTTE with the two stacked blocks TRIE (learnable spatial-temporal rotation matrices + attention) and SC-MoE; on the right, the Trajectory Modality Predictor (source: [the TransferTraj paper](https://arxiv.org/pdf/2505.12672))
```

### Trajectory Modality Mixing

The **spatial modality** uses neither normalization nor grid discretization: each point takes its coordinate difference relative to the trajectory's first point, which a linear layer turns into the embedding $e^s_i \in \mathbb{R}^d$:

$$
(x_i, y_i) = (lng_i - lng_1,\; lat_i - lat_1)
$$ (transfertraj_rel_coord)

The relative representation preserves the scale differences between regions and avoids the inconsistent spatial scales that normalization/gridization produce across regions. The **temporal modality** represents $t_i$ as a 4-dimensional vector (day of week, hour, minute, minutes relative to $t_1$), which passes through a learnable Fourier encoding layer and is projected to $e^t_i \in \mathbb{R}^d$. The **POI and road-network modalities**: the text embeddings of the POIs/road segments within the distance neighborhood are mean-pooled and linearly transformed into $e^p_i, e^r_i \in \mathbb{R}^d$.

The four modality embeddings are fed to a Transformer as a sequence of length 4, fused across modalities by mean pooling, yielding the mixed embedding $e_i \in \mathbb{R}^d$ of each trajectory point; the sequence $\langle e_1, \dots, e_n \rangle$ enters the $L$-layer stack (each layer = a TRIE block + an SC-MoE block).

### TRIE: relative spatial information extraction

TRIE must model both embedding-vector correlations and relative spatial information in the attention computation, and this modeling must generalize across regions. A learnable linear map first turns spatial coordinates into spatial representation vectors ($W^{\Phi} \in \mathbb{R}^{d/2 \times 2}$, $\|$ denoting vector concatenation):

$$
\Phi(x, y) = W^{\Phi} \bigl( x \,\|\, y \bigr)
$$ (transfertraj_phi)

A **learnable spatial-temporal rotation matrix** $R_{\Phi(x,y)} \in \mathbb{R}^{d \times d}$ is then introduced: it arranges $d/2$ $2\times 2$ rotation blocks along the diagonal, where the $k$-th block uses as its rotation angle the product of $\phi_k(x,y)$ (the $k$-th component of $\Phi$) and the frequency weight $\theta_k = 10000^{-2k/d}$:

$$
R_{\Phi(x,y)} =
\begin{pmatrix}
\cos \phi_1(x,y)\,\theta_1 & -\sin \phi_1(x,y)\,\theta_1 & \cdots & 0 & 0 \\
\sin \phi_1(x,y)\,\theta_1 & \cos \phi_1(x,y)\,\theta_1 & \cdots & 0 & 0 \\
\vdots & \vdots & \ddots & \vdots & \vdots \\
0 & 0 & \cdots & \cos \phi_{d/2}(x,y)\,\theta_{d/2} & -\sin \phi_{d/2}(x,y)\,\theta_{d/2} \\
0 & 0 & \cdots & \sin \phi_{d/2}(x,y)\,\theta_{d/2} & \cos \phi_{d/2}(x,y)\,\theta_{d/2}
\end{pmatrix}
$$ (transfertraj_rotmat)

The rotation matrix is applied to the attention queries and keys ($W^q, W^k, W^v \in \mathbb{R}^{d \times d}$ are the mapping matrices), yielding $h_i$:

$$
q_i = R_{\Phi(x_i,y_i)}\, W^q e_i, \qquad
k_j = R_{\Phi(x_j,y_j)}\, W^k e_j, \qquad
v_j = W^v e_j
$$ (transfertraj_qkv)

The relativity follows from the trigonometric identities of the rotation matrices: expanding $q_i \cdot k_j^{\top}$ (the paper's Appendix D gives the full derivation), the rotation matrices of the two points combine under the product into a rotation matrix that **depends only on the coordinate difference between the two points**:

$$
\begin{aligned}
q_i \cdot k_j^{\top}
&= \bigl(R_{\Phi(x_i,y_i)} W^q e_i\bigr)^{\top} \bigl(R_{\Phi(x_j,y_j)} W^k e_j\bigr) \\
&= e_i^{\top} W^{q\top}\, R^{\top}_{\Phi(x_i-x_j,\; y_i-y_j)}\, W^k e_j
\end{aligned}
$$ (transfertraj_relproof)

The attention score therefore does not memorize "absolute coordinates in some region" but natively sees the true relative distance/displacement $\Phi(x_i-x_j, y_i-y_j)$, so the model is not biased toward regions seen in training; moreover, the trigonometric functions are continuous and periodic, extrapolating to trajectories longer than those in training.

### SC-MoE: spatial-context mixture-of-experts

Different local contexts correspond to different movement patterns (highway / sparse-POI areas → high-speed straight driving; POI-dense, road-network-complex areas → stop-and-go). Global context distributions differ across regions, but **similar local contexts exist across regions** — on that basis SC-MoE uses $C$ independently parameterized expert networks (each a two-layer MLP) to take on the movement patterns of different contexts, with a gating network emitting $C$-dimensional weights; the SC-MoE output for point $i$:

$$
h'_i = \sum_{j=1}^{C} G_j(h_i + e_i)\; E_j(h_i + e_i)
$$ (transfertraj_moe)

where $h_i$ is the point embedding output by the TRIE layer, $e_i$ the modality-mixing embedding, $G(\cdot)$ the gating network, and $E_j(\cdot)$ the output of the $j$-th expert network. To keep one fixed set of experts from monopolizing all movement patterns — and to explore better expert combinations under different contexts — a noisy top-$K$ gating is applied before the softmax:

$$
\begin{aligned}
G(h_i + e_i) &= \mathrm{Softmax}\bigl(\mathrm{TopK}(H(h_i + e_i),\, k)\bigr) \\
H(h_i + e_i)_j &= \bigl((h_i + e_i) \cdot W_g\bigr)_j + \mathcal{N}(0, 1) \cdot \mathrm{Softplus}\bigl(((h_i + e_i) \cdot W_{noise})_j\bigr) \\
\mathrm{TopK}(a, k)_j &=
\begin{cases}
a_j, & a_j \text{ is among the top } k \text{ elements of } a \\
-\infty, & \text{otherwise}
\end{cases}
\end{aligned}
$$ (transfertraj_topk)

The noise term makes routing explore stochastically during training, the softmax normalizes only over the top-$k$ logits, and each point's context is routed to the $k$ best-suited experts.

The paper's SC-MoE analysis confirms the division of labor among experts: grouping local contexts by the density of surrounding POIs and road segments into high density (> 15), medium density (5–15), and low density (< 5), and tallying the frequency distribution of activated expert combinations within each group (see [Figure 2](#transfertraj-activation)), the dominant expert combinations differ across the three density tiers — the model indeed selects specialized expert combinations dynamically by spatial context to characterize the movement patterns of different situations.

```{figure} ../_static/images/transfertraj_expert_activation.jpg
:alt: Expert activation distributions under different spatial-context densities
:align: center
:width: 620px
:name: transfertraj-activation

Figure 2. Expected SC-MoE activation distribution: under the high/medium/low-density local-context groups, the normalized frequencies of activated expert combinations (numbered, e.g. [1,3,5,6]) show a clear division of labor (source: [the TransferTraj paper](https://arxiv.org/pdf/2505.12672))
```


### The trajectory modality predictor and the pre-training loss

After the $L$-layer encoder stack, the hidden vector $z_i$ of point $p_i$ feeds the trajectory modality predictor: the spatial modality is predicted by a linear projection as $(\hat{x}_i, \hat{y}_i)$, to which the first point's coordinates are added to recover the absolute latitude/longitude $(\widehat{lng}_i, \widehat{lat}_i)$; the temporal modality is predicted by a linear projection plus Softplus as $\hat{t}_i$. Both modalities are supervised with an MSE reconstruction:

$$
\mathcal{L}^{s}_{i} = (\hat{x}_i - x_i)^2 + (\hat{y}_i - y_i)^2, \qquad
\mathcal{L}^{t}_{i} = \lVert \hat{t}_i - t_i \rVert^2
$$ (transfertraj_mse)

### The task-transferable input-output scheme and pre-training

Scheme one: **modality masking** — in the input, the spatial or temporal modality of an individual point is replaced by the special mask token $[m]$; when the spatial modality is masked, the POI and road-network modalities bound to it are masked as well:

$$
p^{ms}_i = ([m],\, t_i,\, [m],\, [m]), \qquad
p^{mt}_i = \bigl((lng_i, lat_i),\, [m],\, P_i,\, R_i\bigr)
$$ (transfertraj_mask_mod)

Scheme two: **trajectory-point masking** — all modalities of a whole point are set to $[m]$, written $p_{[m]} = ([m],[m],[m],[m])$. Masked modalities/points are restored by the predictor to $\hat{p}_i$ at the same output time step.

**Pre-training protocol**: for each trajectory $T$, start and end points $s, e \sim U(1, n)$ with $s < e$ are sampled from the uniform distribution to cut out the sub-trajectory $\langle p_s, \dots, p_e \rangle$, whose points are all fully masked and must be restored completely in the output; the remaining points $p_1, \dots, p_{s-1}, p_{e+1}, \dots, p_n$ have their spatial or temporal modality masked at equal probability, to be restored from the output. The pre-training loss is the sum of the reconstruction losses over all masked modalities and points. Pre-training on the two masks mixed lets the model simultaneously learn "extending points forward" (trajectory prediction), "densifying sparse samples" (trajectory recovery), and "deriving the arrival time from the OD pair and departure time" (OD TTE) — downstream adaptation merely rearranges the input-output, with no retraining:

* **TP (trajectory prediction)**: the history segment plus $n - n'$ copies of $p_{[m]}$ as input, restoring the future segment; the experiments use $n' = n - 5$, with the MAE/RMSE of ground-surface shortest distance as metrics;
* **TR (trajectory recovery)**: with a dense sampling interval $\epsilon$ and a sparse sampling interval $\mu > \epsilon$, $\mu/\epsilon$ copies of $p_{[m]}$ are inserted between consecutive sparse points, and the restored spatial modalities are the imputed points; the experiments use $\mu = 4\epsilon$, $8\epsilon$, and $16\epsilon$;
* **OD TTE**: only $\langle p_1, p'_n \rangle$ is input, where $p'_n = ((lng_n, lat_n), [m], P_n, R_n)$ — the departure time is masked, and the trip duration is derived from the temporal modality restored at the last point; the metrics are MAE/RMSE/MAPE.

```{note}
The TrajDL implementation (`python/trajdl/algorithms/transfertraj/`) maps to the paper module by module: `RoPE_Attention_float` in `layers.py` corresponds to TRIE, and `SCMoE`/`NoisyTopkRouter` to SC-MoE (experts $C=8$, top-$k=4$); the span masking of pre-training is implemented in the collate of `python/trajdl/datasets/modules/transfertraj.py` (`span_div_ratio=0.2` and `span_mask_ratio=0.4` partition and select the masked spans, `feature_mask_prob=0.2` controls the scattered-point modality masking) — relative to the paper's $s,e$ sampling, this is the engineered equivalent "multiple random spans + ratio selection"; the POI/road-network distance thresholds `poi_dist`/`rn_dist` follow the authors' code configuration (see the training-protocol table below).
```

### Evaluation metrics

TP/TR use the ground-surface distance error between predicted and true points, OD TTE uses the time error, all computed by the formulas below ($\hat{y}_i$ the predicted value, $y_i$ the target, $n$ the number of samples); lower is better:

$$
\mathrm{RMSE} = \sqrt{\frac{1}{n}\sum_{i=1}^{n}(\hat{y}_i - y_i)^2}, \qquad
\mathrm{MAE} = \frac{1}{n}\sum_{i=1}^{n}|\hat{y}_i - y_i|, \qquad
\mathrm{MAPE} = \frac{1}{n}\sum_{i=1}^{n}\frac{|\hat{y}_i - y_i|}{y_i} \times 100\%
$$ (transfertraj_metrics)


## Training protocol (author-aligned)

| Item | Value |
|----|-----|
| Data split | train/valid/test = 8:1:1 in chronological order of departure time |
| Optimizer | Adam, lr $10^{-3}$ |
| Pre-training | 30 epochs; the paper states batch size 64, which in practice is a hard GPU-memory constraint (see the note below) |
| Backbone hyperparameters | $d = 128$, $L = 2$, $C = 8$, top-$k$ $= 4$, embedding dimension 64 |
| Distance thresholds | $\varphi^{poi}_{dist} = \varphi^{road}_{dist} = 100$ m (in the authors' code semantics this is a squared-distance comparison, so the effective hit radius is $\sqrt{100} = 10$ m; faithfully preserved) |
| Data filtering | three-hop resampling makes most sampling intervals ≥ 6 s; points outside the range $[5, 120]$ are dropped |
| Spatial coordinates | GPS → UTM, relative to the first point's coordinates (UTM zone 48 for chengdu / 49 for xian) |
| Downstream fine-tuning | 50 epochs per task-specific stage (TP/ODTTE/Rec each with its own settings) |
| Precision | 32-true (FP32) |

```{note}
The hyperparameters $L, d, C$ follow the paper's Appendix B.2 (Appendix G separately states an optimum of $d$ at 256, inconsistent with B.2; the implementation follows the authors' code configuration `d_model=128`); top-$k=4$ comes from the SC-MoE analysis in Appendix G; the three span-masking parameters and the batch size and other reproduction settings are in `{city}_transfertraj_pretrain.yaml` under `scripts/benchmark/transfertraj/configs/` (the single ledger — the unified-matrix side copy was retired with the matrix). **The cross-city pre-train → fine-tune chain** (source-anchor side): settings are named `{city}_{tier}`; the `{city}_pretrain` tier runs pre-training only, and the `{city}_tp`/`{city}_odtte`/`{city}_rec` fine-tuning tiers reuse the **same-seed** pre-training weights via `pretrain.load=true` — in batch jobs, the artifact directory reported back by the preceding pre-training job is first placed into the model cache directory as `SEED_PRETRAIN_DIR` before the fine-tuning starts; the city data file name is the settings name minus the first `_` suffix (overridable with `CITY_H5`), and artifact paths must retain the city name (the UTM zone is sniffed from the path); for the data-chain details see `scripts/run.sh` in the TransferTraj authors' public reference implementation.
```


## Code examples

The TrajDL-side reproduction pipeline is self-contained under `scripts/benchmark/transfertraj/` (since wave-six batch A: execution and directories are fully self-contained; the cross-comparison encoder adapters remain registered in `trajdl.evaluation.adapters`): convert and publish the corpus → TransferTraj pre-training (tp span mask) → unified 4-task evaluation. The one-shot script defaults to Chengdu:

```bash
bash scripts/benchmark/transfertraj/run.sh
```

Switch cities with the `CITY=chengdu` (default) or `CITY=xian` prefix; the two evaluation tiers are `EVAL_MODES=wo_finetune,full` (frozen probe / joint fine-tuning); for data requirements, step-by-step execution, and other basis details see `scripts/benchmark/transfertraj/README.md`. The intermediate-artifact root defaults to `WORK_DIR=/tmp/transfertraj_dl` and must be explicitly overridden on a dev machine: `WORK_DIR=<dir> bash scripts/benchmark/transfertraj/run.sh`.

```{tip}
1. The core idea of TransferTraj is "pre-train once, transfer across both regions and tasks": region transfer rests on RTTE (relative coordinates + the TRIE rotation matrices + SC-MoE routed by local context + POI/road-network text embeddings), task transfer on unifying the generative tasks into modality/whole-point mask-and-restore.
2. TRIE's rotation mechanism makes the attention score depend only on the coordinate difference between two points (the Appendix D derivation) — the mathematical root of "no bias toward particular regions"; the SC-MoE expert activation distributions show a clear division of labor across high-/medium-/low-density contexts.
3. Reproduction notes: whole-point masking and scattered modality masking are generated in the pre-training collate; the POI/road-network distance thresholds follow the authors' code configuration (squared-distance semantics); during evaluation, encoding uses `encode_batched` (chunk fixed at 64) to bound the distance-matrix GPU memory.
4. **Declared deviation**: between the reproduction pipeline and the source anchor, the corpus protocol difference (`traj_clip(5,120)` vs the open-city corpus preprocessing filter — the `unite` subcommand of `scripts/benchmark/common/scripts/samples.py`, keeping trips with 6..120 raw points and keeping same-second duplicate points, matching the authors' own `data.py` basis) is a **Declared deviation** on both sides; the reproduction basis and re-measurement details are in the TransferTraj section of `docs/supplementary/benchmarking.md`.
```
