# TrajCL

[[ICDE'23] Contrastive Trajectory Similarity Learning with Dual-Feature Attention](https://arxiv.org/pdf/2210.05155)


## Abstract

Computing *trajectory similarity* is a foundational task of trajectory data mining: similarity acts both as a query predicate determining trajectory-database query results and as a direct driver of query efficiency. Trajectory data lack a comparison criterion as universal as for numeric or character data, so similarity measurement has long been a research direction of its own. The paper summarizes the shortcomings of prior approaches in two points:

  1. **Ineffective**: heuristic measures with hand-crafted rules are easily misled by low-quality trajectories; existing learned measures are mostly not designed for trajectory data and struggle to capture long-range spatial associations within trajectories and among similar trajectories — low-sampling-rate, noisy trajectories markedly degrade them;
  2. **Inefficient**: heuristic measures perform point-to-point comparisons with time complexity at least quadratic in the number of trajectory points; existing learned measures (e.g. t2vec) rely on recurrent structure and cannot fully exploit GPU parallelism.

The authors therefore propose **TrajCL** — a trajectory similarity measure built on contrastive learning, trained entirely without supervised data. The paper's contributions:

  1. Propose TrajCL: a contrastive trajectory similarity measure robust to low-quality trajectories and efficient to compute (a single similarity computation takes only 0.14 microseconds);
  2. Design **four trajectory augmentation** methods — point shifting, point masking, trajectory truncating, trajectory simplification — to automatically generate the positive/negative sample pairs contrastive learning needs;
  3. Propose the **Dual-feature Self-Attention-based Trajectory Backbone** DualSTB: jointly encoding location information at the two granularities of *structural feature* and *spatial feature*, with its core module DualMSM learning attention coefficients for the two feature types and fusing them adaptively; the model has no recurrent structure and infers efficiently;
  4. Experiments on 4 real datasets: vs the then-best learned measure, TrajCL improves similarity-measurement accuracy by 3.22× on average and cuts runtime by over 50%; used as a fast estimator for heuristic measures, its similarity-query accuracy is up to 56% above the best supervised method.


## Preliminaries

**Trajectory**. TrajCL represents a trajectory as a point sequence recording the moving entity's discrete locations:

$$
T = [\,p_1, p_2, \dots, p_{|T|}\,], \qquad p_i = (x_i, y_i)
$$ (trajcl_traj_def)

where $p_i$ is the $i$-th point of $T$, $(x_i, y_i)$ its coordinates in Euclidean space, and $|T|$ the number of points.

**Task formalization**. Learn a trajectory encoder $\mathcal{F}: T \mapsto h$ mapping trajectories to $d$-dimensional embeddings $h \in \mathbb{R}^d$, requiring that **the distance between two trajectory embeddings is negatively correlated with their similarity** (the paper's experiments use the $L_1$ distance). With such an encoder, downstream applications like kNN retrieval complete entirely in the embedding space. Since trajectory similarity has no ready ground truth, $\mathcal{F}$'s training signal comes from self-supervised contrastive learning: maximize the consistency of positive pairs (two augmented views of the same trajectory) and minimize it for negative pairs.

**Gridding and structural initialization embeddings**. TrajCL partitions the data space with a regular grid of fixed side length (the grid side length is a system parameter), and trajectory points are represented by their containing grid cell: the cell sequence describes the trajectory's shape, and cell adjacency describes point connectivity. Feeding raw cell ids is too sparse and loses adjacency information, so the authors instead run *Node2Vec* on the grid graph whose edges join each cell with its 8 surrounding cells; the learned vertex embeddings initialize the cell embeddings (dimension $d_t = 256$ — this value and the 100 m grid side length below both come from the paper's experimental settings and the authors' code configuration). This is TrajCL's source of *structural information*.

**Per-point spatial features**. For fine-grained location information, each point also carries 4-dimensional spatial features $(x_i, y_i, r_i, l_i)$: $r_i$ is the angle (in radians) between the two trajectory segments adjacent to the point, and $l_i$ is the mean of the two segment lengths:

$$
r_i = \angle\, p_{i-1}\, p_i\, p_{i+1}; \qquad
l_i = 0.5 \times \bigl(\,|p_{i-1}, p_i| + |p_i, p_{i+1}|\,\bigr)
$$ (trajcl_spatial_feat)

The spatial-feature embedding matrix is $S \in \mathbb{R}^{l \times d_s}$ ($d_s = 4$, $l$ the maximum number of points, padded with 0).

**Positional encoding**. Neither embedding carries point-order information, so following the Transformer's sine/cosine scheme, a positional component is added to the $j$-th dimension of point $i$:

$$
e_{i,j} =
\begin{cases}
\sin\bigl(i / 10000^{j/d_p}\bigr), & j \text{ even} \\
\cos\bigl(i / 10000^{(j-1)/d_p}\bigr), & j \text{ odd}
\end{cases}
$$ (trajcl_posenc)

with the update rule $T[i,j] \leftarrow T[i,j] + e_{i,j}$ and $S[i,j] \leftarrow S[i,j] + e_{i,j}$, where $d_p$ is the corresponding embedding dimension.


## The TrajCL Algorithm

TrajCL's overall structure is shown in [Figure 1](#trajcl-arch): it follows MoCo's two-branch contrastive skeleton — each trajectory first yields two augmented views, whose feature-enrichment layers produce the structural and spatial embeddings, the backbone encoder DualSTB turns them into trajectory representations, and a projection head feeds them into the InfoNCE loss. The paper's original designs concentrate in **data augmentation** (constructing positive/negative samples) and **DualSTB** (the backbone encoder).

```{figure} ../_static/images/trajcl_architecture.jpg
:alt: TrajCL model architecture
:align: center
:width: 660px
:name: trajcl-arch

Figure 1. TrajCL model architecture; the red modules are the paper's core contributions (source: [TrajCL paper](https://arxiv.org/pdf/2210.05155))
```

### Dual-view data augmentation

Contrastive learning needs sample pairs, but trajectories carry no similarity labels. The authors' solution: apply two augmentations to each input trajectory $T$, producing views $\tilde{T}$ and $\tilde{T}'$ as one positive pair — the default configuration assigns point masking and trajectory truncating to the two views respectively as fixed partners (what varies each time are the augmentation parameters, e.g. which points are masked and the truncation start position) — an augmented view can be viewed as a "low-quality variant" of the original trajectory, so the model learns to recognize the same movement under noise, sparsity, and incompleteness perturbations. The four augmentation methods are shown in [Figure 2](#trajcl-aug):

```{figure} ../_static/images/trajcl_augmentation.jpg
:alt: Examples of the four trajectory augmentation methods
:align: center
:width: 520px
:name: trajcl-aug

Figure 2. Examples of the four trajectory augmentation methods; dark blue is the input trajectory, light blue the augmented view (source: [TrajCL paper](https://arxiv.org/pdf/2210.05155))
```

* **Point shifting**: add a random offset to every point's coordinates, simulating positioning noise. The offset follows a truncated Gaussian $X_n \sim \frac{\rho_m}{\lambda} \cdot \mathcal{N}(\mu, \sigma^2)$ ($\rho_m$ is the maximum offset distance, 100 meters in the experiments; $\lambda$ normalizes the cumulative distribution of $X_n$ to 1):

$$
p'_i = (x_i + \Delta x_i,\; y_i + \Delta y_i), \qquad
\Delta x_i \sim X_n, \quad \Delta y_i \sim X_n
$$ (trajcl_aug_shift)

* **Point masking**: randomly delete some points, simulating different sampling rates and incomplete records, with masking ratio $\rho_d = 0.3$:

$$
\tilde{T} = [\,p_{n_1}, p_{n_2}, \dots, p_{n_{|\tilde{T}|}}\,], \qquad
|{\tilde T}| = \lfloor (1 - \rho_d) \cdot |T| \rfloor
$$ (trajcl_aug_mask)

* **Trajectory truncating**: randomly keep one contiguous sub-trajectory, simulating partially overlapping trips (e.g. carpooling retrieval), with keep ratio $\rho_b = 0.7$:

$$
\tilde{T} = [\,p_i, p_{i+1}, \dots, p_{\lfloor i + \rho_b \cdot |T| \rfloor}\,], \qquad
i \in [\,1, \lceil (1 - \rho_b) \cdot |T| \rceil\,]
$$ (trajcl_aug_trunc)

* **Trajectory simplification**: use the Douglas-Peucker algorithm to keep the points critical to the overall shape and trend (e.g. turn points): $\tilde{T} = \mathrm{Douglas\,Peucker}(T)$ with distance threshold $\rho_p = 100$ meters.

```{note}
The default augmentation combination in the authors' experiments is **point masking + trajectory truncating**: point masking helps learn associations between non-adjacent points (adapting to trajectories of different sampling rates), and trajectory truncating helps learn the similarity between partial and complete trajectories. Ablations show using the same augmentation for both views is instead suboptimal (it limits the learning space), and no augmentation at all (Raw&Raw) is worst on HR@5.
```

### The dual-stream backbone encoder DualSTB

DualSTB takes the structural-feature matrix $T \in \mathbb{R}^{l \times d_t}$ (stacked cell embeddings) and the spatial-feature matrix $S \in \mathbb{R}^{l \times d_s}$ (both already with positional encoding). It is a multi-layer Transformer encoder overall; the new designs concentrate in the attention module DualMSM and the "two input types".

Inside DualMSM, linear transforms of the structural feature $T$ give the value/key/query matrices of head $i$, $V_t^i = T W_v^i$, $K_t^i = T W_k^i$, $Q_t^i = T W_q^i$ ($h$ is the number of heads), yielding the structural attention coefficient matrix:

$$
A_t^{i} = \mathrm{Softmax}\Bigl(\frac{Q_t^{i} K_t^{i\top}}{\sqrt{d_t / h}}\Bigr)
$$ (trajcl_attn_t)

The spatial feature $S$ is processed identically with another independent parameter group, giving $V_s^i, K_s^i, Q_s^i$ and the spatial attention $A_s^i$, with the spatial stream's head outputs aggregated first:

$$
C_s^{i} = A_s^{i} \times V_s^{i}; \qquad
C_s = (\,C_s^{1} \,\|\, C_s^{2} \,\|\, \cdots \,\|\, C_s^{h}\,)\, W_o
$$ (trajcl_attn_s)

DualMSM's output for head $i$ fuses the two attention types with a learnable weight $\gamma$ and applies the result to the structural stream's value matrix:

$$
C_{ts}^{i} = (\,A_t^{i} + \gamma\, A_s^{i}\,)\, V_t^{i}
$$ (trajcl_attn_fuse)

The head outputs are concatenated and linearly transformed into DualMSM's final output $C_{ts}$. Standard residual connections, layer normalization, and a residual point-wise feed-forward network follow:

$$
\hat{C}_{ts} = \mathrm{LayerNorm}(\,T + \mathrm{Dropout}(\,C_{ts}\,)\,)
$$ (trajcl_res1)

$$
H_{ts} = \mathrm{LayerNorm}\bigl(\,\hat{C}_{ts} + \mathrm{Dropout}(\,\mathrm{MLP}(\hat{C}_{ts})\,)\,\bigr)
$$ (trajcl_res2)

DualMSM is stacked in multiple layers (2 in the experiments), and the final layer's $H_{ts}$ is average-pooled along the point dimension to give the trajectory representation $h \in \mathbb{R}^d$.

```{note}
Against the two variants "plain attention on structural features only" (TrajCL-MSM) and "the two feature types concatenated then fed to plain attention" (TrajCL-concat), DualSTB lowers mean rank by at least 72.29% and 89.08% respectively (the latter worst) — "model separately, fuse adaptively" is exactly the value of dual-feature attention.
```

### Projection head, InfoNCE loss, and momentum update

The trajectory representation $h$ passes through a "FC–ReLU–FC" projection head into a low-dimensional contrastive vector:

$$
z = P(h) = (\mathrm{FC} \circ \mathrm{ReLU} \circ \mathrm{FC})(h)
$$ (trajcl_proj)

The $z$ and $z'$ of views $\tilde{T}$ and $\tilde{T}'$ form the positive pair, trained with the InfoNCE loss ($\mathrm{sim}$ is cosine similarity and $\tau$ the temperature):

$$
\mathcal{L}(T) = -\log \frac{\exp\bigl(\mathrm{sim}(z, z')/\tau\bigr)}{\exp\bigl(\mathrm{sim}(z, z')/\tau\bigr) + \sum_{j=1}^{|\mathcal{Q}_{neg}|} \exp\bigl(\mathrm{sim}(z, z_j^{-})/\tau\bigr)}
$$ (trajcl_infonce)

Negatives come from the queue $\mathcal{Q}_{neg}$: key-side projection-head outputs from the current and the most recent training batches (except this batch's $z'$) all serve as negatives of $z$; the queue capacity is fixed, enlarging the negative pool at low cost. For the negatives from recent batches to stay reusable, the key encoder $F'$ and projection head $P'$ must vary smoothly across batches, so the authors follow MoCo's momentum-update rule:

$$
\Theta_{F'}' = m\,\Theta_{F'}' + (1-m)\,\Theta_{F}; \qquad
\Theta_{P'}' = m\,\Theta_{P'}' + (1-m)\,\Theta_{P}
$$ (trajcl_momentum)

where $m \in (0,1)$ is the momentum coefficient (0.999 in the experiments); the query-side parameters $\Theta_F, \Theta_P$ are still updated normally by stochastic gradient descent. The double-prime notation on $\Theta'$ in these equations is the paper's original in-place update notation, written here in normalized form.

```{note}
The formulas for the projection head, InfoNCE, the negative queue, and the momentum update are all quoted from the paper; the projection output dimension (128), queue capacity (2048), and temperature $\tau$ (0.05) are not given numerically in the paper and come from the authors' released code configuration. The TrajDL implementation (`python/trajdl/algorithms/trajcl/`) mirrors the paper module by module.
```

### Complexity and deployment

Encoding one $l$-point trajectory with DualSTB costs $O(l^2 \cdot d \cdot L)$ ($L$ the number of DualMSM layers); the $O(l)$ per-point feature computation is subsumed by the encoding cost. Once embeddings are available, one similarity computation is merely a distance between $d$-dimensional vectors, about 0.14 microseconds per call (vs t2vec's 0.34 microseconds and Hausdorff's 6.63 microseconds), matching the paper's "over 50% runtime reduction vs the then-best learned measure". The paper also demonstrates two downstream uses of the pre-trained encoder: attach a two-layer MLP and **fine-tune** on a small annotation budget with the MSE loss into fast estimators of heuristic measures (EDR, EDwP, Hausdorff, Fréchet); or feed embeddings straight into a Faiss index serving kNN queries, with response times about two orders of magnitude faster than the most advanced heuristic indexing scheme.


## Training Protocol (Author-Aligned)

| Item | Value |
|----|-----|
| Optimizer | Adam, lr $10^{-3}$, weight decay $10^{-4}$, StepLR(step_size=5, gamma=0.5) |
| batch size | 128 |
| epochs | 20 (early stopping on train loss, patience 5) |
| Backbone hyper-parameters | DualMSM 2 layers, $d=256$, feedforward 2048, 4 heads, dropout 0.1 |
| Contrastive hyper-parameters | projection-head output 128, negative queue 2048, temperature 0.05 (authors' code basis) |
| Gridding | cell side 100 m, Node2Vec cell embeddings 256-dimensional, frozen throughout training |
| Augmentation | default point masking + trajectory truncating, fixedly assigned to view 1 / view 2 (aligned with the authors' code aug1=mask, aug2=subset) |
| Augmentation seed | `aug_seed=2000` (consistent with the authors' protocol; views identical across all runs) |
| Determinism | `CUDNN_DETERMINISTIC=1` (the authors' `cudnn.deterministic=True`) |
| Precision | 32-true (FP32) |

```{note}
The paper's experiments report means over 5 random seeds; the TrajDL reproduction protocol (with alignment details) is in the TrajCL section of `docs/supplementary/benchmarking.md`.
```


## Code Example

Reproducing TrajCL takes three steps: grid preprocessing and Node2Vec cell-embedding training → TrajCL contrastive pre-training → similarity retrieval evaluation. The one-shot script runs the whole pipeline in order (preprocessing → Node2Vec → pre-training → evaluation):

```bash
bash scripts/benchmark/trajcl/run.sh
```

The author-protocol hyper-parameters are in `scripts/benchmark/trajcl/configs/porto_config_aligned.yaml`; data requirements and step-by-step execution and other basis details are in `scripts/benchmark/trajcl/README.md`. The intermediate-artifact root defaults to `WORK_DIR=/tmp/trajcl_dl`; on a development machine override it explicitly with `WORK_DIR=<dir> bash scripts/benchmark/trajcl/run.sh`.

```{tip}
1. TrajCL is a contrastive measure that needs no supervised data: positive pairs come from the four augmentations and negatives from the MoCo queue; no similarity label is needed anywhere in training.
2. DualMSM is TrajCL's core: structural features (grid-cell topology) and spatial features (per-point geometry) each learn attention coefficients, then fuse adaptively via the learnable weight γ, covering location information at both coarse and fine granularity.
3. Once the encoder is trained it is ready to use off the shelf: the $L_1$ distance between embeddings is the similarity; alternatively attach a small MLP and fine-tune into a fast estimator of a heuristic measure.
4. **Declared deviation**: upon audit, the authors' original code misuses `repeat` at the multi-head expansion of DualSTB's spatial attention, making each trajectory's embedding depend on other trajectories in the same batch, so the retrieval metrics reported in the paper are **artificially inflated** and vary with batch size; TrajDL provides a corrected implementation and a detailed audit report — see the TrajCL section of `docs/supplementary/benchmarking.md`.
```
