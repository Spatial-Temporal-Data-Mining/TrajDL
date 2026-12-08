# BLUE

[[KDD'25] Blurred Encoding for Trajectory Representation Learning](https://arxiv.org/pdf/2511.13741)


## Abstract

Trajectory representation learning (TRL) maps variable-length trajectories to fixed-length vector embeddings, supporting downstream tasks such as trajectory classification, similar-trajectory retrieval, and travel-time estimation. State-of-the-art TRL methods first convert raw GPS trajectories into grid trajectories or road trajectories to capture higher-level travel semantics such as regions and streets. The paper summarizes the shortcomings of these two representations in three points:

  1. **Limited resolution**: multiple GPS points are merged into the same grid cell or road segment, and the fine-grained per-point spatio-temporal detail is lost along the way — grid cells cannot carry exact timestamps and road segments typically keep only the average time of their points, which directly hurts tasks that depend on fine-grained information such as travel-time estimation;
  2. **Poor generalization**: grid partitions and road-network structures vary from city to city, so switching cities requires rebuilding grid-ID / road-ID embeddings, and model performance degrades sharply under cross-city transfer;
  3. **Poor robustness**: grid methods require tuning the grid side length per dataset, and the representation quality of road-network methods is bounded by the map-matching algorithm and the accuracy of the road-network data.

To this end, the authors propose **BLUE**, a **blurred encoding** method: it drops the lowest-order decimal digits of GPS coordinates, merges points sharing the same coordinate prefix into a patch, and forms hierarchical patches ordered from fewest to most dropped digits — low-level patches are small and preserve fine-grained spatio-temporal detail, while high-level patches are large and capture the overall mobility pattern; taking hierarchical patch trajectories as input, the BLUE model is a self-supervised encoder-decoder architecture. The contributions of the paper:

  1. Identify that the grid/road representations relied on by state-of-the-art TRL methods suffer from three problems: limited resolution, poor generalization, and poor robustness;
  2. Propose blurred encoding: generate hierarchical patch trajectories by progressively dropping GPS decimal digits, capturing both low-level detail and high-level semantics without depending on grid sizes or map matching;
  3. Design, on top of patch trajectories, the BLUE model with a pyramid structure so that patch trajectories of adjacent levels mutually reinforce each other: the encoder compresses level by level and the decoder restores level by level, pooling is implemented with attention and upsampling with cross-attention, trained end to end with the MSE loss of spatio-temporal reconstruction;
  4. Compare against 8 state-of-the-art TRL methods on 3 downstream tasks: on average across two datasets, BLUE achieves relative accuracy improvements of 71.57% on travel-time estimation, 14.48% on most-similar-trajectory retrieval, and 1.82% on trajectory classification (abstract basis: an average 30.90% improvement over the best baseline); cross-city transfer experiments show BLUE's performance loss is far smaller than that of all baselines.


## Preliminaries

**GPS trajectory**. Definition 1 of the paper: a GPS trajectory $T$ is a time-ordered sequence of points collected by a GPS device at fixed or variable sampling intervals, with the $i$-th point

$$
g_i = (\,x_i,\; y_i,\; t_i\,), \qquad g_i \in T
$$ (blue_traj_def)

where $x_i, y_i$ are the latitude/longitude coordinates and $t_i$ is the timestamp.

**Task formalization**. Definition 2 of the paper: given a set of GPS trajectories, TRL learns a $d$-dimensional vector representation for each trajectory such that downstream tasks (travel-time estimation, trajectory classification, most-similar-trajectory retrieval, etc.) can directly achieve high accuracy on top of it. BLUE follows the self-supervised route: pre-training uses no task labels, and the signal comes from the proxy task of reconstructing the original trajectory from its coarse-grained representation.

**Hierarchical patches and precision@k**. A discrete cell obtained by rounding GPS coordinates to $k$ decimal places is called **precision@k**. The paper uses three levels: precision@5 (level-1, 1 m resolution, i.e. the original GPS trajectory), precision@3 (level-2, 100 m resolution), and precision@2 (level-3, 1 km resolution); precision@4 (10 m) shows no significant difference from precision@5 and is skipped. Consecutive GPS points sharing the same precision@k cell are merged into one patch, so a trajectory becomes a patch sequence (patch trajectory) at that level; merging low-level patches again at the next coarser precision (fewer decimals) yields high-level patches, forming the hierarchy. Compared with the fixed-length patches in CV / time-series forecasting, these patches adapt their length to GPS density, and points within the same patch share local semantics.

**Downstream tasks**. Of the paper's 3 downstream tasks, travel-time estimation and trajectory classification are fine-tuning tasks — a two-layer MLP is attached after the patch encoder to respectively regress travel time and classify the travel modality; most similar trajectory search (MSTS) directly uses the pre-trained embeddings for vector retrieval, without fine-tuning. The retrieval protocol follows TrajCL: randomly take 1,000 trajectories as the query set $\mathcal{D}_q$ and 100,000 as the database $\mathcal{D}_d$; keep each query trajectory's first and last points (origin and destination), downsample the remaining points at ratio 0.3 to obtain the sub-trajectory set $\mathcal{D}'_q$, merge it into the database to get $\mathcal{D}'_d$, and report mean rank (MR) and hit ratio HR@k from the sub-trajectories' ranks in the embedding space.


## The BLUE Algorithm

The overall structure of BLUE is shown in [Figure 1](#blue-arch): both the encoder and the decoder are pyramids with three model levels each, bottom-up and top-down respectively, in one-to-one correspondence with the three patch-trajectory levels precision@5/3/2. The paper decomposes the model into four modules: 1) the **spatio-temporal embedding** converts GPS points into hidden embeddings; 2) the **patch encoder** compresses the sequence level by level with Transformers and attention pooling, learning the hierarchical patch embeddings; 3) the **patch decoder** restores the high-level representation to the current level with cross-attention; 4) **spatio-temporal reconstruction** trains the coordinate and time prediction heads with the MSE loss.

```{figure} ../_static/images/blue_architecture.jpg
:alt: BLUE model architecture
:align: center
:width: 420px
:name: blue-arch

Figure 1. Overview of the BLUE model: hierarchical patch encoder on the left, hierarchical patch decoder on the right (source: [BLUE paper](https://arxiv.org/pdf/2511.13741))
```

### Spatio-temporal embedding

**Spatial encoding**. The only spatial information of an individual GPS point is its coordinate, so the paper augments it with per-point relative geometry inside the trajectory: for point $g_i$ it computes the forward distance and forward azimuth to the next point $g_{i+1}$ (forward distance / azimuth) and the backward distance and backward azimuth to the previous point $g_{i-1}$ (backward distance / azimuth); the two backward terms of the first point and the two forward terms of the last point are set to 0. These two boundary conventions are combined with the min-max-normalized latitude and longitude — 6 dimensions in total — into the spatial context vector $s_i \in \mathbb{R}^6$, which a linear layer maps into the spatial embedding:

$$
\mathrm{e}^{s}_{i} = \mathrm{Linear}(s_i) \in \mathbb{R}^{d}
$$ (blue_spatial_emb)

**Temporal encoding**. The raw timestamp components (year, month, day, hour, minute, second) have wildly different periods; using them directly would make the input scales inconsistent. The paper instead uses the six within-period components day-of-year, day-of-month, day-of-week, hour-of-day, minute-of-hour, second-of-minute, normalizing each component to $[0,1]$ and subtracting 0.5 (landing in $[-0.5, 0.5]$) to obtain the temporal context vector $t_i \in \mathbb{R}^6$, then encodes it as below — the linear and sine terms each take half the dimensions, concatenated into $d$ dimensions:

$$
\mathrm{e}^{t}_{i} = W_1 t_i \,\|\, \sin(W_2 t_i), \qquad W_1, W_2 \in \mathbb{R}^{\frac{d}{2} \times 6}
$$ (blue_temporal_emb)

where $\|$ denotes concatenation and $\sin(\cdot)$ serves to learn temporal periodicity. The final per-point input embedding is the sum of the two branches:

$$
\mathrm{e}_i = \mathrm{e}^{s}_{i} + \mathrm{e}^{t}_{i}
$$ (blue_input_emb)

The correspondence between blurred encoding and the three precision levels is shown in [Figure 2](#blue-encoding): for the same point sequence with 5 decimal places, precision@3 merges $g_2, g_3, g_4$ into one 100 m-level patch (sequence length 6 → 3), and precision@2 merges further down to 2 remaining 1 km-level patches; the model input always stays at precision@5, and high-level patches only serve as the targets of level-by-level inference.

```{figure} ../_static/images/blue_blurred_encoding.jpg
:alt: Blurred encoding generates hierarchical patches by progressively dropping GPS decimal digits
:align: center
:width: 560px
:name: blue-encoding

Figure 2. Blurred encoding: precision@5 → @3 → @2 rounds and merges into patches level by level, shrinking the sequence length from 6 to 3 to 2 (source: [BLUE paper](https://arxiv.org/pdf/2511.13741))
```

### Pyramid encoder

The patch encoder alternates between Transformer blocks and blurred encoding: the Transformer captures the global sequence information at the current level, and patching + pooling compresses the sequence into the next level's patch embeddings. At level-1, positional encoding is first applied to the per-point embeddings (reusing the Transformer's sinusoidal positional encoding, re-applied before every Transformer entry) and the sequence is modeled globally:

$$
E = [\,\mathrm{e}_1, \mathrm{e}_2, \dots, \mathrm{e}_{|T|}\,], \qquad
H = \mathrm{TransformerEncoder}(E)
$$ (blue_enc_transformer)

where $H \in \mathbb{R}^{|T| \times d}$. The sequence is then split according to the patch lengths given by blurred encoding: write $H = [h_1, \dots, h_{|T|}]$; the per-patch lengths computed by blurred encoding at data-loading time form $L = [l_1, \dots, l_{|T_n|}]$ ($|T_n|$ is the next level's patch-sequence length, $\sum_{i=1}^{|T_n|} l_i = |T|$); after splitting, zero padding equalizes the lengths, yielding the patch-embedding set $\mathcal{P}$:

$$
\mathcal{P} = \mathrm{Padding}\bigl(\mathrm{Patchify}(H,\, L)\bigr) \in \mathbb{R}^{|T_n| \times M \times d}
$$ (blue_patchify)

$M$ is the maximum patch length in the batch (computed dynamically). To remove the interference of zero-padded embeddings with pooling, the authors replace simple aggregation with attention pooling: for the $j$-th embedding $\mathrm{p}_{ij}$ inside a patch, an MLP first scores it ($\alpha_{ij} = \mathrm{MLP}(\mathrm{p}_{ij})$, the MLP being linear layer, layer norm, ReLU, linear layer in order), zero-padded positions get score $\mathrm{float}(-\infty)$, and a softmax normalizes the scores within the patch:

$$
\alpha'_{ij} = \frac{e^{\alpha_{ij}}}{\sum_{k=1}^{M} e^{\alpha_{ik}}}, \qquad
\alpha_{ij} = \mathrm{float}(-\infty) \Rightarrow \alpha'_{ij} = 0
$$ (blue_patch_softmax)

The weighted sum gives the input embedding sequence of the next level:

$$
\mathrm{e}'_i = \sum_{j=1}^{M} \alpha'_{ij} \cdot \mathrm{p}_{ij}, \qquad
E' = [\,\mathrm{e}'_1, \dots, \mathrm{e}'_{|T_n|}\,], \quad |T_n| < |T|
$$ (blue_pool)

"Transformer → patching → pooling" repeats until level-3 (the encoder keeps the three levels' $H$, $H'$, $H''$ for the decoder to consume), and the [CLS] embedding of $H''$ is the final trajectory representation used by the downstream tasks; [CLS] does not participate in patching and is re-attached at the front of the sequence after pooling.

### Pyramid decoder

The decoder mirrors the encoder: the final representation $H''$ first passes through one more Transformer (for depth and symmetry) to give $\hat{H}''$, and the model then restores level by level via "upsample + Transformer refine". Trajectory lengths differ per sample and batches are further padded, so CV's fixed-size upsampling such as transposed convolution does not apply; the authors implement length-agnostic upsampling with cross-attention (restoring level-3 → level-2):

$$
\hat{E}' = \mathrm{CrossAttn}(\mathrm{query}=H',\; \mathrm{key}=\hat{H}'',\; \mathrm{value}=\hat{H}'')
$$ (blue_up_cross)

The query side comes from the encoder's level-2 output $H'$ — a cross-attention output takes the shape of the query, so $H'$ provides exactly the target length to restore without injecting content: the restored embeddings are weighted sums over the value side ($\hat{H}''$), and $H'$ only helps position them. The restored sequence is now longer, so a self-attention pass first lets the restored representation capture global information at the new length:

$$
\bar{E}' = \mathrm{SelfAttn}(\mathrm{query}=\hat{E}',\; \mathrm{key}=\hat{E}',\; \mathrm{value}=\hat{E}')
$$ (blue_up_self)

The encoder's $H'$ is then added back as a shortcut connection and fed into a Transformer for refinement, giving a more accurate level-2 reconstruction; repeating down to level-1 yields $\hat{H} \in \mathbb{R}^{|T| \times d}$. No positional encoding is applied inside the decoder — the encoder's $H'$ and $H$ already carry the positional information:

$$
\hat{H}' = \mathrm{TransformerEncoder}(\,\bar{E}' + H'\,)
$$ (blue_up_refine)

### Reconstruction loss and training

For each point embedding $\hat{h}_i$ of $\hat{H}$, two independent MLPs predict the 6-dimensional spatial and temporal context vectors respectively:

$$
y^{s}_{i} = \mathrm{MLP}_1(\hat{h}_i) \in \mathbb{R}^{6}, \qquad
y^{t}_{i} = \mathrm{MLP}_2(\hat{h}_i) \in \mathbb{R}^{6}
$$ (blue_predict)

The spatio-temporal reconstruction loss of trajectory $T$ is the per-point sum of MSEs:

$$
\mathcal{L}_T = \sum_{i=1}^{|T|} \bigl(y^{s}_{i} - s_i\bigr)^{2} + \sum_{i=1}^{|T|} \bigl(y^{t}_{i} - t_i\bigr)^{2}
$$ (blue_recon_loss)

Averaging over the $N$ trajectories in the batch gives the final loss. Compared with prior work that uses only the spatial loss, the temporal loss explicitly constrains low-level reconstruction accuracy; compared with the MLM cross-entropy losses that grid/road methods use to classify grid or road-segment IDs, MSE avoids a Softmax over tens of thousands of classes, making training more efficient.

```{note}
Complexity: attention cost grows quadratically with sequence length. With the three levels' patch-sequence lengths $n_1 \gg n_2 \gg n_3$ and Transformer depth $L_1, L_2, L_3$, the training complexity is the encoder's $O(L_1 n_1^2 + L_2 n_2^2 + L_3 n_3^2)$ plus the decoder's (including the restoration-direction cross-attention terms $n_1 n_2$, $n_2 n_3$ and the self-attention terms), while inference needs only the encoder. The pyramid shrinks the high-level sequences drastically, so the practical overall complexity is approximately $O(L_1 n_1^2)$; the paper's appendix measures the average level-3 patch-sequence length as a single-digit number.
```

### Experimental setup and ablations

The paper experiments on Porto (1,133,593 taxi trajectories, average sampling interval about 15 s) and Chengdu (1,114,194 trajectories, non-uniform sampling intervals of 3–60 s), splitting train/validation/test 0.6/0.2/0.2; the backbone uses $d = 128$, the encoder and decoder stack 2/4/2 Transformer layers at level-1/2/3 respectively, 4 attention heads, dropout 0.1, the Adam optimizer (learning rate 1e-4), batch size 256, and 30 pre-training epochs. Compared against 8 baselines — Traj2vec, TrajCL, Trembr, PIM, JCLRNT, START, MMTEC, JGRM (with TrajCL the best grid-based, START the best road-network-based, and JGRM the best multi-modal one) — BLUE reaches a single-digit-second MAE on Porto. The ablation study (7 variants) highlights:

* among the three precision levels, **low-level information matters most**: removing the level-1 Transformer (w/o P@5) raises Porto's retrieval MR from 1.136 to 20.677 (and Chengdu's from 1.441 to 14.047) — the spatio-temporal associations captured by the low-level Transformer are the model's foundation, and the high levels contribute relatively little;
* removing the patching module entirely (w/o Patch) worsens Porto's retrieval MR to 1578, essentially collapsing retrieval performance, yet affects travel-time estimation only mildly — the GPS sequence itself retains the sampling-rate information;
* replacing attention pooling with min / max / mean pooling all degrade retrieval: min/max keep only the most salient features, while mean smooths the features away and loses spatio-temporal detail.


## Training Protocol (Author-Aligned)

| Item | Value |
|----|-----|
| Optimizer | Adam, lr $10^{-4}$; cosine warmup 5 epochs → lr_min $10^{-6}$ (warmup parameters from the authors' code configuration) |
| batch size | 256 (paper; the train loader's drop_last from the authors' code configuration) |
| epochs | 30 (paper Implementation: all methods uniformly pre-trained for 30 epochs, following the START protocol) |
| Backbone hyper-parameters | $d_{model}=128$, encoder/decoder 2/4/2 layers at level-1/2/3, 4 heads, $d_{ff}=512$, dropout 0.1 |
| Temporal encoding | 6 periodic features normalized to $[-0.5, 0.5]$, linear∥sine each half-dimensional |
| Patch levels | precision@5/3/2 three levels (recorded as s5/s3/s2 in the code), $M$ dynamic within the batch |
| Downstream classification | 30 epochs, EarlyStopping(patience=7, monitor val_loss) (early-stopping parameters from the authors' code configuration) |
| Sequence cap | at most 256 points per trajectory (from the authors' code configuration) |
| Precision | 32-true (FP32) |

```{note}
The TrajDL implementation (`python/trajdl/algorithms/blue/` and the data module `python/trajdl/datasets/modules/blue.py`) mirrors the paper module by module; the per-point features and patch partitioning are pinned bit-for-bit against the BLUE authors' public reference implementation by parity unit tests. The authors' released BLUE_porto.zip matches the paper basis (1,133,593 trajectories), but our corpus regenerated from the public Kaggle Porto data along the paper's processing chain is about 39% larger than the authors' package — the authors' sampling snapshot cannot be reverse-engineered, so the reproduction runs as a two-sided author / regen dual-data-axis comparison × 5 seeds; the data-provenance facts and the reproduction verdict are in the BLUE section of `docs/supplementary/benchmarking.md`.
```


## Code Example

Reproducing BLUE takes three steps: feature materialization (per-point geometry + multi-scale patches) → pyramid encoder-decoder pre-training → downstream dual evaluation (travel classification + similarity retrieval). The one-shot script runs the whole pipeline in order; you must supply the authors' released `BLUE_porto.zip` under `DATA_DIR`:

```bash
DATA_DIR=/path/to/your/data bash scripts/benchmark/blue/run.sh
```

The author-protocol hyper-parameters are in `scripts/benchmark/blue/configs/porto_pretrain.yaml` and `scripts/benchmark/blue/configs/porto_classification.yaml`; the data acquisition channel, the `DATA_VARIANT=author|regen` dual data axes, step-by-step execution, and other basis details are in `scripts/benchmark/blue/README.md`. The intermediate-artifact root defaults to `WORK_DIR=/tmp/blue_dl`; on a development machine override it explicitly with `WORK_DIR=<dir> bash scripts/benchmark/blue/run.sh`.

```{tip}
1. BLUE's core observation: the per-point fine-grained spatio-temporal information discarded by grid/road representations can be preserved tier by tier at nearly zero cost simply by "keeping GPS decimal digits" — the higher precision@k, the closer to the original trajectory; the lower, the closer to region-level semantics — and hierarchical patch trajectories therefore get the best of both.
2. Training uses only the self-supervised spatio-temporal-reconstruction MSE: with no dependence on grid IDs / road-segment IDs, the parameter count does not grow with city scale, which is also why BLUE's cross-city transfer loss is far below the grid/road baselines.
3. The encoder-decoder asymmetry determines usage: downstream tasks take only the encoder's [CLS] embedding (retrieval needs no fine-tuning); the decoder and the reconstruction loss matter only during pre-training.
4. **Declared deviation**: the reproduction adopts "the author + regen dual data axes × 5 seeds two-sided comparison" (the authors' data package's sampling is not reversible); the authors' released code contains 5 release bugs unrelated to algorithm semantics (e.g. the classification optimizer omits the MLP-head parameters), and the TrajDL side aligns on the fixed basis — see the BLUE section of `docs/supplementary/benchmarking.md`.
```
