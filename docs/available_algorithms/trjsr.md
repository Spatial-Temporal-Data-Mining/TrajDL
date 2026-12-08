# TrjSR

[[IJCNN'21] On Accurate Computation of Trajectory Similarity via Single Image Super-Resolution](https://ieeexplore.ieee.org/document/9533802)

The official IEEE version is paywalled; the formulas and figures on this page follow the open version on first author Hanlin Cao's homepage ([paper_new.pdf](https://c-harlin.github.io/paper_new.pdf)), and the official implementation is at [C-Harlin/trjsr](https://github.com/C-Harlin/trjsr).


## Summary

Computing *trajectory similarity* is a foundational task of trajectory data mining, and its result directly determines the quality of downstream applications such as moving-together discovery, trajectory-user linking, trajectory clustering, and anomaly detection. The paper traces the root cause of inaccurate similarity in practice to **low-quality trajectory data**, manifesting in two ways:

  1. **Non-uniform sampling rates**: device settings and communication conditions differ, so trajectories — and even different segments of the same trajectory — vary in point density; trajectories derived from geo-tagged social data are non-uniform by nature;
  2. **Noise**: signal occlusion, atmospheric conditions, and receiver quality make recorded positions deviate from the true trajectory.

The paper then catalogs the shortcomings of existing approaches:

  1. **Point-matching methods** (DTW, LCSS, EDR, etc.) measure similarity through aggregated point-pair distances and implicitly assume "consistent sampling rates": under EDR's threshold-matching rule, two genuinely dissimilar trajectories can score a distance as low as 1 while two same-shaped trajectories with different sampling densities can score as high as 6 (the example in the paper's Fig. 1) — the verdicts are nearly inverted;
  2. **Recurrent neural network (RNN) methods** impute missing positions by prediction, but at inference they condition on the model's own past predictions, producing **exposure bias** with errors accumulating along the sequence, and they use only historical points, unable to exploit the near-future points of the same trajectory;
  3. Both families treat trajectories as **sequential data** and judge similarity by ordering — yet in scenarios such as trajectory-user linking, the "outbound and return" traversals of the same route share an identical spatial shape and should count as similar, which existing methods can hardly tell apart.

To this end, the authors propose **TrjSR** (Trajectory via single image **S**uper **R**esolution): each trajectory is rendered into a single-channel grayscale image, **single image super-resolution** (SISR) restores a high-quality image from the low-quality one, and similarity is then computed on the embeddings of the trajectory images. The paper's contributions:

  1. The first introduction of SISR into trajectory similarity computation, imputing sparse and noisy trajectory segments in a generative manner, more accurately than prior methods;
  2. The **similarity-aware perceptual loss**: it yields super-resolved images that are better perceptually while making the deep embedding representation directly usable for similarity measurement;
  3. On the Porto and Chengdu real-world datasets, TrjSR's mean rank beats LCSS, EDR, EDwP, Fréchet, Hausdorff, and t2vec across the board, and it is the most robust to both non-uniform sampling and noise degradations.


## Preliminaries

**Route and trajectory**. The paper first distinguishes two concepts: a *route* is the object's actual movement through space, a continuous function from time to space — limited by the sampling nature of positioning technology, it exists only in theory and cannot be recorded. A *trajectory* is the spatio-temporal position sequence sampled from the route:

$$
T = \{\,(x_0, y_0, t_0),\ \dots,\ (x_k, y_k, t_k)\,\}
$$ (trjsr_traj_def)

where $(x_i, y_i)$ are geometric coordinates and $t_i$ is the timestamp at which the moving point passed that position.

**Task formalization**. Given a set of raw trajectories collected from the same region, find the trajectories sharing similar routes — that is, care more about spatial proximity to one another; timestamps do not enter the modeling, and the two-dimensional coordinates already carry sufficient spatial pattern. The ideal reference of similarity is the underlying route $R$, but $R$ is unobservable, so the paper takes the raw trajectory $T_{\mathrm{raw}}$ closest to $R$ in the dataset as a **pseudo-route**: trajectories degraded from the same $T_{\mathrm{raw}}$ are pairwise deemed similar (each other's ground-truth).

**Evaluation protocol**. The retrieval protocol: 1000 trajectories form the query set $D_Q$, the rest form the database $D_B$ (of the size under evaluation); each trajectory $T$ is split into two sub-trajectories by **alternating point selection**, ensuring they are similar yet distinct:

$$
T_a = (\,p_0, p_2, p_4, \dots\,), \qquad T_a' = (\,p_1, p_3, p_5, \dots\,)
$$ (trjsr_alt_sample)

Query $T_a$ retrieves over $D'_a \cup D'_b$ (the database side is split the same way; when evaluating a degradation scenario, the same degradation is applied to the database side), and $\mathrm{rank}_0$ denotes $T_a'$'s **zero-based rank** in the ascending distance list ($d_{ij}=\lVert v_i^Q-v_j^D\rVert_1$, $v$ being the representation under test; ties take the last position — consistent with the authors' code):

$$
\mathrm{rank}_0(i) = \bigl|\{\,j:\ d_{ij} < d_{ii}\,\}\bigr| + \bigl|\{\,j:\ d_{ij} = d_{ii}\,\}\bigr| - 1
$$ (trjsr_rank)

**mean rank** is the average over all queries, smaller being better; TrjSR's mean rank is computed on the embeddings.


## The TrjSR algorithm

TrjSR's overall structure is shown in [Figure 1](#trjsr-arch): the trajectory is first rendered into a low-resolution image $I^{\mathrm{LR}}$; the super-resolution network $G$ restores it into $I^{\mathrm{SR}}$ aligned with the target image $I^{\mathrm{HR}}$; the embedding block then maps both images to low-dimensional vectors, and the similarity loss is defined in vector space. The paper's original designs concentrate in four places: **trajectory image generation**, **degraded sample-pair construction**, the **lightweight SISR + embedding architecture**, and the **loss function**.

```{figure} ../_static/images/trjsr_architecture.jpg
:alt: The TrjSR model architecture
:align: center
:width: 660px
:name: trjsr-arch

Figure 1. The TrjSR model architecture: top, the data flow (I^LR passes through SISR into I^SR, which enters the Embed Block together with I^HR to yield vectors feeding the Similarity Loss); bottom left, the SISR network internals; bottom right, the embedding network internals (source: [the TrjSR paper](https://c-harlin.github.io/paper_new.pdf))
```

### Trajectory image generation

Given the region of trajectory distribution, a square urban subregion containing enough trajectories is taken and scaled to a fixed-size image, with coordinates mapped to pixels via the Web Mercator projection. Discrete pixels alone are too sparse, so the paper instead partitions the image into equal grids, drops the trajectory points into cells, and assigns pixel values by the number of points falling in each cell — more points mean the moving object lingered longer in that small area, hence a higher pixel value, thereby **carrying temporal information in the gray level**; the trajectory finally becomes a single-channel grayscale image, generated in the four steps of [Figure 2](#trjsr-imggen):

```{figure} ../_static/images/trjsr_image_generation.jpg
:alt: The four-step trajectory image generation pipeline
:align: center
:width: 720px
:name: trjsr-imggen

Figure 2. The trajectory image generation process: (a) map coordinates onto the region image, (b) partition the grid, (c) assign pixel values by the per-cell point counts, (d) the grayscale trajectory image (source: [the TrjSR paper](https://c-harlin.github.io/paper_new.pdf))
```

Images replace sequences as the trajectory representation for three observations: spatially close points are not necessarily adjacent in the sequence; sequence-based methods cannot recognize same-route trajectories in opposite order; and convolution kernels act only near non-zero pixels, their receptive fields covering both halves of the current road segment at once — natively sidestepping the RNN's exposure bias and its "history only" limitation.

### Degraded sample-pair construction

Training needs reliable HR–LR image pairs. The underlying routes are unobservable, so the authors take a **relatively high-sampling trajectory** $T^k_{\mathrm{high}} = T^k_{\mathrm{raw}}$ (rendered as the HR image) and a **relatively low-sampling trajectory** $T^{k'}_{\mathrm{low}}$ (rendered as the LR image, $k' \le k$), the latter obtained from the former by randomly dropping points; Gaussian noise is then added to the coordinates of $T^{k'}_{\mathrm{low}}$ to simulate a noisy trajectory:

$$
T^{\mathrm{low}}_{\mathrm{p},\mathrm{q}} = \mathrm{Down}_{\mathrm{q}}\bigl(\mathrm{Dist}_{\mathrm{p}}(T^{\mathrm{raw}})\bigr); \qquad
I^{\mathrm{HR}} = \mathcal{R}_{\mathrm{hr}}(T^{\mathrm{high}}), \qquad
I^{\mathrm{LR}} = \mathcal{R}_{\mathrm{lr}}\bigl(T^{\mathrm{low}}_{\mathrm{p},\mathrm{q}}\bigr)
$$ (trjsr_degrade)

where Dist perturbs each point with probability $\mathrm{p}$ (on Web Mercator metric coordinates):

$$
x \leftarrow x + 100 \cdot d_x, \quad d_x \sim \mathcal{N}(0,1); \qquad
y \leftarrow y + 100 \cdot d_y, \quad d_y \sim \mathcal{N}(0,1)
$$ (trjsr_noise)

The 100 meters come from the grid cell edge length being roughly 100 meters. The downsample and distortion operators each take four probability levels $[0,\ 0.2,\ 0.4,\ 0.6]$, so each raw trajectory yields $4 \times 4 = 16$ low-quality variants, i.e. 16 training pairs $\langle I^{\mathrm{LR}}, I^{\mathrm{HR}} \rangle$.

```{note}
The construction order in the paper's main text is "downsample first, then add noise"; the composition order in the authors' `create_dataset` code is noise first, then downsampling — TrajDL follows the source code's order, with the same parameter grids for the two operators. The paper writes in terms of square images (LR 128×128 → HR 256×256, flattened to 32×32 for a 1024-dimensional vector); the authors' code uses Porto's actual rectangular region — LR 162×128 / HR 324×256, a 1280-dimensional embedding (= 32×40), with gray values $105 + n \times 50$ ($n$ the cell's point count, capped at 255) — all taken from the authors' code configuration.
```

### SISR and the embedding block

The generator $G_{\theta_g}$ (the SRResNet / Generator in the paper and code, corresponding to the SISR module in the figure) aims to restore $I^{\mathrm{LR}}$ into an $I^{\mathrm{SR}}$ as close to $I^{\mathrm{HR}}$ as possible, i.e. to maximize the conditional probability $P(I^{\mathrm{HR}} \mid I^{\mathrm{LR}})$. Existing SISR models are designed for photographic RGB images and are parameter-heavy; trajectory grayscale images have few textural details, so the authors build a lighter one: a 9×9 convolution + PReLU at the input, 3 residual blocks (16 channels), a 3×3 convolution + BN added to the shallow features, PixelShuffle ×2 upsampling, and a 9×9 convolution at the output (tanh scaled to [0,1]) — precisely the optimum "3 residual blocks × 16 convolutional kernels" configuration from the paper's parameter study (the authors' code defines 5 residual blocks but chains only 3 of them in forward, consistent with `num_residual_blocks=3` in the TrajDL implementation).

The embedding block $E_{\theta_e}$ (called the embed block in the paper, named `MyDiscriminator` in the authors' code, and `Discriminator` in TrajDL) progressively reduces resolution with max pooling and strided convolutions, then flattens to a one-dimensional vector:

$$
\mathbf{v}_{\mathrm{SR}} = E_{\theta_e}(I^{\mathrm{SR}}), \qquad
\mathbf{v}_{\mathrm{HR}} = E_{\theta_e}(I^{\mathrm{HR}})
$$ (trjsr_embed)

The reason not to compare SR images directly: an image has thousands of pixels, pixel-wise comparison is slow, and most pixels of a trajectory image are zero, so the redundancy is severe. The embedding serves both similarity retrieval and the loss function.

### Loss function and training

The similarity loss is defined on the embeddings (the subscript 1 denotes the L1 norm; the paper's prose says Euclidean distance, but both the formula and the subsequent argument are L1 — the formula prevails, and its $1/|\mathbf{v}|$ normalization is in fact omitted in the authors' code):

$$
l_{\mathrm{vec}} = \frac{1}{|\mathbf{v}|}\,\lVert \mathbf{v}_{\mathrm{SR}} - \mathbf{v}_{\mathrm{HR}} \rVert_{1}
$$ (trjsr_vec_loss)

L1 over L2 is chosen so that per-dimension disagreements keep their magnitude (the paper's example: the L1 of $[0.5,0.5,0.5,0.5]$ versus $[1,1,0,0]$ equals that of other splits, while L2 would give the former a smaller loss, when in fact the large disagreement in the first two dimensions is what best proves the vector's discriminative power). The perceptual loss is the pixel-level MSE:

$$
l_{\mathrm{MSE}} = \frac{1}{r^{2}WH} \sum_{x=1}^{rW} \sum_{y=1}^{rH} \Bigl( I^{\mathrm{HR}}_{x,y} - G_{\theta_g}\bigl(I^{\mathrm{LR}}\bigr)_{x,y} \Bigr)^{2}
$$ (trjsr_mse_loss)

where $r$ is the upscale factor and $WH$ the number of LR pixels. The weighted sum of the two is the **similarity-aware perceptual loss**:

$$
l_{\mathrm{SR}} = \lambda \cdot l_{\mathrm{MSE}} + \mu \cdot l_{\mathrm{vec}}
$$ (trjsr_sr_loss)

Each mini-batch alternates the two steps of Algorithm 1: with $G$'s output fixed, $\mathbf{v}_{\mathrm{SR}}$ and $\mathbf{v}_{\mathrm{HR}}$ are generated, stochastic gradient descent on $\frac{1}{n}\sum_i l^{(i)}_{\mathrm{vec}}$ first updates the embedding block, then stochastic gradient descent on $\frac{1}{n}\sum_i l^{(i)}_{\mathrm{SR}}$ updates $G$. Mapped onto the authors' code and the TrajDL implementation (`python/trajdl/algorithms/trjsr/`): the embedding block minimizes the summed-L1 distance between HR and SR (with the SR side's gradient truncated), and the generator's objective is $g = 0.1 \cdot l_{\mathrm{MSE}}^{\mathrm{sum}} + 1.0 \cdot l_{\mathrm{vec}}^{\mathrm{sum}}$ with the embedding components detached, so the generator's actual gradients come only from the image MSE term — corresponding to Algorithm 1's structure of "updating the embedding block and the SISR separately".

```{note}
Weights $\lambda = 0.1$, $\mu = 1$; Adam ($\beta_1 = 0.9$, $\beta_2 = 0.999$, $\epsilon = 10^{-8}$); learning rate $10^{-4}$; batch size 32; 90,000 training iterations ≈ 4 epochs — all from the paper's experimental setup. L1 beating L2 is confirmed by the paper's comparison experiments: on Porto, the L2-trained embedding reaches a mean rank of 94.759 at down-sampling rate 0.4 (L1: 12.806).
```

### Efficiency and experimental results

In the retrieval stage, one similarity computation is just an L1 distance between embeddings. In the paper's experiments, TrjSR attains the best mean rank of the seven methods on all datasets and degradation levels (compared against LCSS, EDR, EDwP, Fréchet, Hausdorff, t2vec):

  - **Clean data** (Porto, database 20k→100k, Table I): mean rank rises gently from 1.179 to 1.466, while t2vec goes 1.292→1.972 and Hausdorff 1.26→2.129 over the same range;
  - **Non-uniform sampling** (down-sampling rate $r_1$, $|D'_a \cup D'_b| = 100\mathrm{K}$, Table II): on Porto at $r_1 = 0.6$, TrjSR's mean rank is 43.636 versus 44.891 for the best baseline EDwP, with t2vec degrading to 184.508 — the RNN-based method falls first as sampling deteriorates;
  - **Noise** (perturbation rate $r_2$, Table III): TrjSR goes from 1.602 ($r_2=0.2$) to 2.169 ($r_2=0.6$) while t2vec goes 3.365→10.518 — the most robust to noise;
  - **Ablations**: image embeddings beat comparing images directly by MSE / SSIM (mean rank 1.041 vs MSE 1.063 and SSIM 1.341 on a 4k database, Table V — and the database was shrunk only because SSIM's computation cost was unaffordable); the SISR capacity peaks at the "3 residual blocks × 16 convolutional kernels" combination (Table IV).


## Training protocol (author-aligned)

| Item | Value |
|----|-----|
| Data | Porto (publicly available via UCI): ≥ 60 points and fully within the region; the first 200k trajectories split 80/20 into train/val, the following 101k used for evaluation |
| Optimizer | Adam, lr $10^{-4}$, batch 32; one optimizer each for G and D (GAN-style manual optimization); $\beta_1/\beta_2/\epsilon$ as in the paper |
| Epochs | capped at 10, EarlyStopping monitoring `val/vec_loss` (patience 3); the authors' code runs a fixed 90,000 iterations ≈ 4 epochs |
| Networks | Generator: 16 channels, 3 residual blocks, PixelShuffle ×2; embedding network: HR 256×324 → 1280-dimensional embedding |
| Images and degradation | HR 324×256 / LR 162×128 (grid ≈100 m / ≈200 m); distort × downsample each with four levels $[0, 0.2, 0.4, 0.6]$ for 16 combinations; the LR Parquet is pre-generated in preprocessing |
| Training samples | the first 80k train trajectories × 16 degradations = 1,280,000 pairs, 320,000 pairs on validation under the same basis (matching the actual truncation of the authors' `dataset.py`) |
| Model selection | ModelCheckpoint keeps the top-3 by minimum `val/vec_loss` + last; `run.sh` automatically evaluates the best one |
| Evaluation | mean rank over L1 distances of embeddings, 13 degradations + a database-size ablation; the evaluation-degradation generation uses fixed random seed 3 (per the authors' code basis) |
| Determinism | image generation is deterministic (same input, same output); the 5 seeds only cover weight initialization and DataLoader shuffling |

```{note}
The paper's experiments cover both the Porto and Chengdu datasets; the TrajDL reproduction covers Porto only. For the reproduction protocol and alignment details see the TrjSR section of `docs/supplementary/benchmarking.md`.
```


## Code examples

The TrjSR reproduction comprises three steps: preprocessing (filtering + pre-generating the 16 degraded LR trajectories) → SR GAN training → similarity-retrieval evaluation (evaluation-degradation generation → embedding extraction → mean rank). The one-shot script runs the whole flow in order:

```bash
bash scripts/benchmark/trjsr/run.sh
```

The author-protocol hyperparameters are in `scripts/benchmark/trjsr/configs/trjsr_pretrain.yaml`; for data requirements and step-by-step execution basis details see `scripts/benchmark/trjsr/README.md`. The intermediate-artifact root defaults to `WORK_DIR=/tmp/trjsr_dl`; on a dev machine, override it explicitly with `WORK_DIR=<dir> bash scripts/benchmark/trjsr/run.sh`.

```{tip}
1. TrjSR's reframing is the starting point of every design: a low-quality trajectory ≈ a low-resolution image (non-uniform sampling ≈ down-sampling, noise ≈ blur), so "imputing trajectories" becomes single-image super-resolution and similarity moves from point-pair comparison to embedding comparison.
2. The similarity-aware perceptual loss $l_{\mathrm{SR}} = \lambda \cdot l_{\mathrm{MSE}} + \mu \cdot l_{\mathrm{vec}}$ is the core: image reconstruction and embedding metric are trained jointly, with the embedding block both the carrier of the similarity loss during training and the exit for retrieval vectors at deployment — and the L1 choice for $l_{\mathrm{vec}}$ is backed by the paper's experiments.
3. The model serves immediately once trained: render the trajectory → $G$ → $E$ for a 1280-dimensional vector, and an L1 distance suffices to retrieve; it is extremely stable under noise-type degradation but still degrades markedly under heavy down-sampling (the paper's Table II trend).
4. **Declared deviation**: the TrajDL reproduction covers Porto only and, under the same evaluation matrix, is "more accurate and far more stable" than the anchor — the TrjSR section of `docs/supplementary/benchmarking.md` records verbatim: "**TrajDL is both more accurate and far more stable.** Overall mean rank improves from 28.54 → 14.01 (−51%), while std drops from 23.64 → 1.73 (−93%)"; the basis for the 16 training degradations / 13 evaluation-degradation settings is that section.
```
