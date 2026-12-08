# TrajMamba

[[NeurIPS'25] TrajMamba: An Efficient and Semantic-rich Vehicle Trajectory Pre-training Model](https://arxiv.org/pdf/2510.17545)


## Abstract

Vehicle GPS trajectories record a vehicle's movement over a period and carry *travel semantics* — movement patterns (movement pattern, e.g. turning, accelerating, going straight) and travel purposes (travel purpose, e.g. commuting). Mining travel semantics supports downstream tasks such as trajectory prediction, travel-time estimation, anomaly detection, similarity retrieval, and trajectory clustering. The paper summarizes the obstacles to efficiently obtaining travel semantics in two points:

  1. **Extracting travel purpose is computationally expensive**: travel purpose is tied to the functions of the road segments and points-of-interest (point-of-interest, POI) a trip passes, and those functions are encoded in textual addresses and descriptions — a language model (language model, LM) can extract the functional semantics, but LMs are typically orders of magnitude larger than trajectory learning models, and direct integration significantly drives up compute cost;
  2. **Redundant points hurt both efficiency and quality**: vehicle trajectories are sampled at high frequency, and redundant points from stops and constant-speed driving both reduce encoding efficiency and degrade embedding quality; existing compression methods are mostly rule- or geometry-based (Douglas-Peucker, Visvalingam-Whyatt) with high time complexity, leaving efficient learnable trajectory compression an open problem.

The authors therefore propose **TrajMamba**, whose contributions are:

  1. Propose the **Traj-Mamba Encoder**: $L$ stacked Traj-Mamba blocks, each combining GPS-SSM and Road-SSM, two multi-input selective state space model (SSM) branches that jointly model the GPS and road-network views of a trajectory, capturing long-range spatio-temporal associations with linear time complexity;
  2. Propose **Travel Purpose-aware Pre-training**: build road/POI dual text views of trajectories with a text encoder and inject travel purpose into trajectory embeddings through contrastive learning, adding zero overhead to embedding computation;
  3. Propose **Knowledge Distillation Pre-training**: a learnable mask generator identifies key trajectory points to compress trajectories, and a teacher network then aligns the compressed representation with the full-trajectory embeddings, yielding efficient compressed-trajectory embeddings;
  4. Outperform 9 SOTA baselines on 2 real datasets and 3 downstream task families: average relative improvements of 18.28%, 27.89%, and 17.68% on the three tasks (in the order the paper's main text introduces them: destination prediction DP, arrival-time estimation ATE, similar trajectory retrieval STS); on efficiency, the embedding time (1.721/3.918 seconds, chengdu/xian) is the shortest among the ten compared methods in the paper's efficiency table (Tab. 4), matching the lightness and embedding speed of RNN methods such as t2vec and Trembr.


## Preliminaries

**Road network**. The road network is modeled as a directed graph $G=(V,E)$: nodes $v_i\in V$ are road-segment intersections or endpoints, edges $e_i\in E$ are the road segments connecting two nodes, and each edge is defined by its start/end nodes and a textual description (road name and type): $e_i=(v_j,v_k,\mathrm{desc}^{\mathrm{Road}}_i)$.

**Vehicle trajectories and points of interest**. A vehicle trajectory is a timestamped location sequence $T=\langle\tau_1,\tau_2,\dots,\tau_n\rangle$ with $n$ points, where each point $\tau_i=(g_i,e_i,t_i)$ consists of the GPS coordinate $g_i=(\mathrm{lng}_i,\mathrm{lat}_i)$, the matched road segment $e_i$, and the timestamp $t_i$. A point of interest is $p_i=(g_i,\mathrm{desc}^{\mathrm{POI}}_i)$, where $\mathrm{desc}^{\mathrm{POI}}_i$ is a text description with name, type, and address.

**Task formalization**. Vehicle trajectory learning aims to construct a model $f_\Theta$ ($\Theta$ the learnable parameters) that computes an embedding $e_T=f_\Theta(T)$ for a given trajectory $T$: $e_T$ captures $T$'s travel semantics, and attaching a prediction module serves downstream applications.

**Structured state space models**. Inspired by a pair of linear ordinary differential equations, an SSM maps a one-dimensional input function $x(t)\in\mathbb{R}$ to an output $y(t)\in\mathbb{R}$ via an intermediate hidden state $h(t)\in\mathbb{R}^N$:

$$
h'(t) = A\,h(t) + B\,x(t), \qquad y(t) = C\,h(t)
$$ (trajmamba_ssm_ode)

where $A\in\mathbb{R}^{N\times N}$, $B\in\mathbb{R}^{N\times 1}$, and $C\in\mathbb{R}^{1\times N}$ are the hidden-state, input, and output mapping matrices. Applied to discrete sequences, a timescale parameter $\Delta$ is introduced and the continuous parameters are discretized via the zero-order hold (ZOH) as $\bar{A}=\exp(\Delta A)$, $\bar{B}=(\Delta A)^{-1}(\exp(\Delta A)-I)\cdot\Delta B$, yielding the discrete recurrence:

$$
h_t = \bar{A}\,h_{t-1} + \bar{B}\,x_t, \qquad y_t = C\,h_t
$$ (trajmamba_ssm_disc)

Eq. ({eq}`trajmamba_ssm_disc`) can be expanded into a convolution for parallel training thanks to its linear time-invariant (LTI) nature. Mamba2 further proposes the multi-input SSM: rearrange the input $x_t\in\mathbb{R}^D$ into $H$ heads, and the recurrence for head $i$ (when $D/H=1$) is

$$
h_{t,i} = \bar{A}_i I\,h_{t-1,i} + \bar{B}_i\,x_{t,i}, \qquad y_{t,i} = C\,h_{t,i}
$$ (trajmamba_ssm_multiinput)

where $h_t\in\mathbb{R}^{H\times N}$, $\bar{A}\in\mathbb{R}^{H}$, $\bar{B}\in\mathbb{R}^{H\times N}$, and $I\in\mathbb{R}^{N\times N}$ is the identity; the output $y_t\in\mathbb{R}^{H\times\frac{D}{H}}$ is rearranged back to $y_t\in\mathbb{R}^{D}$. The LTI form guarantees efficiency but cannot focus on inputs dynamically by content — the selective SSM makes the parameters $B$, $C$, $\Delta$ depend on the input $x\in\mathbb{R}^{L\times D}$:

$$
B = \mathrm{Linear}(x), \quad C = \mathrm{Linear}(x), \quad \Delta = \sigma_\Delta\bigl(\mathrm{Linear}(x) + b_\Delta\bigr)
$$ (trajmamba_selective)

so every token owns input-dependent parameters and inputs are selectively processed or ignored, while hardware-efficient algorithms keep the complexity linear in sequence length. TrajMamba's encoder builds precisely on such selective scanning; the notation of its formulas ($S_T$, $\sigma_\Delta$, $b_\Delta$, etc.) follows the paper.


## The TrajMamba Algorithm

TrajMamba's overall framework is shown in [Figure 1](#trajmamba-arch) and proceeds in three steps: ① the Traj-Mamba Encoder encodes trajectories to capture movement patterns; ② travel purpose-aware pre-training aligns the embeddings with the trajectory's road/POI text views, and after pre-training the encoder weights are frozen to serve as the teacher model; ③ knowledge distillation pre-training compresses trajectories with the learnable mask generator and aligns the compressed representation with the teacher's full-trajectory embeddings.

```{figure} ../_static/images/trajmamba_framework.jpg
:alt: TrajMamba framework: (a) travel purpose-aware pre-training, (b) knowledge distillation pre-training
:align: center
:width: 660px
:name: trajmamba-arch

Figure 1. TrajMamba framework: (a) travel purpose-aware pre-training, (b) knowledge distillation pre-training (source: [TrajMamba paper](https://arxiv.org/pdf/2510.17545))
```

### The Traj-Mamba encoder

The encoder stacks $L$ Traj-Mamba blocks (structure in [Figure 2](#trajmamba-block), Figure 2 of this page). Given a trajectory $T$, two latent vector sequences $Z_T^G, Z_T^R \in \mathbb{R}^{n\times\frac{E}{2}}$ are first extracted per point as the first block's input ($E$ is the trajectory embedding dimension): the GPS view uses 3 features — the coordinate, the time difference $\Delta t_i$ relative to $t_1$, and the minute-level timestamp; the road-network view uses 4 features — the road-segment ID, day-in-week, hour-in-day, minute-in-hour. The embedding scheme is in Appendix H (Eq. {eq}`trajmamba_feat_embed` of this page): coordinates and time features pass through learnable Fourier encoding layers, and road segments through the index lookup embedding layer $E_{\mathrm{idx}}$:

$$
z_i^{G} = \mathrm{Linear}(g_i) + \mathrm{Linear}\bigl(\mathrm{Cat}(\mathrm{Fourier}(t_i^{\mathrm{dur}}))\bigr); \quad
z_i^{R} = \mathrm{Linear}\bigl(E_{\mathrm{idx}}(e_i)\bigr) + \mathrm{Linear}\bigl(\mathrm{Cat}(\mathrm{Fourier}(t_i^{\mathrm{cyc}}))\bigr)
$$ (trajmamba_feat_embed)

where $t_i^{\mathrm{dur}}$ are the two duration features (minute difference from $t_1$, minute-level timestamp), $t_i^{\mathrm{cyc}}$ the three cyclic features (day-in-week, hour-in-day, minute-in-hour), and $\mathrm{Cat}$ vector concatenation. Additionally, speed, acceleration, and movement angle are computed per point into the higher-order movement behavior feature sequence $S_T\in\mathbb{R}^{n\times 3}$ (concatenated after min-max normalization, with the last point set to 0).

```{figure} ../_static/images/trajmamba_block.jpg
:alt: Traj-Mamba block structure: GPS-SSM and Road-SSM dual branches
:align: center
:width: 520px
:name: trajmamba-block

Figure 2. Traj-Mamba block structure: GPS-SSM is parameterized by the higher-order movement features, Road-SSM by the GPS branch's output, and the two streams fuse via dot-product gating (source: [TrajMamba paper](https://arxiv.org/pdf/2510.17545))
```

Inside a block, the GPS-SSM branch passes the input $Z_{i-1}^G$ through a linear layer and a 1-D causal convolution (SiLU activation $\sigma$) to capture local dependencies, giving $X_i^G\in\mathbb{R}^{n\times E}$. The hidden-state mapping matrix $A\in\mathbb{R}^{H}$ is randomly initialized and learnable, while the other three parameter matrices are computed from the higher-order movement feature sequence $S_T$ — exactly the instantiation of the selection mechanism of Eq. ({eq}`trajmamba_selective`) with $S_T$ as input:

$$
B = \mathrm{Linear}(S_T), \quad C = \mathrm{Linear}(S_T), \quad \Delta = \sigma_\Delta\bigl(\mathrm{Linear}(S_T) + b_\Delta\bigr)
$$ (trajmamba_gps_select)

where $\sigma_\Delta$ is the Softplus activation and $b_\Delta$ the bias parameter of $\Delta$; $B,C\in\mathbb{R}^{n\times N}$ ($N$ the state dimension) and $\Delta\in\mathbb{R}^{n\times H}$ ($H$ the number of heads). The paper abbreviates this parameterization as $B,C,\Delta=\mathrm{Param}(S_T)$: it extends the GPS-SSM's state space onto higher-order movement behaviors, precisely controlling how movement-behavior changes influence the selective processing of the GPS input embeddings. The GPS-SSM then produces the output $Y_i^G\in\mathbb{R}^{n\times E}$.

The Road-SSM branch proceeds similarly: the input $Z_{i-1}^R$ passes through a SiLU-activated linear layer into $X_i^R\in\mathbb{R}^{n\times E}$, but its state space extends onto the trajectory's geographic space — its parameters are instantiated from the GPS branch's output, i.e. $B',C',\Delta'=\mathrm{Param}(Y_i^G)$, computing $Y_i^R\in\mathbb{R}^{n\times E}$ the same way. The block's outputs are

$$
Z_i^{G} = \mathrm{Linear}\bigl(\mathrm{RMSNorm}(Y_i^{G} \odot X_i^{R})\bigr), \qquad
Z_i^{R} = \mathrm{Linear}(Y_i^{R})
$$ (trajmamba_block_out)

where $\odot$ is element-wise multiplication: the road-network-side signal $X_i^R$ dot-product-gates $Y_i^G$, implementing feature selection at the road-network view level. $Z_i^G, Z_i^R$ have the same shapes as the block inputs and pass to the next block; the last block's outputs $Z_L^G, Z_L^R$ are concatenated and average-pooled into the trajectory embedding $z_T\in\mathbb{R}^{E}$.

### Travel purpose-aware pre-training

This stage (Figure 1(a)) first models the trajectory's road/POI text views to extract travel purpose, then aligns the encoder output with the two views via contrastive learning. Given $T$ and the road network $G$, each trajectory point is matched to its geographically nearest POI, and the shared pre-trained text embedding module $E_{\mathrm{text}}$ (OpenAI text-embedding-3-large in the paper) yields initial text embeddings of road segments and POIs, $z_{e_i}, z_{p_i}\in\mathbb{R}^{E}$; the embeddings are then updated by aggregating local information from neighboring road segments/POIs and global information from the endpoints $\tau_1,\tau_n$ (a residual connection retains the original text information), with each unique POI additionally given a learnable index embedding $E_{\mathrm{Pid}}(p_i)$:

$$
\tilde{z}_{e_i} = z_{e_i} + \mathrm{Agg}_{\mathrm{Road}}\bigl(z_{e_j}, z_{e_1}, z_{e_n} \mid j \in \mathcal{N}_i\bigr); \quad
\tilde{z}_{p_i} = z_{p_i} + \mathrm{Agg}_{\mathrm{POI}}\bigl(z_{p_j}, z_{p_1}, z_{p_n} \mid j \in \mathcal{N}'_i\bigr) + E_{\mathrm{Pid}}(p_i)
$$ (trajmamba_view_agg)

where $\mathcal{N}_i,\mathcal{N}'_i$ are the neighbor sets of $e_i$ and $p_i$ (the POI neighborhood takes the nearest 10 within radius $R=300$ meters). The embedding sequences $\langle\tilde z_{e_1},\dots,\tilde z_{e_n}\rangle$ and $\langle\tilde z_{p_1},\dots,\tilde z_{p_n}\rangle$ each pass through 2 Mamba2 blocks and average pooling, giving the trajectory's road view $z_T^{\mathrm{Road}}$ and POI view $z_T^{\mathrm{POI}}$.

In contrastive learning, the embedding $z_{T_i}$ of trajectory $T_i$ in a batch $B$ is the Anchor, its two views are positives, and other trajectories' views in the batch are negatives; the InfoNCE losses $L_T^{\mathrm{Road}}$ and $L_T^{\mathrm{POI}}$ are applied to the two views respectively (the temperature parameters are log-parameterized multiplicative scalars optimized directly during training), and the total loss is

$$
\mathcal{L}_T = \tfrac{1}{2}\bigl(L_T^{\mathrm{Road}} + L_T^{\mathrm{POI}}\bigr)
$$ (trajmamba_clip_loss)

After pre-training the encoder weights are frozen as the next step's teacher model — travel purpose is thereby injected into $z_T$, while embedding computation itself carries no text-module overhead.

### Knowledge distillation pre-training

This stage (Figure 1(b)) first compresses trajectories with the learnable mask generator, then aligns the student encoder's output — its weights loaded from the teacher — with the teacher's full-trajectory embeddings. The mask generator first removes explicitly redundant points by rule filtering (intermediate stop points, constant-speed points on the same segment), giving a preprocessed trajectory $\tilde T^{\mathrm{pre}}$ of length $n'\le n$; for each point, the point-level mask comes from a sparse stochastic gate $g(\cdot)$: $m_i=g(\mu_i)=\max\bigl(0,\min(1,\mu_i+\epsilon)\bigr)$, with noise $\epsilon\sim\mathcal{N}(0,\delta^2)$ injected during training and removed at test time, $\delta$ fixed throughout. The gating parameter $\mu$ is built by a lightweight Mamba block using temporal correlations among features with Sigmoid temperature scaling:

$$
\mu = \mathrm{MeanPool}\bigl(\hat{\mu} \odot \mathrm{Sigmoid}(\mathrm{Mamba}(\tilde{T}^{\mathrm{pre}}))\hat{\mu}\bigr)
$$ (trajmamba_gate_mask)

where $\hat{\mu}$ is a randomly initialized learnable parameter. Filtering by the mask $m$ yields the compressed trajectory $\tilde T$, and the student encoder's output $\tilde z_T$ on it is the trajectory embedding serving downstream tasks.

The distillation alignment uses the MEC loss (maximum entropy coding, following the infomax principle), maximizing the information the compressed representations $\tilde Z=\{\tilde z_{T_i}\}$ carry about the teacher's full-trajectory embeddings $Z=\{z_{T_i}\}$:

$$
\mathcal{L}_T^{\mathrm{MEC}} = -\mathrm{trace}\Bigl(\frac{B+E}{2}\sum_{k=1}^{K}\frac{(-1)^{k+1}}{k}\Bigl(\frac{E}{B\,\epsilon^{2}}\,Z^{\top}\tilde{Z}\Bigr)\Bigr)
$$ (trajmamba_mec_loss)

where $K$ is the Taylor expansion order and $\epsilon$ the decoding error bound (hyper-parameters follow the MMTEC settings). Eq. ({eq}`trajmamba_mec_loss`) is transcribed verbatim from the paper's layout, with two erratum notes (span-level re-verification evidence in the errata section of the task-7 report): first, the leading term is the whole stacked fraction $\frac{B+E}{2}$ of the numerator $B+E$ (the numerator and denominator midpoints differ by only 0.2 pt), not $B+\frac{E}{2}$; second, the paper's original typesetting of the $\Sigma$ general term has no $k$-th power after the final parenthesis — in the span dump only `,` and the equation tag `(5)` follow `))`, with no small superscript — judged a typographical omission of the Taylor term's $k$-th power. The authors' `mec()` (verbatim identical between the Baselines anchor and the TrajDL implementation) genuinely computes $c^k$ on the implementation basis (loop body `power = mm(power, c)`; `lamda_inv` is the reciprocal schedule of the paper's coefficient $\frac{E}{B\,\epsilon^{2}}$), and the series becomes equivalent to the code once the summands carry the $k$-th power:

$$
\sum_{k=1}^{K}\frac{(-1)^{k+1}}{k}\Bigl(\frac{E}{B\,\epsilon^{2}}\,Z^{\top}\tilde{Z}\Bigr)^{k}
$$

While satisfying view consistency between $\tilde Z$ and $Z$ (both derived from $T$), this loss maximizes the entropy of $\tilde Z$, strengthening the compressed representation's generalization across downstream tasks. The mask is additionally constrained by a Gaussian error function (erf) on the compressed trajectory length to guarantee encoding efficiency:

$$
\mathcal{L}_T^{\mathrm{mask}} = \mathrm{Mean}\Bigl(\frac{1}{2} + \frac{1}{2}\,\mathrm{erf}\bigl(\langle \mu_{T_1}, \mu_{T_2}, \cdots, \mu_{T_B} \rangle / (\sqrt{2}\,\delta)\bigr)\Bigr)
$$ (trajmamba_mask_loss)

where $\mu_{T_i}$ is the mask-generator parameter for $T_i$ computed by Eq. ({eq}`trajmamba_gate_mask`). The total knowledge-distillation loss is a balanced combination of the two objectives:

$$
\mathcal{L}'_T = \tfrac{1}{2}\bigl(\mathcal{L}_T^{\mathrm{MEC}} + \mathcal{L}_T^{\mathrm{mask}}\bigr)
$$ (trajmamba_kd_loss)

```{note}
The mechanisms, losses, and figure notation of the two pre-training stages (Mask Generator, Load Weight, Pos+/Neg−) are all quoted from the paper §4; among the hyper-parameter values, $K$ and $\epsilon$ are not given numerically in the paper (following the MMTEC settings), and the values actually used come from the authors' code configuration — see the training protocol table below. The constant factor $\frac{B+E}{2}$ in Eq. ({eq}`trajmamba_mec_loss`) belongs to the paper's original formula but has no counterpart in the authors' `mec()` (nor in code with $B+\frac{E}{2}$); it is a constant with zero gradient and does not affect the mechanism statement.
```

### Complexity and efficiency

Inference time complexity is $O(n'd^2 + \tilde n d E + L\tilde n E^2)$ ($d$ the number of mask-generator input features, $\tilde n$ the compressed trajectory length, $n',\tilde n\propto n$): linear in the trajectory length $n$, avoiding the baselines' quadratic terms — JGRM incurs $O(m^2)$ from its Transformer module and START depends on $O(n^2)$. In the paper's efficiency comparison (Tab. 4) TrajMamba's embedding time is 1.721/3.918 seconds (chengdu/xian), the shortest of the ten compared methods, with a model size of 5.407/5.182 MB on par with RNN methods; the paper's dedicated analysis (§5.5 "Quantitative Study on Knowledge Distillation Pre-training Loss Weights", Tab. 6, chengdu) of the MEC loss (Eq. {eq}`trajmamba_mec_loss`) and mask loss (Eq. {eq}`trajmamba_mask_loss`) weights gives four weight pairs $(1.0,0.0)/(0.7,0.3)/(0.3,0.7)/(0.5,0.5)$ with embedding times 1.944/1.731/1.692/1.721 seconds, and the original sentence's basis for $(0.5,0.5)$ is "achieving the best comprehensive downstream performance and efficient encoding time" — all embedding-time figures above are the paper's original values; the paper also honestly notes its training time is not the shortest, but pre-training adds no burden to embedding, and in real applications embedding efficiency matters more, making the extra training time worthwhile.


## Training Protocol (Author-Aligned)

| Item | Value |
|----|-----|
| Key hyper-parameters | $L=5$, $E=256$, $N=32$, $H=4$ (paper experimental settings; corresponding to the authors' config `d_model=256`, `n_layer=5`, `d_state=32`, `headdim=64`) |
| Two-stage pre-training | TrajCLIP contrastive pre-training and MEC distillation pre-training, 15 epochs each, Adam (paper basis); learning rates $10^{-3}$ / $10^{-4}$ (consistent with the authors' config `lr_1`/`lr_2`) |
| batch size | 16 (the paper's main text says $B=128$; the reproduction takes 16 from the released settings config file) |
| MEC loss hyper-parameters | $K=5$, $\epsilon=512$, projection head 256, warmup 5 epochs, loss weight 0.5 (the paper only states following the MMTEC settings; values from the authors' code configuration `MEC_config`) |
| POI neighborhood | radius $R=300$ m, at most 10 neighbors; aggregation weight hyper-parameters $\alpha=1.0$, $\beta=0.5$ (Appendix B.1) |
| Fine-tuning / destination prediction | drop the last 5 trajectory points to predict the destination; fine-tuning ≤20 epochs, val acc@1 early stopping (patience 5); search uses the pre-training weights (authors' setting-1 semantics) |
| Corpus preprocessing | after three-hop resampling, drop trajectories with <5 or >120 points; split 8:1:1 by departure time |
| Precision | FP32 — model construction passes `dtype=torch.float32` explicitly, the training driver uses no autocast |
| mamba dependency | `trajdl[mamba]` extras lazily load mamba_ssm; pyproject pins mamba-ssm==2.2.4 / causal-conv1d==1.5.0.post8 (triton kernels, required on GPU) |

```{note}
The TrajDL implementation (`python/trajdl/algorithms/trajmamba/`) is aligned bit-for-bit with the authors' source semantics (including the teacher-embeds generation order of the two-stage pre-training and the early-stopping and search-weight basis), with the data side switched to the columnar TripColumnarStore; the reproduction protocol (with alignment details and measured numbers) is in the TrajMamba section of `docs/supplementary/benchmarking.md`.
```


## Code Example

Reproducing TrajMamba takes two steps: first the columnar preprocessing from the authors' processed artifacts, then one-shot pre-training → fine-tuning → testing (→ retrieval). The one-shot script (`CITY=chengdu` / `xian` switches between the twin same-named city configurations under `scripts/benchmark/trajmamba/configs/`):

```bash
CITY=chengdu AUTHOR_PROCESSED_DIR=/path/to/processed_data DATA_DIR=/path/out \
    bash scripts/benchmark/trajmamba/run.sh
```

Data requirements, step-by-step execution, the local_test smoke, and other basis details are in `scripts/benchmark/trajmamba/README.md`. The training-artifact root defaults to `WORK_DIR=/tmp/trajmamba_dl`; on a development machine override it explicitly with `WORK_DIR=<dir> bash scripts/benchmark/trajmamba/run.sh` (the script already supports this environment variable, with ckpt/metrics landing under `${WORK_DIR}/output/${CITY}`).

```{tip}
1. TrajMamba's three-stage design treats one pain point each: the Traj-Mamba block (dual selective SSM + dot-product gating) jointly models the GPS/road-network views to capture movement patterns; the text views appear only during pre-training, so embedding computation carries zero extra burden; the mask generator leaves redundancy in the training set and efficiency in inference.
2. The selective scan's "input-dependent parameters" carry information between the branches: GPS-SSM's parameters are computed from the higher-order movement features $S_T$, and Road-SSM's from the GPS branch's output $Y_i^G$ — the dual-view interaction happens at the parameterization level, not by feature concatenation.
3. Beware of the evaluation basis: search (similar trajectory retrieval) uses the pre-training weights rather than the fine-tuning weights (authors' setting-1 semantics), separate from the dest task's fine-tuning basis.
4. **Declared deviation**: the authors' dataset and training protocol are unpublished — "the authors' release ships only a small local_test sample, with no full data or training protocol; both sides consume the UniTE-released chengdu/xian same data for the comparison", the paper's numbers do not participate in the alignment verdict, which defers to the reproduction comparison against the authors' reference implementation; the reproduction side has two further authors'-code issues ("the author release's search entry crashes outright (SearchPadder 8-column numeric layout; fixed as a Declared deviation); the author code has no seed control"); the reproduction verdict is in the TrajMamba section of `docs/supplementary/benchmarking.md`.
```
