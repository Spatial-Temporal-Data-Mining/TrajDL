# UniTraj

[[NeurIPS'25] UniTraj: Learning a Universal Trajectory Foundation Model from Billion-Scale Worldwide Traces](https://arxiv.org/pdf/2411.03859)


## Summary

Trajectory data is the foundational data source for understanding movement patterns, yet existing trajectory modeling methods suffer from three recurring limitations (the paper's summary of prior work):

  1. **Task specificity**: designed for a single task — switching tasks requires major changes to both architecture and training pipeline;
  2. **Regional dependency**: the model is tied to its training region and fails when moved to cities with different travel patterns and road structures;
  3. **Data sensitivity**: real trajectories are noisy, unevenly sampled, and contain gaps, so models are sensitive to data quality and need extensive task-specific preprocessing.

Taking inspiration from how pre-trained foundation models unified multiple tasks in NLP/CV, the authors propose the **universal trajectory foundation model UniTraj** — it consumes only the three minimal pieces of trajectory information (longitude, latitude, timestamp) and depends on no region-bound features such as POIs or road networks. The paper's contributions:

  1. The **WorldTrace** dataset: 2.45 million trajectories and 8.8 billion raw GPS points covering 70 countries (data sourced from OpenStreetMap GPS traces, spanning 2021-08 to 2023-12; after normalization to 1 point per second each trajectory averages about 358 points, with an average duration of about 6 minutes, distance of 5.73 km, and speed of 48.0 km/h), providing — and open-sourcing — the geographic diversity cross-domain modeling requires;
  2. Two pre-training strategies — **Adaptive Trajectory Resampling** ATR and **Self-supervised Trajectory Masking** STM — that let the model learn robustly on heterogeneous trajectories that differ in sampling rate, length, and quality;
  3. A tailored, flexible **encoder-decoder** architecture (a RoPE Transformer) pre-trained with masked reconstruction as the proxy task, adapted zero-shot or fine-tuned via adapters to trajectory recovery, prediction, classification, generation, and more; it beats all compared methods across the board on six real-world datasets under both zero-shot and fine-tuned settings, and scales well with corpus size, diversity, and parameter settings.


## Preliminaries

**Trajectories and trajectory datasets**. The paper defines a trajectory of length $n$ as a sequentially sampled GPS point sequence in which each point carries a longitude, a latitude, and a timestamp, with a sampling interval between consecutive points:

$$
\mathcal{T} = \{\,p_1, p_2, \dots, p_n\,\}, \qquad p_i = \langle\,lng_i,\; lat_i,\; t_i\,\rangle, \qquad \Delta t_i = t_i - t_{i-1}
$$ (unitraj_traj_def)

where $i = 2, \dots, n$; the sampling interval may be uniform or fluctuate wildly with the collecting device and environment — precisely what the downstream pre-training strategies must absorb. A trajectory dataset is a set of trajectories $\mathcal{D} = \{\mathcal{T}_1, \mathcal{T}_2, \dots, \mathcal{T}_{|\mathcal{D}|}\}$, with datasets differing in geographic coverage, sampling rate, and quality.

**Task formalization: universal trajectory modeling**. Given a trajectory set $\mathcal{D}$, the goal is to learn a function projecting raw trajectories to $d$-dimensional representations:

$$
\mathcal{F}:\, \mathcal{T} \mapsto h \in \mathbb{R}^d
$$ (unitraj_goal)

corresponding to $F: \tau \mapsto h \in \mathbb{R}^d$ in the paper's Problem Statement (the $\mathcal{T}, h$ notation here is unified with the rest of this page's formulas). Beyond capturing intrinsic spatio-temporal patterns, $\mathcal{F}$ must additionally have three capabilities: task adaptability (classification/prediction/anomaly detection, etc.), region independence (zero-shot generalization to unfamiliar geographic settings), and resilience to data-quality variation — handling uneven sampling, variable lengths, and noise without heavy preprocessing or per-task architectural changes.


## The UniTraj algorithm

UniTraj works end to end as shown in [Figure 1](#unitraj-overview): WorldTrace data construction → the ATR + STM pre-training strategies → the spatio-temporal tokenized encoder-decoder architecture → downstream tasks attached via adapters. The method answers three questions — where the data comes from (§WorldTrace), how the pre-training signal is constructed (§pre-training strategies), and how the architecture is built (§universal trajectory modeling).

```{figure} ../_static/images/unitraj_overview.jpg
:alt: UniTraj overview: the WorldTrace dataset, pre-training strategies, architecture, and downstream tasks
:align: center
:width: 660px
:name: unitraj-overview

Figure 1. UniTraj overview: the pre-trained UniTraj serves as the backbone, and training per-region, per-task adapters suffices to serve downstream tasks (source: [the UniTraj paper](https://arxiv.org/pdf/2411.03859))
```

### The WorldTrace dataset

The raw trajectories come from OpenStreetMap GPS traces (contributions uploaded 2021–2023 and tagged as motorized travel, in GPX format). The preprocessing pipeline has three steps: **normalization** — raw data runs up to 10 Hz and is uniformly resampled to 1 point per second, leaving room for the secondary resampling during training; **filtering** — dropping short trips with fewer than 32 points or under 100 m of travel, GPS outliers with suspected speeds above 120 km/h, and distance/loop outlier trajectories; **correction** — map matching aligns the raw GPS points to the road network, fixing positioning errors from building occlusion and multipath effects.

### Pretraining strategies

Pre-training uses no task annotations; the signal comes from two complementary strategies: resampling + masked reconstruction.

**Adaptive Trajectory Resampling ATR**. Real trajectories differ in sampling interval and length across devices and collection standards, and features learned under a single sampling regime transfer poorly. ATR has two components. The first is **dynamic multi-scale resampling**: a logarithmic function of the trajectory length $n$ sets the retention ratio $R(n)$, preserving detail on short trajectories and compressing long ones efficiently:

$$
R(n) = R_{\min} + (1 - R_{\min}) \cdot \frac{\ln\,(n - n_{\min} + 1)}{\ln\,(n_{\max} - n_{\min} + 1)}, \qquad n_{\min} < n < n_{\max}
$$ (unitraj_atr_ratio)

where $n_{\min}$ and $n_{\max}$ are the "short/long" trajectory length thresholds and $R_{\min}$ the minimum sampling ratio. The display formula above follows the paper's main-text Eq. (2) (its domain $n_{\min} < n < n_{\max}$, stated in the same main-text paragraph, has been added to the display). Appendix B.1 writes the same strategy in full piecewise form (paper Eqs. (7)–(8)), with the normalization factor $\phi(n)$ being the logarithmic fraction above: $R(n) = 1$ (full retention) when $n \le n_{\min}$, $R(n) = 1 - (1 - R_{\min})\,\phi(n)$ when $n_{\min} < n < n_{\max}$, and $R(n) = R_{\min}$ when $n \ge n_{\max}$. The authors' released `logarithmic_sampling_ratio` code matches Appendix Eq. (7) (identical three-way branching, with the middle branch's return value passed through a `max(ratio, min_ratio)` floor). The main-text Eq. (2), Appendix Eq. (7), and the authors' code disagree on the monotone direction of $R(n)$: the former rises from $R_{\min}$ to 1 as $n$ grows, the latter two fall from 1 to $R_{\min}$; this page's display formula follows the main text, while actual execution follows the code basis (consistent with the main text's wording "short trajectories keep detail, long trajectories get a compressed ratio"). The paper justifies the logarithmic form from an information-theoretic angle: trajectory information grows sub-linearly with length ($I(\mathcal{T}) \propto n^{\alpha}$, $0 < \alpha < 1$, paper Eq. (12)), the per-point information density $D(n) \propto n^{\alpha-1}$ decays accordingly, and the optimal sampling ratio should track this decay (Eq. (18)); the logarithmic form's derivative in the middle domain, $\mathrm{d}R/\mathrm{d}n \propto 1/n$ (Eq. (19)), is approximately of the same order as the optimal ratio's derivative $\mathrm{d}R_{\mathrm{opt}}/\mathrm{d}n \propto n^{\alpha-2}$ (Eq. (20)). The second component is **interval-consistent resampling**: within each trajectory, points are selected at the uniform time interval $\Delta t$, regularizing irregular sampling into a regular time structure:

$$
\mathcal{T}' = \{\, p_{k_j} \mid k_j = 1 + (j-1)\,\Delta t, \;\; j = 1, 2, \dots, m \,\}
$$ (unitraj_atr_interval)

**Self-supervised Trajectory Masking STM**. Given the resampled trajectory $\mathcal{T}'$, the masking function replaces a ratio $r$ of the points with the `[MASK]` marker:

$$
\tilde{\mathcal{T}} = \mathcal{M}(\mathcal{T}', r) = \{\, p_1, \dots, [\mathrm{MASK}]_{i \in I}, \dots, p_n \,\}, \qquad I \subseteq \{1, 2, \dots, n\}, \;\; r = |I| / n
$$ (unitraj_stm_mask)

Four complementary mask-position strategies each simulate one class of real data loss (cf. the Random/Block/KeyPoints/LastN four branches of the Trajectory Masking module in the [Figure 2](#unitraj-arch) architecture diagram; the schematic is the paper's Appendix Fig. 7): random masking samples uniform positions, simulating transient sensor failures; block masking conceals contiguous segments, simulating tunnel/urban-canyon style continuous signal loss; key-point masking uses the Ramer-Douglas-Peucker algorithm to find the turning structural points that define the trajectory's shape; last-N masking conceals the trajectory tail, directly simulating the prediction task:

$$
I_{\mathrm{rand}} \sim \mathrm{Uniform}(\{1, 2, \dots, n\}); \qquad I_{\mathrm{block}} = \{\,k, k+1, \dots, k+b-1\,\}
$$ (unitraj_stm_rand_block)

$$
I_{\mathrm{key}} = \{\, p_k \mid d_{\max}(p_k,\, \overline{p_1 p_n}) > \epsilon \,\}; \qquad I_{\mathrm{last}} = \{\, n-N+1,\, n-N+2, \dots, n \,\}
$$ (unitraj_stm_key_last)

where $d_{\max}(p_k, \overline{p_1 p_n})$ is the maximum perpendicular distance from point $p_k$ to the line joining the first and last points and $\epsilon$ is the threshold (selected recursively by RDP, see the paper's Algorithm 1). During training the four strategies are mixed and drawn with fixed probabilities — 0.7, 0.15, 0.05, 0.1 for Random Masking, Key Points Masking, Block Masking, and Last N Masking respectively (paper Table 5, cross-validated by the 0.7 / 0.85 / 0.9 strategy-routing thresholds in the authors' `utils/dataset.py`); each strategy first determines the number of masked points as $\lfloor r \cdot \text{len} \rfloor$ ($r = 0.5$), and if the target count is not reached, remaining positions are filled in randomly (this fill-in rule is not in the paper's Table 5 and is taken from the authors' code configuration).

### Universal trajectory modeling

The architecture is shown in [Figure 2](#unitraj-arch): spatio-temporal tokenization + a RoPE Transformer encoder + an MAE decoder, with inputs taking only normalized coordinates and time intervals.

```{figure} ../_static/images/unitraj_architecture.jpg
:alt: UniTraj main architecture: spatio-temporal Tokenization, Encoder, and Decoder structures
:align: center
:width: 680px
:name: unitraj-arch

Figure 2. The UniTraj main architecture and components (source: [the UniTraj paper](https://arxiv.org/pdf/2411.03859))
```

**Trajectory embedding (spatio-temporal tokenization)**. For numerical stability and region independence, all coordinates are first centered relative to the trajectory's first point: $(x_i, y_i) = (lng_i - lng_1,\; lat_i - lat_1)$; the spatial components are projected to $d$ dimensions by a 1D convolution of kernel size 1, the temporal component (the sampling interval $\Delta t_i$) by a linear layer into the same space, and the two are added element-wise into the per-point embedding — this decoupled design lets the model learn relative displacement and temporal dependence, and natively tolerates a missing component (paper Eqs. (39)–(41)):

$$
h^{s}_{i} = \mathrm{Conv1D}([x_i, y_i];\, \theta_s); \qquad
h^{t}_{i} = W_t\, \Delta t_i + b_t; \qquad
h_i = h^{s}_{i} + h^{t}_{i}
$$ (unitraj_token)

**RoPE rotary position encoding**. To preserve the relative positional relation between points, a rotation is applied to the merged embedding $h_i$ ($h_i^{(1)}, h_i^{(2)}$ are the two halves of the embedding):

$$
\mathrm{RoPE}(h_i) =
\begin{pmatrix} \cos \theta_i & -\sin \theta_i \\ \sin \theta_i & \cos \theta_i \end{pmatrix}
\begin{pmatrix} h_i^{(1)} \\ h_i^{(2)} \end{pmatrix},
\qquad \theta_i = i \,/\, 10000^{\,2k/d}
$$ (unitraj_rope)

where $k$ is the embedding-dimension index and $d$ the embedding dimension (the authors' code implements exactly $\mathrm{inv\_freq} = 1/10000^{2k/d}$ with the rotation angle = position × inv_freq). The self-attention of both encoder and decoder inner-products the RoPE-applied queries and keys (paper Appendix Eq. (43), $d_k$ the head dimension):

$$
\mathrm{Attention}(Q, K, V) = \mathrm{softmax}\!\left(\frac{Q_{\mathrm{RoPE}}\, K_{\mathrm{RoPE}}^{\top}}{\sqrt{d_k}}\right) V
$$ (unitraj_attn)

**Encoder: visible points only**. The encoder $\mathcal{E}_\theta$ consumes only the embeddings $H = \{h_1, h_2, \dots, h_m\}$ of the $m$ unmasked points ($m \ll n$, $i \notin I$) and outputs $z_{\mathrm{enc}} = \mathcal{E}_\theta(H)$. The authors' realization of "dropping masked points" uses PatchShuffle: all tokens are randomly permuted and only the first $m$ enter the encoder (the inverse permutation is recorded for the decoder to restore positions). RoPE makes attention depend only on relative order, so the visible sequence need not retain its original indices.

**Decoder: re-slotting and reconstruction**. The decoder input is first reordered (Reorder): unmasked positions receive back their corresponding encoder outputs and masked positions are filled with a learnable `[MASK]` vector ($\mathrm{Index}(j)$ maps the $j$-th encoder output back to its original-order position; the $z$ of paper Eq. (5) is isomorphic to the $H_d^0$ of Appendix Eq. (47), unified as $z$ here):

$$
z^{\mathrm{dec}}_i = \mathrm{Reorder}\begin{cases} z_i = z_{\mathrm{enc},j}, & \text{if } i = \mathrm{Index}(j),\; i \notin I \\ [MASK], & \text{if } i \in I \end{cases}
$$ (unitraj_reorder)

The decoder's output (an $L_d$-layer stack of isomorphic Transformer blocks, with information flowing freely in the attention between visible and masked positions) is projected back to coordinate space by a linear head, $\hat{\mathcal{T}} = \mathrm{Linear}(\mathcal{D}_\theta(z^{\mathrm{dec}}))$, and then translated back into the original coordinate system.

**Reconstruction loss**. The model minimizes the squared $L_2$ error between predicted and original points at the masked positions (paper Eq. (6); Appendix Eq. (50) gives the equivalent formulation on normalized coordinates $(\hat{x}_j, \hat{y}_j)$ — the main-text subscript $i$ and the appendix subscript $j$ both refer to masked positions, and the main text's $i$ is used here):

$$
\mathcal{L} = \frac{1}{|I|} \sum_{i \in I} \bigl\|\, f_{\theta,\phi}(\tilde{\mathcal{T}})_i - \mathcal{T}_i \,\bigr\|_2^2
$$ (unitraj_recon_loss)

where $f_{\theta,\phi}(\tilde{\mathcal{T}})$ is the encoder-decoder network's forward output on the masked trajectory (the notation follows the paper Eq. (6)'s $f_{\theta,\phi}$, with $\theta, \phi$ the learnable parameters).

**Task adaptation**. Two downstream routes: **zero-shot transfer** — the pre-trained encoder directly extracts embeddings, with a 2–3-layer MLP adapter $\mathcal{H}_{\mathrm{ada}} = W_2\,\mathrm{ReLU}(W_1 \mathcal{H}_e + b_1) + b_2$ attached (paper Eqs. (51)–(52)); **fine-tuning** — backbone and adapter are updated jointly. Adapters are chosen per task: recovery/prediction reuse the decoder directly, classification attaches pooling + a fully-connected layer on the embedding to emit class logits, and generation hands the conditioned trajectory embedding to a generative model. The paper's downstream experiments cover trajectory recovery, prediction, classification, and generation (generation details in Appendix D.2): on recovery, zero-shot MAE drops to 10.22 m on WorldTrace (47.64 m for the best baseline TrajFM) and further to 6.94 m after fine-tuning; on classification, zero-shot reaches 71.3% accuracy on GeoLife and fine-tuning reaches 79.3% on Grab-Posisi. The parameter study yields two directly reusable conclusions: MAE falls sharply as the encoder depth grows from 2 to 8 blocks and plateaus beyond 8; the masking ratio 50% is optimal — too low leaves the training signal insufficient, too high loses too much information.


## Training protocol (author-aligned)

| Item | Value |
|----|-----|
| Corpus | WorldTrace sample (2000 trajectories, the authors' released protocol); the authors' full corpus is published on HF/MS under `OpenTrace/WorldTrace` |
| Model | encoder 8 layers / decoder 4 layers, 4 heads, embedding dimension $d = 128$, about 2.38 M parameters, RoPE (paper Table 5) |
| Resampling | $n_{\min} = 36$, $n_{\max} = 600$, $R_{\min} = 0.35$ (paper Table 5; implemented by the authors' `logarithmic_sampling_ratio`) |
| Masking | $r = 0.5$, the four strategies mixed at 0.7 / 0.15 / 0.05 / 0.1 (Random / Key Points / Block / Last N) |
| Length | truncate/pad to 200 after resampling; RoPE supports up to 512 |
| Optimization | Adam, lr $10^{-3}$, MSE loss; batch size 1024, early stopping on the validation loss (paper Appendix D) |
| LR schedule | ReduceLROnPlateau (factor 0.5, patience 2) — the paper only says "a learning rate scheduler"; the concrete parameters come from the authors' code configuration |
| Training rounds | paper Appendix D: 200 epochs + early stopping; the authors' code is configured with `n_epochs=1000` + early stopping, which is never reached in practice |
| Resources | batch size 1024 OOMs on a V100-16G, with the V100-32G the minimum tier; CPU peak 7.9–12.2/96 core (absolute core-count basis, see the UniTraJ section of `docs/supplementary/benchmarking.md`) |

```{note}
The TrajDL reproduction protocol (including the 5-seed alignment results) is in the UniTraJ section of `docs/supplementary/benchmarking.md`.
```


## Code examples

The released UniTraj covers pre-training only (masked reconstruction), and the one-shot script completes the authors' full protocol (authors' pkl corpus → L2 Arrow conversion → pre-training):

```bash
bash scripts/benchmark/unitraj/run.sh
```

The pre-training configuration is in `scripts/benchmark/unitraj/configs/worldtrace_pretrain.yaml`; for data requirements and basis details (both `worldtrace_sample.pkl` and the authors' released weights `model.pt` must be downloaded manually from the authors' official channels into `DATA_DIR`; this project's hub does not distribute that data) see `scripts/benchmark/unitraj/README.md`. The intermediate-artifact root defaults to `WORK_DIR=/tmp/unitraj_dl`; on a dev machine, override it explicitly with `WORK_DIR=<dir> bash scripts/benchmark/unitraj/run.sh`. The published reproduction scope is pre-training only; the open-city downstream tasks (destination / tte / search / classification) remain available as TrajDL extensions through the retained evaluation framework — attach the pre-trained weights to the `unitraj` encoder adapter (`trajdl.evaluation.adapters.UnitrajEncoder`) via the evaluation CLI `scripts/benchmark/common/scripts/evaluate.py`.

```{tip}
1. UniTraj is the trajectory foundation model on the minimal "coordinates + timestamps" input contract: no dependence on region-bound features such as POIs/road networks, with cross-city zero-shot transfer as its principal motivation; downstream, attach an MLP adapter per task or reuse the decoder directly.
2. The pre-training signal = log-ratio adaptive resampling + four-strategy mixed masking (0.7/0.15/0.05/0.1 for Random / Key Points / Block / Last N respectively, paper Table 5), with the MSE computed only at masked positions; the masking ratio 50% and an 8-layer encoder are the plateau configurations the paper reports.
3. **Declared deviation**: the authors released only the pre-training code (masked-reconstruction MSE, with no downstream evaluation code, so the paper's Trajectory Recovery/Prediction metrics have no corresponding implementation) — hence the reproduction scope contracts to pre-training, the sole credential being the two-sided 5-seed pre-training val-loss alignment, and the downstream dest/search numbers are extended experiments under TrajDL's open-city downstream protocol (data: UniTE-released chengdu/xian corpora, run through `scripts/benchmark/common/scripts/evaluate.py`); see the UniTraJ section of `docs/supplementary/benchmarking.md`.
```
