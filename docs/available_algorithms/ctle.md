# CTLE

[[AAAI'21] Pre-training Context and Time Aware Location Embeddings from Spatial-Temporal Trajectories for User Next Location Prediction](https://cdn.aaai.org/ojs/16548/16548-13-20042-1-2-20210518.pdf)


## Abstract

Pre-training location embeddings for user next location prediction is a foundational piece of spatio-temporal trajectory mining: prediction models rely on embedding vectors to distinguish locations, unsupervised/self-supervised embeddings obtained by pre-training carry richer location information than a plug-and-play fully-connected embedding layer, and they can be reused across downstream models. The paper summarizes the shortcomings of prior approaches in two points:

  1. **Multi-functional locations are conflated**: real-world locations are often multi-functional (a mall houses restaurants and a cinema; an office tower houses a gym). Embedding methods based on distributed word representation — Skip-gram, POI2Vec, etc. — assign each location a single fixed hidden vector, which amounts to naively mixing all context environments and cannot distinguish the different roles the same location plays in different contexts;
  2. **The time information unique to trajectories is only partially exploited**: existing time-aware methods (Geo-Teaser, TALE, HIER) all exploit only the **absolute visit time** — Geo-Teaser merely distinguishes weekdays from weekends, too coarse-grained; TALE and HIER use the visit-hour index — and none explicitly models the **relative visit-time interval** between locations, precisely the quantity that reveals visit frequency and stay duration.

To this end, the authors propose **CTLE** (Context and Time aware Location Embedding), a context- and time-aware location embedding model. The paper makes the following contributions:

  1. Propose the context-aware location embedding model CTLE: instead of equipping each location with a static vector, a parameterized mapping function generates the target location's embedding dynamically from its **concrete context**, distinguishing a location's mutable roles across context environments. The mapping function is implemented with a bidirectional Transformer encoder;
  2. Devise an elegant **temporal encoding module** and a novel **Masked Hour (MH)** pre-training objective, modeling the two temporal facets of trajectories — relative visit-time intervals and absolute visit times — respectively;
  3. Feed CTLE embeddings into three downstream prediction models — ST-RNN, ERPP, and ST-LSTM — and run extensive experiments on two real-world mobile-user trajectory datasets: prediction accuracy improves significantly, validating the model's superiority.


## Preliminaries

**Spatio-temporal trajectory**. In location-based services, a user's movement over a period can be represented as a trajectory $s$ of consecutive visit records. A visit record $(u, l, t)$ means user $u$ visited location $l$ at time $t$; let $S$ be the set of all user trajectories, $L$ the set of locations appearing in the dataset, and $U$ the set of users. A trajectory is written as:

$$
s = \{\, (u, l_1, t_1),\ (u, l_2, t_2),\ \dots,\ (u, l_n, t_n) \,\}
$$ (ctle_traj_def)

**Context**. For a location $l_i$ in trajectory $s$, all locations of $s$ other than it are its context:

$$
C(l_i) = \{\, l_1,\ \dots,\ l_n \,\} \setminus \{\, l_i \,\}
$$ (ctle_ctx_def)

**Task formalization (pre-training contextual location embeddings)**. Given a set of user spatio-temporal trajectories $S$, pre-train a parameterized mapping function $f$: for a target location $l$, when its context $C(l)$ is known, produce the contextual embedding vector $z(l)$. The function must be trained self-supervised, without any task-specific objective.

**The two temporal facets of trajectories**. The paper's [Figure 2](#ctle-temporal) shows the two facets of temporal information in trajectories: one is the relative visit-time interval — within a trajectory, the time gap between two consecutive visits to the same location $l_1$ reveals that location's **visited frequency**, while the time gap between two consecutive visit records is the **stayed duration** at the preceding location; the other is the absolute visit time — human routines make "when a location is visited" a direct reflection of its function: schools peak during working hours, restaurants show a midday/evening double peak, and residential areas peak at night.


## The CTLE Algorithm

The overall structure of CTLE is shown in [Figure 1](#ctle-arch), consisting of three parts: 1) the **encoding layer**, fusing temporal encoding vectors with location encoding vectors to extract information from relative visit-time intervals; 2) the **bidirectional Transformer encoder**, acting as the mapping function — given the concrete contextual neighbors of a target location, it computes the location's embedding; 3) the **pre-training objectives**, injecting location feature information into the embeddings by modeling the co-occurrence probability between the target location and its context, plus the target location's absolute visit time.

```{figure} ../_static/images/ctle_architecture.jpg
:alt: CTLE model architecture
:align: center
:width: 660px
:name: ctle-arch

Figure 1. CTLE model architecture: (a) the encoding layer; (b) the pre-training procedure, where two feed-forward networks predict the masked record's original location and visit-hour index respectively; (c) using CTLE to compute contextual embeddings for downstream prediction, with the full trajectory as input and a special attention mask preventing information leakage (source: [CTLE paper](https://cdn.aaai.org/ojs/16548/16548-13-20042-1-2-20210518.pdf))
```

### Generating contextual embeddings with a bidirectional Transformer

A single visit record $(u, l, t)$ cannot directly indicate which function a multi-functional location is playing at that moment, whereas nearby visit records in the trajectory (the context) indicate it much more clearly. Accordingly, given the target location $l$ and its context $C(l)$, the embedding vector $z(l)$ is computed by the parameterized mapping function $f$; the paper's abstract form is:

$$
z(l) = f(\,l,\ C(l)\,)
$$ (ctle_map)

Only when the embedding vector varies with the context environment can a location's concrete function possibly be distinguished. $f$ is implemented with a bidirectional Transformer encoder, for two reasons given in the paper: locations in a trajectory relate to context on both the left and the right, so the bidirectional structure captures both sides and considers their interaction; and the Transformer architecture is more expressive than traditional sequence models such as LSTM.

Concretely: for a trajectory $s$, each location first takes its input hidden vector from the location encoding module (location encoding module, a fully-connected embedding layer $\Omega$):

$$
z'(l) = \Omega(l)
$$ (ctle_locenc)

yielding the input sequence $\{z'(l_1), z'(l_2), \dots, z'(l_n)\}$, which is fed into a stack of Transformer encoder layers — each layer consisting of multi-head self-attention and a point-wise fully-connected feed-forward network. The output memory sequence of layer $k$ is:

$$
\{\, h_1^{(k)},\ h_2^{(k)},\ \dots,\ h_n^{(k)} \,\}
= \mathrm{TransEncLayer}\bigl(\,\{\, h_1^{(k-1)},\ h_2^{(k-1)},\ \dots,\ h_n^{(k-1)} \,\}\,\bigr),
\qquad
\{\, h_1^{(0)},\ \dots,\ h_n^{(0)} \,\} = \{\, z'(l_1),\ \dots,\ z'(l_n) \,\}
$$ (ctle_stack)

Let the model stack $N$ layers in total; the $i$-th entry of the last layer's output memory sequence, $h_i^{(N)}$, is the contextual embedding vector of location $l_i$ in that trajectory. Rewritten with the context notation $C(l_i)$, the computation chain of $z(l_i)$ is:

$$
z(l_i) = h_i^{(N)}
= \mathrm{TransEnc}\bigl(\{z'(l_1), \dots, z'(l_n)\}\bigr)_i
= \mathrm{TransEnc}\bigl(\Omega(\{l_1, \dots, l_n\})\bigr)_i
= f(\{l_1, \dots, l_n\})_i
= f(\,l_i,\ C(l_i)\,)_i
$$ (ctle_ctxemb)

Matching the abstract form above, $\mathrm{TransEnc}$ denotes the stacking of the encoder layers.

What the model should learn is the association between the target location and its context, so the paper borrows BERT's Masked Language Model (MLM) to construct the self-supervised objective: for a trajectory $s$, **randomly** select 20% of the records as masked records, replace their location and visit time with the special tokens `[ml]` and `[mt]`, and obtain the input $\tilde{s}$. For a masked location $l_m$, the mapping function's output predicts its original token:

$$
\widehat{l_m} = \mathrm{FFN}_{\mathrm{MLM}}\bigl(\,h_m^{(N)}\,\bigr)
= \mathrm{FFN}_{\mathrm{MLM}}\bigl(\,f(\tilde{s})_m\,\bigr)
$$ (ctle_mlm_pred)

where $\mathrm{FFN}_{\mathrm{MLM}}$ is the fully-connected feed-forward network projecting the encoder's output memory vector into a location-token prediction. Treating masked locations as targets and unmasked ones as context, the MLM objective maximizes the co-occurrence probability of target and context:

$$
\mathcal{O}_{\mathrm{MLM}}
= \arg\max_{\theta} \sum_{l_m \in \Gamma} p\bigl(\,l_m \mid \mathrm{FFN}_{\mathrm{MLM}}(f(\tilde{s})_m)\,\bigr)
= \arg\max_{\theta} \sum_{l_m \in \Gamma} p\bigl(\,l_m \mid \mathrm{FFN}_{\mathrm{MLM}}(f(C(l_m))_m)\,\bigr)
$$ (ctle_mlm_obj)

where $\Gamma$ is the set of all masked records in the training set and $\theta$ all learnable parameters of the embedding model. Once the co-occurrence probability is maximized, locations with similar context environments obtain closer embedding vectors — functional information enters the embeddings this way, in a spirit similar to Word2Vec; the key difference is that Word2Vec directly optimizes a set of static embedding vectors, whereas CTLE optimizes **the parameters of the mapping function**, producing embeddings that vary with context.

### Injecting time information

The temporal information of trajectories rides mainly on visit times, in the two facets of relative visit-time intervals and absolute visit times; the paper exploits them with one temporal encoding module and one new pre-training objective respectively.

```{figure} ../_static/images/ctle_temporal_information.jpg
:alt: The two facets of temporal information in trajectories
:align: center
:width: 520px
:name: ctle-temporal

Figure 2. The two facets of temporal information in trajectories: (a) the visit-time gap between two visits to the same location reveals visit frequency, and the gap between adjacent records is the stay duration; (b) locations of different functions show markedly different visit-time distributions (source: [CTLE paper](https://cdn.aaai.org/ojs/16548/16548-13-20042-1-2-20210518.pdf))
```

**Temporal encoding in the encoding layer**. The original Transformer uses positional encoding to distinguish token order; with $o$ the position index and the encoding vector of dimension $2d$:

$$
\Phi(o) = \bigl[\, \cos(\omega_1 o),\ \sin(\omega_1 o),\ \dots,\ \cos(\omega_d o),\ \sin(\omega_d o) \,\bigr],
\qquad
\omega_k = 1/10000^{2k/d}
$$ (ctle_posenc)

Positional encoding can only express simple order; trajectory visit records are unevenly distributed on the time axis, and relative time gaps conceal visit frequency and stay duration. Inspired by (Xu et al. 2020), temporal encoding makes two simple changes to positional encoding — replace the position index $o$ with the absolute visit timestamp $t$, and make the parameters $\{\omega_1, \omega_2, \dots, \omega_d\}$ trainable:

$$
\Psi(t) = \bigl[\, \cos(\omega_1 t),\ \sin(\omega_1 t),\ \dots,\ \cos(\omega_d t),\ \sin(\omega_d t) \,\bigr]
$$ (ctle_tempenc)

Then the dot product of any two temporal encodings depends only on the time difference:

$$
\Psi(t) \cdot \Psi(t + \delta)
= \cos(\omega_1 \delta) + \cos(\omega_2 \delta) + \cdots + \cos(\omega_d \delta)
$$ (ctle_templen)

i.e. the dot-product distance between $\Psi(t)$ and $\Psi(t+\delta)$ is **learnable and independent of $t$**; the Transformer encoder internals are full of dot products, so this distance information is bound to be captured by the model. Temporal and positional encodings are fused by direct addition, modifying the paper's Eq. (2) into taking the input hidden vector per record $(u, l, t)$:

$$
z'(l) = \Omega(l) + \Psi(t)
$$ (ctle_enc_fuse)

The model thereby brings the temporal information carried by relative visit-time intervals into both pre-training and embedding generation, yielding higher-quality embedding vectors.

**The Masked Hour objective in pre-training**. To extract further information from absolute visit times, the paper proposes the Masked Hour (MH) objective: for a masked visit time $t_m$, predict its original hour index:

$$
\widehat{\mathrm{Hour}(t_m)} = \mathrm{FFN}_{\mathrm{MH}}\bigl(\,f(\tilde{s})_m\,\bigr)
$$ (ctle_mh_pred)

where $\mathrm{Hour}(t)$ is the hour index of time $t$ and $\mathrm{FFN}_{\mathrm{MH}}$ is the fully-connected network projecting the encoder's output memory vector into an hour-index prediction. MH joins MLM to form multi-task learning (multi-task learning):

$$
\mathcal{O}_{\mathrm{MH}}
= \arg\max_{\theta} \sum_{t_m \in \Gamma} p\bigl(\,\mathrm{Hour}(t_m) \mid \mathrm{FFN}_{\mathrm{MH}}(f(\tilde{s})_m)\,\bigr)
$$ (ctle_mh_obj)

$$
\mathcal{O} = \mathcal{O}_{\mathrm{MLM}} + \mathcal{O}_{\mathrm{MH}}
$$ (ctle_total_obj)

The overall pre-training objective abstracts to $\arg\max_\theta\, p(l_m, t_m \mid C(l_m))$: maximize the probability that "the target location is visited at a given time slot given its context", and the information in absolute visit times enters the model — the model can thereby extract location functions from time-slot distributions, further improving embedding quality.

### Downstream usage and scope of applicability

The downstream next location prediction usage appears in Figure 1(c): the embedding sequence corresponding to the trajectory, $\{z(l_1), z(l_2), \dots, z(l_i)\}$, is fed to the prediction model; since the embedding of the to-be-predicted location also passes through the encoder, a **special attention mask** must be applied to prevent information from the to-be-predicted location leaking into the history sequence. Apart from the FC Layer, none of the embedding methods participates in backpropagation during prediction. The paper's ablations also confirm the two temporal designs are each effective: against the Basic variant (MLM-only + original positional encoding) as the baseline, replacing positional with temporal encoding (+TempEnc) or adding the MH objective (+MH) each improves downstream accuracy; the two target different facets of temporal influence and combine for the best result.

```{note}
Scope of applicability: for contextual embeddings to work, trajectories must be relatively dense, so that the association between target location and context is strong enough and the context complete enough to reveal the target's function. Check-in style sparse trajectories lack exactly these two properties, and POIs are mostly hand-classified already, so their multi-functional attribute is not salient — the paper therefore states explicitly: on very sparse trajectories, CTLE loses its advantage over existing distributed embedding methods.
```


## Training Protocol (Author-Aligned)

| Item | Value |
|----|-----|
| Optimizer | Adam, lr $10^{-4}$ (the paper's "across the board") |
| batch size | 64 (both stages, from the authors' code configuration) |
| Pre-training | 200 epochs, temporal encoding, the dual MLM + MH objectives, mask ratio 0.2 |
| Backbone hyper-parameters | Transformer encoder 4 layers, 8 attention heads, FFN hidden 512, embedding dimension 128 |
| Downstream predictor | ERPP: LSTM hidden 512 × 2 layers, teacher-forcing (the mechanism is the paper's Settings, implementation details from the authors' code) |
| Downstream training | Cross-entropy loss, early stopping on per-day per-location Accuracy over validation days (paper Settings); joint training of all parameters (`ctle_detach=false`, from the authors' code configuration) |
| Data split | by day 3/1/1 (train/val/test, paper Settings); the last 3 points of each trajectory as prediction targets (pre_len=3) |
| Mask randomness | the 20% mask is drawn freshly at every batch fetch and regenerated per epoch (random rather than fixed masking, empirically consistent across both sides' code) |
| Sequence truncation | `max_len=100` (from the configuration file, not given in the paper) |
| Precision | 32-true (FP32) |

```{note}
The paper's experiments evaluate on the two datasets Mobile-PEK and Mobile-SHE with the three downstream models ST-RNN / ERPP / ST-LSTM; the TrajDL reproduction protocol (PEK-only and other alignment details) is in the CTLE section of `docs/supplementary/benchmarking.md`.
```


## Code Example

Reproducing CTLE takes four steps: data preprocessing and tokenizer fitting → pre-training (dual MLM + MH objectives) → downstream fine-tuning (ERPP predictor, early stopping) → independent evaluation on the test set. The one-shot script runs the whole pipeline in order:

```bash
DATASET=pek bash scripts/benchmark/ctle/run.sh
```

Data requirements (the `pek` branch is a hub dataset — the authors' released Mobile-PEK h5 ships on the hubs as `Davidham3/ctle-pek` (sha256-pinned) and is auto-downloaded and cached under `cache_ctle_pek/` by `PekDataset` on first run, no data to supply yourself; the hub endpoint switch is `TRAJDL_DATASET_SOURCE` (`huggingface` (default) / `modelscope`); the `foursquare_*` / `gowalla` branches run the exploration protocol on hub public data) and step-by-step execution and other basis details are in `scripts/benchmark/ctle/README.md`. The intermediate-artifact root defaults to `WORK_DIR=/tmp/ctle_dl`; on a development machine override it explicitly with `WORK_DIR=<dir> DATASET=pek bash scripts/benchmark/ctle/run.sh`.

```{tip}
1. The heart of CTLE is "embedding = output of a mapping function": a location no longer owns a static vector, $z(l) = f(l, C(l))$, so the same location gets different embeddings in different contexts, and the different functions of a multi-functional location become distinguishable.
2. The two temporal designs each govern one facet: temporal encoding replaces the Transformer's position indices with timestamp encodings over trainable frequencies, letting "relative visit-time intervals" into the attention; the MH objective further has the model predict the masked record's hour index, pulling "absolute visit time" into pre-training — ablations show each is effective on its own and best when combined.
3. **Declared deviation**: the TrajDL reproduction is restricted to Mobile-PEK ("Mobile-SHE not public"), and "the systematic +1.2pp elevation over paper Table 4 runs in the same direction on both sides (adaptation items such as early-stopping backfill), and does not point to an implementation difference"; the Anchor basis is "PEK author-protocol reproduction acc@1 0.0767 vs anchor 0.0768 (relative gap 0.13%)"; the verdict and all alignment details are in the CTLE section of `docs/supplementary/benchmarking.md`.
4. A reminder from the paper's own measurements: CTLE's advantage presumes dense trajectories and is lost against traditional distributed embedding methods on sparse check-in data — assess your data density before choosing.
```
