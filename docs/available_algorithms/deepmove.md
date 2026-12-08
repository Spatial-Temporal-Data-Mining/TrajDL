# DeepMove

[[WWW'18] DeepMove: Predicting Human Mobility with Attentional Recurrent Networks](https://vonfeng.github.io/files/WWW2018_DeepMove.pdf)

## Abstract

Predicting a human's next movement location (mobility prediction) underlies a large family of location services such as transport planning, capacity dispatching, and personalized recommendation. Song et al.'s classic study found about 93% of human mobility predictable, but turning the predictability at hand into a prediction model raises three challenges, as the paper summarizes:

  1. **Complex sequential transition patterns**: transitions between two locations are both *time-dependent* (the "home → office" probability during the weekday morning rush is far above weekend mornings) and *high-order* (a commute may stop by a breakfast shop en route, violating the first-order Markov assumption);
  2. **Multi-level periodicity**: human activity is governed by intertwined daily and weekly cycles, yearly rhythms, and even personal cycles, while existing prediction models are almost all sequence models that only learn transition patterns and cannot exploit periodicity in a principled way;
  3. **Heterogeneous and sparse data**: positioning-service records are produced only when the user invokes the location service and are sparsely sampled — a single user's data cannot train an individual model, while pooling all users blurs personalized patterns into one average.

To this end, the authors propose **DeepMove**, an attentional recurrent network for predicting human mobility from long-range, sparse trajectories. The paper makes the following contributions:

  1. Propose the attentional recurrent model DeepMove, combining in a principled way within a single model the two patterns that govern human mobility — heterogeneous transition patterns and multi-level periodicity (the authors call it the first mobility prediction model to combine both);
  2. Design **two attention mechanisms** working in concert with the recurrent module: the first embeds history records directly into independent latent vectors (embedding encode) and uses the current status to select relevant history steps; the second preserves the sequential information among history records (sequential encode). Both reveal periodicity through "current status × history record" matching and make the prediction process interpretable;
  3. Run extensive experiments on three representative real-world mobility datasets (Foursquare check-ins, mobile-app positioning, cellular-network CDR): DeepMove improves over the best baseline by more than 10%, is robust across dataset characteristics, and the attention weights give intuitive explanations.

```{note}
This documentation page corresponds to the WWW'18 conference version (10 pages, official version hosted on the authors' homepage). The authors' later TKDE extension, "Predicting Human Mobility With Semantic Motivation via Multi-Task Attentional Recurrent Networks", is a separate paper — do not conflate them.
```


## Preliminaries

**Trajectories and task formalization**. The paper's notation (Definitions 1/2 and Problem 1; the superscript $u$ and subscript $t w_m$ are kept as in the original): a spatio-temporal point $q$ is a pair of timestamp and location identifier, $q=(t,l)$; given a user identifier $u$, a *trajectory sequence* is a sequence of spatio-temporal points $S^{u}=q_1q_2\dots q_n$. Given a time window $t w$ (a day, a week, or a month of the year), the subsequence $S^{u}_{t w}=q_iq_{i+1}\dots q_{i+k}$ of $S^{u}$ falling within the window is a *trajectory*. The task is then:

$$
S^{u}_{t w_m}=q_1q_2\dots q_n,
\qquad \text{known history } S^{u}_{t w_1}S^{u}_{t w_2}\dots S^{u}_{t w_{m-1}}
\;\longrightarrow\; \text{predict } q_{n+1}
$$ (deepmove_task_def)

i.e. **given the current trajectory $S^{u}_{t w_m}$ and all of the user's earlier trajectory history, predict the next spatio-temporal point of the trajectory**. The paper quantizes the time interval between adjacent spatio-temporal points to the fixed value of 30 minutes, and the task reduces to predicting the next location identifier $l$ in the next time slot (per-point next-location prediction).

**The GRU recurrent unit**. DeepMove's basic recurrent unit is the GRU (the paper uses Chung et al.'s notation, Eq.1–4, keeping the original names: $f_t$ is the update weight, $r_t$ the reset gate, $c_t$ the candidate, and $h_t$ the output):

$$
f_t=\sigma\bigl(W^{fx}x_t+W^{fh}h_{t-1}+b_f\bigr)
$$ (deepmove_gru_update)

$$
r_t=\sigma\bigl(W^{rx}x_t+W^{rh}h_{t-1}+b_r\bigr)
$$ (deepmove_gru_reset)

$$
c_t=\tanh\bigl(W^{cx}x_t+r_t\ast\bigl(W^{ch}h_{t-1}\bigr)+b_c\bigr)
$$ (deepmove_gru_candidate)

$$
h_t=(1-f_t)\ast c_t+f_t\ast h_{t-1}
$$ (deepmove_gru_out)

where $x_t$ is the step-$t$ input, $h_{t-1}$ the previous output, and $\ast$ element-wise multiplication. The authors cite Chung et al.'s conclusion that the GRU reaches LSTM-comparable performance across many tasks with less computation, and select it as the basic recurrent unit.

**Motivation**. Applying recurrent networks directly to mobility prediction faces two difficulties: daily trajectories are too long (mobile-app data average 20–100 points per day, beyond the effective capacity of recurrent networks; the paper measures with a simple RNN that prediction accuracy degrades as trajectories grow longer), and recurrent networks cannot handle multi-level periodicity and sparse missingness. The paper's intuition is shown in [Figure 1](#deepmove-motivation): the next destination is determined both by the **sequential information of the current activity** (sequential effect) and by the **periodic information in the trajectory history** (historical effect) — the 19:00 prediction today looks both at the trajectory at hand and at what the user was doing yesterday and last week at the same time.

```{figure} ../_static/images/deepmove_motivation.jpg
:alt: Motivation of the DeepMove design: sequential effect and historical effect
:align: center
:width: 660px
:name: deepmove-motivation

Figure 1. Motivation and intuition: the sequential information of the current activity and the periodic information of the trajectory history jointly determine the next move (source: [DeepMove paper](https://vonfeng.github.io/files/WWW2018_DeepMove.pdf))
```


## The DeepMove Algorithm

The overall structure of DeepMove is shown in [Figure 2](#deepmove-architecture), built from three components: **feature extracting and embedding** → **recurrent module and historical attention** → **prediction**. The current trajectory is handled by the recurrent module to model the sequential information, while the trajectory history is handled by the historical attention module to extract periodic patterns; the two run in parallel and the whole model is trained jointly end to end.

```{figure} ../_static/images/deepmove_architecture.jpg
:alt: DeepMove main architecture
:align: center
:width: 480px
:name: deepmove-architecture

Figure 2. DeepMove main architecture: multi-modal embedding layer at the bottom, recurrent layer and historical attention module in parallel in the middle, concatenate layer, fully-connected layers and output layer at the top (source: [DeepMove paper](https://vonfeng.github.io/files/WWW2018_DeepMove.pdf))
```

### Multi-modal embedding and prediction framework

A simple model (e.g. a Markov chain) can only capture low-order transitions between locations, while mobility transitions are governed by many factors such as time and user preference. DeepMove therefore takes **all available features of a trajectory point (time, location, user ID), numbers them, converts them to one-hot vectors, and feeds them into the multi-modal embedding module** to be jointly embedded into dense representations: dense representations both capture precise spatio-temporal semantics better than one-hot (the authors cite the word2vec conclusion) and are lower-dimensional, easing subsequent computation. A new user unseen in the training set gets user ID fixed to 0.

The **recurrent module** takes the embedded sequence of spatio-temporal vectors and outputs a hidden state at each step — each step's hidden state is called the current mobility status and flows simultaneously into the historical attention module and the prediction module.

The **prediction module** consists of a concatenate layer, several fully-connected layers, and the output layer: the concatenate layer joins the features from the historical attention module, the recurrent module, and the embedding module into a new vector, the fully-connected layers compress further, and the output layer is a **softmax layer with negative sampling** — the location candidate set can reach tens of thousands, and the softmax log-probability is approximated via negative sampling maximization (negative samples follow the uniform distribution), letting the model converge quickly even on an enormous vocabulary. The loss is cross-entropy, training uses BPTT + Adam, and the whole network is trained jointly end to end without hand-crafted features (the paper's Algorithm 1: assemble each user's (current trajectory, trajectory history) pair per time window into the training set $\mathcal{D}$ and update the parameters $\theta$ over multiple passes).

### The historical attention module: attention selector

The historical attention module implements an "automatic selector": from a long history it picks the records most relevant to the current mobility status as the periodicity representation. It comprises an **attention candidate generator** and an **attention selector**. The selector is a feed-forward network trained jointly with the whole network, aggregating the similarities between the query vector (the current mobility status $h_t$) and the candidate vectors into a context vector (Eq.5–7):

$$
c_t=\sum_{i}\alpha_i\,s_i
$$ (deepmove_attn_context)

$$
\alpha_i=\sigma\bigl(f(h_t,s_i)\bigr)
$$ (deepmove_attn_alpha)

$$
f(h_t,s)=\tanh\bigl(h_t\,W\,s\bigr)
$$ (deepmove_attn_score)

where $s$ is a history feature, $W$ a learnable parameter, $f$ the scoring function, $\sigma$ the softmax function, and $c_t$ the periodicity context relevant to the current mobility status. The authors state they chose the original scheme as "the simplest with general expressiveness" among many attention variants.

### The two attention candidate generators

**1) The embedding encode module** embeds history records directly into **mutually independent** latent vectors as candidates, in three layers. The *shaping layer* is a hand-specified fixed structure and parameters: it rearranges trajectory vectors into two-dimensional matrices — along time, aligning all trajectory points onto a "week" or "two-day" periodic grid (mirroring the periodic nature); along space, gathering all locations seen in a time slot into "the set of locations visited in that slot". The *sampling layer* picks one representative from the location set per time slot, with three strategies in the paper: **average sampling** (average the embeddings of all locations in the slot, keeping all history), **maximum sampling** (take the embedding of the most frequently visited location, based on the periodic assumption that the most-visited location is highly meaningful to the user), and **none sampling** (no processing — flatten along the time dimension keeping all locations); the paper's experiments default to average sampling. The *fully-connected layer* then reshapes the spatio-temporal vectors to a suitable shape.

**2) The sequential encode module** runs the history records through a recurrent network and **keeps every step's intermediate output** as candidate vectors. It does not model periodicity directly and retains full spatio-temporal information, leaving periodicity matching entirely to the downstream attention selector; meanwhile history and current trajectory share the same embedding and an isomorphic recurrent network, projecting history into a latent space close to the current mobility status, which benefits subsequent attention scoring.

### Training objective and model comparison

With the vocabulary as the full location set and labels as the next location, prediction is multi-class classification, and the authors adopt cross-entropy (the code basis is per-position $\log\text{softmax}+\mathrm{NLLLoss}$, equivalent to cross-entropy; pad positions contribute no loss):

$$
\mathcal{L}=-\frac{1}{|\mathcal{S}|}\sum_{\mathrm{sess}\in\mathcal{S}}\;\frac{1}{|T_{\mathrm{sess}}|}\sum_{t\in T_{\mathrm{sess}}}\log P\bigl(l_{t+1}\mid x_{\le t},\, S^{u}_{h},\, u\bigr)
$$ (deepmove_loss)

where $x_{\le t}$ is the prefix of the current session up to step $t$, $S^{u}_{h}=S^{u}_{t w_1}\dots S^{u}_{t w_{m-1}}$ is the user's trajectory history, and $\mathcal{S}$ is the set of sessions in one batch — averaging per position within a session and averaging sessions with equal weight is the loss-aggregation basis of the authors' code, which TrajDL implements as such. Around the core claim "does historical attention really contribute", the authors implement three progressively stronger controls: **Simple** (pure RNN, current session only), **Simple-long** (also feeding the longer history stream into the RNN), and **attn-avg-long-user** (the paper's headline: on the Simple backbone, a long-history mean-pool candidate + attention selector in parallel, plus the user ID embedding), along with the per-record-attention **Local-attn-long** variant and the per-user first-order-transition **Markov control**.


## Experimental Results (Paper Basis)

**Data**. The paper evaluates on three datasets with entirely different recording mechanisms (Foursquare check-ins = user-initiated posts; mobile-app positioning = produced when the positioning service is requested; CDR = the base station records access to the cellular network):

| Dataset | City | Span | Users | Records | Locations | Locations per user |
|--------|------|------|--------|--------|--------|--------------|
| Foursquare check-in | New York | 1 year | 15639 | 293559 | 43379 | 40 |
| Mobile app | Beijing | 1 month | 5000 | 15007511 | 31522 | 48 |
| Cellular CDR | Shanghai | 1 month | 1075 | 491077 | 17785 | 40 |

(Data: paper Table 1.) The Foursquare data are first filtered (users with record count < 10 removed), sessions are split by the interval between adjacent records (default threshold 72 hours), short sessions (< 5 records) and users with < 5 sessions are filtered out, and timestamps are normalized to a week; the two dense daily datasets are split into daily sessions, aggregating repeated records within each of the 48 daily slots.

**Overall accuracy**. The baselines are Markov, PMM (a periodic method from a spatio-temporal mixture model), and RNN (= DeepMove without the historical attention module: RNN-Short fed day by day, RNN-Long fed the whole month). Top-1 accuracy: on Foursquare DeepMove averages **31.63%** above the general RNN; on the mobile-app data **8.04%** and on the cellular data **5.16%** higher — read together with the abstract's "more than 10% over the then-best baseline", the attention gain narrows as data density grows. The trend is even clearer on the dense data's raw schema (no deduplication): Markov alone reaches 0.459 (cellular) / 0.595 (mobile app), and DeepMove is only about +1% over the general RNN (reaching 0.694 on the mobile app) — when a user stays at a single location for a long time, simply repeating the current input suffices, leaving the attention mechanism little to contribute.

**The two candidate generators compared**. sequential encode (attention 2) attains higher top-1 on both datasets (cellular 0.24 vs 0.22, mobile app 0.27 vs 0.24) but at greater compute cost (cellular ≈1600 vs ≈600, mobile app ≈11200 vs ≈2600; paper Table 4 lists order-of-magnitude values in seconds); embedding encode buys compute efficiency, sequential encode buys accuracy — the latter also learns some sequential information along the trajectory and sits closer to the current status's latent space, hence its accuracy edge.

**Ablations and group analysis**. Among the three sampling strategies, average sampling is the best overall and maximum sampling is slightly behind, with the three-way gap on the cellular data larger than on the mobile-app data; adding the user ID embedding clearly helps the general RNN but is negligible for DeepMove — the model already captures personal patterns from the longer history. The attention-weight heatmap shows a prominent diagonal (strong correlation across days at the same time slot), and weekends are more periodic than weekdays; grouping users by mobility entropy / exploration ratio / radius of gyration, DeepMove beats the general RNN in almost every user group, gaining more for non-routine users — exactly the historical attention module's design goal.


## Training Protocol (Author-Aligned)

| Item | Value |
|----|-----|
| Optimizer | Adam, lr $10^{-3}$, lr_decay 0.1 (the authors step down at `lr_step=5`; TrajDL reproduces the "reduce when worse" semantics with ReduceLROnPlateau(patience=5, factor=0.1) monitoring `val_acc1`), gradient clipping 5.0 |
| batch size | 64 (the authors train sample by sample with batch=1, **Declared deviation**, see the tip at the page end) |
| epochs | 20 (best-epoch selected by maximal test acc — author semantics, no separate val) |
| Backbone hyper-parameters | hidden 300, dropout 0.2, RNN type LSTM, attention attn_type=dot (all from the authors' released `res.txt`) |
| Embedding dimensions | location 100, time 10, user ID 30 (from the authors' released `res.txt`; paper Table 2 instead lists 256/16/16 — the code configuration is authoritative) |
| Regularization and stability | L2 weight decay $0$, clip 5.0 (released `res.txt`; paper Table 2 lists L2 $10^{-5}$, clip 1.0) |
| Initialization | the initialization basis follows the authors' Keras defaults: RNN weights xavier_uniform (input side) / orthogonal (recurrent side), zero biases |
| Time features | tim48: weekdays take hour, weekends hour + 24 (48 dimensions) |
| Precision | 32-true (FP32) |

```{note}
Hyper-parameters follow the authors' code-released `res.txt` (headline model attn_avg_long_user). The authors' paper does not spell out the random-seed mechanism, only stating "repeated at least 3 times with different random seeds"; the TrajDL reproduction protocol uses seed=[42, 43, 44, 45, 46] for a two-sided 5-seed alignment; the basis is detailed in the DeepMove section of `docs/supplementary/benchmarking.md`.
```


## Code Example

The DeepMove one-shot script runs the whole pipeline in order (preprocessing → training (evaluation embedded in the training loop, per-epoch accuracy) → re-evaluation with the best checkpoint):

```bash
bash scripts/benchmark/deepmove/run.sh
```

The author-protocol hyper-parameters are in `scripts/benchmark/deepmove/configs/deepmove_nyc.yaml`; data requirements, multi-seed runs, and the authors' released-data reproduction path (one-shot `scripts/benchmark/deepmove/scripts/convert.py`, then `STAGES=training,evaluation`) and other basis details are in `scripts/benchmark/deepmove/README.md`. The intermediate-artifact root defaults to `WORK_DIR=/tmp/deepmove_dl`; on a development machine override it explicitly with `WORK_DIR=<dir> bash scripts/benchmark/deepmove/run.sh`.

```{tip}
1. DeepMove models "the sequential information of the current session" and "the periodic information of the trajectory history" in parallel: the recurrent module produces the current mobility status, the historical attention module selects the context from history conditioned on that status, and the concatenation passes through fully-connected layers to predict the next location — periodicity matching is learned from data, with no preset periodic template.
2. History candidates have two generators: embedding encode (shape onto the time grid + sampling, default average sampling) is cheap, sequential encode (run history through a recurrent network and use every step's output as candidates) is more accurate but costlier; the headline model attn_avg_long_user is the former plus the user ID embedding.
3. When reproducing, do not "fix along the way" two author semantics: the long-history mean-pool group-counting loop misses its final flush (tail records do not participate in pooling), and the best-epoch is selected by test acc (author semantics, no separate val) — both are parts pinned bit-for-bit by the TrajDL reproduction protocol; see `scripts/benchmark/deepmove/README.md`.
4. **Declared deviation**: batch 1→64 is the largest **Declared deviation** — "the SGD gradient combination changes, so it is not bit-for-bit comparable with the authors' training trajectory"; the alignment verdict instead uses the authors' single-run anchor tolerance band plus the two-sided 5-seed variance; see the DeepMove section of `docs/supplementary/benchmarking.md`.
```
