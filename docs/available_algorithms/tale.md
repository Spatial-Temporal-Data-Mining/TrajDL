# TALE

[[TKDE'22] Pre-Training Time-Aware Location Embeddings from Spatial-Temporal Trajectories](https://ieeexplore.ieee.org/document/9351627)


## Abstract

A location embedding maps every place (typically a POI) to a low-dimensional vector reused by downstream tasks such as next-location prediction and trajectory classification. Most prior practice borrows the word2vec training paradigm: treat location-visit sequences as sentence corpora and extract "place function" from co-occurrence contexts. But human mobility is highly time-regular — the same place can play entirely different roles at different times of day — and pure context models are blind to the "visit time", the core pain point the authors identify. TALE's (**T**ime-**A**ware **L**ocation **E**mbedding) solution: on top of the word2vec-style context objective, split the day into **time slices** and **build one Huffman tree per time slice from that slice's POI frequency distribution**, using hierarchical softmax to encode the visit time directly into the output layer (the authors' repo states: "TALE introduces a temporal tree structure that segments time into intervals and utilizes hierarchical softmax to further incorporate temporal information"). The paper's contributions:

  1. Propose TALE: a time-aware hierarchical-softmax location-embedding model — context information is still carried by word2vec-style input embeddings, while temporal information enters per-slice output structures (each visit is expanded into node-wise binary classifications along its time slice's Huffman path);
  2. **An influence span** soft-membership mechanism: one visit can be apportioned across adjacent time slices in proportion to time, avoiding the hard switch at slice boundaries; with span 0 it degenerates to single-slice hard membership;
  3. Produces a **static** location-embedding lookup table that plugs into downstream models out of the box once training ends; the paper's experiments cover three downstream families — classification, next-location prediction, and flow prediction (the authors' code entries `downstream/classify.py` / `next_loc.py` / `flow.py` map to these three).


## Preliminaries

**Check-in sequences and visit moments**. TALE's training corpus is each user's time-ordered visit sequence (the paper and code treat trajectory data and check-in data alike):

$$
S_u = \bigl[\,(l_1, t_1),\ (l_2, t_2),\ \dots,\ (l_{n}, t_{n})\,\bigr], \qquad l_i \in \mathcal{L}
$$ (tale_visit_seq)

$l_i$ is the POI id of the $i$-th visit ($\mathcal{L}$ is the full POI set) and $t_i$ the visit moment. A day is reduced to minute resolution: the code identifies a visit's moment of the day with its "minute of day"—

$$
m(t) \;=\; \Bigl\lfloor \frac{t \bmod (24 \times 60 \times 60)}{60} \Bigr\rfloor \;\in\; [\,0,\,1440\,)
$$ (tale_minute_of_day)

Each POI has an embedding of dimension $d$ (experiments use $d = 128$), and what pre-training learns is precisely this embedding table $U \in \mathbb{R}^{|\mathcal{L}| \times d}$; the training product is a **static** lookup table (downstream only looks up, never updates — the authors' protocol has downstream `freeze_embedding: true`; TrajDL's default fine-tuning protocol instead permits joint fine-tuning).

**Task formalization**. Two stages. **Pre-training**: self-supervised learning of the location-embedding table $U$ (the signal is the hierarchical-softmax objective below, no labels). **Downstream next-location prediction**: given the prefix of a user's visit history, predict the next visited location:

$$
\hat{l}_{n+1} \;=\; \arg\max_{l \,\in\, \mathcal{L}}\; P\bigl(\,l \;\big|\; (l_1,t_1),\dots,(l_n,t_n)\,\bigr)
$$ (tale_nextloc_task)

The primary metric is acc@1. This repo's benchmark reproduces the next-loc downstream family; the authors' code has two further downstream entries (classification and flow prediction) not included in the unified matrix.


## The TALE Algorithm

TALE's mechanism splits into five blocks: time slicing and visit membership → one Huffman tree per time slice → sliding-window context-target sample pairs → the time-aware hierarchical-softmax loss → pre-training and downstream integration. All formulas in this section were checked line by line against the authors' released code; line numbers refer to the TALE authors' public repository (Logan-Lin/TALE, see References) and the TrajDL implementation `python/trajdl/algorithms/embeddings/tale.py`.

```{note}
At the time of writing, the paper's official PDF was unavailable (IEEE paywall, see the references at the page end), so the formulas take the authors' code as the first source of truth; only mechanisms that can be cross-confirmed are stated, and paper formula numbers/symbols are never transcribed from secondary sources.
```

### Time slicing and visit membership

The day's minute axis $m \in [0, 1440)$ is cut into $\lceil 1440 / T_s \rceil$ time slices of length $T_s$ (minutes), and the slice of visit $m$ is:

$$
\mathrm{slot}(m) \;=\; \Bigl\lfloor \frac{m \bmod 1440}{T_s} \Bigr\rfloor
$$ (tale_slot)

The authors' run configuration uses $T_s = 240$ (6 slices per day). If the **influence span** $L > 0$ is set, a visit's influence interval is $[\,m - L/2,\; m + L/2\,]$ of length $L$; intersecting that interval with each time slice it spans, the $j$-th intersected slice receives the fraction

$$
\mathrm{prop}_j \;=\; \frac{\bigl|\;[\,m - L/2,\ m + L/2\,] \;\cap\; \mathrm{slot}_j\,\bigr|}{L}, \qquad \sum_j \mathrm{prop}_j = 1
$$ (tale_influ_span)

The code implementation merges the interval endpoints and the interior slice boundaries into an ascending list of minute breakpoints; the difference between adjacent breakpoints divided by $L$ gives the fraction; **the authors' run configuration has $L = 0$, i.e. every visit belongs to exactly one slice with weight 1.0** — the soft assignment is an optional mechanism kept in the code (`embed/tale.py:13-25` gen_all_slots, TrajDL's same logic at `embeddings/tale.py:67-91`).

### One Huffman tree per time slice

For each time slice $s$, count the frequency of each POI among the visits falling in that slice

$$
f_s(l) \;=\; \bigl|\, \{(l_i, t_i) \in \textstyle\bigcup_u S_u \;:\; \mathrm{slot}(t_i) = s\}\,\bigr|
$$ (tale_freq_stat)

and build a Huffman tree from the frequency table $f_s$: repeatedly merge the two lowest-frequency nodes, summing their frequencies (`embed/w2v.py:161-180` `_build_tree`) — high-frequency POIs get short paths and low-frequency ones long, so a prediction's compute concentrates on high-traffic places. The root-to-leaf path encodes branches as 0/1: left as 1, right as 0 (`w2v.py:182-199` `_gen_path`: left `code + [1]`, right `code + [0]`). The inner nodes on POI $l$'s path in slice $s$'s tree split into two groups by code value:

$$
\mathrm{path}_{s}(l) \;=\; \mathrm{pos}_{s}(l) \;\|\; \mathrm{neg}_{s}(l), \qquad \mathrm{pos}_{s}(l) = \{\,n \in \mathrm{path}_{s}(l) : \mathrm{code}(n) = 1\,\}
$$ (tale_huffman_split)

($\mathrm{neg}_s(l)$ is the inner-node set with code 0; `w2v.py:201-211` `_get_all_pos_neg` produces `id2pos / id2neg`; the authors' code pushes POIs onto the heap in ascending id order, so with tied frequencies the tree shape is decided by heap-insertion order.) The inner-node ids of all slices are globally offset and concatenated into one "forest":

$$
\mathrm{id}_{\mathrm{global}}(n, s) \;=\; \mathrm{id}_{\mathrm{local}}(n) \;-\; \mathrm{offset}_s^{\mathrm{tree}} \;+\; \mathrm{offset}_s^{\mathrm{global}}, \qquad \mathrm{offset}_s^{\mathrm{global}} = \sum_{s' < s} \mathrm{inner}(s')
$$ (tale_forest_offset)

(`embed/tale.py:74-75` first subtracts each tree's own leaf-id offset, then accumulates the cross-slice offset `_total_offset`, `tale.py:64`; inner-node global ids start at 1, and **id 0 is reserved as path padding** — the output embedding table sets `padding_idx=0`, keeping it identically zero and out of the gradient — `embed/tale.py:93`.) TrajDL parallelizes forest construction (corpus statistics → per-slice tree building → CSR assembly) into Rust (`build_tale_huffman_forest`, `src/binding/algo/tale_forest.rs`): measured at xian scale 3h20m → 2.04s, bit-for-bit identical with the original Python implementation.

### Context window and training samples

Per the authors' `run.py` configuration, each user sequence produces training rows with a $2w + 1$ sliding window ($w = 2$): the center POI is the prediction target, and the $w$ POIs before and after form the context—

$$
C_i \;=\; \bigl[\, l_{i-w},\, \dots,\, l_{i-1},\;\; l_{i+1},\, \dots,\, l_{i+w} \,\bigr]
$$ (tale_context_window)

(`embed/tale.py:66-81` `gen_path_pairs`: center `sentence[i+w]`, context `sentence[i:i+w] + sentence[i+w+1:i+2w+1]`.) Each visit of the center POI looks up its path and weights $(\mathrm{pos}_s, \mathrm{neg}_s, \mathrm{id}_s, \mathrm{prop}_s)$ by its time slice; one (window row × time slice) is one training row — with $L = 0$ each window row corresponds to exactly one row.

### The time-aware hierarchical-softmax loss

The model has three embedding tables (`embed/tale.py:84-100`): input embeddings $u_l$ (the POI table, output as the product after training), inner-node embeddings $w_n$ (shared across the forest), and time-slice embeddings $e_s$; input embeddings initialize uniformly on $[-0.5/d,\ 0.5/d]$ and the other two are zero-initialized. Given a training row $(C, s, \mathrm{prop}, \mathrm{pos}_s, \mathrm{neg}_s)$, the context embeddings are first summed into the query vector (CBOW style):

$$
v_C \;=\; \sum_{l \,\in\, C} u_l
$$ (tale_cbow_sum)

Each inner node on the target POI's path in that slice's tree gets a binary-classification score: for the code-1 node set $\mathrm{pos}_s$, node scores $x_n = v_C \cdot w_n$ take the log sigmoid $\bigl(\log \sigma(-x_n)\bigr)$, and for the code-0 set $\mathrm{neg}_s$, $\log \sigma(x_n)$ (the authors' implementation convention: path nodes of one batch are passed split by code value, two branches `F.logsigmoid(-1 \cdot \mathrm{score})` and `F.logsigmoid(+\mathrm{score})` — `embed/tale.py:114-124`, translated line by line in TrajDL at `embeddings/tale.py:661-671`):

$$
\ell_{\mathrm{path}} \;=\; \sum_{n \,\in\, \mathrm{pos}_{s}} \log \sigma\bigl(-\,v_C \cdot w_{n}\bigr) \;+\; \sum_{n \,\in\, \mathrm{neg}_{s}} \log \sigma\bigl(v_C \cdot w_{n}\bigr)
$$ (tale_loss_path)

A third term treats **the time slice itself** as a target: the slice embedding $e_s$ is scored against the query vector the same way:

$$
\ell_{\mathrm{slot}} \;=\; \log \sigma\bigl(-\,v_C \cdot e_{s}\bigr)
$$ (tale_loss_slot)

(`embed/tale.py:126-128`.) A training row's loss is weighted by its slice weight $\mathrm{prop}$ and **summed** over rows within the batch (not averaged — the learning rate must be tuned on this basis — `embed/tale.py:130`):

$$
\mathcal{L}_{\mathrm{TALE}}(C, s) \;=\; -\,\mathrm{prop} \cdot \bigl(\, \ell_{\mathrm{path}} + \ell_{\mathrm{slot}} \,\bigr)
$$ (tale_loss_total)

```{note}
The hierarchical-softmax output distribution expands over the tree as $\prod \sigma(\cdot)^{1-\mathrm{code}} (1-\sigma(\cdot))^{\mathrm{code}}$, and $\ell_{\mathrm{path}}$ is its negative log-likelihood decomposed node by node. The authors' code has no separate random negative-sampling branch — the "negative samples" are the code=0 sibling inner nodes on the target POI's Huffman path; random negative sampling (`ns`) is merely the control baseline in the same repo (the authors' public repository).
```

### Pre-training and downstream integration

The training loop flattens each batch into a (window row × slice) matrix, pads the variable-length paths with 0, and runs forward/backward (`embed/tale.py:133-167` `train_tale`); the authors' run configuration uses the Adam-family sparse optimizer SparseAdam, lr $10^{-3}$, batch 64, 10 epochs (`run.py:30-34, 86-97`). At the end only the input embeddings $u$ are output as location embeddings (`train_tale` returns `u_embeddings.weight`); the inner-node and slice embeddings are training scaffolding and unused downstream. Downstream attaches the frozen embedding table to a sequence model (the authors' repo has classification / next-loc / flow task entries; its Foursquare next-loc benchmark uses a single-layer GRU), metric acc@1.

### Control embeddings (authors' code basis)

The same downstream code switches the `--embed` embedding source (`run.py:69`): besides `tale` there are `fc` (a randomly initialized embedding layer **trained end to end with the downstream task**, `run.py:77`), `random` (a uniform random matrix **frozen**, `run.py:78-81`), `ns` / `hs` (plain word2vec negative-sampling / hierarchical-softmax baselines), and `p2v` / `teaser` (POI2Vec, Geo-Teaser). The TrajDL side provides `configs/foursquare_*_random.yaml` random-control configurations (no pre-trained weights loaded, the downstream protocol matching the main experiment item by item, `scripts/benchmark/tale/README.md` "Random baseline" section; integration acceptance line: TALE acc@1 ≥ random-control acc@1 × 1.20).

```{tip}
1. TALE's time awareness comes not from concatenating time features but from the **output structure**: one Huffman tree per time slice grown from that slice's POI frequencies, the prediction target expanded into node-wise binary classifications, so the visit moment directly shapes the loss; 6 slices a day, one tree each, is precisely the minimal "temporal tree structure".
2. The batch loss is weighted by slice weight prop and then **summed** (not averaged), inner-node id 0 is the padding slot, and with tied frequencies the tree shape depends on heap-insertion order — these three details must be pinned for a bit-for-bit reproduction, and `py_tests/algorithms/parity/test_tale_parity.py` nails each one with golden fixtures.
3. On the reproduction basis, the TrajDL version's four-city acc@1 all fall within the authors' 5-seed anchor's ±1 std neighborhood (0.97×–1.02×, see the TALE section of `docs/supplementary/benchmarking.md`); one **Declared deviation**: the pre-training optimizer — "the authors use SparseAdam lr 1e-3 × 10 epochs / batch 64; TrajDL uses dense Adam lr 1e-3 with a val_loss patience-3 guardrail; measured to have no material impact" (verbatim from the TALE section's Some tips in `docs/supplementary/benchmarking.md`).
```


## Training Protocol (Author-Aligned)

| Item | Value |
|----|-----|
| Embedding dimension | embed_size = 128 |
| Sliding window | window_size = 2 (context takes 2 points on each side) |
| Time slicing | slice_len = 240 min (6 slices per day), influ_len = 0 (single-slice hard membership) |
| Pre-training | lr 1e-3, batch 64, ≤10 epochs + EarlyStopping(patience=3) |
| Pre-training optimizer | TrajDL dense Adam (the authors' SparseAdam, **Declared deviation**, see tip 3 above) |
| Downstream data protocol | Foursquare split globally 60/20/20 by day; pre-training corpus = one complete sequence per user within the train days; next-loc samples = growing prefixes within 12h sessions, pre_len = 1 (`scripts/benchmark/tale/scripts/samples.py`) |
| Vocabulary | all POIs (tokenizer `min_count=0`) |
| Downstream protocol | default ERPP (2-layer LSTM hidden 512 / lr 1e-4 / joint embedding fine-tuning); the authors' protocol `foursquare_nyc_finetune_author.yaml` (single-layer GRU 256 / lr 1e-3 / val_acc1 early stopping / frozen embeddings) |
| Determinism | `run.sh --seed_everything <seed>` through the whole chain; 5-seed basis [42, 43, 44, 45, 46] |

```{note}
Every value in the table aligns item by item with the authors' `run.py` hard-coded configuration and this repo's README "key hyper-parameters" table; why two downstream protocols coexist and the complete **Declared deviation** list are in the TALE section of `docs/supplementary/benchmarking.md`, not expanded on this page.
```


## Code Example

Reproducing TALE takes four steps: preprocessing (splitting location sequences + tokenizer) → pre-training (offline Huffman-forest construction + embedding training) → downstream fine-tuning → independent evaluation. The one-shot script runs the whole pipeline in order:

```bash
bash scripts/benchmark/tale/run.sh
```

Data requirements, step-by-step execution, and the author-protocol switch and other basis details are in `scripts/benchmark/tale/README.md`. The intermediate-artifact root defaults to `WORK_DIR=/tmp/tale_dl`; on a development machine override it explicitly with `WORK_DIR=<dir> bash scripts/benchmark/tale/run.sh`.


## References

- [TKDE'22 — Pre-Training Time-Aware Location Embeddings from Spatial-Temporal Trajectories](https://ieeexplore.ieee.org/document/9351627) (the official IEEE TKDE 34(11) page, **paywall**). Authors' bibliographic entry: H. Wan, Y. Lin, S. Guo, Y. Lin, IEEE TKDE, vol. 34, no. 11, pp. 5510-5523 (2021 online). The free mirror `openreview.net/pdf?id=38kcZnve95` was unreachable on the day (HEAD/GET anti-crawl 403; the PDF was not retrieved in three attempts in 2026-10). **All mechanisms and formulas on this page are limited to what is cross-confirmed by the authors' released source (Logan-Lin/TALE, algorithm files byte-identical to upstream); no formula was transcribed from the paper PDF**.
- Official implementation: the authors' public repository [Logan-Lin/TALE](https://github.com/Logan-Lin/TALE).
- The reproduction verdict and run-batch basis: the TALE section of `docs/supplementary/benchmarking.md`.
