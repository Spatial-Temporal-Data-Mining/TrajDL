# T2VEC

Deep representation learning for trajectory similarity computation (ICDE 2018, the original paper PDF link is no longer valid)


## Abstract

Computing *trajectory similarity* is an important task in the trajectory-sequence domain. Traditional algorithms are mostly based on *dynamic programming*, which suffers from the following main drawbacks:

  1. time complexity $O(n^2)$
  2. poor performance on *non-uniform*, *low-sampling-rate*, and *noisy* trajectory sequences

The authors therefore propose **T2VEC** (**t**rajectory **to** **v**ector), a deep-learning method built on the seq2seq model, aiming to learn high-quality *trajectory embeddings* that address the above difficulties. The paper's contributions:

  1. Without sample labels, construct learning samples through sequence-sample augmentation.
  2. Improve the positive-label sampling of the *noise contrastive estimation* loss using the spatial-proximity prior, proposing the *spatial proximity aware loss*.

In this way, T2VEC better represents the distance-related information of locations in trajectory sequences.


## Preliminaries

The seq2seq model structure is shown in [Figure 1](#seq2seq-arch); the input is a token sequence $\mathrm{x}$ and the output is a token sequence $\mathrm{y}$:

```{figure} ../_static/images/t2vec_seq2seq_model.jpg
:alt: seq2seq model structure
:align: center
:width: 600px
:name: seq2seq-arch

Figure 1. seq2seq model structure (source: T2VEC paper, original PDF link no longer valid)
```

From the chain rule of the seq2seq model we obtain:

$$
\mathbb{P}(y_1,...,y_{|y|} \vert x_1,...,x_{|x|}) = \mathbb{P}(y_1 \vert x) \prod_{t=2}^{|y|} \mathbb{P}(y_t \vert y_{1:t-1},x)
$$ (chain_rule_1)

The input trajectory sequence $\mathrm{x}$ passes through the *encoder* and outputs a fixed-dimension (e.g. $d=512$) vector representation $v$; in RNN-family models this is the hidden state output by the encoder's last *unit*, so {math:numref}`chain_rule_1` simplifies to:

$$
  \mathbb{P}(y_t \vert y_{1:t-1}, x) = \mathbb{P}(y_t \vert y_{1:t-1}, v)
$$ (chain_rule_2)

The *decoder* turns $v$ and $y_{1:t-1}$ into the hidden state $h_{t}$ at every time step $t$:

$$
  h_t = f_{dec}(v, y_{1:t-1}) = \begin{cases} f_{dec}(v, EOS) & t=1 \\ f_{dec}(h_{t-1}, y_{t-1}) &  t >= 2, \end{cases}
$$ (decoding)

So $\mathbb{P}(y_t \vert y_{1:t-1}, v)$ can be modeled as:

$$
  \mathbb{P}(y_t=u \vert y_{1:t-1}, v) = \mathbb{P}(y_t=u|h_t)=\frac{\exp(W_u^Th_t)}{\sum_{v \in V}\exp(W_v^Th_t)}
$$ (post_prob)

$W^T$ is the mapping matrix from the *hidden state space* to the *vocabulary*, $u$ is a candidate element of the vocabulary, $W_u^T$ is row $u$ of that matrix, and $V$ denotes the size of the dictionary space.

Combining Eqs. {math:numref}`chain_rule_1`, {math:numref}`chain_rule_2`, {math:numref}`decoding` and {math:numref}`post_prob`: obtaining the output $\mathrm{y}$ from the input $\mathrm{x}$ through the seq2seq model, the model can be trained with the cross-entropy loss under the supervised-learning paradigm.


## The T2VEC Algorithm


### Definitions

Before the method modeling, we define:

* $T$: a *trajectory sequence*, a sequence of discrete trajectory points collected in the real world.
* $R$: the *underlying route*, a continuous distribution in the *hidden state space*; sampling from this distribution yields a discrete trajectory sequence in the real world. The distribution has no direct closed form (we cannot write its mathematical formula); we can only observe its real-world samples — the set of trajectory sequences.
* $P_\theta(T|R)$: the prior distribution; sampling it directly yields a trajectory-sequence sample $T$ of the underlying route $R$
* $Q_\phi(R|T)$: the posterior distribution, which infers from a trajectory-sequence sample $T$ the distribution $R$ in the hidden state space; this distribution also has no closed form.

```{figure} ../_static/images/latent_space.svg
:alt: Underlying-route modeling
:align: center
:width: 300px
:name: latent-model

Figure 2. Hidden state space modeling
```

```{tip}
This style of modeling is already common in deep learning; for a deeper understanding see [Auto-Encoding Variational Bayes](https://arxiv.org/pdf/1312.6114).
```

In the definitions above, $R$ is regarded as the compressed representation of $T$ in a continuous vector space: if a model can capture this hidden state distribution well, $R$ is a good *vector representation* of $T$. Given such a model, feeding in trajectory $T$ yields $T$'s vector representation $R$.

For this kind of trajectory-sequence representation problem, RNN-family models come immediately to mind; the crux is how to train the model.


### Method modeling

T2VEC's goal is: given trajectory $T$, generate its vector representation in the hidden state space — the underlying route $R$ — described as:

$$
\mathcal{L} = \max\mathbb{P}(R|T)
$$ (max_post_prob)

As noted in the definitions, $T$ is a real-world trajectory-sequence point set while $R$ is a hidden state variable assumed during modeling — never directly observed, and a closed form of its distribution is hard to obtain. In other words, we cannot compute the value of $R$ given $T$ directly from any mathematical formula or model with known parameters.

T2VEC therefore models as follows: suppose a route $R$ has two observable trajectory sequences $T_a$ and $T_b$ ($R$ is a distribution in a continuous space and can have many sampled trajectory-sequence samples). Both sequences are non-uniform (real trajectory sequences are non-uniform), but $T_a$ is sampled at a low rate while $T_b$ at a high rate. We then regard $T_b$ as closer to $R$ than $T_a$, giving the relation:

$$
  \max \mathbb{P}(R|T_a) \approx \max \mathbb{P}(T_b|T_a)
$$ (sim_by_sampling)

Note that because $R$ is a hidden variable whose distribution is unknown, we cannot sample $R$ to obtain observation pairs $(T_a, T_b)$, and we have no "labels" telling whether two sequences were generated by the same distribution. The authors therefore construct the sample pairs $(T_a, T_b)$ with the following clever device:

* Randomly sample a trajectory sequence $T_{original}$ from the real dataset, then randomly sample a sequence $T_a$ from $T_{original}$ at rate $r_a$ and a sequence $T_b$ from $T_{original}$ at rate $r_b$, with $r_b > r_a$; this yields an observation pair $(T_a, T_b)$ originating from the same route $R$ (under the assumptions above).

This resolves the label problem in computing $\max\mathbb{P}(R|T)$. In the seq2seq *encoder-decoder* architecture, the input is $T_a$, the label is $T_b$; the encoder turns $T_a$ into a high-dimensional vector representation $v$ — precisely the vector representation of the hidden route $R$ in the modeling above — and the decoder generates $\tilde{T}_b$ step by step.

After training, if $\tilde{T}_b$ is sufficiently close to $T_b$ (e.g. under the mean squared error or cross-entropy measures), the model has captured the vector features $v$ of trajectory sequences $T$ well.

Further, to make the learned features more robust to noise in the data, the sample construction applies different degrees of *distortion* (manifesting here as added noise) to the samples:

* For the sequence $T_a$, randomly pick a trajectory point $P(p_x, p_y)$ and add Gaussian perturbation:

  $$
  p\prime_x=p_x + 30·d_x
  $$ (distortion_1)

  $$
  p\prime_y = p_y + 30·d_y
  $$ (distortion_2)

where $d_x \sim Gaussian(0,1), d_y \sim Gaussian(0,1)$. This sample-construction scheme, combined with model training, copes well with the three problems raised earlier: **non-uniformity**, **low sampling rate**, and **noise**.

```{tip}
Without labels, augmenting the original sample (sampling, distortion, masking, etc.), pairing the new sample with the original one, and training on such pairs is today's common unsupervised contrastive sample construction — e.g. [MAE(2021)](https://arxiv.org/pdf/2111.06377) in computer vision and [BERT(2019)](https://arxiv.org/pdf/1810.04805) in natural language processing.
```


### Loss functions

In {math:numref}`post_prob` we can see the decoder's output head is actually a classification model: the hidden variable $h_t$, combining historical trajectory-sequence features and encoder features, passes through a linear layer ($W$) and a $\mathrm{softmax}$ layer to output the predicted probability of every location element in the vocabulary.

For this classification problem's loss, seq2seq-based natural language processing tasks typically use the *negative log-likelihood loss*:

$$
  \mathcal{L_1}=-\log \prod_{t}\mathbb{P}(y_t \vert y_{1:t-1}, x)
$$ (nll_loss)

Applied directly to the trajectory-sequence task, this loss has a drawback: suppose the label at time $t$ is $y_t$, two other candidates are $y_1$ and $y_2$ with $\mathrm{distance}(y_t, y_1)>\mathrm{distance}(y_t, y_2)$ — the loss penalizes both with equal weight, which is unreasonable: the candidate $y_1$ farther from the label $y_t$ should receive a larger penalty. {math:numref}`nll_loss` does not express this spatial-neighbor relation, yet this spatial-proximity prior can be brought into the loss.

T2VEC therefore proposes the spatial-distance-weighted loss, the *spatial proximity aware loss*:

$$
  \mathcal{L_2}=-\sum_{t=1}^{|y|}\sum_{u \in V}w_{uy_t} \log \frac{\exp(W_u^Th_t)}{\sum_{v \in V}\exp(W_v^Th_t)}
$$ (spa_loss)

where:

$$
  w_{uy_t}=\frac{\exp(-||u-y_t||_2/\theta)}{\sum_{v \in V}\exp(-||v - y_t||_2/\theta)}
$$ (spa_weight)

Here $u$ is a candidate label in the vocabulary, $y_t$ is the true label, and $||u-y_t||_2$ is the *euclidean distance* between the two grid centers. $w_{uy_t}$ is thus the softmax-normalized weight of the distance between the candidate label and the true label: the larger $||u-y_t||_2$, the larger $w_{uy_t}$ and the larger its share of the penalty.

When the model predicts few classes — e.g. ResNet classifies only 1000 classes on ImageNet — computing the $\mathrm{softmax}$ is fine; but when the class count is huge — vocabularies in the trajectory-sequence and NLP domains can reach tens of thousands — the $\mathrm{softmax}$ becomes very slow and hard to train.

That is, {math:numref}`spa_loss` requires two sums over the whole vocabulary during training, so its computational complexity is large when the dictionary is big.

$$
  \sum_{u \in V}w_{uy_t}(w_{u}^Th_t-\log \sum_{v \in V} \exp(W_v^Th_t))
$$ (spa_loss_2)

For this type of problem, the usual solution from the NLP domain is *noise constrative estimation*.

```{tip}
On noise contrastive estimation, see [NCE](http://proceedings.mlr.press/v9/gutmann10a/gutmann10a.pdf) and [Candidate Sampling](https://www.tensorflow.org/extras/candidate_sampling.pdf).
```

### Positive/negative label sampling

From observations of the real data the authors draw two conclusions:

* Apart from the candidate labels close to the true label $y_t$, the vast majority of $w_{uy_t}$ in {math:numref}`spa_weight` are extremely small;
* For {math:numref}`spa_loss`, an approximate rather than exact computation suffices.

Based on these, T2VEC proposes approximating {math:numref}`spa_loss` and {math:numref}`spa_weight` (an improved NCE algorithm):

* Candidate label set: the weights need only be computed for the $K$ grids closest to $y_t$, defined as $\mathcal{N}_K(y_t)$.
* Negative label set: sample it with the NCE method, i.e. from $V-\mathcal{N}_K(y_t)$, giving the negative label set $\mathcal{O}(y_t)$, where $V$ is the full vocabulary.

Hence Eqs. {math:numref}`spa_loss` and {math:numref}`spa_weight` further derive to:

$$
  \mathcal{L}_3=-\sum_{t=1}^{|y|}\sum_{u \in \mathcal{N}_k(y_t)}w_{uy_t}(W_u^Th_t-\log\sum_{v \in \mathcal{NO}}\exp(W_v^Th_t))
$$ (spa_loss_with_nce)

where,

$$
  w_{uy_t}=\frac{exp(-||u-y_t||_2/\theta)}{\sum_{v \in \mathcal{N}_K(y_t)}\exp(-||v-y_t||_2/\theta)}
$$ (spa_weight_with_nce)

$$
  \mathcal{NO}=\mathcal{N}_K(y_t) \cup \mathcal{O}(y_t)
$$ (nce_candidate_set)

```{tip}
For negative-label sampling, see Tensorflow's [sampled_softmax_loss](https://www.tensorflow.org/api_docs/python/tf/nn/sampled_softmax_loss) and the [log_uniform_candidate_sampler](https://github.com/tensorflow/tensorflow/blob/v2.16.1/tensorflow/python/ops/candidate_sampling_ops.py) implementation.
```


## Code Example

We implement T2VEC training and inference on the Porto dataset with `TrajDL` in notebook form; see the [T2VEC code example](../examples/t2vec_example.md).


```{tip}
1. This section covered the trajectory-similarity task, its state of the art, and its difficulties.
2. This section covered the T2VEC algorithm, which builds on the seq2seq model and improves it with sample-contrast augmentation and a spatial-proximity loss, capturing high-quality sequence representations.
```
