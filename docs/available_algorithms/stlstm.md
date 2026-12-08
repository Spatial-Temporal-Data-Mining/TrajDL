# HST-LSTM

[[ICJAI2018] HST-LSTM: A Hierarchical Spatial-Temporal Long-Short Term Memory Network for Location Prediction ](https://www.ijcai.org/proceedings/2018/0324.pdf)


## Abstract

Location prediction is an important research area within trajectory-sequence analysis. In this paper the authors propose an improved HST-LSTM model aimed at predicting the user's next location under weak time constraints. The model improves upon the LSTM by incorporating spatio-temporal constraints, alleviating the challenges brought by data sparsity. The authors further propose an Encoder-Decoder hierarchical HST-LSTM model, namely HST-LSTM, which introduces a contextual location representation layer that integrates the contextual location information of the user's historical visits, thereby effectively improving the accuracy of next-location prediction.


## Preliminaries

### Terminology

Before introducing HST-LSTM, the paper's key terms must first be defined:

* **AOI** (Area of Interest): a geographic region providing related functions, such as a shopping mall, a residential community, or an office building. An AOI is depicted on a map by enclosing a region in a polygon, forming a closed area; that area is an AOI.
* **Visit Record**: the set of AOIs a user has visited over a past period (weeks or months).
* **Visit Session**: the sequence of AOIs a user visited within a specific time span (in this paper, natural days are used for the split, so one span is one day). AOIs within the same session are strongly correlated and reveal the user's movement pattern.
* **Visit Session Sequence**: a visit session sequence contains a user's consecutive visit sessions. A user's historical visit-session information can be viewed as context information, usable to help predict the next AOI the user will visit or future visit sessions.


### Symbol definitions

For the domain terms above, we now give the mathematical symbol definitions used in reading the paper.

Suppose a user $u$ has $n$ past visit sessions $\{S_1, S_2, \ldots, S_n\}$, where one visit session $S_i(i \in [1, n])$ consists of an AOI sequence $\{l_1^i, l_2^i, \ldots, l_{m_i}^i\}$ and $m_i$ is the length of session $S_i$. The user $u$'s visit record $V_u$ can then be written as $\{\ldots, l_1^i, l_2^i, \ldots, l_{m_i}^i,\ldots,l_1^n, l_2^n, \ldots, l_{m_n}^n\}$; for simplicity we define $V_u$ as $\{l_1^u, l_2^u, \ldots, l_N^u\}$, where $N$ is all locations user $u$ has visited.

The location prediction task in this paper is thus defined as: given the set of the first $j$ locations visited by user $u$, $\{l_1^u, \ldots, l_j^u\}$, predict the set of the future $N-j$ locations the user is most likely to visit, $\{l_{j+1}^u, \ldots,l_N^u\}$.

```{figure} ../_static/images/stlstm_aoi.jpg
:alt: AOI example
:align: center
:width: 600px
:name: stlstm-aoi

Figure 1. AOI example (source: [HST-LSTM](https://www.ijcai.org/proceedings/2018/0324.pdf))
```

## HST-LSTM

The HST-LSTM structure diagram is as follows:

```{figure} ../_static/images/stlstm_arch.jpg
:alt: HST-LSTM structure diagram
:align: center
:width: 600px
:name: HST-LSTM-arch

Figure 2. HST-LSTM structure diagram (source: [HST-LSTM](https://www.ijcai.org/proceedings/2018/0324.pdf))
```

HST-LSTM is an encoder-decoder architecture; its most reused module, the HST-LSTM unit, improves the standard LSTM by folding in temporal and spatial information, while the Contextual-LSTM module represents the historical visit sessions, bringing in context information.

### The HST-LSTM module

The HST-LSTM unit is an improved standard LSTM. Given the input $l_t$ at time $t$ and letting $h_t$ be the unit's output hidden state, the HST-LSTM inference formulas are:

$$
g_t = \phi(\mathbf{W}_{lg}l_t + W_{hg}h_{t-1} + b_g)
$$ (g_t)

$$
i_t = \sigma(\mathbf{W}_{li}l_t + W_{h_i}h_{t-1} + F_i(s_{t-1},q_{t-1}) + b_i)
$$ (i_t)

$$
f_t = \sigma(\mathbf{W}_{lf}l_t + W_{hf}h_{t-1} + F_f(s_{t-1},q_{t-1}) + b_f)
$$ (f_t)

$$
o_t = \sigma(\mathbf{W}_{lo}l_t + W_{ho}h_{t-1} + F_f(s_{t-1},q_{t-1}) + b_o)
$$ (o_t)

$$
c_t = f_t \cdot c_{t-1} + i_t \cdot g_t
$$ (c_t)

$$
h_t = o_t \cdot \phi(c_t)
$$ (h_t)

where $s,q \in \mathbb{R}^d$ are the spatial influence factor and temporal influence factor defined in HST-LSTM. $s_{t-1}$ and $q_{t-1}$ are the spatial and temporal vector representations between location $l_{t-1}$ and location $l_t$. $F(\cdot)$ is a linear additive function defined as:

$$
F_k(s_{t-1}, q_{t-1}) = \mathbf{W}_{sk}s_{t-1} + \mathbf{W}_{qk}q_{t-1},k=i,f,o
$$ (calc_sp_feat)

where $\mathbf{W}_{sk},\mathbf{W}_{qk} \in \mathbb{R}^{|c| \times d}$ are linear transformation matrices and $|c|$ is the HST-LSTM hidden-layer dimension.

Here, because in the physical world the time intervals and spatial intervals collected between two AOIs are continuous variables, they must be discretized into tokens before they can be fed to the model; combined with an embedding layer they become model input. The authors' discretization slices these continuous intervals into slots, each slot being one token. The concrete discretization is described below.

Define a real-world time interval $v_q$ and spatial interval $v_s$ — e.g. a user moving from shopping area $AOI_1$ to residential community $AOI_2$ takes time $v_q$ and covers distance $v_s$ — then to discretize $v_q$ and $v_s$:

$$
q = \frac{\mathbf{Q}_{u(v_q)}[u(v_q)-v_q] +\mathbf{Q}_{l(v_q)}[v_q - l(v_q)]}{u(v_q) - l(v_q)}
$$ (time_slot)

$$
s = \frac{\mathbf{S}_{u(v_s)}[u(v_s)-v_s] +\mathbf{S}_{l(v_s)}[v_s - l(v_s)]}{u(v_s) - l(v_s)}
$$ (distance_slot)

where $u(v_q)$ and $l(v_q)$ are the upper and lower bounds of $v_q$ among the time slots, and $u(v_s)$ and $l(v_s)$ the upper and lower bounds among the distance slots (they can be seen as tokens). $Q \in \mathbb{R}^{N_q \times d}$ and $S \in \mathbb{R}^{N_s \times d}$ are the temporal and spatial factor matrices (they can be seen as embedding matrices), where $N_q$ and $N_s$ are the total numbers of temporal and spatial slots (they can be seen as the vocabulary size)

For example, if time slots are cut hourly and distance slots every 200 meters, and a user travels from the shopping mall back to their residential community taking 1.3 hours and covering 700 meters, then $v_q=1.3$, $v_s=700$; $v_q$ lies between time slots $[2, 3]$ and $v_s$ lies between distance slots $[3, 4]$, so $u(v_q)=3, l(v_q)=2, u(v_s)=4, l(v_s)=3$ give the vectorized $q$ and $v$.

### Encoder

Now the encoder's working principle. As said above about visit sessions, the visited-location sequence (AOI sequence) within a session is strongly correlated. Given a user $u$'s visit record $V_u$ containing sessions $\{S_1, S_2, \ldots,S_n\}$, for time step $i \in [1, n-1]$, the session $S_i = \{l_1^i, l_2^i, \ldots, l_{m_i}^i\}$ is first encoded into vector representations:

$$
\mathbf{l}_j^i = \mathbf{W}_l \cdot l_j^i
$$ (encoder_l)

$$
\mathbf{h}_j^{e,i} = STLSTM^e(\mathbf{h}_{j-1}^{e,i},\mathbf{l}_j^i)
$$ (encoder_h)

where $\mathbf{h}_0^{e,i}= \mathbf{0},j=1,\ldots,m_i,\mathbf{h}_e^i=\mathbf{h}_{m_i}^{e,i},\mathbf{h}_e^0=\mathbf{0}$. Using the HST-LSTM module, the encoder turns the AOI sequence of session $S_i$ into vector representations, where $\mathbf{W}_l$ is the embedding layer converting AOI location IDs into vectors. The last hidden state the encoder outputs for a session, $h_{m_i}^{e,i}$, serves as the vector representation of the whole session $S_i$, defined as $\mathbf{h}_e^i$.

### Global context encoding

After encoding the visit sessions into vectors, we hold the representations of all sessions $\{\mathbf{h}_e^0,\mathbf{h}_e^1,\ldots,\mathbf{h}_e^{n-1}\}$; an LSTM module encodes the context vectors across sessions to capture long-period features:

$$
h_c^i = LSTM^c(h_c^{i-1}, h_c^{i-1})
$$ (global_context)

where $h_c^0 = \mathbf{0};i=1, \ldots,n$. The $\mathbf{h}_c^i$ in {math:numref}`global_context` is the global context representation at time step $t$.

### Decoder and location prediction

For user $u$ we have the visit sessions ${S_1, S_2, \ldots, S_n}$ and the context representations $\{\mathbf{h}_c^0,\mathbf{h}_c^1,\ldots,\mathbf{h}_c^{n-1}\}$, so the decoding formulas are:

$$
\mathbf{l}_j^i=\mathbf{W}_l \cdot l_j^i
$$ (decoder_l)

$$
\mathbf{h}_j^{d,i}=STLSTM^d(\mathbf{h}_{j-1}^{d,i}, \mathbf{l}_j^i)
$$ (decode_h)

$$
\mathbf{h}_0^{d,i}=\mathbf{h}_c^i;j=1,\ldots,m_i;
$$ (decode_des)

where $l_j^i$ is the $j$-th AOI token in session $S_i$.

We define $\mathbf{h}_j^{d,i}$ as the combined features of the $j$ areas passed so far in session $S_i$, representing the user's routing purpose within time $j$; we therefore predict the probability of the user's next location from it:

$$
\mathbf{p}_j^i=softmax(\mathbf{W}_p \cdot \mathbf{h}_j^{d,i} + b_p)
$$ (project_layer)

$\mathbf{p}_j^i$ is the predicted probability over AOIs for the next location, from which the maximal probability of the next AOI is:

$$
p_j^i = max(\mathbf{p}_j^i)
$$ (max_prob)

### Optimization objective

Next-location prediction is essentially a classification task over candidate locations, so the optimization target is the same as for classification — maximum likelihood:

$$
J(\theta)=\sum_{k=1}^{\mathcal{N}} \sum_{S_i \in V^k} \sum_{j=1}^{m_i}\log p(l_j^i|l_1^i, l_2^i,\ldots,l_{j-1}^i, \mathbf{\theta})
$$ (optimization)

where $\mathcal{N}$ is all visit records, $l_j^i$ is the $j$-th AOI of session $S_i$, $m_i$ is the number of AOIs in $S_i$, and $\theta$ is all model parameters.

Clearly this objective converts to the *cross entropy* computation, which is not repeated here.

## Code Example

We implement ST-LSTM training and inference with `TrajDL` in notebook form; see the [ST-LSTM code example](../examples/stlstm_example.md).

```{tip}
1. This section covered the location prediction task in the trajectory-sequence domain.
2. This section covered the HST-LSTM model, which fuses and enriches features via spatio-temporal data features and global context features.
```
