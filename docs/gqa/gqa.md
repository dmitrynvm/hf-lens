# Grouped-query attention: notes

Notes from a Q&A about the GQA step in the hf-lens Layer Inspector, with gpt-oss-120b as the running example: hidden size 2880, 64 query heads, 8 K/V heads, head dim 64. Numbers in brackets refer to the numbered papers in [`papers/`](papers/), listed in [References](#references).

## 1. The GQA step is a reshape

As a computation, the GQA card is a pure reshape. `q.view(8, 8, 64)` does no arithmetic (0 FLOPs) and copies no memory: the same 4096 numbers are read with a different index. That is why the strips on both sides of the card are identical and only their markings differ: 64 head bands on the left, 8 groups of 8 heads on the right.

GQA as an idea is not the `view`. It is the architectural decision that 64 query heads share 8 K/V heads [[39]][39]. That decision shows up in other steps:

| Step | What happens |
|---|---|
| **Projection** | k and v are projected to 8 heads (`[8 × 64]`), q to 64. The KV cache is 8× smaller than with multi-head attention (MHA). |
| **GQA** | Bookkeeping: query heads 8j … 8j+7 are placed together because they share K/V head j. |
| **Q·Kᵀ** | Broadcasting: each group of 8 query heads is multiplied by its one K head. This is where the shared K/V are actually used. |

The same result can be computed the other way round. Hugging Face transformers does not group q; it repeats K and V 8 times (`repeat_kv`). The maths is identical, but that is a real copy, not a `view`.

## 2. Why regroup the heads

To multiply q by K in one batched matmul without copying K.

**The shapes don't match.** Q·Kᵀ is a batched product over heads, and the head counts differ:

- q: `[64 × 64]`, 64 query heads of 64 channels;
- K: `[8 × n × 64]`, 8 K heads over n cached tokens.

A batched `@` needs the same number of matrices on both sides; 64 ≠ 8.

**The view fixes it.** `q.view(8, 8, 64)` makes q 8 groups of 8 heads, so both sides have batch size 8:

$$
\underbrace{[8 \times 8 \times 64]}_{q} \;@\; \underbrace{[8 \times 64 \times n]}_{K^\top} \;=\; \underbrace{[8 \times 8 \times n]}_{s}
$$

Each K head j meets its 8 query heads `8j…8j+7` in one product, and K is stored once.

**Why a view is enough.** In the checkpoint, query head h uses K/V head `h // 8`, so a group's heads are contiguous. A different reading of the same memory suffices. If the mapping were `h % 8`, a `transpose` would be needed, which is a copy.

**The alternative, repeating K.** `repeat_kv` copies K and V 8× to `[64 × n × 64]` so the shapes match q. Same result, but 8 copies of the whole cache, which costs memory and bandwidth on long contexts.

**Why it matters in practice.** Decoding is bound by reading the KV cache from memory, not by arithmetic. With grouping, each K head is read once and used for 8 queries: 8× the arithmetic per byte read. That is the point of GQA, and of multi-query attention (MQA) before it [[25]][25]: an 8× smaller cache and 8× less reading at little cost in quality. Production kernels (FlashAttention and the like) do the same grouping internally through the index `h // 8`; the GQA card shows it explicitly.

## 3. What it means physically

The `view` itself has no physical meaning; it is bookkeeping about how heads lie in memory. The meaning lies in what it implements: K/V shared between heads.

**Roles in attention** (the key/value split comes from key-value memories [[15]][15]):
- **q (query)**: what the current token is looking for ("I need the subject", "where is the opening bracket").
- **k (key)**: how each past token describes itself, its "address" for lookup.
- **v (value)**: what the token hands over if it is chosen.

**What GQA changes.** In MHA each of 64 heads has its own "catalogue + contents", so every past token is stored in the cache in 64 descriptions. In GQA there are 8 descriptions and 8 different questions per description. Analogy: 8 library catalogues with 8 readers each. The catalogue is shared, but each reader finds something different in it: the 8 heads of a group have different attention weights over the same past tokens.

**Why the model barely suffers.** In MHA the keys and values of different heads are highly redundant: many heads describe the past alike and differ mostly in their questions [[22]][22] [[23]][23] [[29]][29]. GQA compresses the redundant part (memory) and keeps the expressive part (queries) diverse.

**Geometrically.** Within a group, all 8 query vectors project onto the same 64-dimensional key space; they differ only in the direction they look. The score tensor `[8 × 8 × n]` is 8 "lenses" on each of 8 shared representations of the past.

**Physically, in hardware.** The past (the KV cache) is the most expensive resource during generation: it must be stored and read at every step. GQA makes it 8× smaller, and grouping the queries lets a K head loaded once into on-chip memory serve all 8 of its readers instead of being loaded 8 times.

In short: **shared memory, different questions.** The regrouping only queues together the readers of the same memory.

## 4. Low-rank products: what matters is $W_{QK}$ and $W_{OV}$

The view from the transformer-circuits framework [[36]][36]: q, k and v matter less than the low-rank products they form.

For one head, the score between tokens $i$ and $j$ is

$$
s_{ij} = (x_i W_Q)(x_j W_K)^\top = x_i \underbrace{W_Q W_K^\top}_{W_{QK}} x_j^\top ,
$$

a bilinear form $W_{QK}$ of size $2880 \times 2880$ and rank at most 64 [[26]][26]. Likewise the head's output is fixed by $W_{OV} = W_V W_O$, also of rank at most 64.

**$W_Q$ and $W_K$ are not separately identifiable.** Replacing $W_Q \to W_Q M$, $W_K \to W_K M^{-\top}$ for any invertible $64 \times 64$ matrix $M$ changes nothing. This is a gauge freedom, a $GL(64)$ symmetry. So the particular values of q and k carry no meaning; only $W_{QK}$ and $W_{OV}$ do.

**RoPE partly removes this freedom** [[32]][32]:

$$
s_{ij} = x_i\, W_Q\, R_{(j-i)\theta}\, W_K^\top x_j^\top ,
$$

so the form now depends on the distance between tokens. Only matrices $M$ that commute with the rotations survive: a rotation-and-scale inside each frequency pair.

**Grouping does not create the products; it constrains them.** The products exist mathematically without any grouping. GQA imposes a structural constraint on them. For query heads $h = 8g \dots 8g+7$:

$$
W_{QK}^h = W_Q^h \,(W_K^{g})^\top, \qquad W_{OV}^h = W_V^{g}\, W_O^h .
$$

**The 8 bilinear forms of a group share their right factor:**
- all 8 read the same 64-dimensional subspace of the residual stream from past tokens (the key side of $W_{QK}$);
- all 8 take values from the same subspace (the read side of $W_{OV}$).

They differ only on the query side and in where they write ($W_O^h$). This is factor tying, a modelling decision, not shape fitting. The shape fitting is only the `view`: a way to compute 8 products with a shared factor in one batched matmul without duplicating the factor. "Grouping = fitting shapes" is true of the implementation; "grouping = a constraint on the rank structure" is true of the model.

**Why store factors rather than the product.** One head's $W_{QK}$ is 8.3 M numbers versus $2 \times 2880 \times 64 \approx 0.37$ M. More importantly, factorisation lets the cache hold $x_j W_K$ (64 numbers per head) rather than all of $x_j$. GQA cuts the number of cached factors from 64 to 8.

Multi-head latent attention (MLA, DeepSeek-V2 [[45]][45], used by Kimi-K3) takes this to its end. The model multiplies factors explicitly (`kv_b_proj` absorbed into the query, as the Q·Kᵀ card shows) so that the cache holds one shared rank-512 latent for all heads. It is the same "the product is what matters" idea, applied to the structure of the cache.

## 5. QK, OV and KV: the products in the architecture

**In one line: QK decides *where to look*, OV decides *what to move*, and KV is *memory*.** There is no separate "KV product" in ordinary softmax attention: K and V are two parallel readings of the same past token and are never multiplied together. A KV product appears only in linear attention, and there it becomes the memory.

### QK and OV: two independent circuits inside a head

| | QK circuit | OV circuit |
|---|---|---|
| Product | $W_{QK} = W_Q W_K^\top$ | $W_{OV} = W_V W_O$ |
| Kind | bilinear form | linear map |
| Reads | **two** tokens: the current $x_i$ and a past $x_j$ | **one**: the past $x_j$ |
| Produces | a number: the score $x_i W_{QK} x_j^\top$ | a vector: what to write into token $i$'s residual stream |
| Nonlinearity | through the softmax: keys compete | linear once the pattern is fixed: $\sum_j a_{ij}\, x_j W_{OV}$ |
| RoPE | acts on it: $W_Q R_{(j-i)\theta} W_K^\top$ | does not act |
| Gauge | $W_Q M,\; W_K M^{-\top}$ | $W_V N,\; W_O N^{-1}$ |
| What GQA ties | the K side | the V (read) side |

Both circuits have rank at most $d_{head} = 64$. They are independent: a head can look at one thing (QK) and move something quite different (OV). An induction head, for example, attends to the token *after* the previous occurrence of the current word and copies that token's identity [[36]][36].

### KV: a product only without the softmax

In softmax attention the order of evaluation is fixed:

$$
o = \operatorname{softmax}(QK^\top)\, V .
$$

Remove the softmax (or replace it by a feature map) and the product can be reassociated [[49]][49]:

$$
o = (QK^\top)V = Q\,\underbrace{(K^\top V)}_{S}, \qquad S = \sum_j k_j^\top v_j \in \mathbb{R}^{d_{head}\times d_{head}} .
$$

$S$ is the **KV product**: a sum of outer products of keys and values, a fixed-size compressed memory instead of a growing cache. This is the fast-weight memory [[5]][5] [[30]][30]. The delta rule replaces plain accumulation with a corrective write [[30]][30] [[46]][46]. Kimi-K3's KDA layers work this way, as the Delta rule card shows: `S = S + β·k (v − k S)` [[48]][48].

How it differs from QK and OV:
- **QK and OV are products of weights.** They are static, the same for every input, and describe the circuit.
- **$QK^\top$ (scores) and $K^\top V$ (state) are products of activations.** They depend on the data and are computed on the fly.
- Softmax attention computes the $n \times n$ $QK^\top$ and keeps all of K and V. Linear attention computes the $d \times d$ $K^\top V$ and keeps only that. The trade-off: linear attention is cheaper, but its memory is lossy.

### Other products in the architecture

**Through the residual stream.** Any write followed by a read forms "virtual weights" [[36]][36]:

| Product | Formula | Meaning |
|---|---|---|
| Direct path | $W_E W_U$ | bigram statistics: token → next token |
| Through one head | $W_E W_{OV} W_U$ | skip-trigram: "if A appeared earlier, B is likely now" |
| Q-composition | $W_{OV}^{(1)} \cdot W_Q^{(2)}$ | head 2 asks about what head 1 brought |
| K-composition | $W_{OV}^{(1)} \cdot W_K^{(2)}$ | head 2 searches by what head 1 brought; this is how induction heads work |
| V-composition | $W_{OV}^{(1)} \cdot W_{OV}^{(2)}$ | a two-hop move |

**Multiplicative gates**: products of two linear forms of the input, i.e. bilinear interactions:
- SwiGLU in the FFN [[50]][50]: $\text{act}(xW_{gate}) \odot (xW_{up})$;
- mixture of experts [[4]][4] [[16]][16]: $\sum_k p_k(x)\, E_k(x)$, router weights multiplying expert outputs;
- the output gate of Kimi's MLA and Norm·Gate in KDA: $o \odot \sigma(xW_g)$.

**Products that fold away**, adding no new meaning:
- RMSNorm's weight: $\operatorname{diag}(\gamma)\, W_Q$, the norm's gain absorbed into the next matrix;
- **absorption in MLA** [[45]][45]: $W_Q^h (W_{UK}^h)^\top$ and $W_{UV}^h W_O^h$, the same QK and OV circuits routed through a shared latent. The KV_b card shows them as `w_uk, w_uv`.

**Attention over depth** (AttnRes in Kimi-K3): $\operatorname{softmax}(\operatorname{rmsnorm}(V)\, w)$, a QK-like score taken over layers rather than tokens.

**In short:** QK is *where* (bilinear, through the softmax), OV is *what* (linear), KV is *memory* (only once the softmax is gone). Everything else is a composition of these circuits through the residual stream, or a multiplicative gate.

## 6. Why hard-wire structural constraints

Constraints go where freedom is expensive and buys little. In a transformer that place is the KV cache.

**Main reason: memory during generation.** Training cannot shrink the cache. Even if the heads learn nearly identical K and V, the architecture still stores all 64 copies. Only structure can compress the cache, so the constraint is hard-wired.

For gpt-oss-120b, one sequence at maximum context, bf16:

| | K/V heads per layer | KV cache |
|---|---|---|
| Multi-head attention | 64 | ≈ 38 GiB (8 × the GQA figure) |
| GQA (as shipped) | 8 | 4.79 GiB (hf-lens) |

The ×8 means 8× more concurrent requests on the same GPU, or an 8× longer context. The constraints save few FLOPs, but decoding is limited by reading the cache at every step, so a smaller cache means a proportionally faster step [[25]][25].

**Why it is nearly free in quality.** The constraint compresses what is redundant anyway. Trained MHA models have strongly correlated keys and values across heads: the past is described alike, the questions differ [[22]][22] [[23]][23] [[29]][29]. GQA ties the side that is redundant (K/V) and leaves free the side that carries expressiveness (Q, $W_O$). Empirically GQA comes close to MHA quality, while MQA with a single K/V head loses quality and can train less stably [[39]][39]. (PaLM, by contrast, reported a neutral effect of MQA on quality and training speed [[37]][37].)

**Constraints as inductive bias.** Other constraints in the layer are not about memory but about learning faster and generalising better:

| Constraint | What it builds in |
|---|---|
| Splitting into heads (rank ≤ 64 each) [[18]][18] | many different attention patterns instead of one: each head has its own softmax |
| RoPE [[32]][32] | relative distance matters, not absolute position; extends past training lengths with rescaling [[43]][43] |
| Sliding window (half the layers of gpt-oss) [[21]][21] [[27]][27] [[44]][44] | locality: many layers need only a near window, and their cache stops growing |
| Mixture of experts (4 of 128) [[4]][4] [[16]][16] | sparsity: each token uses a small fraction of the parameters |

A model could learn such structure itself, at the cost of data and compute, and it still would not get the memory savings.

**The general principle:** freedom stays where it is cheap (parameters, queries); constraints go where the resource is scarce (cache, memory bandwidth) and where the model would be redundant anyway.

## 7. The KV cache: not part of the model, but the reason for MQA, GQA and MLA

**The cache is not part of the network.** The model is its architecture plus its weights: a function from a token sequence to a distribution over the next token. The KV cache is runtime state of generation: the stored k and v of every token already processed, in every layer. Without it, each decoding step would rerun the whole sequence and get the same result up to rounding; with it, only the new token is computed and the past k and v are read from memory. It is memoisation, as in dynamic programming. In the program analogy, the weights are the code and the KV cache is the working memory during execution. Training has no KV cache at all: the whole sequence is processed in parallel under the causal mask.

**Yet the architecture is designed around it. MQA, GQA and MLA were invented to make the cache smaller.** Decoding is bound by memory bandwidth: every step re-reads the whole cache [[25]][25]. Shrinking what is cached per token is therefore the main lever on generation speed, batch size and context length, and each of these schemes is a different answer to "what is the least we need to cache":

| Scheme | What is cached per token per layer | gpt-oss-120b dims (64 query heads, head dim 64) |
|---|---|---|
| MHA [[18]][18] | k and v for every query head | 2 × 64 × 64 = 8192 values |
| GQA [[39]][39] | k and v for each of 8 shared K/V heads | 2 × 8 × 64 = 1024 values (what gpt-oss caches) |
| MQA [[25]][25] | k and v for one shared head | 2 × 1 × 64 = 128 values |
| MLA [[45]][45] | one low-rank latent shared by all heads, plus a small RoPE key | Kimi-K3: 512 + 64 = 576 values, whatever the head count |

- **MQA** (Shazeer 2019) came straight from the bandwidth analysis: the cost of repeatedly loading the large key and value tensors dominates incremental decoding, so cache one K/V head [[25]][25].
- **GQA** (Ainslie et al. 2023) chose a middle point that keeps MHA-like quality at close to MQA speed [[39]][39].
- **MLA** (DeepSeek-V2 2024) caches a shared latent and absorbs the up-projections into the query and output; DeepSeek-V2 reports a 93.3% smaller KV cache than DeepSeek 67B [[45]][45].
- **Sliding windows** bound the cache instead of thinning it: a sliding layer of gpt-oss sees only the last 128 tokens by definition, so its cache stops growing [[21]][21] [[27]][27] [[44]][44].

The cache is not part of the model, but what gets cached is a first-class design decision, and these architectures are shaped by it.

**In recurrent layers the state is the model.** In linear attention the KV product $S = \sum_j k_j^\top v_j$ (section 5) replaces the cache [[49]][49]. In Kimi-K3's KDA layers the matrix `S` is not an optional cache but the computation itself: the architecture is defined as the rule that updates `S` at each token, and there is no other way to compute the result [[30]][30] [[46]][46] [[48]][48]. That is why hf-lens shows the KDA state as an input and output of the Delta rule step, alongside the KV cache of the attention layers.

**In short:** the KV cache is inference working memory, not part of the network, yet networks are designed with it in mind. In linear attention the distinction disappears: there the state is the model.

## 8. Getting a feel for "K/V redundant, Q and $W_O$ expressive"

The roles make it visible. **k and v describe a past token** ("what I am"); **q describes the current token's need** ("what I want now"). There are few facts about a token and very many possible questions about them.

**Analogy: one table, many queries.** Think of the KV cache as a database table with one row per past token:
- **K**: the indexed columns ("noun", "plural", "opening bracket", "3 tokens back");
- **V**: what the row returns on a match.

Each query head is its own SQL query:
- head A: "find the subject";
- head B: "find the matching bracket";
- head C: "find where this word occurred before" (an induction head [[36]][36]).

MHA keeps 64 copies of the table, each with its own index. GQA keeps 8 tables and runs 8 different queries on each. A 64-dimensional index is rich enough to answer all 8. The copies of the table are nearly identical because the token is the same and so are the facts about it; the queries are entirely different.

**Geometrically.** Within a group, all 8 heads measure similarity in the same 64 key coordinates and differ only in the direction they look. Toy example with key axes "noun", "verb", "bracket", "nearby in position": query head A points along "noun" and attends to nouns, head B points along "bracket" and attends to brackets. Shared keys, different attention maps. Eight directions are never crowded in 64 dimensions.

**Why $W_O$ must stay free too.** Having read the same value, heads use it differently. $W_O^h$ decides where in the residual stream to write: one head copies a token's identity to predict the next token, another writes a "plural subject" feature for verb agreement. Same read, different writes.

**How to check it on weights.** On an MHA model such as GPT-2:

1. Concatenate $W_K$ of all heads in a layer and look at the singular value spectrum. An effective rank well below $12 \times 64$ means the heads' key subspaces overlap: redundancy.
2. Do the same for $W_Q$ and compare.
3. Compute principal angles between the subspaces $W_K^h$ of different heads: small angles mean the heads describe the past alike.

Cordonnier et al. [[29]][29] show exactly this effect: per-head $W_Q W_K^\top$ is not low rank, but the concatenation across heads is, i.e. heads learn to focus on a shared subspace. Low-rank KV-cache compression and MLA [[45]][45], which stores one 512-dimensional latent for all heads instead of separate K and V per head, point the same way: they lose little quality, so the K/V side is redundant.

## 9. Grouping as an equivalence relation and a quotient set

On the set of query heads $H = \{0, \dots, 63\}$, grouping defines

$$
h \sim h' \iff \lfloor h/8 \rfloor = \lfloor h'/8 \rfloor ,
$$

two heads being equivalent when they read the same K/V head.

**The quotient set** $H/{\sim} \cong G = \{0, \dots, 7\}$ is the set of K/V heads. The canonical projection

$$
\pi : H \to G, \qquad \pi(h) = \lfloor h/8 \rfloor ,
$$

is surjective with all fibres of size 8, and $\sim$ is its kernel in the set-theoretic sense.

**K and V factor through the quotient.** As functions on $H$ they are constant on equivalence classes:

$$
W_K^h = \widetilde W_K^{\,\pi(h)}, \qquad W_V^h = \widetilde W_V^{\,\pi(h)},
$$

i.e. $W_K = \widetilde W_K \circ \pi$, a function that descends to the quotient. Q and $W_O$ are arbitrary functions on $H$ and do not factor through it. That is the formal content of "K/V tied, Q and $W_O$ free".

**What the `view` does.** It chooses the identification $H \cong G \times R$ with $R = \{0, \dots, 7\}$:

$$
h = 8g + r \;\longleftrightarrow\; (g, r),
$$

under which $\pi$ becomes the first coordinate. The classes are contiguous, so a `view` suffices. Had the same class structure been given by $h \bmod 8$, the identification with the product would differ and a `transpose` would be needed: same equivalence relation up to relabelling heads, different coordinate presentation.

**The general picture:**

| Scheme | Partition of $H$ | Quotient set |
|---|---|---|
| MHA [[18]][18] | discrete (each head its own class) | all of $H$: 64 K/V heads |
| GQA [[39]][39] | 8 classes of 8 | 8 K/V heads |
| MQA [[25]][25] | one class | a point: 1 K/V head |

All three are points in the lattice of partitions of $H$; GQA sits between the two extremes.

**Symmetries.** Heads can be relabelled without changing the model's function.
- **MHA:** any permutation; symmetry group $S_{64}$.
- **GQA:** only permutations that preserve the partition, within a class and of whole classes. That is the wreath product $S_8 \wr S_8 = S_8^{\,8} \rtimes S_8$.

By choosing $\sim$, the architecture narrows the symmetry group from $S_{64}$ to the stabiliser of the partition.

## 10. The symmetry group in tensor-algebra terms

Each piece of this group has a meaning in terms of tensors.

**The `view` is a tensor factorisation of head space.** The head index lives in $\mathbb{R}^{H} = \mathbb{R}^{64}$, and $h = 8g + r$ is the isomorphism

$$
\mathbb{R}^{64} \;\cong\; \mathbb{R}^{G} \otimes \mathbb{R}^{R}, \qquad e_h \mapsto e_g \otimes e_r .
$$

Then:
- **q** is an arbitrary tensor in $\mathbb{R}^G \otimes \mathbb{R}^R \otimes \mathbb{R}^{d}$;
- **K, V** are tensors of the form $\widetilde K \otimes \mathbf 1_R$, with $\mathbf 1_R = (1,\dots,1)$.

"Factors through the quotient" means, in tensor terms, "lies in the $S_R$-invariant subspace", the trivial isotypic component of the second factor. Hugging Face's `repeat_kv` is literally $\otimes\, \mathbf 1_R$: the embedding from the quotient back into the full space.

**The wreath product is the stabiliser of a direct sum of blocks.** $\mathbb{R}^{64} = \bigoplus_{g} \mathbb{R}^{8}$. Permutations preserving this decomposition may permute within each block independently ($S_8^{\,8}$) and permute the blocks ($S_8$); hence $S_8 \wr S_8$. In einsum terms, see the signature `'grd,gnd->grn'`: $g$ is shared and not summed (a batch index), while $r$ appears only in q and the output. A permutation of $r$ can therefore be chosen separately for each $g$, which is why the group is $S_8^{\,8}$ and not $S_8$.

**Why permutations, not $GL(64)$.** Heads cannot be mixed linearly because softmax is taken per head. That nonlinearity breaks the linear symmetry over the head index down to permutations. Consequence: a head's number means nothing; only the partition into classes carries meaning.

**Inside a head the linear symmetry survives: gauge.** Between $W_Q$ and $W_K$ there is no nonlinearity, only a bilinear form, so $GL(d_{head})$ remains:

$$
W_Q^h \to W_Q^h M, \quad W_K^{g} \to W_K^{g} M^{-\top}.
$$

GQA narrows this part too. Since $W_K^g$ is shared by the group, $M$ must be **one per group**, not one per head. The same holds for OV: $W_V^g N$, $W_O^h N^{-1}$. RoPE further narrows the QK gauge to the commutant of the rotations: a scaled rotation in each frequency pair, $(\mathbb{C}^\*)^{32}$.

**The full picture:**

$$
\text{MHA:}\; S_{64} \ltimes \big(GL_{QK} \times GL_{OV}\big)^{64}
\qquad\longrightarrow\qquad
\text{GQA:}\; (S_8 \wr S_8) \ltimes \big(GL_{QK} \times GL_{OV}\big)^{8}.
$$

**What this gives in practice.**
- **Identifiability.** The true parameter space is the orbit space of this group [[3]][3] [[6]][6]. Compare heads or models by invariants ($W_{QK}$, $W_{OV}$, attention maps), not by raw weights.
- **Loss landscape.** Every minimum repeats along its whole orbit; these minima are equivalent and separated only by symmetry [[7]][7] [[35]][35].
- **Converting MHA → GQA.** Ainslie et al. mean-pool the K/V heads within a group, then uptrain for about 5% of the original compute [[39]][39]. Averaging over $S_R$ is the Reynolds operator, the projection onto the invariant subspace above. The catch is gauge: heads of one group in MHA were trained in independent gauges $M_h$, and averaging them "in different coordinates" is not well defined, so naive pooling loses quality and needs uptraining. Aligning the heads' gauges first (an orthogonal Procrustes problem) and only then merging fixes exactly that [[47]][47]. It mirrors permutation alignment before merging whole networks [[38]][38].

## 11. History: how these things were found

Nearly all of it was found in reverse order: engineering need and experiment first, then a working trick, and only later the theory of why it works.

### Attention: from alignment to memory addressing

- **2013–2014, prehistory.** Graves's handwriting generation used a soft window over the input [[9]][9]. Neural Turing Machines [[12]][12] and Memory Networks [[11]][11] addressed memory by content: compare a query with keys, read a weighted mix.
- **2014, Bahdanau, Cho, Bengio** [[10]][10]. Attention as a learned **alignment** in machine translation, fighting the bottleneck of squeezing the whole source into one vector. The score was additive, via a small MLP.
- **2015, Luong et al.** [[13]][13]. Dot-product scores: cheaper and simpler.
- **2016, Miller et al., Key-Value Memory Networks** [[15]][15]. An explicit split into key (what to match on) and value (what to retrieve). The q/k/v vocabulary comes from information retrieval.
- **2017, Vaswani et al.** [[18]][18]. Recurrence removed entirely. The $1/\sqrt{d}$ scale was motivated by softmax saturation with small gradients. **Multi-head** was justified intuitively: different heads attend to different subspaces.

A parallel line understood only in hindsight: Schmidhuber's **fast weights** (1991) [[5]][5]. Schlag, Irie and Schmidhuber (2021) showed that linear attention is a fast-weight programmer and that the **delta rule** improves it [[30]][30]. DeltaNet made it trainable at scale [[46]][46], and Kimi Delta Attention in Kimi-K3 continues the line directly [[48]][48].

### Positions: from adding sinusoids to the shift group

- **2017, sinusoidal encoding** [[18]][18], added to the embedding. Sinusoids were chosen so that a shift is a linear map; the property was there but used indirectly.
- **2018, Shaw et al.** [[19]][19]. Relative positions directly in the score. Then Transformer-XL [[20]][20] and T5's relative bias [[24]][24].
- **2021, RoPE.** Su Jianlin first posted the idea on his blog [[31]][31], then the RoFormer paper [[32]][32]. The move was purely mathematical: require $\langle f(q,m), f(k,n)\rangle$ to depend only on $m-n$ and solve it in complex numbers. The solution is multiplication by $e^{im\theta}$, a rotation. A rare case of a method derived from an invariance property rather than found by search.
- **2023, context extension, close to folklore.**
  - Meta's Position Interpolation [[40]][40] (concurrently with the community's kaiokendev): compress positions linearly.
  - Around the same time the Reddit user **bloc97** posted "NTK-aware" scaling [[41]][41]: stretch only the slow frequencies, giving longer context without fine-tuning.
  - The community extended it to "Dynamic NTK" (emozilla) and "NTK-by-parts" (bloc97). Peng, Quesnelle, Fan and Shippole wrote it up as **YaRN** [[43]][43], with a ramp over frequencies and the ×1.347 temperature that gpt-oss uses.

### GQA: pressure from inference

- **2019, Shazeer, "One Write-Head is All You Need"** [[25]][25]. A short paper with a roofline-style analysis: in incremental decoding the bottleneck is reading K/V from memory, not FLOPs. Conclusion: one K/V head for all, **MQA**.
- **2019, evidence that heads are redundant.** Michel, Levy, Neubig, "Are Sixteen Heads Really Better than One?" [[23]][23]; Voita et al., "…Specialized Heads Do the Heavy Lifting, the Rest Can Be Pruned" [[22]][22]. Most heads can be removed with little loss: the empirical basis for "K/V are redundant".
- **2022, PaLM** [[37]][37] puts MQA in production and reports a neutral effect on quality and training speed.
- **2023, Ainslie et al., GQA** [[39]][39]. The middle point of the partition lattice, plus the **uptraining** recipe: convert an MHA checkpoint to GQA by mean-pooling K/V heads per group (the Reynolds operator of section 10) and train briefly. Adopted at once by Llama 2 34B/70B [[42]][42] and Mistral 7B [[44]][44].
- **2024, DeepSeek-V2, MLA** [[45]][45]. The next step: instead of shared heads, a shared **low-rank latent** plus the matrix-absorption trick. Kimi-K3 uses the same scheme.

### Low rank and "the products are what matter"

- **2013, Denil et al., "Predicting Parameters in Deep Learning"** [[8]][8]. Most weights are predictable from a few: the matrices are low rank.
- **2020, Bhojanapalli et al., "Low-Rank Bottleneck in Multi-head Attention Models"** [[26]][26]. Each head's $W_{QK}$ rank is capped by $d_{head}$, a real limit on expressiveness.
- **2020, Linformer** [[28]][28]. The attention matrix itself is often low rank. Cordonnier et al. [[29]][29]: heads share a low-rank key/query subspace.
- **2021, Elhage et al. (Anthropic), "A Mathematical Framework for Transformer Circuits"** [[36]][36]. The reformulation: $W_{QK}$ and $W_{OV}$ carry the meaning; q and k are only their factors. An **after-the-fact interpretation** of an architecture that already worked.
- **2021, LoRA** [[34]][34]. The same low rank, applied to fine-tuning.

### Weight-space symmetries: found early, needed late

- **1990, Hecht-Nielsen** [[3]][3]. Permuting hidden units, and flipping signs for `tanh`, leaves the network's function unchanged. **1992, Sussmann** [[6]][6] proved that minimal networks have no other symmetries (identifiability up to these). **1993, Chen, Lu, Hecht-Nielsen** [[7]][7]: the geometry of the error surface under these symmetries.
- For thirty years this was an academic fact.
- **2021–2022, Entezari et al.** [[35]][35] and **Git Re-Basin** (Ainsworth et al.) [[38]][38]. After aligning two independently trained networks by permuting neurons, they can be interpolated linearly with little loss. This led to model merging and to "align the gauge first, then average" [[47]][47].

A separate line treats **equivariance as a design principle**: CNNs with translation equivariance (Fukushima 1980 [[1]][1], LeCun 1989 [[2]][2]); group-equivariant CNNs (Cohen & Welling 2016) [[14]][14]; permutation invariance in Deep Sets (Zaheer et al. 2017) [[17]][17]; and the Geometric Deep Learning programme (Bronstein et al. 2021) [[33]][33], where a transformer is a permutation-equivariant network on a complete graph.

### The pattern

| What | How it was found |
|---|---|
| Attention, multi-head, $1/\sqrt d$ | engineering and experiment, explanation afterwards |
| RoPE | **from an invariance requirement**, a rare "theory first" case |
| NTK scaling / YaRN | an enthusiast's hack, written up as a paper within months |
| MQA / GQA | hardware cost analysis plus empirical head redundancy |
| $W_{QK}$, $W_{OV}$, gauge freedom | after-the-fact interpretation |
| Weight symmetries | known since the 1990s, needed once models were merged |

The language used in these notes (quotient sets, wreath products, gauge) almost always arrived after the trick. It explains why the trick works and where it will break. RoPE is the notable exception: there, the statement of the invariance produced the method.

## References

Files are in [`papers/`](papers/). Entries 1–48 are numbered chronologically; 49–50 were added later with section 5. Entries 3, 6 and 7 are paywalled and were not downloaded; their links go to the publisher.

1. K. Fukushima. *Neocognitron: A self-organizing neural network model for a mechanism of pattern recognition unaffected by shift in position.* Biological Cybernetics, 1980. [pdf][1]
2. Y. LeCun et al. *Backpropagation applied to handwritten zip code recognition.* Neural Computation, 1989. [pdf][2]
3. R. Hecht-Nielsen. *On the algebraic structure of feedforward network weight spaces.* In Advanced Neural Computers, Elsevier, 1990. Not downloaded (paywalled); no link.
4. R. A. Jacobs, M. I. Jordan, S. J. Nowlan, G. E. Hinton. *Adaptive mixtures of local experts.* Neural Computation, 1991. [pdf][4]
5. J. Schmidhuber. *Learning to control fast-weight memories: an alternative to recurrent nets.* Tech. report FKI-147-91, TU Munich, 1991. [pdf][5]
6. H. J. Sussmann. *Uniqueness of the weights for minimal feedforward nets with a given input-output map.* Neural Networks, 1992. [doi:10.1016/S0893-6080(05)80037-1][6] (paywalled)
7. A. M. Chen, H. Lu, R. Hecht-Nielsen. *On the geometry of feedforward neural network error surfaces.* Neural Computation, 1993. [doi:10.1162/neco.1993.5.6.910][7] (paywalled)
8. M. Denil et al. *Predicting Parameters in Deep Learning.* 2013. arXiv:1306.0543. [pdf][8]
9. A. Graves. *Generating Sequences With Recurrent Neural Networks.* 2013. arXiv:1308.0850. [pdf][9]
10. D. Bahdanau, K. Cho, Y. Bengio. *Neural Machine Translation by Jointly Learning to Align and Translate.* 2014. arXiv:1409.0473. [pdf][10]
11. J. Weston, S. Chopra, A. Bordes. *Memory Networks.* 2014. arXiv:1410.3916. [pdf][11]
12. A. Graves, G. Wayne, I. Danihelka. *Neural Turing Machines.* 2014. arXiv:1410.5401. [pdf][12]
13. M.-T. Luong, H. Pham, C. D. Manning. *Effective Approaches to Attention-based Neural Machine Translation.* 2015. arXiv:1508.04025. [pdf][13]
14. T. S. Cohen, M. Welling. *Group Equivariant Convolutional Networks.* 2016. arXiv:1602.07576. [pdf][14]
15. A. Miller et al. *Key-Value Memory Networks for Directly Reading Documents.* 2016. arXiv:1606.03126. [pdf][15]
16. N. Shazeer et al. *Outrageously Large Neural Networks: The Sparsely-Gated Mixture-of-Experts Layer.* 2017. arXiv:1701.06538. [pdf][16]
17. M. Zaheer et al. *Deep Sets.* 2017. arXiv:1703.06114. [pdf][17]
18. A. Vaswani et al. *Attention Is All You Need.* 2017. arXiv:1706.03762. [pdf][18]
19. P. Shaw, J. Uszkoreit, A. Vaswani. *Self-Attention with Relative Position Representations.* 2018. arXiv:1803.02155. [pdf][19]
20. Z. Dai et al. *Transformer-XL: Attentive Language Models Beyond a Fixed-Length Context.* 2019. arXiv:1901.02860. [pdf][20]
21. R. Child et al. *Generating Long Sequences with Sparse Transformers.* 2019. arXiv:1904.10509. [pdf][21]
22. E. Voita et al. *Analyzing Multi-Head Self-Attention: Specialized Heads Do the Heavy Lifting, the Rest Can Be Pruned.* 2019. arXiv:1905.09418. [pdf][22]
23. P. Michel, O. Levy, G. Neubig. *Are Sixteen Heads Really Better than One?* 2019. arXiv:1905.10650. [pdf][23]
24. C. Raffel et al. *Exploring the Limits of Transfer Learning with a Unified Text-to-Text Transformer* (T5). 2019. arXiv:1910.10683. [pdf][24]
25. N. Shazeer. *Fast Transformer Decoding: One Write-Head is All You Need* (MQA). 2019. arXiv:1911.02150. [pdf][25]
26. S. Bhojanapalli et al. *Low-Rank Bottleneck in Multi-head Attention Models.* 2020. arXiv:2002.07028. [pdf][26]
27. I. Beltagy, M. E. Peters, A. Cohan. *Longformer: The Long-Document Transformer.* 2020. arXiv:2004.05150. [pdf][27]
28. S. Wang et al. *Linformer: Self-Attention with Linear Complexity.* 2020. arXiv:2006.04768. [pdf][28]
29. J.-B. Cordonnier, A. Loukas, M. Jaggi. *Multi-Head Attention: Collaborate Instead of Concatenate.* 2020. arXiv:2006.16362. [pdf][29]
30. I. Schlag, K. Irie, J. Schmidhuber. *Linear Transformers Are Secretly Fast Weight Programmers.* 2021. arXiv:2102.11174. [pdf][30]
31. J. Su (苏剑林). *Transformer升级之路：2、博采众长的旋转式位置编码* (RoPE blog post). kexue.fm, 2021-03-23. https://kexue.fm/archives/8265. [pdf][31]
32. J. Su et al. *RoFormer: Enhanced Transformer with Rotary Position Embedding.* 2021. arXiv:2104.09864. [pdf][32]
33. M. M. Bronstein, J. Bruna, T. Cohen, P. Veličković. *Geometric Deep Learning: Grids, Groups, Graphs, Geodesics, and Gauges.* 2021. arXiv:2104.13478. [pdf][33]
34. E. J. Hu et al. *LoRA: Low-Rank Adaptation of Large Language Models.* 2021. arXiv:2106.09685. [pdf][34]
35. R. Entezari et al. *The Role of Permutation Invariance in Linear Mode Connectivity of Neural Networks.* 2021. arXiv:2110.06296. [pdf][35]
36. N. Elhage et al. *A Mathematical Framework for Transformer Circuits.* Transformer Circuits Thread, 2021. https://transformer-circuits.pub/2021/framework/index.html. [pdf][36]
37. A. Chowdhery et al. *PaLM: Scaling Language Modeling with Pathways.* 2022. arXiv:2204.02311. [pdf][37]
38. S. K. Ainsworth, J. Hayase, S. Srinivasa. *Git Re-Basin: Merging Models modulo Permutation Symmetries.* 2022. arXiv:2209.04836. [pdf][38]
39. J. Ainslie et al. *GQA: Training Generalized Multi-Query Transformer Models from Multi-Head Checkpoints.* 2023. arXiv:2305.13245. [pdf][39]
40. S. Chen et al. *Extending Context Window of Large Language Models via Positional Interpolation.* 2023. arXiv:2306.15595. [pdf][40]
41. bloc97. *NTK-Aware Scaled RoPE allows LLaMA models to have extended (8k+) context size without any fine-tuning and minimal perplexity degradation.* r/LocalLLaMA, 2023. https://www.reddit.com/r/LocalLLaMA/comments/14lz7j5/. [pdf, via the Internet Archive][41]
42. H. Touvron et al. *Llama 2: Open Foundation and Fine-Tuned Chat Models.* 2023. arXiv:2307.09288. [pdf][42]
43. B. Peng, J. Quesnelle, H. Fan, E. Shippole. *YaRN: Efficient Context Window Extension of Large Language Models.* 2023. arXiv:2309.00071. [pdf][43]
44. A. Q. Jiang et al. *Mistral 7B.* 2023. arXiv:2310.06825. [pdf][44]
45. DeepSeek-AI. *DeepSeek-V2: A Strong, Economical, and Efficient Mixture-of-Experts Language Model* (MLA). 2024. arXiv:2405.04434. [pdf][45]
46. S. Yang et al. *Parallelizing Linear Transformers with the Delta Rule over Sequence Length* (DeltaNet). 2024. arXiv:2406.06484. [pdf][46]
47. Q. Jin et al. *Align Attention Heads Before Merging Them: An Effective Way for Converting MHA to GQA.* 2024. arXiv:2412.20677. [pdf][47]
48. Kimi Team. *Kimi Linear: An Expressive, Efficient Attention Architecture* (Kimi Delta Attention). 2025. arXiv:2510.26692. [pdf][48]
49. A. Katharopoulos, A. Vyas, N. Pappas, F. Fleuret. *Transformers are RNNs: Fast Autoregressive Transformers with Linear Attention.* 2020. arXiv:2006.16236. [pdf][49]
50. N. Shazeer. *GLU Variants Improve Transformer.* 2020. arXiv:2002.05202. [pdf][50]

[1]: papers/01-fukushima-1980-neocognitron.pdf
[2]: papers/02-lecun-1989-zip-code-backprop.pdf
[3]: #references
[4]: papers/04-jacobs-1991-mixtures-of-local-experts.pdf
[5]: papers/05-schmidhuber-1991-fast-weight-memories.pdf
[6]: https://doi.org/10.1016/S0893-6080(05)80037-1
[7]: https://doi.org/10.1162/neco.1993.5.6.910
[8]: papers/08-denil-2013-predicting-parameters.pdf
[9]: papers/09-graves-2013-generating-sequences.pdf
[10]: papers/10-bahdanau-2014-align-and-translate.pdf
[11]: papers/11-weston-2014-memory-networks.pdf
[12]: papers/12-graves-2014-neural-turing-machines.pdf
[13]: papers/13-luong-2015-effective-attention.pdf
[14]: papers/14-cohen-2016-group-equivariant-cnn.pdf
[15]: papers/15-miller-2016-key-value-memory-networks.pdf
[16]: papers/16-shazeer-2017-sparsely-gated-moe.pdf
[17]: papers/17-zaheer-2017-deep-sets.pdf
[18]: papers/18-vaswani-2017-attention-is-all-you-need.pdf
[19]: papers/19-shaw-2018-relative-position.pdf
[20]: papers/20-dai-2019-transformer-xl.pdf
[21]: papers/21-child-2019-sparse-transformers.pdf
[22]: papers/22-voita-2019-specialized-heads.pdf
[23]: papers/23-michel-2019-sixteen-heads.pdf
[24]: papers/24-raffel-2019-t5.pdf
[25]: papers/25-shazeer-2019-multi-query-attention.pdf
[26]: papers/26-bhojanapalli-2020-low-rank-bottleneck.pdf
[27]: papers/27-beltagy-2020-longformer.pdf
[28]: papers/28-wang-2020-linformer.pdf
[29]: papers/29-cordonnier-2020-collaborate-not-concatenate.pdf
[30]: papers/30-schlag-2021-fast-weight-programmers.pdf
[31]: papers/31-su-2021-rope-blog-kexue.pdf
[32]: papers/32-su-2021-roformer.pdf
[33]: papers/33-bronstein-2021-geometric-deep-learning.pdf
[34]: papers/34-hu-2021-lora.pdf
[35]: papers/35-entezari-2021-permutation-invariance.pdf
[36]: papers/36-elhage-2021-transformer-circuits-framework.pdf
[37]: papers/37-chowdhery-2022-palm.pdf
[38]: papers/38-ainsworth-2022-git-re-basin.pdf
[39]: papers/39-ainslie-2023-gqa.pdf
[40]: papers/40-chen-2023-position-interpolation.pdf
[41]: papers/41-bloc97-2023-ntk-aware-scaled-rope.pdf
[42]: papers/42-touvron-2023-llama-2.pdf
[43]: papers/43-peng-2023-yarn.pdf
[44]: papers/44-jiang-2023-mistral-7b.pdf
[45]: papers/45-deepseek-2024-deepseek-v2-mla.pdf
[46]: papers/46-yang-2024-deltanet.pdf
[47]: papers/47-jin-2024-align-heads-before-merging.pdf
[48]: papers/48-kimi-2025-kimi-linear.pdf
[49]: papers/49-katharopoulos-2020-transformers-are-rnns.pdf
[50]: papers/50-shazeer-2020-glu-variants.pdf
