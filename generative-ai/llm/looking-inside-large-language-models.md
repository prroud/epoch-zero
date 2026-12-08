# Looking Inside Large Language Models

> A guided tour of the computations inside a Transformer LLM: from token IDs to next-token probabilities, and from the original architecture to modern efficiency improvements.

## Contents

1. [A Transformer at a Glance](#1-a-transformer-at-a-glance)
2. [Inputs and Outputs of a Trained LLM](#2-inputs-and-outputs-of-a-trained-llm)
3. [The Components of the Forward Pass](#3-the-components-of-the-forward-pass)
4. [Choosing One Token: Sampling and Decoding](#4-choosing-one-token-sampling-and-decoding)
5. [Parallel Processing and Context Size](#5-parallel-processing-and-context-size)
6. [Speeding Up Generation with a KV Cache](#6-speeding-up-generation-with-a-kv-cache)
7. [Inside a Transformer Block](#7-inside-a-transformer-block)
8. [Recent Improvements to Transformer Architecture](#8-recent-improvements-to-transformer-architecture)
9. [More Efficient Attention](#9-more-efficient-attention)
10. [Modern Transformer Blocks](#10-modern-transformer-blocks)
11. [Rotary Positional Embeddings (RoPE)](#11-rotary-positional-embeddings-rope)
12. [Other Architectural Experiments and Improvements](#12-other-architectural-experiments-and-improvements)
13. [Summary](#13-summary)

---

## 1. A Transformer at a Glance

A decoder-only Transformer LLM is a stack of repeated neural-network blocks. It accepts a sequence of token IDs, converts each ID to a vector, mixes information across positions with causal self-attention, transforms each position with a feed-forward network, and finally scores every vocabulary token as a possible continuation.

For a prompt `x₁, x₂, …, xₜ`, the model estimates a distribution for the next token:

`pθ(xₜ₊₁ | x₁, …, xₜ)`.

The model does not normally emit a whole paragraph in one forward pass. A decoding loop selects one next token, appends it to the context, and runs the model again. Training can process known sequences in parallel; generation is autoregressive because each new token depends on previous choices.

The original Transformer was an encoder–decoder model for sequence-to-sequence tasks such as translation. Modern text-generation LLMs commonly use only the decoder stack with a causal mask. The key ideas—attention, position information, residual paths, normalization, and per-position nonlinear transformations—remain recognizable, while many details have changed. The original paper is [“Attention Is All You Need”](https://arxiv.org/abs/1706.03762).

**Intuition.** Each position has a working vector. Attention lets it retrieve and combine information from other allowed positions; the feed-forward sublayer processes that updated vector. Repeating this many times builds increasingly useful representations of the prefix.

## 2. Inputs and Outputs of a Trained LLM

### From text to hidden states

The tokenizer converts text into integer IDs from a vocabulary of size `V`. The model’s token embedding table `E ∈ ℝ^(V×d)` maps ID `i` to a vector `Eᵢ`, where `d` is the model’s hidden width. These initial vectors do not yet contain a complete contextual interpretation. Position information is added or applied inside attention so the model can distinguish order.

For a batch of `B` sequences, padded to `T` tokens, a typical hidden-state tensor has shape `H ∈ ℝ^(B×T×d)`. Padding masks indicate which positions are real. A causal mask ensures that position `t` cannot use information from positions after `t` when predicting the next token.

### From hidden states to vocabulary scores

After the final Transformer block, a normalization layer produces final states. A linear output projection maps each position to `V` logits:

`zₜ = W_out hₜ + b`, with `zₜ ∈ ℝ^V`.

A softmax turns logits into probabilities: `pᵢ = exp(zᵢ) / Σⱼ exp(zⱼ)`. The model may tie `W_out` to the input embedding matrix, but this is an architectural choice. Logits are unnormalized scores; a larger logit means a token is favored relative to other vocabulary entries at that position, not that it is objectively true.

### What “trained” means here

During next-token pretraining, every position in a known sequence provides a target: predict token `xₜ₊₁` from tokens through `xₜ`. The usual objective is cross-entropy, or negative log-likelihood:

`L(θ) = −Σₜ log pθ(xₜ₊₁ | x₁, …, xₜ)`.

Gradient-based optimization adjusts parameters so observed next tokens receive more probability. In an assistant, later supervised fine-tuning and preference training alter response behavior, but the inference path still maps context to next-token scores. The model’s output is sampled or selected from these scores.

## 3. The Components of the Forward Pass

Let `H⁽⁰⁾` be the sequence of token embeddings with position information. A decoder block takes `H⁽ˡ⁾` and returns `H⁽ˡ⁺¹⁾`. A simplified pre-normalized block is:

```text
U = H + SelfAttention(Norm(H), causal_mask)
H_next = U + FeedForward(Norm(U))
```

The residual additions preserve a direct path for information and gradients. `Norm` stabilizes activation scale. Self-attention communicates between positions; the feed-forward network adds nonlinear computation independently at each position. The process repeats for `L` layers.

In each attention layer, a learned projection creates queries, keys, and values:

`Q = HW_Q`, `K = HW_K`, `V = HW_V`.

Scaled dot-product attention is

`Attention(Q,K,V) = softmax((QKᵀ / √dₖ) + M) V`,

where `dₖ` is the key dimension and `M` is the mask: allowed positions receive `0`, forbidden positions receive a very negative value (conceptually `−∞`) before softmax. Dividing by `√dₖ` keeps dot products from growing too large with dimension. Multi-head attention performs this calculation in several learned subspaces, concatenates their outputs, and projects the result back to width `d`.

The feed-forward sublayer commonly expands each token vector to a larger inner width, applies a nonlinearity or gate, and projects back. It is often called an MLP or FFN. Attention and FFN have different roles: attention moves information across sequence positions, while the FFN transforms features at each position.

## 4. Choosing One Token: Sampling and Decoding

At the last context position, the model returns logits `z`. A decoding rule turns them into a chosen next token. The next token is appended, and the process repeats until a stop condition or output limit.

### Greedy decoding

Greedy decoding chooses `argmaxᵢ zᵢ` at each step. It is deterministic (for fixed model and implementation) and fast, but locally likely choices can lead to repetitive or dull continuations. It does not generally find the globally most likely complete sequence because future distributions depend on prior selections.

### Temperature sampling

Temperature `τ > 0` rescales logits before softmax:

`pᵢ(τ) = softmax(zᵢ / τ)`.

Low temperature concentrates mass on the highest-scoring tokens; high temperature spreads it out. As `τ → 0`, selection approaches greedy decoding; very high temperature approaches a more uniform distribution over the available tokens. Temperature changes randomness and diversity, not the underlying trained model. It does not guarantee factuality or creativity.

### Top-k and nucleus (top-p) sampling

- **Top-k** keeps only the `k` highest-probability tokens and renormalizes their probabilities. It caps the candidate set, but the probability mass of that set varies by context.
- **Top-p (nucleus)** sorts tokens by probability and keeps the smallest set whose cumulative probability reaches `p`. The candidate-set size adapts to how concentrated the distribution is.

These filters are often combined with temperature. Some serving stacks also provide typical sampling, min-p, repetition penalties, or constrained decoding. Such controls change the selection policy. A repetition penalty may help with loops but can damage legitimate repeated wording; constrained decoding can enforce a grammar or schema but does not ensure the content is correct.

### Beam search and scoring

Beam search tracks several partial sequences and expands likely candidates. Length normalization and penalties are often used because raw sequence probability tends to favor short outputs. Beam search is useful in some structured generation and translation settings, but can reduce diversity and is not automatically best for conversational text.

### Stop conditions and special tokens

Generation may stop when the model emits an end-of-turn token, a configured stop sequence, or reaches `max_new_tokens`. Chat models may distinguish “message ended,” “assistant turn complete,” and “handoff to tool” with different special tokens. The application must interpret these according to the model’s chat format; decoding only the visible text can hide control-flow distinctions.

## 5. Parallel Processing and Context Size

### Training is parallel; generation is sequential

With teacher forcing, the correct previous tokens are known during training. A causal attention mask hides future positions, but all positions in a training batch can still be computed together using matrix operations on accelerators. The model gets a next-token loss at each position in one training pass.

During inference, future generated tokens are not known. The model must first compute the prompt, then produce token one, then token two conditioned on token one, and so on. This dependence creates a sequential latency floor. Batching independent requests improves device utilization, and speculative decoding can reduce the number of large-model steps by having a smaller draft model propose tokens for verification.

### Prefill and decode

Serving often separates two phases:

1. **Prefill:** process the prompt sequence and build the model states and KV cache. This phase processes many input tokens in parallel, and attention work grows approximately quadratically with prompt length for dense full attention.
2. **Decode:** generate tokens one at a time. Each step attends to prior cached keys and values. The amount of old context read grows as the context grows; decode can become memory-bandwidth-bound.

Thus a long prompt can increase time-to-first-token, while a long generated answer increases per-token work and total latency. Exact behavior depends on model, hardware, kernels, batching, and cache policy.

### Context window

The context window is the maximum sequence the model and serving system accept in one request. It includes the system and user messages, tool results, retrieved passages, previous conversation, and sometimes room reserved for output. A larger context can preserve long dependencies, but it costs memory and computation and does not guarantee that the model will reliably use every detail. Retrieval and careful prompt construction can be more effective than adding irrelevant context.

At training time, position encodings and data sequence lengths shape what context the model learns to handle. At inference, model architecture, positional scaling, cache implementation, and server limits all matter. “The API accepts this many tokens” and “the model reasons accurately over this many tokens” are different claims.

## 6. Speeding Up Generation with a KV Cache

At each layer, attention projects each token into a key and value. For causal generation, old tokens’ keys and values do not change when a new token is appended. A KV cache stores them so the model only computes the new position’s query, key, and value at each decoding step rather than recomputing the full prefix at every layer.

Without caching, generating `T` tokens can repeatedly recompute large portions of the prefix. With caching, each new token still attends to the prior context, but past projections are reused. The cache reduces redundant computation; it does not make attention to history free.

For batch size `B`, layers `L`, context length `T`, `nₖᵥ` key/value heads, head dimension `dₕ`, and `s` bytes per stored value, approximate cache memory is

`M_KV ≈ 2 · B · L · T · nₖᵥ · dₕ · s`.

The factor 2 accounts for keys and values. This omits allocator overhead, alignment, temporary workspaces, and implementation details. It explains why long contexts and large batches consume substantial accelerator memory.

### Multi-head, multi-query, and grouped-query attention

Standard multi-head attention (MHA) stores a key and value head for each query head. Multi-query attention (MQA) shares one key/value head across all query heads, greatly reducing cache size but reducing representational flexibility. Grouped-query attention (GQA) is an intermediate design: several query heads share each key/value head. It trades some head independence for lower cache memory and bandwidth. [Ainslie et al. (2023)](https://arxiv.org/abs/2305.13245) describe GQA and conversion from multi-head checkpoints.

Other techniques include lower-precision KV caches, cache eviction or sliding-window policies, prefix-cache reuse across requests, and paged allocation to reduce fragmentation. Each has trade-offs: quantization can affect numerics, sliding windows discard distant states, and prefix reuse requires exact compatible prefixes and model settings.

## 7. Inside a Transformer Block

The block is the repeated unit that gives a Transformer depth. It combines attention and an MLP/FFN, usually with normalization and residual connections. The broad sequence of operations stays similar across many decoder LLMs; implementations differ in order, activation, normalization, and attention layout.

### Original post-norm layout

The original Transformer used residual addition followed by layer normalization around each sublayer:

`H′ = LayerNorm(H + Attention(H))`

`H_next = LayerNorm(H′ + FFN(H′))`.

This is often called post-norm. It worked well for the original depth and training recipe, but very deep stacks can be harder to optimize with post-norm.

### Pre-norm layout

Many decoder LLMs normalize before each sublayer and add the sublayer output to the unnormalized residual stream:

`H′ = H + Attention(Norm(H))`

`H_next = H′ + FFN(Norm(H′))`.

The direct residual path can improve gradient flow and stability as depth grows. Pre-norm does not mean the network has no normalization; it changes where normalization occurs. Some architectures use extra final normalization or other scaling strategies.

### Multi-head self-attention

For each head, queries compare against keys to produce attention weights, and those weights mix values. With a causal mask, token `t` can read only tokens `≤ t`. Heads can specialize in different patterns, but head visualizations are not complete explanations of model reasoning. Attention weights describe one information-mixing operation; the model’s output also depends on value vectors, MLPs, residual streams, and all later layers.

### Feed-forward sublayer

The classic FFN is `FFN(x) = W₂ φ(W₁x + b₁) + b₂`, applied independently to each token. The inner dimension is often several times larger than the hidden width. Gated variants such as SwiGLU use two projections and multiply a transformed gate by another projection, e.g. `SwiGLU(x) = (SiLU(xW₁) ⊙ xW₂)W₃`. Gating gives the network a flexible feature-selection mechanism and is common in modern LLM blocks.

## 8. Recent Improvements to Transformer Architecture

“Transformer improvement” can mean several different things. Some techniques preserve the mathematical attention result but compute it more efficiently; others change which tokens interact, reduce memory, alter the block, or replace attention altogether. Compare methods by quality, throughput, memory, latency, context behavior, and training cost—not by a single complexity label.

| Area | Classic choice | Common newer direction | Main motivation / trade-off |
| --- | --- | --- | --- |
| Attention kernel | Materialize score matrix `QKᵀ` | FlashAttention and fused kernels | Reduce memory traffic; same exact dense attention result |
| KV heads | One key/value pair per query head | MQA / GQA | Lower decode cache size; potential quality trade-off |
| Attention pattern | Full causal attention | Sliding-window, block-sparse, or hybrid global attention | Lower long-sequence cost; less direct global access |
| Position | Sinusoidal or learned absolute vectors | RoPE, relative biases, ALiBi and scaling variants | Encode relative position and support length adaptation |
| Normalization | LayerNorm | RMSNorm and pre-norm layouts | Simplify normalization and stabilize deep optimization |
| FFN | Dense ReLU/GELU MLP | SwiGLU and other gated FFNs | Improve feature transformation at extra projection cost |
| Layer capacity | Dense FFN active for every token | Mixture-of-experts routing | Increase total parameters without activating all experts per token |
| Sequence mixing | Self-attention only | Attention/SSM hybrids or state-space layers | Improve long-sequence efficiency; different inductive bias |

Most successful changes are empirical engineering choices. A mathematically elegant method may lose after accounting for hardware kernels, communication, training stability, or evaluation quality. New architecture names also cover different designs; inspect the actual configuration rather than assuming a family label fixes every detail.

## 9. More Efficient Attention

### Standard dense attention

For sequence length `T` and hidden width `d`, full attention computes interactions for every allowed query-key pair. Its arithmetic is roughly `O(T²d)` and the naïvely materialized score/weight matrices use `O(T²)` memory per head. The causal triangle reduces the number of valid pairs by about half, but the asymptotic dependence remains quadratic. For short prompts this can be efficient; long contexts stress memory and compute.

### FlashAttention: exact attention with less data movement

FlashAttention tiles the query, key, and value blocks so intermediate score matrices stay in fast on-chip memory instead of being repeatedly written to high-bandwidth memory. It uses an online softmax calculation to combine partial blocks while preserving the exact dense-attention result up to normal floating-point rounding. It reduces IO and activation-memory costs; it does **not** make dense attention linear in sequence length. [Dao et al. (2022)](https://arxiv.org/abs/2205.14135) introduce the IO-aware algorithm; [FlashAttention-2](https://arxiv.org/abs/2307.08691) improves work partitioning and parallelism.

The distinction is important: an optimized kernel computes the same mathematical operation more efficiently, while an approximation or sparse pattern changes the operation itself. FlashAttention speedups depend on sequence length, head dimensions, hardware, and implementation.

### Sparse, local, and block attention

Sliding-window attention lets each token see only a recent local neighborhood. Block-sparse patterns attend to selected blocks, and hybrid designs add occasional global attention or special global tokens. These patterns can lower pairwise work and cache size, but a token may no longer directly retrieve a distant fact in one layer. Multiple layers can pass information indirectly, though that path may be less reliable or more costly in depth.

### Linear and kernelized attention

Some approaches rearrange or approximate the softmax attention computation to avoid constructing all pairwise scores. They can provide lower asymptotic cost under assumptions about the kernel or feature map, but may change accuracy and retrieval behavior. “Linear attention” is a broad label, not one algorithm. It should be evaluated on long-range recall and real workloads, not only theoretical complexity.

## 10. Modern Transformer Blocks

A common modern decoder block looks conceptually like this:

```text
H = H + Attention(RMSNorm(H), causal_mask, positional_transform)
H = H + SwiGLU(RMSNorm(H))
```

Attention may use GQA and a FlashAttention-compatible kernel. The block may also use dropout, residual scaling, or other stabilization choices. This schematic is not universal; real models differ in normalization placement, bias terms, attention variants, FFN widths, and whether layers share or alternate patterns.

### RMSNorm

LayerNorm subtracts a feature mean and divides by standard deviation, then typically applies learned scale and bias. RMSNorm divides by the root mean square without subtracting the mean:

`RMSNorm(x) = x / sqrt(mean(x²) + ε) ⊙ g`.

It is a simpler normalization used by many modern decoder models. Neither RMSNorm nor pre-norm is automatically better in every architecture; the full training recipe matters.

### SwiGLU and gated MLPs

SwiGLU uses a smooth gate to modulate features. In one common form, `SiLU(xW_g) ⊙ (xW_u)` is projected by `W_d`. Because it uses additional projections, implementations often adjust the inner width so the block’s parameter or compute budget remains comparable. It is a block-level design change, distinct from attention optimization.

### Mixture-of-experts blocks

An MoE FFN contains several expert networks and a router that selects one or a few experts for each token. Only selected experts perform the token’s FFN computation, so active FLOPs can be lower than a dense model with the same total parameter count. However, the system must store or distribute all experts, and routing introduces communication, load-balancing, and capacity challenges. Report total parameters, active parameters per token, and serving cost separately.

## 11. Rotary Positional Embeddings (RoPE)

Attention compares positions through dot products, so the model needs positional information. Classic sinusoidal position embeddings add a fixed vector to each token embedding; learned absolute embeddings assign a trained vector to each position. Relative-position schemes instead modify attention scores based on distance.

RoPE applies position-dependent rotations to pairs of coordinates in the query and key vectors. For one two-dimensional pair, rotation at position `m` and angular frequency `θ` is:

`R(mθ) = [[cos(mθ), −sin(mθ)], [sin(mθ), cos(mθ)]]`.

For multiple coordinate pairs, the model uses a range of frequencies. It computes `q′ₘ = Rₘ qₘ` and `k′ₙ = Rₙ kₙ`; values are typically not rotated. A useful identity is

`(Rₘ q)ᵀ (Rₙ k) = qᵀ R_(n−m) k`,

so the attention score depends on the relative displacement as well as token content. This gives attention a structured sense of relative position without adding a separate position vector to every hidden state. [Su et al. (2021)](https://arxiv.org/abs/2104.09864) introduced RoPE in RoFormer.

### Extending RoPE to longer contexts

Using a model beyond its training context is not automatically reliable. RoPE scaling methods modify frequencies or interpolate positions so a model can operate at longer lengths. Examples include linear position interpolation, NTK-aware scaling, and YaRN-style methods. They may extend usable context, often with additional training or careful calibration, but do not guarantee that the model has learned to retrieve distant details. Test quality at the target lengths and on tasks that require using far-apart evidence.

RoPE is widely used, but not mandatory. Learned positions, relative biases such as T5-style biases, ALiBi’s distance-dependent score bias, and combinations or variants remain alternatives. Position method and attention pattern together determine how position and distance affect information flow.

## 12. Other Architectural Experiments and Improvements

### Residual and normalization refinements

Deep networks depend on stable signal and gradient paths. Pre-norm, RMSNorm, residual scaling, and initialization choices address optimization stability. These choices interact: changing depth, width, precision, or optimizer may change which normalization works best. Reproducing a model means matching more than its headline architecture.

### Multi-query and grouped-query attention

MQA shares one K/V head across query heads; GQA groups query heads and shares K/V within each group. This targets inference memory traffic and cache size. It is especially relevant to autoregressive decode, where the model repeatedly reads cached states. The quality–speed trade-off should be measured at realistic context and batch sizes.

### State-space models and hybrids

State-space models (SSMs) process sequences through a recurrent state update rather than full all-pairs attention. Selective SSMs such as Mamba make parts of the state update input-dependent and use hardware-aware algorithms. They offer a different approach to long-sequence cost, with a different ability to retrieve or preserve information than explicit attention. Hybrid models combine attention and state-space or convolutional layers to balance global retrieval and efficient sequence processing. These are architectural alternatives or mixtures, not simply faster attention kernels. See [Mamba (Gu and Dao, 2023)](https://arxiv.org/abs/2312.00752).

### Mixture-of-experts and conditional computation

MoE expands total model capacity while routing each token through only a subset of experts. This can improve parameter efficiency in FLOPs, but distributed expert communication can become a bottleneck. Router balance, expert capacity, dropped tokens, and serving infrastructure all influence results. “Sparse activation” does not mean the full model is small in memory.

### Inference-side improvements

Some substantial speedups do not alter the Transformer’s learned block: KV caching, continuous batching, quantization, fused kernels, prefix caching, and speculative decoding. Speculative decoding uses a smaller draft model to propose tokens that a larger target model verifies; a correct acceptance procedure can preserve the target distribution, while actual speed depends on proposal acceptance and overhead. Keep algorithmic architecture changes distinct from serving optimizations when comparing models.

### How to compare a proposed improvement

Ask four questions:

1. Does it compute the same function more efficiently, or change the function/attention pattern?
2. Which cost is reduced: FLOPs, activation memory, KV cache, weight memory, data movement, or latency?
3. What behavior might be lost: global access, head diversity, numerical precision, or training stability?
4. Was quality evaluated at the same parameter, data, compute, context, batch, and hardware budget?

This checklist prevents common comparisons such as calling FlashAttention “linear-time” or assuming that a 100B-parameter MoE model activates all 100B parameters for every token.

## 13. Summary

A decoder-only Transformer maps token IDs to vectors, repeatedly mixes context with causally masked attention, transforms each position with an FFN, and projects final states to vocabulary logits. Training predicts all known next-token targets in parallel; generation selects one token at a time. Sampling rules such as temperature, top-k, and top-p operate on the output distribution. A KV cache avoids recomputing old keys and values, while GQA/MQA reduce cache size by sharing them across query heads.

Modern blocks often use pre-norm, RMSNorm, gated FFNs such as SwiGLU, RoPE, and GQA. FlashAttention computes exact dense attention with less memory traffic; sparse and linear attention change the computation or interaction pattern. SSMs, MoE routing, and hybrid architectures explore different ways to improve sequence efficiency or model capacity. Each technique addresses a particular bottleneck and must be assessed against quality, memory, latency, and hardware—not treated as a universal upgrade.

### Further reading

- Vaswani et al., [“Attention Is All You Need” (2017)](https://arxiv.org/abs/1706.03762).
- Su et al., [“RoFormer: Enhanced Transformer with Rotary Position Embedding” (2021)](https://arxiv.org/abs/2104.09864).
- Dao et al., [“FlashAttention: Fast and Memory-Efficient Exact Attention with IO-Awareness” (2022)](https://arxiv.org/abs/2205.14135).
- Ainslie et al., [“GQA: Training Generalized Multi-Query Transformer Models from Multi-Head Checkpoints” (2023)](https://arxiv.org/abs/2305.13245).
- Dao, [“FlashAttention-2: Faster Attention with Better Parallelism and Work Partitioning” (2023)](https://arxiv.org/abs/2307.08691).
- Gu and Dao, [“Mamba: Linear-Time Sequence Modeling with Selective State Spaces” (2023)](https://arxiv.org/abs/2312.00752).
