# Large Language Models: Concepts, Training, and Use

> A practical and mathematical guide to the ideas behind modern LLMs, from language representations to serving and responsible use.

## Contents

1. [What Is Language AI?](#1-what-is-language-ai)
2. [A Brief History of Language AI](#2-a-brief-history-of-language-ai)
3. [Representing Language as a Bag of Words](#3-representing-language-as-a-bag-of-words)
4. [Dense Vector Embeddings](#4-dense-vector-embeddings)
5. [Types of Embeddings](#5-types-of-embeddings)
6. [Encoding and Decoding Context with Attention](#6-encoding-and-decoding-context-with-attention)
7. [The Transformer: “Attention Is All You Need”](#7-the-transformer-attention-is-all-you-need)
8. [Encoder-Only and Decoder-Only Models](#8-encoder-only-and-decoder-only-models)
9. [The Year of Generative AI](#9-the-year-of-generative-ai)
10. [What Makes a Model “Large”](#10-what-makes-a-model-large)
11. [The Training Paradigm](#11-the-training-paradigm)
12. [Applications and Why LLMs Are Useful](#12-applications-and-why-llms-are-useful)
13. [Responsible LLM Development and Use](#13-responsible-llm-development-and-use)
14. [Working with Limited Resources](#14-working-with-limited-resources)
15. [Interfacing with LLMs](#15-interfacing-with-llms)
16. [Generating Your First Text](#16-generating-your-first-text)

---

## 1. What Is Language AI?

Language AI is the family of computational methods that analyze, transform, or produce human language. Its tasks include classification (spam detection, sentiment), extraction (entities and facts), translation, summarization, question answering, and open-ended generation. An LLM is a neural network trained on large collections of token sequences to model language patterns. It is not a database of sentences or a human mind: it computes a probability distribution over possible next tokens, conditioned on the context it was given.

For a token sequence `x₁, …, xₜ`, an autoregressive language model estimates

`p(xₜ₊₁ | x₁, …, xₜ)`.

By repeatedly sampling or selecting from that distribution, the model produces a continuation. A prompt can make this continuation behave like an answer, a translation, code, or a structured record because training data contains many such patterns and later training teaches preferred interaction behavior. The mechanism is general; reliability is not. Plausible continuation does not guarantee factual correctness, grounded reasoning, or intent understanding.

**Intuition.** Think of autocomplete whose context window includes the entire preceding conversation. At each step it asks, “Which token would make a likely continuation here?” A capable model has learned rich statistical regularities, but it still needs evidence, constraints, and evaluation for consequential work.

### AI, machine learning, and language models

Artificial intelligence is the broad goal of making machines perform tasks associated with intelligent behavior. Machine learning is a way to build such systems by fitting parameters to data rather than hand-writing every rule. Deep learning uses neural networks with many learned layers. A language model is a deep-learning system whose training objective concerns sequences of language. “Generative” describes its ability to sample new sequences, not a guarantee that every output is novel or true.

## 2. A Brief History of Language AI

The history is not a clean replacement of one method by another. Earlier ideas remain useful when data is small, latency is strict, explanations must be transparent, or the task has a narrow definition.

| Era / approach | Main idea | Strengths | Limitations |
| --- | --- | --- | --- |
| Rules and symbolic NLP | Encode grammar, dictionaries, and decision logic explicitly | Predictable in a narrow domain; inspectable | Brittle to exceptions, ambiguity, and language change |
| Statistical NLP | Estimate probabilities from counts and labeled examples (n-grams, HMMs, CRFs) | Learns from data; often efficient | Sparse contexts, hand-designed features, weak long-range context |
| Distributed representations | Learn dense word vectors and neural sequence models | Generalization across related words; less feature engineering | Static word meaning and sequential computation bottlenecks |
| Attention and Transformers | Let each position retrieve information from other positions | Parallel training and flexible context interactions | Attention cost grows quadratically with sequence length in its standard form |
| Pretrained foundation models | Train broadly once, adapt to many tasks | Transfer, few-shot behavior, natural-language interfaces | Expensive, opaque, data and safety risks; can confidently err |

Early n-gram models estimated a word from the previous `n−1` words. Smoothing assigned some probability to unseen sequences, but context remained short. Recurrent neural networks (RNNs) passed a hidden state from token to token, allowing variable-length context; long chains made training hard. LSTMs and GRUs improved the memory path with gates. Word2vec-style objectives made semantic relationships available as geometry. Attention first helped sequence-to-sequence systems align source and target words; the 2017 Transformer made attention the central sequence operation. Large-scale pretraining then made the same learned representations reusable across tasks.

The modern progression includes instruction tuning, preference optimization, retrieval augmentation, tool use, multimodal inputs, parameter-efficient adaptation, and inference optimizations. These methods address different shortcomings: instruction tuning makes a pretrained model follow requests; retrieval supplies external evidence; tools execute operations; quantization and efficient attention reduce serving cost. None changes the basic distinction between learned pattern completion and verified knowledge.

## 3. Representing Language as a Bag of Words

Before a model can operate on text, text must become numbers. A simple baseline creates a vocabulary of `V` terms and maps a document to a vector `x ∈ ℝᴠ`. In a binary bag-of-words (BoW) vector, `xᵢ = 1` if vocabulary term `i` occurs; in a count vector, it is the number of occurrences. The representation ignores order: “dog bites person” and “person bites dog” may have the same counts.

### TF–IDF

Term frequency–inverse document frequency weights words by local importance and corpus rarity. One common form is

`tfidf(t,d) = tf(t,d) × log((N + 1)/(df(t) + 1))`,

where `tf(t,d)` is the count or normalized frequency of term `t` in document `d`, `N` is the number of documents, and `df(t)` is the number containing `t`. The inverse-document-frequency factor downweights common terms such as “the” and upweights terms that distinguish a document. Variants normalize document vectors or use logarithmic term frequency.

**Intuition.** A word is useful to identify a document when it appears in that document and is unusual across the collection. TF–IDF is interpretable, cheap, and often a strong lexical-search baseline. It cannot recognize that “car” and “automobile” are related, and exact vocabulary overlap can fail on paraphrases, morphology, typos, and unseen words.

BoW remains valuable for small classification tasks, sparse retrieval, and auditability. Modern search systems often combine lexical signals such as BM25 (a length-normalized probabilistic term-matching ranker) with semantic vector retrieval. Sparse and dense representations solve complementary problems: exact terms and rare names versus paraphrase and conceptual similarity.

## 4. Dense Vector Embeddings

An embedding maps a discrete item—token, sentence, passage, image, or user—to a vector in a continuous space. A token embedding table is a matrix `E ∈ ℝ^(V×d)`, where vocabulary item `i` maps to row `eᵢ ∈ ℝᵈ`. The vector dimension `d` is much smaller than `V`; its coordinates are learned and usually do not have individually interpretable meanings.

Embeddings are learned because downstream objectives reward useful geometry. For example, a skip-gram model predicts surrounding words from a center word. A contrastive model brings related examples together and pushes unrelated examples apart. The cosine similarity

`cos(u,v) = (u · v) / (||u||₂ ||v||₂)`

is commonly used to compare normalized embeddings. Nearby points can encode useful semantic or syntactic regularities, but “nearby” depends on training data and objective; it is not a universal measure of truth or equivalence.

### From word vectors to contextual token states

Static embeddings such as classic Word2Vec assign one vector to a word type: “bank” has one vector whether it means a river edge or a financial institution. A Transformer starts from token embeddings and repeatedly contextualizes them. Thus the representation of “bank” can differ depending on its surrounding words. In a neural network, each layer computes new states from the previous states; the final state is a learned summary of token identity plus context.

Embeddings are central to semantic search. A query and each passage are mapped into a shared space; nearest-neighbor search retrieves passages with high similarity. In practice, quality depends on the embedding model, chunking, domain, language, and retrieval evaluation. Similarity is a ranking signal, not proof that retrieved text answers the query.

## 5. Types of Embeddings

“Embedding” can refer to several objects, so the intended unit and training objective matter.

| Type | Represents | Typical use | Key caveat |
| --- | --- | --- | --- |
| Token / subword | A vocabulary item, then a contextual token state | Language-model input; token-level tasks | Static lookup alone has no context |
| Sentence / passage | A whole text in one vector | Semantic search, clustering, deduplication | Compression can lose details; pooling matters |
| Query–document | Query and document vectors trained for retrieval | Dense retrieval | Often asymmetric: queries and passages use different prompts or encoders |
| Entity / knowledge graph | An entity or relation | Link prediction, entity search | May not capture compositional natural-language meaning |
| Multimodal | Text, image, audio, or video in aligned spaces | Cross-modal search and matching | Alignment objective may not support detailed generation |

Subword tokenization helps handle words absent from a fixed word vocabulary. Byte-pair encoding (BPE), WordPiece, and unigram tokenizers construct a vocabulary of frequent pieces; an unknown word can be composed of known pieces or bytes. The tokenizer is part of the model interface: token counts affect context length and cost, and changing a tokenizer without adapting the model changes the meaning of its embedding indices.

Sentence embeddings are commonly produced by pooling token states (for example, a special classification token or a mean) and fine-tuned with contrastive pairs. A typical objective for a positive pair `(q, d⁺)` among a batch is InfoNCE:

`L = −log( exp(sim(q,d⁺)/τ) / Σⱼ exp(sim(q,dⱼ)/τ) )`,

where `τ` is a temperature and other batch examples act as negatives. The objective teaches ranking behavior; hard negatives and domain-representative examples can matter greatly. If the task requires exact identifiers, combine dense vectors with lexical search instead of expecting semantic embeddings to preserve every string.

## 6. Encoding and Decoding Context with Attention

Attention lets a representation at one sequence position selectively gather information from other positions. Each token state is projected into a **query** `q`, **key** `k`, and **value** `v`. The query says what information this position seeks; keys describe what other positions offer; values carry the content to mix. Scaled dot-product attention is

`Attention(Q,K,V) = softmax(QKᵀ / √dₖ) V`.

For each query, dot products with keys are divided by `√dₖ`, converted into weights by softmax, and used to form a weighted sum of values. Scaling keeps dot products from growing too large as dimension increases, which would make softmax overly concentrated and gradients small. The result is a content-dependent mixture rather than a fixed window or a single compressed recurrent state.

### Self-attention, masks, and multi-head attention

In self-attention, queries, keys, and values come from the same sequence. In cross-attention, queries come from one sequence (such as a decoder) while keys and values come from another (such as an encoded source sentence). A causal mask prevents position `t` from attending to future positions `> t`; padding masks prevent attention to nonexistent padding tokens. These masks encode what information is available, not learned preferences.

Multi-head attention uses several independent projections. Each head can learn a different relationship, such as local syntax, distant coreference, or positional patterns. Their outputs are concatenated and linearly mixed. Head behavior is not guaranteed to correspond to neat human concepts, despite useful visualizations.

### Position and context length

Self-attention by itself is permutation-equivariant: without position information, reordering tokens just reorders outputs. Models therefore inject position. The original Transformer added sinusoidal positional vectors; learned absolute positions are another classic choice. Rotary position embeddings (RoPE) rotate query/key coordinates by a position-dependent phase, making attention depend on relative offsets. Relative-position biases add a learned distance term to attention scores. These choices affect extrapolation to longer contexts, but none guarantees reliable use of every token in a very long prompt.

Standard dense attention has roughly `O(n²d)` compute and `O(n²)` attention-score storage for sequence length `n`, which makes long contexts costly. FlashAttention computes exact attention with IO-aware tiling so intermediate score matrices need not be written to high-bandwidth memory; it improves practical memory traffic rather than changing the mathematical attention result. Sparse or sliding-window attention reduces which token pairs interact, trading unrestricted global access for lower cost. Linear-attention methods approximate or reformulate the interaction and may change quality or behavior.

### Decoder and generation

During autoregressive generation, a decoder predicts one token, appends it to the prefix, and predicts again. A key–value (KV) cache stores past layer keys and values so the model need not recompute the full prefix on every step. The cache grows with sequence length, layers, batch size, and number of key/value heads; grouped-query attention (GQA) and multi-query attention (MQA) share key/value heads across query heads to reduce that memory and bandwidth. This is especially helpful during inference, where reading model weights and KV state often limits throughput.

## 7. The Transformer: “Attention Is All You Need”

The 2017 Transformer replaced recurrence in a sequence-to-sequence translation model with attention and position-wise feed-forward layers. Its original encoder and decoder stacks contained multi-head attention, feed-forward networks, residual connections, and layer normalization. The encoder processed the source; the decoder used masked self-attention plus cross-attention to generate the target. [Vaswani et al. (2017)](https://arxiv.org/abs/1706.03762) introduced this design.

A simplified Transformer block performs:

1. **Normalize and attend:** mix information across positions using self-attention.
2. **Residual update:** add the attention result to the block input, preserving a direct path for information and gradients.
3. **Normalize and transform:** apply a feed-forward network independently at each position, usually an expansion, nonlinearity, and projection back down.
4. **Residual update:** add this transformation to the current state.

The feed-forward network adds nonlinear computation per token; attention communicates between tokens. Modern variants often use pre-normalization for stable deep optimization, RMSNorm instead of LayerNorm, SwiGLU-style gated feed-forward networks, RoPE, and GQA. These are engineering and modeling choices, not a new definition of attention.

The original model’s major advantage was parallelism during training: all token positions in a known sequence can be processed together, unlike a recurrent network that must step through time. Generation remains sequential because the next token depends on the previous output. Newer systems reduce this inference bottleneck with KV caching, speculative decoding (a smaller draft proposes several tokens that a larger model verifies), optimized kernels, batching, and quantization. Speculative decoding can preserve the target distribution when verification and acceptance are implemented correctly; speedup depends on how often draft tokens are accepted.

## 8. Encoder-Only and Decoder-Only Models

The Transformer is a design family, not a single model type. The attention mask and training objective determine what information a position can use and what behavior is learned.

| Architecture | Attention pattern | Common objective | Strong fit |
| --- | --- | --- | --- |
| Encoder-only (e.g., BERT-style) | Bidirectional: each token can use left and right context | Masked language modeling; predict hidden/corrupted tokens | Classification, tagging, retrieval representations |
| Decoder-only (GPT-style) | Causal: each token sees only earlier tokens | Next-token prediction | Open-ended generation, instruction following, completion |
| Encoder–decoder (T5-style) | Bidirectional encoder; causal decoder with cross-attention | Corrupted-span reconstruction or conditional sequence generation | Translation, rewriting, conditioned generation |

Masked language modeling hides selected input tokens and predicts them using both left and right context. This is useful for understanding text representations but does not directly train a left-to-right generator. Decoder-only next-token prediction is simple and scales naturally to continuation; it can be conditioned on instructions by placing them before the desired answer. Encoder–decoder systems retain a distinct input representation and output process, which is useful when input and output are separate sequences.

These are tendencies rather than hard boundaries. Decoder models can classify text by prompting or adding a task head; encoders can be strong retrieval models; encoder–decoder models can generate. Architecture selection should follow the product task, data, compute, and deployment needs.

## 9. The Year of Generative AI

“The year of generative AI” is often used for 2023, when chat-based assistants made generative models visible to a broad public. It was an inflection point in adoption, not the invention of the underlying ideas. Generative adversarial networks, variational autoencoders, sequence-to-sequence learning, attention, and pretrained language models had developed over many years. The public shift came from combining capable pretrained models with instruction tuning, conversational interfaces, accessible inference services, and products that made experimentation easy.

The change in interaction mattered. Earlier NLP often exposed a narrow function—translate, classify, or extract. A chat interface accepts instructions in ordinary language and lets one model attempt many tasks. This reduces the cost of trying an idea, but it does not remove the need to validate results. A fluent interface can obscure uncertainty and make failures look authoritative.

The ecosystem now includes proprietary hosted models, downloadable open-weight models, specialist embedding and reranking models, and systems that combine a model with search or tools. “Generative AI” is broader than LLMs: image, audio, video, and code generators share some training ideas but have different representations, evaluation methods, and risks. Multimodal LLMs can accept or emit more than text by converting non-text data into tokens or learned features that interact with language representations.

## 10. What Makes a Model “Large”

There is no universal parameter-count threshold at which a model becomes “large.” The phrase can refer to model parameters, training-token volume, compute budget, context length, or the breadth of capability. Parameter count is the number of learned scalar values; it does not tell us how much useful knowledge the model contains, how well it follows instructions, or how expensive it is to serve. A smaller model trained on better or more relevant data can outperform a larger one on a particular task.

### Scaling parameters, data, and compute

During dense Transformer pretraining, a rough estimate for training compute is proportional to `6ND` floating-point operations, where `N` is the number of parameters and `D` the number of training tokens. The constant is an approximation that varies with architecture, sequence length, and implementation. More parameters can increase representational capacity; more diverse, high-quality tokens can improve what is learned. Both consume compute, and repeated exposure to the same data is not equivalent to adding new information.

Empirical scaling laws model how loss changes with model size, data, and compute. A useful schematic form is

`L(N,D) ≈ L∞ + A·N^(−α) + B·D^(−β)`,

where `L∞`, `A`, `B`, `α`, and `β` are fit to experiments. It is a planning approximation over a measured regime, not a law that predicts every capability or deployment outcome. Compute-optimal training balances model size and token count under a budget; the Chinchilla study showed that many then-current models used too few training tokens for their size. [Hoffmann et al. (2022)](https://arxiv.org/abs/2203.15556) is a key reference, though its estimated balance should not be treated as a timeless recipe: data quality, repeated data, architecture, synthetic data, and the intended use all affect the trade-off.

More compute can lower average next-token loss without proportionally improving every downstream task. Some capabilities emerge gradually; others require explicit tools, suitable data, or training. Benchmarks can be contaminated by training data, and average scores hide important failure modes. Scaling is therefore a way to buy capacity, not a substitute for measurement.

### Dense and mixture-of-experts models

In a dense Transformer, most parameters are used for each token. A mixture-of-experts (MoE) layer contains multiple feed-forward “experts” and a router that selects a small subset per token. This increases total parameter capacity while keeping active computation per token lower than using every expert. It also introduces routing and load-balancing challenges, and total memory still has to hold the experts. Parameter count, active parameters, training FLOPs, and serving cost are different quantities; model comparisons should state which one is meant.

### Capability, context, and reasoning

Long context is the number of tokens the architecture and serving stack accept at once. It is not the same as reliable recall across that entire range. Context must be encoded, stored, and attended to; irrelevant or conflicting material can impair answers. Retrieval can select a smaller set of relevant passages, while long-context models can handle documents whose dependencies are hard to chunk. A useful system often combines both.

Reasoning performance is also not captured by size alone. Instruction examples, preference training, inference-time search or sampling, code execution, and explicit verification can improve task performance. These techniques have costs and can fail. A model’s chain-of-thought-like text is generated output, not a guaranteed faithful trace of its internal computation; use externally checkable intermediate results when correctness matters.

## 11. The Training Paradigm

Most widely used assistant LLMs are produced in stages. The exact data mixture and recipes are often private, but the conceptual pipeline is broadly useful.

### 11.1 Data and tokenization

Raw data may include web pages, books, code, documentation, and licensed or human-created text. A training pipeline filters malformed or low-quality examples, removes duplicates, applies language and safety filters, and converts text to token IDs. These decisions affect coverage and bias. Duplicated data can lead to memorization; aggressive filtering can remove useful minority-language or specialist content. Provenance and license terms matter, particularly when a model is deployed commercially.

### 11.2 Pretraining by next-token prediction

For training sequence `x₁ … x_T`, a causal model predicts each next token. The negative log-likelihood or cross-entropy objective is

`L(θ) = −Σₜ log pθ(xₜ | x₁, …, xₜ₋₁)`.

The model parameters `θ` are adjusted by gradient descent variants such as AdamW: compute gradients through the network, then update parameters to reduce loss. Training uses batches, learning-rate schedules, weight decay, mixed precision, and distributed computation. Validation loss on held-out data helps detect optimization problems and overfitting, but lower validation loss is not itself proof of safety or usefulness.

Pretraining teaches broad continuation patterns. It can encode facts and skills from data, but the objective does not inherently teach instruction following, calibrated uncertainty, or a preference for truthful answers. A model may complete a false premise because its task is to continue likely text.

### 11.3 Supervised fine-tuning and instruction tuning

Supervised fine-tuning (SFT) trains on curated input–response pairs, often formatted as conversations. It teaches the model to treat a user message as a request and produce a desired response style. The common objective remains token-level cross-entropy, now over target assistant tokens. Quality and diversity of examples matter more than volume alone; narrow examples can make behavior brittle or overfit to a style.

Instruction tuning is a form of SFT spanning many task instructions. Chat templates add special tokens that mark roles, boundaries, and turn endings. These are not cosmetic: a model trained with a template may behave poorly if prompts use a different format. System, developer, user, and tool messages are conventionally separated, but role labels do not by themselves enforce a security boundary.

### 11.4 Preference optimization and alignment

Preference methods try to make outputs more useful or acceptable according to feedback. In classic RLHF, human raters compare answers; a reward model learns to score preferred responses; reinforcement learning (often PPO) then optimizes the language model against that reward while constraining drift from the supervised model. The pipeline can improve instruction following but is sensitive to reward-model errors, rater disagreement, and reward hacking.

Direct Preference Optimization (DPO) trains directly from pairs of preferred and rejected completions, avoiding a separately deployed reward-model/RL loop. Its loss uses a reference policy and a preference ratio, with a temperature-like coefficient controlling how strongly preferences change the policy. DPO is operationally simpler in many settings, but it still depends on the quality and coverage of preference data; it does not guarantee truth or eliminate bias. Other alternatives include online preference optimization, AI-generated critiques, and outcome- or process-based reward signals.

“Alignment” names a broad and contested goal: making model behavior better match human instructions, values, and constraints. SFT and preference tuning shape observable behavior; safety classifiers, refusal training, policy layers, tool permissions, and monitoring add further controls. No single training stage can guarantee safe behavior in every context.

### 11.5 Evaluation throughout training

Evaluation should include held-out loss, task benchmarks, human review, adversarial prompts, domain-specific cases, and operational measurements such as latency and cost. A useful test set represents real inputs, including ambiguous requests and edge cases. Keep evaluation data separate from training and inspect examples behind aggregate scores. For deployed systems, evaluate the complete pipeline—prompt construction, retrieval, model, tools, and post-processing—not only the base model.

## 12. Applications and Why LLMs Are Useful

LLMs are useful because one pretrained model can adapt to many language tasks through context or modest additional training. This is called **transfer learning**. A prompt can specify a task without building a separate classifier for each variant. The same interface can summarize, draft, transform, classify, explain code, or extract structured fields. This breadth lowers prototyping cost and makes software more accessible to people who do not know a formal query language.

That flexibility is valuable when tasks vary, examples are limited, or natural-language interaction is a good fit. It is less attractive when deterministic output, very low latency, formal guarantees, or extremely high-volume narrow classification dominates; a conventional program or small task-specific model can be cheaper and easier to validate.

### Retrieval-augmented generation

Retrieval-augmented generation (RAG) combines a model with an external corpus. A typical pipeline chunks and indexes documents, embeds a user query, retrieves relevant passages, optionally reranks them, and puts selected evidence into the prompt. The model generates an answer grounded in that context, ideally with citations or source identifiers. Retrieval helps keep information current and makes a private knowledge base available without retraining the model.

RAG introduces its own failure modes: missing or stale documents, poor chunk boundaries, retrieval mismatch, prompt injection inside retrieved text, and unsupported synthesis. Evaluate retrieval recall and answer faithfulness separately. Citations should be checked against the cited passages rather than assumed valid because they look plausible.

### Tools and structured output

Tool use lets a model request an action—search a database, run code, query an API—through a structured call. The application validates the request, executes it with scoped permissions, and returns the result to the model. This can ground answers in live data or delegate exact computation. Structured output formats such as JSON schemas can constrain shape, but schema validity is not semantic correctness. Treat tool arguments as untrusted input and require authorization for consequential operations.

### A practical selection rule

Start with the least complex method that meets quality requirements. For exact keyword lookup, try lexical search. For paraphrase retrieval, use embeddings and evaluate them. For changing or private facts, retrieve from an authorized source. For exact arithmetic, call a calculator. Use fine-tuning when repeated behavior, style, or domain patterns cannot be expressed adequately in instructions and examples. Use a larger or more capable model when measured performance justifies its latency, cost, and operational burden.

## 13. Responsible LLM Development and Use

Responsible practice is a lifecycle concern: data collection, training, evaluation, deployment, and incident response all matter. The risks depend on the application and affected people; a drafting assistant and a system that helps allocate benefits need different safeguards.

### Data, privacy, and intellectual property

Training data can contain personal information, copyrighted content, or material with uneven representation. Keep records of data provenance and permissions; minimize sensitive data; set retention limits; and provide a way to correct or remove data when required by policy or applicable law. Avoid sending confidential material to a service unless its terms and configuration permit that use. Retrieval systems should enforce access control at retrieval time: placing a secret in a vector index does not make it safe to expose to every user.

### Bias, harmful output, and misuse

Models reflect patterns in data and feedback, including stereotypes and uneven coverage across groups and languages. Test representative cases, assess error rates by relevant subgroup where lawful and appropriate, and involve affected users in evaluation. Filters and refusal training can reduce some harmful outputs but can also block benign requests or be bypassed. For high-impact use, restrict automation, provide human review and appeal routes, and document who is accountable for the final decision.

### Hallucination, security, and transparency

“Hallucination” usually means an unsupported or false assertion presented as if it were grounded. It can result from missing evidence, ambiguity, conflict in context, or the model’s tendency to produce fluent continuations. Ask for sources, retrieve evidence, validate claims against those sources, and abstain or escalate when confidence is inadequate. A model’s self-reported confidence is not automatically calibrated.

Prompt injection is an attempt to make a model ignore intended instructions, often through untrusted user or retrieved content. Treat retrieved text and tool output as data, not privileged instructions. Apply least privilege to tools, validate arguments in application code, separate secrets from model context, and require explicit authorization for external side effects. Log enough to investigate failures while protecting user data.

Transparency means explaining relevant system limits and use of AI, not presenting a generic disclaimer as a substitute for controls. Keep versioned prompts and models, record evaluation results, monitor real-world errors, and provide a path to report and correct harm. Applicable legal requirements vary by jurisdiction and use case; seek qualified advice for regulated deployments.

## 14. Working with Limited Resources

It is possible to learn and build useful systems without training a frontier-scale model. Separate three activities: **inference** (use an existing model), **fine-tuning** (adapt pretrained weights), and **pretraining** (learn a model from scratch). Inference is the lowest-cost starting point; fine-tuning still requires appropriate compute and data; pretraining a general-purpose LLM is usually outside an individual project’s budget.

### Reduce inference cost

- **Choose model size by measurement.** Try a small model on representative examples before moving up. A compact model can be sufficient for extraction, routing, or local workflows.
- **Quantize weights.** Store weights at lower precision, such as 8-bit or 4-bit, to reduce memory use. Quantization can alter output quality and speed; measure on the target hardware and workload. Weight-only quantization reduces weight storage, while KV-cache quantization targets long-context memory.
- **Use efficient attention and caching.** FlashAttention reduces memory traffic during attention; KV caching avoids recomputation during generation. GQA/MQA reduces KV-cache size. These optimizations are commonly supported in modern inference stacks but are hardware and model dependent.
- **Batch and bound work.** Batching can increase accelerator utilization, while continuous/dynamic batching groups requests as they arrive. Set reasonable output-token limits, stop sequences, and context limits. Batch size trades throughput against latency and memory.
- **Use speculative decoding or a cascade.** A small draft model can propose tokens for a larger model to verify. Alternatively, route simple requests to a small model and escalate harder ones. Routing errors and draft acceptance rates determine whether these approaches help.

### Adapt without full fine-tuning

Parameter-efficient fine-tuning (PEFT) changes only a small fraction of weights. LoRA (Low-Rank Adaptation) freezes the pretrained matrix `W` and learns an update `ΔW = BA`, where `B ∈ ℝ^(d×r)`, `A ∈ ℝ^(r×k)`, and rank `r` is small relative to `d` and `k`. This reduces trainable parameters and optimizer memory. Adapters or low-rank updates are useful for style or task behavior; they are not a reliable way to add a frequently changing factual database. RAG is usually a better fit for that.

Distillation trains a smaller student to imitate a larger teacher, using outputs, labels, or probability distributions. It can transfer task behavior at lower inference cost, but the student may inherit teacher errors and omit capabilities not represented in the distillation data. Synthetic data can expand coverage but needs filtering and independent validation to avoid reinforcing mistakes.

### Optimize the whole system

Measure cost per successful task, not just cost per token. Caching repeated results, shortening irrelevant context, retrieving only useful passages, and using deterministic code for exact subproblems may save more than changing the model. Track prompt tokens, generated tokens, latency percentiles, memory, failure rates, and retry rates. A locally hosted open-weight model can reduce per-request fees and improve control, but shifts costs to hardware, operations, security updates, and support.

## 15. Interfacing with LLMs

There are three broad ways to work with a model: call a hosted API, run open weights yourself, or use an open-source framework to assemble a complete application. They are compatible: a framework may route to a hosted model, a local model, or both.

### Proprietary hosted models

A provider operates the model and exposes it through a service. This offers convenient scaling, managed infrastructure, and often strong general capabilities. Review data retention and training policies, regional availability, pricing, rate limits, versioning, and failure behavior. An API’s stable interface does not guarantee that model outputs remain identical after a provider updates the underlying model. Pin versions where possible and maintain regression evaluations.

### Open-weight models

Open-weight releases provide model parameters that can be downloaded and run or adapted. They enable more deployment control, offline operation, and inspection of architecture and weights. “Open weights” does not necessarily mean open training data, fully reproducible training, or unrestricted use: read the license and acceptable-use terms. Hosting requires compatible accelerators or quantization, security maintenance, and enough engineering to serve and monitor the model.

### Open-source frameworks

Libraries such as Hugging Face Transformers provide model loading, tokenization, training, and inference components. Orchestration libraries can connect models to retrieval, tools, and application logic. A framework is not a model and does not guarantee application quality. Keep dependencies and model revisions pinned; inspect prompt templates; and avoid granting orchestration code broader permissions than necessary.

### Choosing an interface

| Need | Reasonable starting point |
| --- | --- |
| Fast prototype, no infrastructure team | Hosted API |
| Sensitive or offline workloads, control over serving | Open-weight model on managed or local hardware |
| Research, custom training, or deep integration | Model framework plus your own evaluation and serving |
| Frequently changing private facts | Any suitable model plus access-controlled retrieval |

Make the decision from measured quality, privacy terms, latency, throughput, reliability, and total operating cost. Design an application boundary so the model provider can be changed without rewriting the domain logic. Store prompts and evaluation cases as versioned artifacts, not invisible strings scattered through code.

## 16. Generating Your First Text

The following minimal example runs a small causal language model locally with the Hugging Face Transformers library. It is an illustration of the complete path: load tokenizer and weights, encode a prompt, generate token IDs, and decode the output. The first run downloads model files and needs internet access; later use may work from a local cache. Check the selected model card and license before use.

```python
# Install once in your environment:
# pip install torch transformers

import torch
from transformers import AutoModelForCausalLM, AutoTokenizer

model_id = "distilgpt2"  # Small teaching model; not an instruction-tuned assistant.
tokenizer = AutoTokenizer.from_pretrained(model_id)
model = AutoModelForCausalLM.from_pretrained(model_id)

prompt = "A large language model works by"
inputs = tokenizer(prompt, return_tensors="pt")

model.eval()
with torch.no_grad():
    output_ids = model.generate(
        **inputs,
        max_new_tokens=60,
        do_sample=True,
        temperature=0.8,
        top_p=0.9,
        pad_token_id=tokenizer.eos_token_id,
    )

print(tokenizer.decode(output_ids[0], skip_special_tokens=True))
```

Generation settings control the sampling distribution. Temperature `T` rescales logits `zᵢ` to `zᵢ/T` before softmax: lower values concentrate probability on likely tokens; higher values spread probability. Top-*p* (nucleus) sampling keeps the smallest set of tokens whose cumulative probability reaches `p`, then samples within that set. Top-*k* keeps only the `k` most likely tokens. Greedy decoding always takes the highest-probability token; beam search tracks several candidate sequences and is often useful for constrained tasks such as translation, but is not automatically better for open-ended chat. There is no universally best setting: evaluate on the task and fix a random seed when reproducibility matters.

`max_new_tokens` limits generated continuation length; it does not include the prompt. Stopping tokens and chat templates depend on the model. `distilgpt2` is a small base continuation model and should not be expected to obey conversational instructions reliably. For an assistant, select an instruction-tuned model and use its documented chat template. For an application, validate and post-process outputs and never assume text that looks like JSON is valid JSON.

### A first checklist

1. Define the task and what counts as a correct answer.
2. Select a model whose license, data handling, and hardware requirements fit the use.
3. Use the model’s tokenizer and required chat template.
4. Start with a clear prompt, bounded context, and modest output limit.
5. Test representative and adversarial examples; inspect failures.
6. Add retrieval, tools, fine-tuning, or a larger model only when evaluation shows a need.

## Summary

An LLM converts text to token IDs, maps them into learned vectors, contextualizes them with Transformer layers, and predicts a probability distribution over the next token. Bag-of-words and static embeddings remain useful baselines; contextual attention enables flexible long-range interactions. Pretraining provides broad continuation ability, while instruction and preference tuning shape assistant behavior. Retrieval and tools connect a model to current evidence and external operations, with their own security and reliability requirements. The most effective system is selected through task-specific evaluation, responsible data handling, and explicit cost and risk trade-offs—not parameter count alone.

### Further reading

- Vaswani et al., [“Attention Is All You Need” (2017)](https://arxiv.org/abs/1706.03762).
- Devlin et al., [“BERT: Pre-training of Deep Bidirectional Transformers for Language Understanding” (2018)](https://arxiv.org/abs/1810.04805).
- Brown et al., [“Language Models are Few-Shot Learners” (2020)](https://arxiv.org/abs/2005.14165).
- Hoffmann et al., [“Training Compute-Optimal Large Language Models” (2022)](https://arxiv.org/abs/2203.15556).
- Hu et al., [“LoRA: Low-Rank Adaptation of Large Language Models” (2021)](https://arxiv.org/abs/2106.09685).
- Rafailov et al., [“Direct Preference Optimization: Your Language Model is Secretly a Reward Model” (2023)](https://arxiv.org/abs/2305.18290).
- Dao et al., [“FlashAttention: Fast and Memory-Efficient Exact Attention with IO-Awareness” (2022)](https://arxiv.org/abs/2205.14135).

