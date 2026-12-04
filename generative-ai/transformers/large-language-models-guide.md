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

