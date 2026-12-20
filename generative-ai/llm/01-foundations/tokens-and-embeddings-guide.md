# Tokens and Embeddings: From Text to Useful Vectors

> A practical guide to how language becomes model input, how models represent meaning, and how embeddings power search and recommendation.

## Contents

1. [LLM Tokenization](#1-llm-tokenization)
2. [How Tokenizers Prepare Model Inputs](#2-how-tokenizers-prepare-model-inputs)
3. [Downloading and Running a Language Model](#3-downloading-and-running-a-language-model)
4. [How Tokenizers Break Down Text](#4-how-tokenizers-break-down-text)
5. [Words, Subwords, Characters, and Bytes](#5-words-subwords-characters-and-bytes)
6. [Comparing Trained Tokenizers](#6-comparing-trained-tokenizers)
7. [Tokenizer Properties](#7-tokenizer-properties)
8. [Token Embeddings](#8-token-embeddings)
9. [Contextualized Word Embeddings](#9-contextualized-word-embeddings)
10. [Text Embeddings](#10-text-embeddings)
11. [Word Embeddings Beyond LLMs](#11-word-embeddings-beyond-llms)
12. [Word2Vec and Contrastive Training](#12-word2vec-and-contrastive-training)
13. [Embeddings for Recommendation Systems](#13-embeddings-for-recommendation-systems)
14. [Recommending Songs by Embedding](#14-recommending-songs-by-embedding)
15. [Training a Song Embedding Model](#15-training-a-song-embedding-model)

---

## 1. LLM Tokenization

Language models operate on integer IDs, not directly on strings. **Tokenization** turns text into a sequence of tokens; a tokenizer maps each token to an ID from a finite vocabulary. For example, a tokenizer might represent “unbelievable!” as `["un", "believ", "able", "!"]`, though actual splits depend on the trained vocabulary. The model looks up or computes a vector for each ID and processes those vectors through its neural network.

The tokenizer and model are a coupled system. The model’s embedding table has one row per vocabulary ID. If an ID means one subword during training and a different subword at inference, the row is interpreted incorrectly. Therefore a model checkpoint must be used with its compatible tokenizer, special-token definitions, and chat template.

Tokenization affects more than preprocessing. It determines sequence length, context-window usage, inference cost, and how easily the model handles uncommon names, code, morphology, and scripts. “A token” is not necessarily a word: it may be a whole frequent word, part of a word, punctuation, whitespace, or one or more bytes. Token counts are model-specific and language-specific, so character or word counts do not reliably predict them.

## 2. How Tokenizers Prepare Model Inputs

A tokenizer typically performs a pipeline of normalization, pre-tokenization, subword segmentation, and post-processing. Not every tokenizer uses every stage.

1. **Normalization** may apply Unicode normalization, case folding, or cleanup. Many modern tokenizers preserve case because capitalization carries meaning.
2. **Pre-tokenization** identifies boundaries or pieces to tokenize separately, often using whitespace, punctuation, or a regular expression. It constrains which merges can occur.
3. **Subword model** maps these pieces to vocabulary items using BPE, WordPiece, Unigram, or another algorithm.
4. **Post-processing** may add beginning/end markers, separators, or task-specific tokens.
5. **Encoding** returns IDs and often an attention mask, token-type IDs, and offsets. The attention mask distinguishes real tokens from padding; offsets map tokens back to character spans.

For a causal model, a conversation is commonly serialized with special markers for roles, message boundaries, and turn endings. These special markers are dedicated IDs, not ordinary text strings, even if a debugging view prints them as readable text. The exact format is part of the model’s training contract. Applying a different chat template can change behavior substantially.

When batching sequences of different lengths, shorter inputs may be padded. The attention mask tells the model which positions are padding. Truncation drops tokens beyond a chosen maximum, potentially removing the question or relevant evidence; applications should decide whether to truncate, split into chunks, or reject an oversized input. Padding and truncation policy are thus semantic as well as computational choices.

## 3. Downloading and Running a Language Model

For a pretrained model, load its model weights and matching tokenizer from the same model repository or local checkpoint. The example below uses Hugging Face Transformers; model IDs and APIs can evolve, so consult the model card and library documentation for the selected checkpoint.

```python
# pip install torch transformers
import torch
from transformers import AutoModelForCausalLM, AutoTokenizer

model_id = "distilgpt2"  # Small base model for demonstrating tokenization.
tokenizer = AutoTokenizer.from_pretrained(model_id)
model = AutoModelForCausalLM.from_pretrained(model_id)

text = "Embeddings turn tokens into vectors."
batch = tokenizer(text, return_tensors="pt")
print("IDs:", batch["input_ids"][0].tolist())
print("Tokens:", tokenizer.convert_ids_to_tokens(batch["input_ids"][0]))
print("Decoded:", tokenizer.decode(batch["input_ids"][0]))

model.eval()
with torch.no_grad():
    result = model.generate(**batch, max_new_tokens=24)
print(tokenizer.decode(result[0], skip_special_tokens=True))
```

The first load may download files and needs storage for weights and tokenizer assets. Model loading is not model training: the checkpoint already contains learned parameters. For efficient inference, use an appropriate device and dtype supported by both hardware and checkpoint. Inspect the license, source, and trust settings before loading third-party code or model artifacts; a model repository can include custom code, so enable remote code only when you have reviewed and trust it.

## 4. How Tokenizers Break Down Text

Subword tokenization solves a tension between two extremes. A word-level vocabulary has compact sequences but cannot represent unseen words without an unknown token. A character-level vocabulary covers arbitrary text but creates long sequences and makes the model learn spelling and word structure from many more steps. Subwords reuse common pieces while still composing rare forms.

### Byte-pair encoding (BPE)

BPE begins with small units (characters or bytes) and repeatedly merges the most frequent adjacent pair in a training corpus. The merge list, in rank order, is saved. To encode new text, the tokenizer starts from the initial units and applies available merges according to their learned priorities. Frequent strings become single tokens; uncommon strings remain a sequence of smaller pieces.

### WordPiece

WordPiece also builds a subword vocabulary, but it chooses merges according to an objective related to improving corpus likelihood rather than simply merging the most frequent pair. At inference, it greedily selects vocabulary pieces according to the tokenizer’s scoring or longest-match rules. A continuation marker may indicate that a piece belongs inside a word.

### Unigram language-model tokenization

Unigram tokenizers start from a large set of candidate pieces and assign each a probability. They then remove pieces whose removal least harms the corpus likelihood until reaching the desired vocabulary size. Encoding selects a high-probability segmentation, often via Viterbi-style dynamic programming; implementations may sample segmentations during training to improve robustness.

### Byte-level approaches

Byte-level BPE starts from UTF-8 bytes represented through a reversible visible mapping and merges those units. Since every string is representable as bytes, an unknown-token fallback is not required for ordinary text. This handles unusual Unicode or misspellings robustly, but a character outside the common training distribution can expand to several tokens. “Byte-level” does not mean every byte always becomes its own token after merges.

Tokenization is deterministic at inference for many deployments, but some tokenizers support segmentation sampling or multiple valid segmentations. In all cases, punctuation, spaces, accents, and Unicode normalization can affect boundaries. Inspect actual token IDs when debugging an unexpected sequence length or model behavior.

## 5. Words, Subwords, Characters, and Bytes

| Unit | Advantage | Cost / limitation | Typical use |
| --- | --- | --- | --- |
| Whole words | Short sequences; intuitive units | Huge vocabulary; unseen words and inflection are difficult | Classical NLP, fixed-domain dictionaries |
| Subwords | Reuse frequent roots and affixes; manageable vocabulary | Segmentation can be unintuitive and language-dependent | Most modern LLM tokenizers |
| Characters | Small vocabulary; spelling patterns are explicit | Long sequences; word-level semantics take many steps to learn | Character-level models, noisy text tasks |
| Bytes | Covers arbitrary input and Unicode encodings | Potentially much longer sequences; byte units are not semantic | Robust fallback, byte-level tokenizers |

Subwords are a practical compromise, not a universally fair or optimal representation. A tokenizer trained mostly on English may encode some languages less efficiently, causing those users to consume more context and cost for the same information. Code, emojis, mathematical notation, and names may also tokenize unusually. Token efficiency should be measured over representative languages and content, not inferred from English examples alone.

## 6. Comparing Trained Tokenizers

To compare tokenizers fairly, use the same test strings and report tokens per character or word, token-length distributions, and examples of surprising splits. Include multiple languages, scripts, code, numbers, whitespace, punctuation, accents, and rare names. A lower average token count is helpful for context and cost, but does not by itself prove better model quality: tokenizers were trained with different corpora, vocabularies, and normalization choices.

Useful comparison questions include:

- Does the tokenizer encode every supported input, or produce unknown IDs?
- How many tokens does a representative prompt consume?
- Are important identifiers or common domain terms split into many fragments?
- Does decoding reproduce the original string, including whitespace and Unicode?
- How are special tokens escaped so literal user text cannot accidentally become control structure?
- Is the tokenizer compatible with the model checkpoint and serving stack?

Tokenizers in the same family can still differ by vocabulary size, pre-tokenization rules, merge priorities, normalization, or reserved tokens. Tokenizer properties should therefore be measured rather than assumed from labels such as “BPE.”

## 7. Tokenizer Properties

**Vocabulary size** trades embedding-table parameters against sequence length. A larger vocabulary may encode frequent strings compactly but increases embedding and output-projection size. **Compression ratio** measures how many characters or bytes are represented per token; it varies by domain and language. **Reversibility** asks whether decoding preserves the original text exactly. **Coverage** describes whether arbitrary input can be represented without an unknown token. **Segmentation stability** concerns how sensitive token boundaries are to small text changes.

Token counts can be important for prompt limits and billing, but character-to-token ratios are only rough estimates. When a system has a hard context budget, count using the model’s tokenizer after applying the real chat template and adding retrieved content. Reserve room for the generated answer and any tool messages.

Tokenizer choice is generally made before pretraining. Replacing it later is costly because token IDs index learned embeddings and output logits. Vocabulary expansion can be done by adding rows and training them, but new token vectors need sufficient exposure and careful compatibility testing. Most application developers should use the tokenizer shipped with the model rather than customize it.

### When tokenization matters in practice

Tokenizer differences matter when evaluating multilingual fairness, estimating context and cost, building chunk boundaries, aligning character offsets with labels, handling security-sensitive text filters, and debugging code or tool calls. A content filter that checks a naïve string form may disagree with the model’s token-level interpretation. Robust systems validate at the application layer and do not depend on one presumed token boundary.

## 8. Token Embeddings

After tokenization, an ID is converted into a dense vector using an embedding matrix `E ∈ ℝ^(V×d)`, where `V` is the vocabulary size and `d` is the hidden dimension. Token ID `i` selects row `Eᵢ`. This lookup is mathematically equivalent to multiplying a one-hot vector by `E`, but implementations use an efficient indexed gather. Initially the rows may be random; gradient-based training adjusts them so the model can reduce its objective.

For a sequence of `n` tokens, the embedding lookup produces `X ∈ ℝ^(n×d)`. Position information is added or applied separately, and Transformer layers turn these initial vectors into contextual states. The embedding row alone is not a complete meaning: it represents a token type before context is considered.

Many decoder LLMs use **weight tying**: the input embedding matrix is also used, transposed, to project hidden states into vocabulary logits. Given final state `hₜ`, logits may be `zₜ = hₜ Eᵀ`; a softmax converts these scores to next-token probabilities. Tying reduces parameters and links input and output token representations, though architectures can use separate matrices. The vocabulary and special-token IDs are therefore central to both reading and generating text.

Some systems add type, segment, or modality embeddings. Modern multimodal models may map image patches, audio frames, or other features into the same hidden dimension as text tokens, or use distinct encoders connected through projection layers. Sharing a vector dimension does not automatically make representations semantically aligned; training objectives must create that alignment.

## 9. Contextualized Word Embeddings

The same word can mean different things in different sentences: “She deposited cash at the bank” and “They sat on the river bank.” A static word vector gives `bank` one representation. A contextual language model starts with token embeddings and transforms them using surrounding tokens. The final state for each occurrence can therefore differ. This is the central distinction between a vocabulary embedding and a contextualized token representation.

Let `hₜ⁽⁰⁾ = E[xₜ]` be the initial vector for token `xₜ`. Each Transformer layer computes `hₜ⁽ˡ⁺¹⁾ = fₗ(h₁⁽ˡ⁾, …, hₙ⁽ˡ⁾)`, where attention lets position `t` use information from other allowed positions. For a bidirectional encoder, both left and right context may be visible; for a causal decoder, only the prefix is visible. The final vector is task- and layer-dependent rather than a universal lexical definition.

Contextual states support token classification (such as named-entity recognition), span extraction, and language-model prediction. To get a single sentence vector from an LLM, one must decide how to pool token states—mean pooling, a designated token, or another learned pooling head—and often fine-tune for the target similarity task. A generative model is not automatically a strong sentence-embedding model just because it has contextual states.

## 10. Text Embeddings

A text embedding maps a sentence, query, passage, or document to one fixed-size vector. It compresses variable-length text, making similarity search and clustering efficient. This compression is useful for ranking candidates but can discard details such as negation, exact numbers, or the distinction between closely related entities. For tasks that need token-level matching, a late-interaction approach such as ColBERT retains multiple token vectors and compares them more precisely, at additional storage and compute cost.

### Similarity and retrieval

For vectors `u` and `v`, cosine similarity is `(u·v)/(||u||₂||v||₂)`. If vectors are normalized to unit length, cosine ranking is equivalent to dot-product ranking. Euclidean distance can also be used; its behavior depends on normalization and embedding training. A vector index uses approximate nearest-neighbor structures to quickly retrieve high-scoring items from a large collection, with a recall/latency trade-off.

Text embedding models are commonly trained on query–passage relevance pairs, paraphrases, or contrastive examples. Query and document encoders may be symmetric or asymmetric; asymmetric models are often trained with different query and passage formatting. Rerankers take a query and candidate passage together and score them more precisely, but are slower than vector lookup. A practical retrieval pipeline often uses embeddings to find a candidate set and a reranker to sort that smaller set.

### Pooling and contrastive objectives

Suppose a batch contains a query `qᵢ` and matching passage `dᵢ`. A common in-batch contrastive loss is

`Lᵢ = −log( exp(sim(qᵢ,dᵢ)/τ) / Σⱼ exp(sim(qᵢ,dⱼ)/τ) )`,

where `τ` is a temperature. The positive pair is pulled together relative to other batch passages, which function as negatives. False negatives—passages that are actually relevant—can harm training. Hard-negative mining supplies plausible but non-relevant passages; it can sharpen ranking but also teaches shortcuts if negatives are mislabeled or unrepresentative.

Modern embedding systems may combine supervised relevance data, synthetic query generation, distillation from a reranker, multilingual training, and hard-negative mining. Evaluate on the actual domain and languages. Measure retrieval recall at a candidate depth, ranking quality, and downstream answer quality separately. High cosine similarity is only evidence that the model considers two texts similar under its training objective; it is not proof of factual entailment.

## 11. Word Embeddings Beyond LLMs

Static word embeddings remain useful when memory, speed, interpretability, or a small training corpus matters. They can support lexical similarity, clustering, analogy exploration, and simple text features without running a large Transformer. They are also useful building blocks for recommender systems and lightweight NLP models.

Classic methods include:

- **Count-based vectors:** build a word–context co-occurrence matrix, weight it with measures such as positive pointwise mutual information (PPMI), then reduce dimension with singular value decomposition. This links distributional statistics to low-rank linear algebra.
- **Word2Vec:** train a shallow model to predict nearby words or a center word from context.
- **GloVe:** factorize global co-occurrence statistics with a weighted regression objective.
- **FastText:** represent a word from character n-gram vectors, helping with rare and morphologically complex words.

Pretrained vectors provide useful initialization when labeled data is scarce. However, off-the-shelf embeddings may carry domain mismatch, social bias, outdated terminology, or a static sense that merges polysemous meanings. Embedding arithmetic examples can be suggestive, but analogy performance is not proof that every dimension cleanly encodes a human concept.

## 12. Word2Vec and Contrastive Training

Word2Vec popularized efficient predictive learning of word vectors. The two classic architectures are Continuous Bag of Words (CBOW), which predicts a center word from surrounding context, and Skip-gram, which predicts surrounding words from the center. Skip-gram with negative sampling (SGNS) is especially instructive because its objective is simple and scales well. [Mikolov et al. (2013)](https://arxiv.org/abs/1301.3781) describe these architectures.

For center word `w` and context word `c`, SGNS maximizes the probability of observed pairs and minimizes it for sampled noise pairs. A common per-pair loss is

`−log σ(v_c · v_w) − Σₖ log σ(−v_{nₖ} · v_w)`,

where `v_w` and `v_c` are learned vectors, `nₖ` are negative samples, and `σ(a)=1/(1+e^(−a))`. Positive co-occurrences should have a large dot product; sampled unrelated words should have a small one. Negative sampling replaces an expensive full-vocabulary softmax with a small number of binary classification updates.

The intuition is the **distributional hypothesis**: words appearing in similar contexts tend to have related meanings. Word2Vec learns from local windows, so the resulting geometry reflects the corpus and window definition. It does not use a dictionary or explicit semantic labels. Frequent words appear often and can dominate learning; subsampling very frequent words and choosing a noise distribution help training.

Contrastive learning generalizes the same “pull positives together, distinguish negatives” idea. For sentence embeddings, a positive pair might be a query and a relevant passage; for images and text, it might be an image and its caption. The data definition of positive and negative pairs determines what the geometry means. Good embeddings are task-shaped representations, not neutral maps of all meaning.

## 13. Embeddings for Recommendation Systems

A recommender estimates which items are likely to interest a user, then ranks candidates. An embedding model gives each user and item a vector. A simple matrix-factorization score is

`score(u,i) = pᵤ · qᵢ + bᵤ + bᵢ + μ`,

where `pᵤ` is the user vector, `qᵢ` the item vector, `b` terms are user/item biases, and `μ` is a global mean. If trained well, compatible preferences and item attributes align vectors so their dot product is high.

### Explicit and implicit feedback

Explicit feedback includes ratings or thumbs-up/down. Implicit feedback includes clicks, plays, purchases, skips, and dwell time. A click is not an unambiguous positive preference: the item had to be shown, noticed, and selected. A non-click may mean disinterest, lack of exposure, or simply no opportunity. Recommendation data is therefore observational and affected by the previous ranking policy.

For explicit ratings, regression losses such as squared error are common. For implicit behavior, pairwise ranking objectives learn that an observed positive item should rank above a sampled unobserved item. Bayesian Personalized Ranking (BPR) uses the loss

`L = −Σ_(u,i,j) log σ(score(u,i) − score(u,j)) + λ||Θ||²`,

where `(u,i)` is an observed interaction, `j` is a sampled unobserved item, and `Θ` contains model parameters. It optimizes relative order rather than predicting a rating. The assumption that an unobserved item is negative is only a training approximation. [Rendle et al. (2009)](https://proceedings.mlr.press/r7/rendle09a.html) introduced BPR for personalized ranking from implicit feedback.

### Collaborative, content-based, and hybrid models

Collaborative filtering learns from patterns of user–item interaction: users with similar histories may like similar items, and items co-consumed by similar users may be related. Content-based models use item features such as text, genre, artist, audio descriptors, or images. Hybrid systems combine both. Collaborative models can struggle with new users or items (the cold-start problem); content features help recommend a new item before it has interaction history. New users may need onboarding preferences, popular defaults, or context-aware recommendations.

### Training and evaluation details

Negative sampling strategy affects what the model learns. Uniform negatives are easy; popularity-weighted or in-batch negatives can make the task harder but may overemphasize popular items. Train/validation/test splits should respect time when the intended task predicts future behavior. Random splits can leak future interactions and exaggerate performance. Offline metrics include Recall@K, Precision@K, NDCG@K, and mean reciprocal rank; they evaluate ranking against held-out interactions but do not measure satisfaction, diversity, fairness, or long-term effects.

Online A/B tests measure product outcomes, but require careful guardrails and sufficient duration. Recommenders can create feedback loops: items shown more often receive more interactions and then appear even more popular. Monitor exposure, item and creator diversity, novelty, user control, and performance across user groups, not only clicks or watch time. Privacy, consent, data retention, and the ability to reset or correct a profile are core design concerns.

## 14. Recommending Songs by Embedding

Imagine representing each song by a vector built from listener behavior. If two songs are frequently played by overlapping listeners, their item vectors may become close. A listener profile can be formed from songs they played or liked, perhaps a weighted average:

`pᵤ = normalize(Σᵢ wᵤᵢ qᵢ)`,

where `qᵢ` is a song vector and `wᵤᵢ` gives more weight to stronger or more recent feedback. Candidate songs can be ranked by `pᵤ · qⱼ`, excluding songs already heard when appropriate. For a production system, learned user embeddings or a sequential model may outperform a simple average.

Behavior signals should be interpreted carefully. A full listen may suggest enjoyment, while a skip may suggest dislike, but context matters: a user may skip an intro, replay a song for someone else, or listen in a shared account. Use explicit likes and dislikes when available, and calibrate behavioral weights against product goals.

Content embeddings offer a complementary route. Audio encoders can represent sound, while text encoders represent artist descriptions, lyrics (where licensed), tags, or editorial summaries. Projecting these signals into a shared space can help with cold-start songs and natural-language discovery (“upbeat instrumental jazz for studying”). Content and interaction vectors can be concatenated or combined with a learned model, then evaluated for both relevance and novelty.

## 15. Training a Song Embedding Model

A practical training workflow is:

1. **Define the event and target.** Decide whether the goal is next-song prediction, playlist continuation, personalized ranking, or similar-song retrieval. Define plays, skips, saves, and exposure consistently.
2. **Build interaction examples.** Create positive user–song pairs and suitable comparison items. Filter bots and invalid events, handle repeated plays, and record timestamps and exposure where possible.
3. **Choose a baseline.** Start with popularity, item co-occurrence, or matrix factorization. A simple baseline reveals data and evaluation problems before adding neural complexity.
4. **Train embeddings.** Use explicit-rating regression, implicit matrix factorization, BPR, or a two-tower model. A two-tower setup maps user/context features and song features into a shared space; dot product supports fast candidate retrieval.
5. **Add metadata and sequence context.** Use audio or text features for new items, and sequential models if order and session intent matter. Keep feature availability time-correct to avoid leakage.
6. **Evaluate chronologically.** Train on earlier events and test on later ones. Report ranking metrics at the intended list length and segment results by new/returning users, new/popular songs, and relevant language or region.
7. **Inspect recommendations.** Check nearest neighbors and generated playlists manually. Measure catalog coverage, diversity, novelty, popularity concentration, and harmful or unwanted content exposure.
8. **Deploy with safeguards.** Use approximate nearest-neighbor retrieval for candidate generation, a reranker for context, and constraints for availability, explicit content, and user settings. Monitor drift and provide controls to tune or reset recommendations.

Training data should be split by user and time with care. If the goal is recommendations for existing users, historical user interactions may be available at test time; if evaluating cold-start users, keep those users unseen during training. These are different tasks and should not be mixed into one headline metric. Logged data also reflects what the old recommender exposed, so counterfactual evaluation or randomized exploration may be needed to estimate the impact of a new policy.

## Summary

Tokenization maps strings to vocabulary IDs, and the chosen tokenizer determines sequence length and how text is segmented. Token embeddings provide learned starting vectors; Transformer layers contextualize them. Text embeddings compress passages into vectors for similarity and retrieval, while Word2Vec learns static word geometry from co-occurrence. Recommendation systems use user and item embeddings to rank likely preferences, with implicit-feedback uncertainty, exposure bias, cold start, and feedback loops requiring careful treatment. In every case, an embedding is useful because of the objective and data that shaped it; vector proximity should be validated against the task.

### Further reading

- Hugging Face, [The tokenization pipeline](https://huggingface.co/docs/tokenizers/main/guides/pipeline).
- Mikolov et al., [“Efficient Estimation of Word Representations in Vector Space” (2013)](https://arxiv.org/abs/1301.3781).
- Rendle et al., [“BPR: Bayesian Personalized Ranking from Implicit Feedback” (2009)](https://proceedings.mlr.press/r7/rendle09a.html).
- Reimers and Gurevych, [“Sentence-BERT: Sentence Embeddings using Siamese BERT-Networks” (2019)](https://arxiv.org/abs/1908.10084).
- Khattab and Zaharia, [“ColBERT: Efficient and Effective Passage Search via Contextualized Late Interaction over BERT” (2020)](https://arxiv.org/abs/2004.12832).

