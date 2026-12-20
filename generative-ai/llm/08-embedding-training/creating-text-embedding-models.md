# Creating Text Embedding Models

> A practical and mathematical guide to learning sentence and document vectors: from contrastive learning and SBERT to supervised fine-tuning, careful evaluation, and unsupervised domain adaptation.

## Contents

1. [What Is an Embedding Model?](#1-what-is-an-embedding-model)
2. [Contrastive Learning](#2-contrastive-learning)
3. [SBERT: Siamese Sentence Encoders](#3-sbert-siamese-sentence-encoders)
4. [Creating an Embedding Model](#4-creating-an-embedding-model)
   - [Generating Contrastive Examples](#41-generating-contrastive-examples)
   - [Training the Model](#42-training-the-model)
   - [Loss Functions](#43-loss-functions)
   - [In-Depth Evaluation](#44-in-depth-evaluation)
5. [Fine-Tuning an Embedding Model](#5-fine-tuning-an-embedding-model)
   - [Supervised Fine-Tuning](#51-supervised-fine-tuning)
   - [Augmented SBERT](#52-augmented-sbert)
6. [Unsupervised Learning and Domain Adaptation](#6-unsupervised-learning-and-domain-adaptation)
   - [Transformer-Based Sequential Denoising Auto-Encoder](#61-transformer-based-sequential-denoising-auto-encoder-tsdae)
   - [Using TSDAE for Domain Adaptation](#62-using-tsdae-for-domain-adaptation)
7. [Summary](#7-summary)
8. [Further Reading](#8-further-reading)

---

## 1. What Is an Embedding Model?

An embedding model maps an input into a fixed-length vector. For text `x`, write the encoder as `fθ` and its output as `z = fθ(x) ∈ ℝᵈ`. A useful **text embedding model** places texts with similar task-relevant meaning near one another, so that a simple geometric comparison can support search, deduplication, clustering, recommendation, or classification.

The word “meaning” is task-dependent. A support-search system may treat “reset my password” and “I cannot sign in” as close. A legal retrieval system may need to distinguish clauses that differ by a single exception. An embedding is therefore not a universal representation of truth: it is a learned representation optimized for a training objective and data distribution.

### From transformer tokens to one vector

A transformer produces contextual token vectors `H = (h₁, …, hₙ)`, where `hᵢ ∈ ℝʰ`. A pooling operation converts them to one sentence vector. Common choices include:

- **CLS pooling:** use the contextual state of a designated classification token. It is effective when the encoder was trained to make that state useful for sentence-level tasks; it is not automatically a good sentence embedding for every pretrained model.
- **Mean pooling:** average the non-padding token states, often with the attention mask: `z = (Σᵢ mᵢhᵢ) / (Σᵢ mᵢ)`. This is simple and widely used.
- **Max pooling:** take the coordinate-wise maximum across valid token states; it emphasizes salient activations but can be sensitive to isolated features.
- **Learned pooling:** train an attention or projection layer to aggregate tokens. This adds flexibility and parameters.

The embedding may then be normalized: `ẑ = z / ||z||₂`. For unit vectors, cosine similarity is simply the dot product, `cos(ẑ₁,ẑ₂) = ẑ₁ᵀẑ₂`. Normalization is common for nearest-neighbor retrieval and contrastive training, but the model and index must agree about whether vectors are normalized and which similarity is used.

### Why not average ordinary language-model vectors?

Pretraining teaches a language model to predict or reconstruct tokens, not necessarily to place semantically equivalent full sentences close together. Raw `[CLS]` states or averages from a generic language model can have anisotropic geometry: many vectors occupy a narrow set of directions, and cosine similarity may not rank semantic pairs well. Sentence-level objectives teach the encoder and pooling layer which distinctions matter for the downstream use case.

**Intuition:** imagine a map whose coordinates are learned from examples. Positive pairs should be neighbors; unrelated or explicitly negative pairs should be farther away. Training shapes the map, while the embedding dimension and similarity function determine how it can be searched.

## 2. Contrastive Learning

Contrastive learning teaches a representation by comparing examples. A training record commonly contains an **anchor** and a **positive**: for example, a question and its correct answer, two paraphrases, or a sentence and a semantically equivalent rewrite. A **negative** is a candidate that should not be close for the task. Negatives may be annotated, mined, or supplied by other examples in a minibatch.

Let `zᵢ = fθ(aᵢ)` and `zᵢ⁺ = fθ(pᵢ)` be normalized anchor and positive embeddings, and let `sᵢⱼ = zᵢᵀzⱼ⁺ / τ` be their temperature-scaled cosine score. A common in-batch contrastive objective, InfoNCE, is

`Lᵢ = −log [ exp(sᵢᵢ) / Σⱼ₌₁ᴮ exp(sᵢⱼ) ]`,

where `B` is the batch size. The diagonal is the known positive; other batch items act as candidate negatives. Minimize the average loss across anchors. The temperature `τ > 0` controls how sharply the model focuses on the highest-scoring candidates: a smaller temperature makes the softmax distribution sharper and can strengthen hard-example gradients.

In plain language, the model is asked: **“Among these candidates, which one belongs with this anchor?”** It raises the positive score relative to competing scores. A symmetric variant also searches from positive back to anchor. The current Sentence Transformers implementation exposes `MultipleNegativesRankingLoss`, a commonly used InfoNCE/in-batch-negative objective for positive pairs ([loss overview](https://www.sbert.net/docs/sentence_transformer/loss_overview.html)).

### What makes negatives useful—or dangerous?

More informative negatives can teach finer distinctions. A **hard negative** is plausible but incorrect, such as a passage about a related product that does not answer the query. A random negative may be so unrelated that the model learns little from it. In-batch negatives are inexpensive because no extra annotation is needed.

However, a negative can secretly be relevant. Two answers in a batch may both answer the same question; treating one as the other's negative creates a **false negative** and pushes semantically compatible examples apart. Mitigations include deduplicating/grouping related examples within batches, using curated negatives, excluding known positives, and checking mined negatives before scaling training. Large batches increase the candidate pool but also increase the risk of false negatives.

### Contrastive learning versus classification

Pair classification predicts a label for a pair. Contrastive learning changes the geometry of the encoder's output space so that the vectors can be reused with a simple similarity operation. A classifier can be an appropriate end task; an embedding objective is attractive when the system must compare new items without retraining a classification head for every label.

## 3. SBERT: Siamese Sentence Encoders

**Sentence-BERT (SBERT)** adapts BERT-like encoders for sentence-level similarity using a siamese or triplet network structure ([Reimers & Gurevych, 2019](https://arxiv.org/abs/1908.10084)). “Siamese” means the two inputs pass through the same encoder with shared parameters. Given sentences `u` and `v`, it computes `fθ(u)` and `fθ(v)` independently, then compares their embeddings. Shared weights make the vector spaces compatible.

This differs from two common alternatives:

| Architecture | How it scores two texts | Strength | Trade-off |
|---|---|---|---|
| Cross-encoder | Concatenate both texts and jointly run a transformer | Rich token-level interaction; often strong reranking | Usually must recompute every pair; costly across a large corpus |
| Bi-encoder / SBERT | Encode each text separately, then compare vectors | Precompute corpus vectors; fast nearest-neighbor search | Compresses each input before seeing the other |
| Late-interaction encoder | Keep token-level vectors and compare them after separate encoding | More interaction than one-vector pooling | Larger index and more expensive scoring than a single vector |

For `N` corpus documents and one query, a bi-encoder can encode the corpus once and perform approximate nearest-neighbor lookup. A cross-encoder generally needs a model pass for each query-document candidate pair, so it is often used after a fast first-stage retriever to rerank a small candidate set.

SBERT-style models are not one fixed architecture or objective. They combine a transformer, a pooling strategy, and a training objective. The original paper explored siamese and triplet structures with classification, regression, and triplet losses. Modern sentence-embedding models often use contrastive ranking losses, carefully curated retrieval data, and larger-scale evaluation. Do not assume a generic BERT checkpoint becomes a strong SBERT model merely by adding mean pooling.

## 4. Creating an Embedding Model

Building a model is a data-and-evaluation problem as much as an optimizer problem. Define the intended use first: symmetric similarity, asymmetric query-to-document retrieval, clustering, or another task. Then collect examples whose labels express that use, select an objective that matches their structure, train a baseline, and evaluate on held-out examples that resemble deployment.

### 4.1 Generating Contrastive Examples

Training data should reflect the relationships the application needs to preserve. Useful pair formats include:

| Data format | Example | Typical training signal |
|---|---|---|
| Positive pairs | paraphrase A ↔ paraphrase B | Pull related vectors together; use in-batch negatives |
| Triplets | query, relevant passage, irrelevant passage | Rank positive above negative |
| Scored pairs | sentence A, sentence B, similarity in `[0, 1]` | Fit or rank continuous similarity judgments |
| Query and multiple candidates | query, positive, hard negative(s) | Train retrieval ranking with explicit candidates |

Positive examples can come from duplicate questions, query-click or query-answer logs (with bias checks), entailment pairs, human-written paraphrases, or domain-specific annotation. Synthetic paraphrases can expand a small dataset, but generated text is noisy: validate meaning preservation, remove duplicates, and keep an untouched human-labeled test set. Preserve the direction of a relationship when it matters. A query-to-answer pair is not necessarily interchangeable with answer-to-query, especially in asymmetric retrieval.

Construct **train, validation, and test splits before generating variants**. Split by source document, user, conversation, or canonical duplicate group when related items might otherwise leak across splits. Randomly splitting paraphrase rows can make the test set almost identical to training data and overstate generalization. Keep label definitions explicit, resolve ambiguous examples, and inspect class balance and near-duplicates.

Hard negatives are valuable when they expose the boundary between “related” and “relevant.” Mine them from a baseline retriever, then judge them: the top-ranked result may actually be another valid positive. Do not label every unannotated passage as irrelevant by default.

### 4.2 Training the Model

The following compact example illustrates the current Sentence Transformers `SentenceTransformerTrainer` workflow with anchor-positive pairs. It is a runnable-shaped template, not a claim that a handful of toy examples produces a useful model. Install compatible versions of `sentence-transformers`, `datasets`, and PyTorch first; use a larger, deduplicated dataset for real training.

```python
from datasets import Dataset
from sentence_transformers import SentenceTransformer, SentenceTransformerTrainer
from sentence_transformers import SentenceTransformerTrainingArguments
from sentence_transformers.losses import MultipleNegativesRankingLoss

train_dataset = Dataset.from_dict({
    "anchor": [
        "How can I reset my password?",
        "Where can I find my invoice?",
        "The package arrived later than expected.",
    ],
    "positive": [
        "I forgot my password and need to change it.",
        "Please show me the receipt for my order.",
        "My delivery was delayed.",
    ],
})

model = SentenceTransformer("sentence-transformers/all-MiniLM-L6-v2")
loss = MultipleNegativesRankingLoss(model)
args = SentenceTransformerTrainingArguments(
    output_dir="output/support-embeddings",
    num_train_epochs=1,
    per_device_train_batch_size=16,
    learning_rate=2e-5,
    warmup_ratio=0.1,
    # Add an evaluator and checkpointing for real experiments.
)
trainer = SentenceTransformerTrainer(
    model=model,
    args=args,
    train_dataset=train_dataset,
    loss=loss,
)
trainer.train()
model.save_pretrained("output/support-embeddings/final")
```

In real use, batches of only known positives are typically much larger than the toy batch above. With in-batch negatives, each row's positive is contrasted against other rows' positives; make sure batch construction does not place multiple valid answers in competition accidentally. Consider a validation evaluator, checkpoint selection, reproducible seeds, mixed precision where supported, and saving the tokenizer/model together. The official training guide documents `SentenceTransformerTrainer` and dataset/loss wiring ([training overview](https://www.sbert.net/docs/sentence_transformer/training_overview.html)).

### 4.3 Loss Functions

Select the loss from the annotation format instead of reshaping the labels to fit a fashionable objective. Sentence Transformers' current loss overview maps common input structures to candidate losses ([official loss overview](https://www.sbert.net/docs/sentence_transformer/loss_overview.html)).

#### Multiple Negatives Ranking Loss / InfoNCE

For `(anchor, positive)` pairs with no explicit numeric labels, use an in-batch ranking objective. Each positive competes against other examples in the batch. It is efficient when batches contain valid negatives and works naturally for paraphrase or query-positive training.

#### Triplet loss

For an explicit `(anchor, positive, negative)` triplet, a classical margin loss is

`L = max(0, m + d(a,p) − d(a,n))`,

where `d` is a distance (often Euclidean or cosine-derived) and `m > 0` is a margin. If the negative is already farther than the positive by at least `m`, the triplet contributes no loss. Triplet loss is intuitive but depends strongly on negative quality and mining; too many easy triplets quickly stop contributing.

#### Similarity regression and ranking

For pairs with human similarity scores, **CosineSimilarityLoss** compares predicted cosine similarity with the target score. **CoSENT** and **AnglE** are pairwise ranking-style alternatives supported by current Sentence Transformers; they can be useful when the ordering of pairs matters more than exact calibration. A score of 0.8 is not automatically a calibrated 80% probability—interpret and calibrate scores on the actual task.

#### Binary contrastive and classification losses

With positive/negative pair labels, contrastive losses can pull positives together and push negatives apart, often with a margin. If the goal is a fixed set of classes, a classification objective such as SoftmaxLoss may be more direct. For embedding retrieval, check that the resulting geometry—not only pair accuracy—works for nearest-neighbor ranking.

#### Efficiency and embedding-shape modifiers

Cached/GradCache variants can increase the effective contrastive batch size without retaining all encoder activations simultaneously, at the cost of more complex computation. Matryoshka-style objectives train useful prefixes of an embedding at multiple dimensions, enabling smaller vectors for lower storage or faster search. These techniques do not fix noisy labels or poor negatives; establish a sound baseline first.

### 4.4 In-Depth Evaluation

Evaluate the model as the application will use it. A low training loss only says that the optimizer can fit the training objective. It does not show that the model retrieves the right evidence, generalizes to new topics, or distinguishes near-duplicates correctly.

#### Retrieval metrics

For a query set `Q`, let `Rel(q)` be the relevant documents for query `q` and `TopK(q)` its first `k` returned items.

- **Recall@k:** fraction of relevant documents found among the first `k`. For each query, `|Rel(q) ∩ TopK(q)| / |Rel(q)|`; average over queries. Good for measuring coverage.
- **Precision@k:** fraction of the first `k` results judged relevant. Good when the result list is short and irrelevant items are costly.
- **MRR@k:** average reciprocal rank of the first relevant result, `1 / rank`; emphasizes finding one useful result early.
- **nDCG@k:** discounted cumulative gain normalized by the ideal ranking. It supports graded relevance and rewards placing highly relevant items near the top.

Report corpus size, relevance-judgment coverage, query distribution, and confidence intervals or per-segment results where feasible. Incomplete judgments can make a correct but unjudged result look wrong. Evaluate the final index configuration too: quantization, filtering, chunking, and approximate-neighbor settings can alter ranking.

#### Similarity and transfer evaluation

For semantic textual similarity, compare model scores with human similarity ratings using Spearman rank correlation (ranking agreement) and optionally Pearson correlation (linear agreement). For classification from embeddings, fit a simple linear probe on training vectors and evaluate on held-out examples. For clustering, use task-appropriate clustering measures and human inspection. A model can perform well on one benchmark and poorly on a domain-specific task, so include representative in-domain queries and hard cases.

#### Practical evaluation checklist

1. Compare against a pretrained baseline and a lexical baseline such as BM25.
2. Keep the test split untouched during model, prompt, threshold, and hyperparameter selection.
3. Inspect false positives and false negatives, grouped by language, length, topic, and query type.
4. Test for data leakage, duplicates, train-test overlap, and user/source memorization.
5. Measure latency, memory, vector size, and index recall in addition to ranking quality.
6. Version the encoder, tokenizer, normalization convention, and index together. A changed encoder means old corpus vectors must be recomputed.

## 5. Fine-Tuning an Embedding Model

Fine-tuning starts from a pretrained encoder and adapts it to a target task or domain. It is usually much cheaper than training a transformer from scratch, and it can improve retrieval when the base model's training data does not represent the target vocabulary or relevance criteria. The gains depend on the quality and coverage of the fine-tuning examples; a narrow or biased set can make the model worse outside that slice.

Before tuning, establish a reproducible baseline: freeze the model checkpoint, embedding method, normalization, corpus, and evaluation split. Then change one meaningful factor at a time—training pairs, negative strategy, loss, or model size—and compare on the same held-out queries. Small learning rates, a limited number of epochs, validation-based checkpoint selection, and early stopping reduce overfitting risk.

### 5.1 Supervised Fine-Tuning

Supervised fine-tuning uses human or trustworthy behavioral labels to teach the model which pairs are relevant. The supervision may be direct similarity ratings, duplicate labels, query-to-passage relevance judgments, entailment, or triplets. The best encoding and objective depend on the product's task:

- For **symmetric similarity**, either sentence can play either role; train with paraphrases or judged similarity pairs.
- For **asymmetric retrieval**, preserve query and document roles. Use query/document-specific encoders or prompts when the chosen model expects them; do not casually swap the pair direction.
- For **graded relevance**, retain grades if ranking quality matters. Converting every judgment into a binary label discards useful ordering information.
- For **domain transfer**, include examples from the target domain while retaining enough general examples to avoid catastrophic forgetting.

An effective supervised workflow is:

1. Define relevance and annotation guidelines, including how to label ambiguous or partially relevant items.
2. Sample representative queries and candidates; include hard negatives and examples from likely failure modes.
3. Split by query/source/entity before generating synthetic variants or mined examples.
4. Choose loss and batch sampling to match the available labels.
5. Train a baseline-sized model and evaluate retrieval metrics, latency, and embedding behavior.
6. Review errors with domain experts, improve the data, then repeat.

For retrieval, `MultipleNegativesRankingLoss` can use positive query-document pairs and other documents in the batch as negatives. It is important that these “negatives” are not alternative valid answers. If each query has multiple known positives, use a loss/sampler that supports them or ensure the data and batches avoid pushing known positives apart. Where many examples are ambiguous, a cross-encoder or human judgments can help verify mined negatives before they are fed to a bi-encoder.

Training data should be deduplicated and monitored for shortcuts. For example, a model may learn that all documents from one source are relevant, or associate a label with formatting artifacts. Evaluate by source, language, time period, and topic; compare against BM25 and the original embedding model. If the task requires both general semantic similarity and specialized retrieval, multi-dataset training can balance objectives, but dataset sampling and loss scales then become additional design decisions.

### 5.2 Augmented SBERT

**Augmented SBERT** (often abbreviated A-SBERT) addresses a common constraint: a cross-encoder can judge text pairs well but is expensive to apply to every pair, while a bi-encoder is fast but may have limited task-specific supervision. The general strategy is to use the stronger pairwise model to create extra training signal and distill that signal into a fast sentence encoder. The original work studies data augmentation and cross-encoder-to-bi-encoder transfer ([Thakur et al., 2021](https://arxiv.org/abs/2010.08240)).

```text
small labeled set ──→ train cross-encoder teacher ──→ score candidate pairs
                                                     │
unlabeled corpus ──→ sample/useful hard pairs ──────┘
                          ↓
             combine trusted labels + teacher labels
                          ↓
                train bi-encoder student
```

The teacher sees both texts jointly and can model token-level interactions. It assigns a class, relevance score, or ranking preference to candidate pairs. These **silver labels** augment the more reliable human labels; the bi-encoder is trained to reproduce useful pair judgments while producing independently computable embeddings.

#### Candidate generation and teacher scoring

Do not score arbitrary Cartesian products of a large corpus: the number of pairs grows quadratically. Generate plausible candidates using lexical retrieval, a baseline embedding model, known related items, or targeted paraphrase generation. Ensure the candidate pool includes hard distinctions and likely positives. Apply the teacher to a manageable subset, and treat its output as noisy rather than as ground truth.

When teacher outputs are probabilities or continuous scores, a student can learn with a regression/ranking objective. If they are binary decisions, a classification or contrastive objective may fit. Keep a clean human-labeled validation/test set so that teacher mistakes are not rewarded merely because the student copied them.

#### Benefits and limitations

- **Benefit:** inexpensive unlabeled text can provide additional pairwise training signals after candidate generation.
- **Benefit:** teacher scores can preserve graded distinctions that binary labels would lose.
- **Limitation:** the student inherits teacher blind spots and systematic bias.
- **Limitation:** candidate generation determines what the teacher ever gets to judge.
- **Limitation:** synthetic or teacher-labeled examples can overwhelm high-quality human examples if mixed without care.

Use A-SBERT when a good cross-encoder or annotation process exists, enough candidate pairs can be generated, and serving cost makes a bi-encoder desirable. Track performance separately on human-labeled examples, and inspect teacher-student disagreement: it is often a productive source of new annotation.

## 6. Unsupervised Learning and Domain Adaptation

Unsupervised sentence-embedding methods learn from text without human relevance labels. “Unsupervised” does not mean “without assumptions”: the method creates a training signal from the input itself, often by corrupting it or producing two stochastic views. These objectives can help a pretrained encoder adapt to a target corpus, but they do not guarantee that the resulting vector geometry matches a search task. Evaluate with whatever labels, judgments, or downstream checks are available.

Unsupervised adaptation is especially useful when target-domain text is abundant but annotation is scarce—for example, scientific abstracts, support tickets, or internal documentation. It can teach domain terminology and style. It cannot infer an operational definition of relevance merely from co-occurrence, and adapting too heavily on a narrow corpus can hurt general-purpose behavior.

### 6.1 Transformer-Based Sequential Denoising Auto-Encoder (TSDAE)

A denoising auto-encoder learns to recover an original example from a corrupted version. TSDAE applies this idea to transformer sentence embeddings ([Wang et al., 2021](https://arxiv.org/abs/2104.06979)). A noise function `g` deletes or otherwise perturbs tokens in sentence `x`; an encoder maps the damaged sentence to a fixed-size vector `z = fθ(g(x))`; a decoder conditions on that vector and predicts the original token sequence.

```text
original sentence x ──→ corrupt tokens g(x) ──→ encoder ──→ bottleneck z
                                                               │
                                                               ↓
                                                  decoder predicts original x
```

The objective is a reconstruction negative log-likelihood:

`L_TSDAE(θ, φ) = − Σₜ log pφ(xₜ | x₍<t₎, z)`, where `z = fθ(g(x))`.

Here `φ` denotes decoder parameters, and the decoder predicts each original token given earlier target tokens and the sentence-level vector. The central constraint is that the decoder must reconstruct the sentence through the embedding bottleneck. This can encourage the encoder to store sentence-level information in `z`. During deployment as an embedding model, the decoder is normally discarded; the encoder and pooling remain.

**Intuition:** imagine hiding some words and asking a model to restore the complete sentence from the damaged text. To succeed, it needs to encode useful information about the sentence in a compact representation. The reconstruction target is generated automatically from raw text, so no pairwise labels are required.

#### Why the sequential decoder matters

The decoder predicts a sequence token by token, using previously generated tokens and the embedding bottleneck. This differs from a simple masked-token objective where each hidden word is predicted from surrounding context independently. The single-vector bottleneck forces the encoder to preserve information that helps recover the whole input, though exact reconstruction pressure can also emphasize surface details rather than the semantic distinctions a downstream search system values.

#### Noise, decoder, and limitations

The corruption policy matters. Random token deletion is a common choice; too little noise makes reconstruction trivial, while too much can make the original unrecoverable. Decoder capacity and encoder-decoder parameter tying affect both training cost and what the model can learn. Use a held-out corpus to monitor reconstruction and, more importantly, an evaluation set aligned with the embedding use case.

The Sentence Transformers library exposes `DenoisingAutoEncoderLoss` and a denoising auto-encoder dataset utility; its current documentation describes damaged/original input pairs and decoder requirements ([loss reference](https://www.sbert.net/docs/package_reference/sentence_transformer/losses.html), [dataset reference](https://www.sbert.net/docs/package_reference/sentence_transformer/datasets.html)). Library APIs and compatible transformer architectures evolve, so check the installed-version documentation before building a training script. A conceptual data record is simply `(damaged_sentence, original_sentence)`.

TSDAE is one unsupervised option, not the only one. **Unsupervised SimCSE** sends the same sentence through an encoder twice with different dropout masks; the two stochastic embeddings form a positive pair, while other sentences act as negatives. This is a contrastive objective rather than a reconstruction objective ([SimCSE paper](https://arxiv.org/abs/2104.08821)). The choice is instructive: TSDAE asks the embedding to preserve information needed to reconstruct text; SimCSE asks two views of the same text to agree while remaining distinguishable from other examples.

### 6.2 Using TSDAE for Domain Adaptation

Domain adaptation with TSDAE uses unlabeled target-domain text as reconstruction material. A practical sequence is:

1. **Start from a suitable pretrained encoder.** Prefer a model with reasonable multilingual/domain coverage and compatible tokenizer/architecture.
2. **Prepare the target corpus.** Remove empty, corrupted, duplicated, or sensitive text; define document/sentence boundaries and avoid leaking evaluation material into adaptation data.
3. **Adapt with a denoising objective.** Corrupt in-domain sentences, encode the noisy inputs, and train the decoder to reconstruct the originals.
4. **Discard the decoder for embedding use.** Encode the target corpus and queries with the adapted encoder using a consistent pooling and normalization convention.
5. **Evaluate retrieval or similarity.** Compare adapted and original checkpoints on held-out, domain-specific judgments and a general-domain regression set if general capability matters.
6. **Optionally apply supervised contrastive fine-tuning.** If a smaller labeled relevance set exists, use it after unsupervised adaptation to align the embedding space with the exact task.

The procedure can be viewed as a curriculum: first expose the encoder to the domain's vocabulary and style without labels, then teach the task's positive/negative boundaries with supervised data. Adaptation is worthwhile only if it improves held-out task metrics enough to offset training, maintenance, and re-embedding costs.

#### Practical cautions

- **Unlabeled corpus quality:** repeated boilerplate, template text, or noisy OCR can dominate the training signal.
- **Domain versus task:** learning to reconstruct medical prose does not automatically make a model retrieve the clinically relevant passage.
- **Forgetting:** continue evaluating general-language behavior if users can ask out-of-domain queries.
- **Leakage:** do not adapt on evaluation answers or benchmark examples when measuring generalization.
- **Index lifecycle:** a changed encoder changes vector coordinates. Recompute every corpus vector and rebuild or revalidate the nearest-neighbor index.
- **Privacy and governance:** internal corpora can contain personal or confidential data; apply access controls and retention rules before training.

## 7. Summary

- An embedding model maps each text to a fixed-size vector; pooling and normalization are part of the model's behavior, not incidental details.
- Contrastive learning makes positive pairs score above negatives. In-batch negatives are efficient, but false negatives and duplicate examples can damage the signal.
- SBERT-style shared bi-encoders enable precomputed vectors and fast retrieval; cross-encoders are often more accurate per pair but expensive at corpus scale.
- Build data and evaluation around the target task. Use held-out queries, meaningful relevance judgments, hard cases, and leakage-aware splits.
- Match the objective to the data: in-batch ranking for positive pairs, triplet/contrastive losses for explicit negatives, and ranking or regression objectives for scored pairs.
- Supervised fine-tuning aligns a model to task-specific relevance. Augmented SBERT uses a cross-encoder teacher to generate additional pair labels for a bi-encoder student.
- TSDAE learns from unlabeled text by reconstructing original sequences from corrupted inputs through an embedding bottleneck. It can support domain adaptation, but reconstruction alone does not prove retrieval quality.
- Save and version the full embedding pipeline. After changing the encoder or preprocessing, regenerate embeddings and validate the index before serving results.

## 8. Further Reading

- Reimers & Gurevych, [Sentence-BERT: Sentence Embeddings using Siamese BERT-Networks](https://arxiv.org/abs/1908.10084), 2019.
- Thakur et al., [Augmented SBERT: Data Augmentation Method for Improving Bi-Encoders for Pairwise Sentence Scoring Tasks](https://aclanthology.org/2021.naacl-main.28/), 2021.
- Wang et al., [TSDAE: Using Transformer-based Sequential Denoising Auto-Encoder for Unsupervised Sentence Embedding Learning](https://aclanthology.org/2021.findings-emnlp.59/), 2021.
- Gao, Yao & Chen, [SimCSE: Simple Contrastive Learning of Sentence Embeddings](https://aclanthology.org/2021.emnlp-main.552/), 2021.
- [Sentence Transformers training overview](https://www.sbert.net/docs/sentence_transformer/training_overview.html), loss overview, and package references.
