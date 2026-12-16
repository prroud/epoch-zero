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
