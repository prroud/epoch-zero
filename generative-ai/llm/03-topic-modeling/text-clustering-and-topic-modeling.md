# Text Clustering and Topic Modeling

> A practical guide to finding structure in an unlabeled text collection, from document embeddings and density-based clusters to interpretable BERTopic topics and LLM-generated labels.

## Contents

1. [Why Cluster Text?](#1-why-cluster-text)
2. [A Common Pipeline for Text Clustering](#2-a-common-pipeline-for-text-clustering)
3. [Embedding Documents](#3-embedding-documents)
4. [Reducing the Dimensionality of Embeddings](#4-reducing-the-dimensionality-of-embeddings)
5. [Clustering Reduced Embeddings](#5-clustering-reduced-embeddings)
6. [Inspecting the Clusters](#6-inspecting-the-clusters)
7. [From Text Clustering to Topic Modeling](#7-from-text-clustering-to-topic-modeling)
8. [BERTopic: A Modular Topic Modeling Framework](#8-bertopic-a-modular-topic-modeling-framework)
9. [Adding a Special Representation Block](#9-adding-a-special-representation-block)
10. [The Text Generation Block](#10-the-text-generation-block)
11. [Summary](#11-summary)

---

## 1. Why Cluster Text?

Text clustering groups documents that are similar without requiring a labeled class for each document. It can help explore a collection of support tickets, scientific abstracts, survey answers, news articles, or product feedback. The goal is to discover useful structure—recurring themes, duplicate groups, emerging issues—not to prove that the discovered groups are objectively real categories.

Clustering and classification answer different questions. A classifier learns to assign a predefined label, usually from labeled examples. Clustering discovers groupings from the available representation and algorithm. The meaning of a cluster must be inferred by inspecting its documents and describing what they have in common.

**Intuition.** First turn each document into a point in a space where meaningful semantic neighbors are close. Then group points by their geometry. Finally, look back at the original text to understand what each group represents. Each step can introduce error: a poor embedding obscures similarity, a reducer distorts neighborhoods, a clusterer merges or splits groups, and a label generator can describe them incorrectly.

Text clustering is often an exploratory tool. If the task requires a stable taxonomy, define the categories with domain experts and evaluate a classifier. If you need recurring themes from unlabeled data, topic modeling can provide an interpretable summary, but human review remains part of the process.

## 2. A Common Pipeline for Text Clustering

A practical semantic clustering workflow is:

1. **Prepare documents:** define the unit (sentence, review, ticket, or whole document), remove exact duplicates, handle empty items, and preserve useful metadata.
2. **Embed documents:** use a pretrained sentence/document encoder to map each text to a dense vector.
3. **Reduce dimensions:** optionally project high-dimensional vectors into a lower-dimensional space that is easier to cluster.
4. **Cluster:** group vectors using a method suited to the expected cluster geometry and noise.
5. **Inspect and describe:** examine representative and boundary documents, cluster sizes, distinctive terms, and outliers.
6. **Iterate and validate:** adjust text unit, embedding model, reducer, and cluster settings; compare stability across seeds or samples.

The stages are modular, but not independent in effect. The embedding model defines what “similar” means; the reducer can change neighborhood structure; the clusterer imposes assumptions; and the text representation depends on the words retained by preprocessing. Tune the pipeline against the analysis question, not only against a pleasing two-dimensional plot.

### A first geometric view

Let document `dᵢ` be mapped to vector `eᵢ ∈ ℝᵖ`. A similarity measure such as cosine similarity is

`cos(eᵢ,eⱼ) = (eᵢ · eⱼ) / (||eᵢ||₂ ||eⱼ||₂)`.

When vectors are normalized to unit length, dot product and cosine similarity give the same ranking. A clustering algorithm then assigns labels `zᵢ` based on distances, neighborhoods, or density. These labels are arbitrary identifiers: cluster `2` is not inherently “more positive” or more important than cluster `1`.

## 3. Embedding Documents

An embedding model maps a variable-length document to a fixed-size vector. Contextual sentence encoders are useful because they can place paraphrases near one another even when they share few words. For example, “the package arrived late” and “delivery was delayed” may be closer in embedding space than a lexical count model would make them.

The embedding objective determines which similarities the geometry preserves. A model trained for semantic search may prioritize query–passage relevance; one trained for sentence similarity may prioritize paraphrase; a general-purpose encoder may not represent a specialist domain or a low-resource language well. Validate with known similar and dissimilar pairs from the target collection.

### Choosing the unit and model

The input unit matters as much as the checkpoint. A long report may contain multiple themes, but a single vector compresses them together. Split it into paragraphs or chunks when local themes matter, and preserve document IDs so cluster assignments can be related back to the source. Very short texts lack context; adding neighboring messages or metadata may help, provided those additions are available in the real use case.

Before encoding, remove empty text and exact duplicates where appropriate, but avoid stripping meaningful negation, product codes, names, or domain terms. Embedding all documents can be the most expensive stage; batch encoding and caching vectors make experimentation easier. Normalize vectors if the downstream distance convention expects cosine-like geometry.

Embeddings are not explanations. They do not reveal which words caused two documents to be close, and cosine similarity is not a probability that the documents have the same meaning. Keep original texts for interpretation and auditing.

## 4. Reducing the Dimensionality of Embeddings

Sentence embeddings often have hundreds of dimensions. Distance and density estimation become harder as dimension grows: points can become similarly distant, and irrelevant directions can obscure local neighborhoods. Dimensionality reduction maps vectors from `ℝᵖ` to a smaller space `ℝᵏ`, where `k < p`, before clustering.

### PCA

Principal Component Analysis (PCA) is a linear projection that finds orthogonal directions of high variance. It is relatively fast and reproducible, and can be a useful baseline. High variance is not necessarily semantic variance: PCA may preserve major style or source differences rather than the topic distinctions of interest.

### UMAP

Uniform Manifold Approximation and Projection (UMAP) constructs a graph of local neighbors in the original space and optimizes a low-dimensional representation intended to preserve much of that neighborhood structure. It is widely used before density clustering and for visualization. [McInnes, Healy, and Melville (2018)](https://arxiv.org/abs/1802.03426) introduce UMAP.

Important UMAP settings include:

- `n_neighbors`: how broad a neighborhood to use; smaller values emphasize local structure, while larger values consider broader neighborhoods.
- `n_components`: output dimensions. A low number helps plots; clustering is often performed in more than two dimensions.
- `min_dist`: how tightly points can be packed in the output space; it affects the visual compactness of groups.
- `metric`: the distance used in the original embedding space, commonly cosine for normalized text embeddings.
- `random_state`: controls stochastic variation for reproducibility.

UMAP is not a neutral visualization of all pairwise distances. Nearby points often remain meaningful neighbors, but distances between far-apart groups and apparent island sizes can be distorted. Do not infer topic importance or separation solely from a two-dimensional plot. If you cluster after UMAP, record the reducer settings and test whether the findings persist under nearby settings or another reducer.

### How many dimensions?

Two dimensions are convenient for plotting but may discard structure needed for clustering. BERTopic-style workflows often reduce to several dimensions (for example, 5–15) for clustering and separately create a 2D projection for visualization. The right value depends on dataset size, embedding quality, and cluster structure. Compare with PCA or clustering directly in the original normalized embedding space.

## 5. Clustering Reduced Embeddings

The clusterer encodes assumptions about the shape and density of groups. It is not a generic truth detector.

| Algorithm | Main assumption / behavior | Useful when | Common limitation |
| --- | --- | --- | --- |
| K-means | Choose `K` centroids; assign each point to its nearest centroid | You need a fixed number of balanced-ish groups and fast assignments | Requires `K`; favors roughly spherical groups; no natural noise label |
| Agglomerative clustering | Repeatedly merge clusters according to a linkage rule | You want a hierarchy or can define a distance cut | Results depend on linkage and cut; can be costly at large `n` |
| DBSCAN | Find dense regions using neighborhood radius and minimum points | Clusters have similar density and noise should be left unassigned | One radius can be difficult when densities vary |
| HDBSCAN | Build a hierarchy across density levels and select persistent clusters | Density and cluster sizes vary; outliers should be possible | Sensitive to representation and density settings; can label many items as noise |

HDBSCAN is a common choice for semantic embeddings because it can find clusters of different shapes and leave uncertain points unassigned. `min_cluster_size` sets a lower bound on the size of a group; `min_samples` controls how conservative density estimates are. Larger `min_samples` often yields more noise and more conservative clusters. Many implementations label noise as `-1`. The fraction assigned `-1` is an important result to report, not a bug to hide. See the [HDBSCAN parameter guide](https://hdbscan.readthedocs.io/en/latest/parameter_selection.html).

### Why cluster after a reducer?

Density-based algorithms rely on meaningful neighborhoods and distances. Reducing dimensions can remove noise dimensions and make local density easier to estimate. But the reducer can also create or erase apparent structure. It is possible for points that are separated in the original space to become close after projection, or vice versa. A useful experiment compares cluster assignments and representative documents across a small, principled set of reducer and clusterer settings.

### Evaluate without pretending labels exist

If no ground-truth labels exist, internal scores such as silhouette or Davies–Bouldin can compare geometry, but they do not prove semantic usefulness. Silhouette favors compact, well-separated groups and can penalize useful irregular clusters. For topic discovery, add human judgments: are the top terms coherent, do representative documents match the proposed theme, are important themes split or merged, and are outliers genuinely ambiguous? Stability across seeds and resampled documents is also useful evidence.

## 6. Inspecting the Clusters

For each cluster, inspect its size, distinctive terms, central or representative documents, and borderline examples. A few keywords can conceal multiple themes; a generated label can make a weak cluster sound coherent. Always read original texts.

Useful diagnostics include:

- **Size distribution:** are there a few huge clusters and many tiny ones? Is that plausible for the domain?
- **Noise/outlier rate:** which documents receive `-1`, and do they share a pattern such as language, length, or domain shift?
- **Representative documents:** choose examples near the cluster center or highest membership, and also inspect boundary examples.
- **Distinctive terms:** compare terms within a cluster with their prevalence across all clusters, not just raw frequency.
- **Stability:** do major themes reappear with a different seed or modest parameter change?
- **Coverage:** are important source groups, languages, or time periods missing or overrepresented?

When metadata is available, profile clusters by time, source, product, or language after clustering. Such summaries can reveal meaningful trends or data artifacts. Avoid using metadata to define clusters unless the task specifically intends a supervised or guided analysis.

## 7. From Text Clustering to Topic Modeling

Clustering returns document group IDs; topic modeling adds a human-readable representation of what those groups discuss. In a simple cluster-derived topic model, each topic is a group plus a ranked set of representative words and example documents.

This differs from classical Latent Dirichlet Allocation (LDA). LDA is a probabilistic generative model: each topic is a distribution over words, and each document is modeled as a mixture of topics. This can represent a document with multiple topic proportions. A hard clustering pipeline often assigns each document to one topic (or noise) and describes that topic afterward. These approaches answer related but not identical questions; short documents and very large vocabularies may challenge count-based LDA, while embedding-based methods can miss lexical precision or produce unstable clusters.

### Class-based TF–IDF

Suppose cluster `c` contains a set of documents. Concatenate their token counts into one class-level document. Let `nₜ,꜀` be the count of term `t` in class `c`, `N꜀ = Σₜ nₜ,꜀` its total token count, `fₜ` the total frequency of `t` across all classes, and `A` the average number of tokens per class. A simplified c-TF-IDF weight is:

`cTFIDF(t,c) = (nₜ,꜀ / N꜀) · log(1 + A / fₜ)`.

The normalized class term frequency rewards words common in the cluster; the class-based inverse-frequency factor downweights words common across clusters. The result highlights terms that distinguish a cluster from the others. It is a lexical summary, not a probability that the cluster is a coherent topic. The BERTopic paper introduces this class-based TF–IDF approach: [Grootendorst (2022)](https://arxiv.org/abs/2203.05794).

## 8. BERTopic: A Modular Topic Modeling Framework

BERTopic combines contextual document embeddings, dimensionality reduction, clustering, and class-based TF–IDF topic representation. The default pipeline documented by BERTopic uses a sentence-transformer embedding model, UMAP, HDBSCAN, and c-TF-IDF, but each step can be replaced. The method is described in the [BERTopic paper](https://arxiv.org/abs/2203.05794) and [algorithm documentation](https://maartengr.github.io/BERTopic/dev/algorithm/algorithm.html).

The conceptual flow is:

```text
documents
   ↓ sentence/document encoder
dense embeddings
   ↓ UMAP or another reducer
lower-dimensional vectors
   ↓ HDBSCAN or another clusterer
topic IDs (+ possible outliers)
   ↓ class-level bag of words + c-TF-IDF
ranked topic terms and representative documents
```

### A compact, explicit configuration

The example below demonstrates the modular API. It assumes `docs` is a list of non-empty strings. Install `bertopic`, `sentence-transformers`, `umap-learn`, and `hdbscan`; the embedding checkpoint downloads on first use. A small illustrative collection may produce weak clusters—real topic discovery needs enough diverse documents.

```python
from bertopic import BERTopic
from sentence_transformers import SentenceTransformer
from umap import UMAP
from hdbscan import HDBSCAN
from sklearn.feature_extraction.text import CountVectorizer

embedding_model = SentenceTransformer("sentence-transformers/all-MiniLM-L6-v2")
umap_model = UMAP(
    n_neighbors=15,
    n_components=5,
    min_dist=0.0,
    metric="cosine",
    random_state=42,
)
hdbscan_model = HDBSCAN(
    min_cluster_size=15,
    min_samples=5,
    metric="euclidean",
    cluster_selection_method="eom",
    prediction_data=True,
)
vectorizer_model = CountVectorizer(
    stop_words="english",
    ngram_range=(1, 2),
    min_df=2,
)

topic_model = BERTopic(
    embedding_model=embedding_model,
    umap_model=umap_model,
    hdbscan_model=hdbscan_model,
    vectorizer_model=vectorizer_model,
    calculate_probabilities=False,
    verbose=True,
)
topics, probabilities = topic_model.fit_transform(docs)
```

`topics` contains a topic ID for each document; `-1` typically denotes an outlier. Because `calculate_probabilities=False`, `probabilities` may be `None`. BERTopic can estimate topic memberships in other configurations, but they should not be read as calibrated semantic probabilities without validation.

### Inspect topic summaries

```python
topic_info = topic_model.get_topic_info()
display(topic_info.head(10))

topic_id = topic_info.loc[topic_info["Topic"] != -1, "Topic"].iloc[0]
print(topic_model.get_topic(topic_id))
display(topic_model.get_document_info(docs).head())
```

The top words provide an initial label; document-level information lets an analyst verify it. Use representative documents to write a concise description, note ambiguity, and decide whether topics should be merged, split, or retained as noise. BERTopic supports topic reduction, hierarchical topics, dynamic topics over time, guided or semi-supervised topics, and other variations; these change the analysis question and should be configured deliberately.

## 9. Adding a Special Representation Block

BERTopic is designed as a set of interchangeable “building blocks.” You can replace the embedding model, reducer, clusterer, vectorizer, or topic representation independently. This is useful for domain-specific language and for testing whether a result depends on one component.

Examples of substitutions include:

- **Embeddings:** multilingual or domain-specific sentence encoders, or precomputed embeddings.
- **Reduction:** PCA for a fast linear baseline, UMAP for neighborhood-oriented reduction, or no reduction for smaller datasets.
- **Clustering:** K-means when a fixed number of groups is required; HDBSCAN when variable density and outliers matter.
- **Vectorization:** custom stop words, domain-specific tokenization, n-grams, or phrase handling.
- **Representation:** c-TF-IDF, KeyBERT-inspired terms, maximal marginal relevance (MMR), or an LLM-generated label.

For example, a KeyBERT-inspired representation model can refine the keywords using document embeddings and candidate phrases:

```python
from bertopic.representation import KeyBERTInspired

representation_model = KeyBERTInspired()
topic_model = BERTopic(
    embedding_model=embedding_model,
    umap_model=umap_model,
    hdbscan_model=hdbscan_model,
    vectorizer_model=vectorizer_model,
    representation_model=representation_model,
)
topics, probabilities = topic_model.fit_transform(docs)
```

An alternative representation generally changes the words or label shown for a topic; it does not necessarily change which documents were clustered. Keep this distinction clear when interpreting an improved-looking topic label. A label can become more readable while the underlying cluster remains noisy or incoherent. BERTopic documents its [representation models](https://maartengr.github.io/BERTopic/getting_started/representation/representation.html).

## 10. The Text Generation Block

An instruction-following language model can turn c-TF-IDF keywords and representative documents into a short topic name or description. In this design, clustering still discovers groups; the generative model only writes a human-readable representation for each group. This is often much cheaper than asking an LLM to inspect every document, because it can work from a small set of representative examples per topic.

### A generation prompt

A useful prompt asks for a concise, evidence-based label and provides both keywords and example documents. It should warn the model not to invent detail unsupported by the examples, and set a strict output format. For example:

```text
You are labeling a cluster of documents.
Use only the keywords and representative documents below.
Return a short topic label (2–6 words) and one-sentence description.
If the examples do not share a clear theme, return "mixed or unclear".

Keywords: [KEYWORDS]
Representative documents:
[DOCUMENTS]

Output:
Label: ...
Description: ...
```

BERTopic provides a `TextGeneration` representation wrapper that can be supplied with a Transformers text-generation pipeline and a prompt. The pattern below follows its [LLM representation documentation](https://maartengr.github.io/BERTopic/getting_started/representation/llm.html):

```python
from transformers import pipeline
from bertopic.representation import TextGeneration

generator = pipeline(
    "text2text-generation",
    model="google/flan-t5-small",
)
prompt = """Use only the keywords and examples to create a short topic label.
Keywords: [KEYWORDS]
Examples: [DOCUMENTS]
Return only the label. If unclear, say mixed or unclear."""
representation_model = TextGeneration(generator, prompt=prompt)

topic_model = BERTopic(
    embedding_model=embedding_model,
    umap_model=umap_model,
    hdbscan_model=hdbscan_model,
    vectorizer_model=vectorizer_model,
    representation_model=representation_model,
)
topics, probabilities = topic_model.fit_transform(docs)
```

The generator adds another model, dependency, and possible source of error. Labels can hallucinate, overstate certainty, or expose private text if a hosted API receives examples. Use representative documents that are appropriate to share, review generated labels, and retain keywords and source examples so labels can be audited. Do not treat generated names as ground-truth categories.

### LLMs can also assist analysis

LLMs may help merge near-duplicate topics, draft summaries, or suggest a broader taxonomy. These are analyst-assistance steps: preserve original topic IDs and document assignments, log merge decisions, and confirm changes against the texts. A model-generated hierarchy is a hypothesis, not a discovered fact.

## 11. Summary

Text clustering starts with a representation, not an algorithm. Embeddings define semantic proximity; dimensionality reduction can make local structure easier to cluster but may distort geometry; clustering assumptions determine group shape and whether outliers are allowed. Topic modeling adds interpretable descriptions to document groups. BERTopic combines embeddings, UMAP, HDBSCAN, and class-based TF–IDF in a modular pipeline, and optional representation blocks can refine keywords or generate names.

Inspect original documents, cluster sizes, noise, distinctive terms, and stability across settings. Use human judgments alongside internal geometric metrics. Treat UMAP plots as exploratory, c-TF-IDF terms as evidence rather than truth, and LLM-generated labels as editable summaries. The final result should help a person understand a corpus, with uncertainty and edge cases visible.

### Further reading

- Grootendorst, [“BERTopic: Neural topic modeling with a class-based TF-IDF procedure” (2022)](https://arxiv.org/abs/2203.05794).
- McInnes, Healy, and Melville, [“UMAP: Uniform Manifold Approximation and Projection for Dimension Reduction” (2018)](https://arxiv.org/abs/1802.03426).
- BERTopic, [Algorithm documentation](https://maartengr.github.io/BERTopic/dev/algorithm/algorithm.html).
- BERTopic, [Parameter tuning](https://maartengr.github.io/BERTopic/dev/getting_started/parameter%20tuning/parametertuning.html).
- BERTopic, [Representation models](https://maartengr.github.io/BERTopic/getting_started/representation/representation.html).
- BERTopic, [LLM and generative-AI representations](https://maartengr.github.io/BERTopic/getting_started/representation/llm.html).
- HDBSCAN, [Parameter selection guide](https://hdbscan.readthedocs.io/en/latest/parameter_selection.html).
