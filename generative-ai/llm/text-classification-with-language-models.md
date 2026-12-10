# Text Classification with Pretrained Language Models

> A practical guide to assigning labels to text, from TF–IDF baselines to encoder fine-tuning, embeddings, zero-shot inference, and generative LLMs.

## Contents

1. [The Task: Classifying Movie Reviews](#1-the-task-classifying-movie-reviews)
2. [Text Classification with Representation Models](#2-text-classification-with-representation-models)
3. [Choosing a Model](#3-choosing-a-model)
4. [Using a Task-Specific Model](#4-using-a-task-specific-model)
5. [Classification with Embeddings](#5-classification-with-embeddings)
6. [Supervised Classification](#6-supervised-classification)
7. [What If We Have No Labels?](#7-what-if-we-have-no-labels)
8. [Text Classification with Generative Models](#8-text-classification-with-generative-models)
9. [Using a Text-to-Text Transformer](#9-using-a-text-to-text-transformer)
10. [Using ChatGPT for Classification](#10-using-chatgpt-for-classification)
11. [Summary](#11-summary)

---

## 1. The Task: Classifying Movie Reviews

Text classification maps an input text to one or more labels. For a movie-review sentiment task, the input might be “A moving story with wonderful performances” and the labels might be `positive` and `negative`. A model estimates a score or probability for each allowed label; a decision rule converts scores into the output used by an application.

For single-label classification with `K` mutually exclusive classes, a model produces logits `z ∈ ℝᴷ` and often probabilities:

`p(y=k | x) = exp(zₖ) / Σⱼ exp(zⱼ)`.

The predicted class is often `argmaxₖ p(y=k | x)`. For multi-label tasks, labels are not mutually exclusive—one review could be both `funny` and `violent`—so a model usually produces one sigmoid probability per label and applies a threshold to each. The task definition determines the right output structure.

### A useful dataset contract

Before choosing a model, define:

- **Label meanings:** What counts as positive, negative, neutral, mixed, or unknown? Write examples and edge cases.
- **Unit of classification:** Whole review, sentence, aspect, or message? Long documents may need chunking or a hierarchical method.
- **Allowed outputs:** One class, several independent labels, a ranking, or an abstention option?
- **Target population:** Which language, domain, time period, and source will the model encounter?
- **Decision costs:** Is a false positive worse than a false negative? Should uncertain cases go to a human?

Sentiment is subjective. Sarcasm, mixed opinions, negation, spoilers, and changing slang make even human labels disagree. “The plot was not bad” and “The plot was bad” differ by one word; a star rating may not match the text’s expressed sentiment. The target label could be the author’s emotional tone, the reviewer’s rating, or a recommendation decision; these are different prediction tasks.

### Splits and leakage

Split data into training, validation, and test sets. The training set fits parameters; validation data selects hyperparameters and thresholds; the test set estimates final performance after choices are fixed. Keep near-duplicate reviews, repeated users, or reviews from the same film grouped appropriately. A random split can leak information when the deployed task predicts future reviews, so a time-based split may be more realistic. Do not select prompts or thresholds repeatedly against the test set.

## 2. Text Classification with Representation Models

Classical classifiers cannot consume raw strings directly, so a representation turns text into features. The classifier learns a decision function over those features. This separation is useful: representation and classifier can be changed independently, and inexpensive baselines make errors easier to understand.

### Bag-of-words and TF–IDF baselines

A bag-of-words (BoW) vector counts vocabulary terms and ignores order. TF–IDF reduces the weight of terms common across documents and emphasizes terms that distinguish a document. A simple model might combine word and character n-gram TF–IDF features with logistic regression or a linear support-vector machine. Character n-grams help with misspellings and morphology; word n-grams preserve short local phrases such as “not good.”

For binary logistic regression, a feature vector `x` maps to a score `s = wᵀx + b`; the positive-class probability is `σ(s) = 1/(1+e^(−s))`. Training minimizes a regularized log-loss. This model is fast, often strong on sentiment, and inspectable through feature weights. It still struggles with long-range composition, subtle context, unseen wording, and domain shifts. A TF–IDF model is not obsolete just because Transformers exist: it is a valuable benchmark and may be the right production choice for a narrow task.

### Representation models

Pretrained representation models learn contextual token or sequence representations from large text corpora. An encoder such as BERT reads context in both directions. A classification model pools a sequence representation—often a special classification token or a pooling operation—and maps it through a task-specific head to `K` logits. Fine-tuning updates some or all pretrained weights using labeled examples.

In supervised fine-tuning, the typical single-label objective is cross-entropy:

`L = −Σᵢ log pθ(yᵢ | xᵢ)`.

The pretrained representation already encodes useful linguistic patterns, so training can adapt it to a task with less data than training from scratch. Fine-tuning can still overfit small datasets, inherit pretraining biases, or fail on unfamiliar domains. Freezing the encoder and training only a small head, parameter-efficient adapters, or gradual unfreezing are possible alternatives when compute or labeled data is limited.

Encoder models are natural for classification because they compute a representation of the input and score labels directly. Decoder-only LLMs can also classify via prompting or fine-tuning, but their ability to generate text does not inherently make their class predictions more accurate or calibrated.

### Metrics and thresholds

Accuracy is the fraction of correct predictions; it can be misleading under class imbalance. Precision asks how many predicted positives are truly positive; recall asks how many actual positives were found. F1 is the harmonic mean of precision and recall. Macro-F1 averages per-class F1 equally, which gives rare classes more influence; micro-F1 aggregates counts and is often dominated by common classes. For multi-label problems, report per-label metrics and specify how thresholds were selected.

Use a confusion matrix to see which classes are confused. Probability calibration asks whether predictions made with confidence `0.8` are correct about 80% of the time; neural softmax probabilities may be overconfident. Thresholds should be chosen on validation data to reflect business costs, not defaulted to `0.5` or `argmax` without thought. For review sentiment, inspect errors by review length, rating, language, and genre, and compare the model label with the exact annotation definition.

