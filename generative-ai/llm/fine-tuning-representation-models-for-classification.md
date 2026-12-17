# Fine-Tuning Representation Models for Classification

> A practical guide to adapting pretrained encoders for classification, from full fine-tuning and frozen layers to few-shot SetFit, continued masked-language-model pretraining, and named-entity recognition.

## Contents

1. [Why Fine-Tune a Representation Model?](#1-why-fine-tune-a-representation-model)
2. [Supervised Classification](#2-supervised-classification)
   - [Fine-Tuning a Pretrained BERT Model](#21-fine-tuning-a-pretrained-bert-model)
   - [Freezing Layers](#22-freezing-layers)
3. [Few-Shot Classification](#3-few-shot-classification)
   - [SetFit: Efficient Fine-Tuning with Few Examples](#31-setfit-efficient-fine-tuning-with-few-examples)
   - [Fine-Tuning for Few-Shot Classification](#32-fine-tuning-for-few-shot-classification)
4. [Continued Pretraining with Masked Language Modeling](#4-continued-pretraining-with-masked-language-modeling)
5. [Named-Entity Recognition](#5-named-entity-recognition)
   - [Preparing Data for NER](#51-preparing-data-for-ner)
   - [Fine-Tuning for NER](#52-fine-tuning-for-ner)
6. [Summary](#6-summary)
7. [Further Reading](#7-further-reading)

---

## 1. Why Fine-Tune a Representation Model?

A pretrained representation model converts text into contextual vectors. Fine-tuning adjusts some or all of its parameters for a labeled task such as sentiment classification, topic labeling, intent detection, or named-entity recognition (NER). The model starts with broad language patterns learned during pretraining; task labels then teach it which distinctions matter for the specific application.

For a single-label classifier with `K` classes, an encoder produces a representation `h = fθ(x)`, and a task head maps it to logits `z = Wh + b`. A softmax turns logits into class probabilities:

`p(y=k | x) = exp(zₖ) / Σⱼ₌₁ᴷ exp(zⱼ)`.

Training usually minimizes cross-entropy:

`L = −(1/N) Σᵢ log p(yᵢ | xᵢ)`.

The head learns a decision boundary in representation space. When the encoder is also trainable, that space can move so examples from the same class become easier to separate. In a multi-label task, labels are not mutually exclusive; a sigmoid and one binary loss per label are more appropriate than softmax.

**Intuition:** pretraining gives the model a useful starting map of language. Fine-tuning draws task-specific borders on that map and, if allowed, reshapes the map around the labeled examples. The more parameters move, the more adaptation is possible—and the more data and regularization are needed to prevent overfitting or forgetting.

Fine-tuning does not automatically make a model reliable. Dataset leakage, label ambiguity, class imbalance, domain shift, and evaluation mismatch can all create misleading scores. Establish a simple baseline, split data before augmentation, and evaluate on representative held-out examples.

## 2. Supervised Classification

Supervised classification learns from text-label pairs `(xᵢ, yᵢ)`. For a task with labels `0 … K−1`, the model emits one score per class. During training, the correct class is encouraged to receive the largest score. At inference, a decision rule—often `argmax`, but sometimes a calibrated threshold—converts scores to labels.

Before training, decide whether the problem is **single-label** (exactly one class per example), **multi-label** (zero or more labels), **ordinal** (labels have an order), or **hierarchical**. The output layer, loss, sampling, and metrics depend on this choice. Accuracy can hide failure on rare classes, so report per-class precision, recall, and F1, and use macro-F1 or balanced accuracy when appropriate.

### 2.1 Fine-Tuning a Pretrained BERT Model

An encoder such as BERT reads all input tokens bidirectionally and creates contextual token states. For sequence classification, a pooled representation—often the `[CLS]` state or a model-specific pooled output—is sent to a classification head. The head is typically initialized for the number of target labels, while the pretrained encoder weights provide the starting point.

With **full fine-tuning**, gradients update both the encoder and the classification head. This can adapt the representation to task-specific vocabulary and boundaries. It is often effective when there is enough representative labeled data and compute, but it can overfit small datasets, require substantial memory, and modify general-purpose behavior. Use a smaller learning rate for pretrained layers than for a newly initialized head when the training setup supports parameter groups.

A modern Hugging Face workflow uses `AutoModelForSequenceClassification` and `Trainer`:

```python
from transformers import AutoModelForSequenceClassification, AutoTokenizer

checkpoint = "google-bert/bert-base-uncased"
tokenizer = AutoTokenizer.from_pretrained(checkpoint)
model = AutoModelForSequenceClassification.from_pretrained(
    checkpoint,
    num_labels=2,
    id2label={0: "negative", 1: "positive"},
    label2id={"negative": 0, "positive": 1},
)
```

The classifier head is task-specific and may be randomly initialized, so it must be trained. Tokenize with truncation and a deliberate maximum length; use dynamic padding in batches where practical. The official Transformers task guides demonstrate the full dataset, training, and evaluation flow ([text classification](https://huggingface.co/docs/transformers/tasks/sequence_classification)).

#### Training choices that matter

- **Learning rate:** fine-tuning rates are usually much smaller than pretraining rates. Too high a rate can erase useful pretrained features; too low a rate may leave the model under-adapted.
- **Batch size and epochs:** larger batches can stabilize gradients but need more memory. On small datasets, one or a few epochs may suffice; inspect validation metrics and stop when they worsen.
- **Weight decay and dropout:** regularize the model, but tune them against held-out data rather than assuming defaults are optimal.
- **Class imbalance:** use stratified splits, class-aware sampling or loss weights when justified; evaluate per class and check probability calibration.
- **Random seeds:** small-data results can vary substantially. Repeat runs or use repeated stratified splits and report variation.
- **Thresholds:** for binary or multi-label outputs, choose thresholds on validation data according to the cost of false positives and false negatives. Do not select thresholds on the test set.

For reproducible model selection, keep train, validation, and test roles separate. Validation informs hyperparameters and checkpoint choice; the test set is used for a final estimate only.

### 2.2 Freezing Layers

Freezing means setting selected parameters to non-trainable so their values remain fixed. A **linear probe** freezes the encoder and trains only the classification head. This measures how separable the task already is in the pretrained representation. Partial fine-tuning unfreezes only the top transformer blocks; full fine-tuning updates all layers.

```python
# Illustrative BERT-style layer access; names vary by architecture.
for parameter in model.bert.embeddings.parameters():
    parameter.requires_grad = False
for layer in model.bert.encoder.layer[:-2]:
    for parameter in layer.parameters():
        parameter.requires_grad = False
```

Freezing can reduce optimizer state and gradient memory, lower training cost, and make small-data optimization less volatile. It also limits adaptation: if a domain uses unfamiliar terms or requires a new distinction, a frozen representation may not contain the right features. Verify the module path for the exact model architecture; `model.bert` is not a universal interface.

#### A practical freezing schedule

1. Train a head-only linear probe as a fast baseline.
2. If the score plateaus, unfreeze the last few transformer blocks and continue with a low learning rate.
3. Compare against full fine-tuning when data and compute allow.
4. Select based on validation quality, latency, memory, and stability across seeds—not training accuracy alone.

Layer-wise learning-rate decay is a related approach: early layers receive smaller updates than later layers. Progressive unfreezing starts with a frozen encoder, then gradually enables more layers. Parameter-efficient methods such as adapters and LoRA insert/train a small number of extra weights while most pretrained parameters remain fixed. They can reduce trainable parameter count and simplify storage of task-specific updates, but still need evaluation against full fine-tuning; “parameter-efficient” does not guarantee equal accuracy or lower end-to-end inference cost.

## 3. Few-Shot Classification

Few-shot learning adapts a model from a small labeled support set, often only a handful of examples per class. This setting is challenging because the learned decision boundary depends heavily on which examples were sampled. A useful evaluation simulates the intended data budget: repeatedly sample the same number per class from training data, train, and evaluate on a separate validation/test set. Never sample demonstrations from the test split.

Few-shot options include a frozen encoder plus a simple classifier, ordinary fine-tuning with strong regularization, SetFit, prompt-based methods, and parameter-efficient tuning. Compare methods under the same label budget, backbone, split, and compute assumptions. More examples per class usually help, but performance gains vary with class overlap, label quality, and whether the pretrained representation already separates the classes.

### 3.1 SetFit: Efficient Fine-Tuning with Few Examples

SetFit combines a pretrained Sentence Transformer body with a classification head and trains them in two phases ([SetFit paper](https://arxiv.org/abs/2209.11055)). First, it creates positive and negative sentence pairs from the labeled examples and contrastively fine-tunes the embedding body. It then encodes the labeled texts and fits a classifier (often logistic regression) on those vectors.

If examples `xᵢ` and `xⱼ` share a class, their embeddings are treated as a positive pair; examples from different classes can be negatives. A contrastive objective encourages the body to organize vectors by class. The classifier head then learns a boundary in the adapted space.

```text
few labeled examples
       ├── generate same-class / different-class pairs
       │          ↓
       │   contrastively tune sentence encoder
       │          ↓
       └── encode examples → train classification head → predict labels
```

This pair generation makes each labeled example participate in multiple comparisons, which is why SetFit can be useful with limited data. It does not create independent new ground truth: all pairs derive from the same small examples, so ambiguity or label mistakes are multiplied across the pair set. A label that contains multiple subtopics can also produce misleading “same class” positives.

The current SetFit API uses `SetFitModel`, `Trainer`, `TrainingArguments`, and `sample_dataset`; the project quickstart demonstrates training and prediction ([SetFit quickstart](https://huggingface.co/docs/setfit/quickstart)).

### 3.2 Fine-Tuning for Few-Shot Classification

SetFit is not the only few-shot strategy. **Head-only tuning** keeps the encoder fixed and fits a linear head; it is fast and often a strong baseline. **Full fine-tuning** adapts the whole encoder but can memorize tiny support sets. **Parameter-efficient fine-tuning (PEFT)** trains adapters, LoRA matrices, or prompt parameters, reducing the number of updated weights. **In-context or prompt-based learning** uses examples in a model input rather than updating weights; it can be convenient for generative models, but consumes context and may be sensitive to wording and example order.

Use a controlled few-shot protocol:

1. Hold out test examples before selecting support examples.
2. Sample `k` examples per class from training data; preserve a representative validation set.
3. Repeat with multiple support-set seeds and report mean and spread.
4. Compare a frozen-encoder head, SetFit, full fine-tuning, and a prompt baseline if relevant.
5. Track macro-F1 and per-class recall, particularly for rare or safety-critical labels.
6. Recheck calibration and robustness when support examples change.

For extremely small data, label definitions and annotation quality can matter more than extra optimizer steps. Add examples that clarify class boundaries rather than collecting many near-duplicates. If a task has new classes at runtime, embedding-based classifiers may be easier to extend than a fixed softmax head, but this depends on class descriptions and the quality of the embedding space.
