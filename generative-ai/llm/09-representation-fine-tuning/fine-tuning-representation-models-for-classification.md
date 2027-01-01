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

The classifier head is task-specific and may be randomly initialized, so it must be trained. This compact end-to-end example uses SST-2; it tokenizes examples, dynamically pads batches, and reports validation accuracy:

~~~python
import evaluate
import numpy as np
from datasets import load_dataset
from transformers import (
    AutoModelForSequenceClassification,
    AutoTokenizer,
    DataCollatorWithPadding,
    Trainer,
    TrainingArguments,
)

checkpoint = "google-bert/bert-base-uncased"
tokenizer = AutoTokenizer.from_pretrained(checkpoint)
raw = load_dataset("glue", "sst2")

def tokenize(batch):
    return tokenizer(batch["sentence"], truncation=True, max_length=128)

tokenized = raw.map(
    tokenize, batched=True, remove_columns=["sentence", "idx"]
)
model = AutoModelForSequenceClassification.from_pretrained(
    checkpoint, num_labels=2
)
accuracy = evaluate.load("accuracy")

def compute_metrics(prediction):
    logits, labels = prediction
    return accuracy.compute(
        predictions=np.argmax(logits, axis=-1), references=labels
    )

args = TrainingArguments(
    output_dir="output/sst2-bert",
    learning_rate=2e-5,
    per_device_train_batch_size=16,
    per_device_eval_batch_size=32,
    num_train_epochs=3,
    weight_decay=0.01,
    eval_strategy="epoch",
    save_strategy="epoch",
    load_best_model_at_end=True,
    report_to="none",
)
trainer = Trainer(
    model=model,
    args=args,
    train_dataset=tokenized["train"],
    eval_dataset=tokenized["validation"],
    processing_class=tokenizer,
    data_collator=DataCollatorWithPadding(tokenizer),
    compute_metrics=compute_metrics,
)
trainer.train()
trainer.evaluate(tokenized["validation"])
~~~

Tokenize with truncation and a deliberate maximum length; dynamic padding avoids padding every example to the longest possible sequence. The official Transformers task guides document this model and trainer flow ([text classification](https://huggingface.co/docs/transformers/tasks/sequence_classification)).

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

Here is a compact example that simulates four examples per class. It uses only the training split for support examples and keeps validation data separate:

~~~python
from datasets import load_dataset
from setfit import SetFitModel, Trainer, TrainingArguments, sample_dataset

dataset = load_dataset("glue", "sst2")
few_shot_train = sample_dataset(
    dataset["train"], label_column="label", num_samples=4, seed=42
)
model = SetFitModel.from_pretrained(
    "sentence-transformers/all-MiniLM-L6-v2",
    labels=["negative", "positive"],
)
args = TrainingArguments(
    batch_size=16,
    num_epochs=(1, 16),
    eval_strategy="epoch",
    save_strategy="epoch",
    load_best_model_at_end=True,
)
trainer = Trainer(
    model=model,
    args=args,
    train_dataset=few_shot_train,
    eval_dataset=dataset["validation"],
    metric="accuracy",
    column_mapping={"sentence": "text", "label": "label"},
)
trainer.train()
trainer.evaluate(dataset["validation"])
~~~

The current SetFit API uses SetFitModel, Trainer, TrainingArguments, and sample_dataset; the project quickstart demonstrates training and prediction ([SetFit quickstart](https://huggingface.co/docs/setfit/quickstart)). In the current API, num_epochs can specify separate epoch counts for embedding and head phases; check the installed SetFit version when adapting the example.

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

## 4. Continued Pretraining with Masked Language Modeling

Fine-tuning uses task labels to train a decision function. **Continued pretraining** instead resumes a model's original self-supervised objective on additional, usually domain-specific, unlabeled text. For BERT-style encoders, that objective is masked language modeling (MLM): mask selected input tokens and predict their original identities from the surrounding context.

Let `x = (x₁, …, xₙ)` be a token sequence and `M` the selected mask positions. The MLM loss is

`L_MLM = − Σᵢ∈M log pθ(xᵢ | x\M)`,

where `x\M` denotes the corrupted sequence presented to the model. Gradients update the encoder to better model the text distribution. The task head used for MLM predicts vocabulary tokens; it is not the eventual sentiment or entity-label head.

### Why continue pretraining?

A general model may not have seen enough of a specialized vocabulary, writing style, or language variety. Continued pretraining exposes it to unlabeled in-domain text before supervised fine-tuning. Two common variants are:

- **Domain-adaptive pretraining (DAPT):** continue on a broad domain corpus, such as biomedical papers or legal documents.
- **Task-adaptive pretraining (TAPT):** continue on the unlabeled text associated with the target task, such as a collection of support messages.

This process may improve token/context representations that downstream labels can use. It does not teach a class boundary or guarantee better task performance. After continued pretraining, fine-tune and evaluate on labeled examples as usual, comparing with the original checkpoint.

### Classic and current masking practice

The original BERT recipe selected about 15% of input tokens for prediction. Among selected positions, the classic 80/10/10 policy replaced 80% with `[MASK]`, 10% with a random token, and left 10% unchanged while still predicting the original token. This reduces excessive dependence on a mask symbol that is absent during ordinary fine-tuning. Modern implementations commonly use **dynamic masking**, resampling corrupted positions when batches are formed, rather than storing one permanently masked copy of every example.

### A small continued-pretraining template

The following example assumes a local UTF-8 `domain.txt` file with one document or passage per line. Prepare a clean corpus, split by source/document before training, and adjust sequence length and batch size to available memory. It uses the original checkpoint tokenizer; changing the vocabulary requires resizing and training the model's token embedding table and is a substantially larger undertaking.

```python
from datasets import load_dataset
from transformers import (
    AutoModelForMaskedLM,
    AutoTokenizer,
    DataCollatorForLanguageModeling,
    Trainer,
    TrainingArguments,
)

checkpoint = "google-bert/bert-base-uncased"
tokenizer = AutoTokenizer.from_pretrained(checkpoint)
model = AutoModelForMaskedLM.from_pretrained(checkpoint)

raw = load_dataset("text", data_files={"train": "domain.txt"})["train"]
raw = raw.filter(lambda row: bool(row["text"].strip()))
splits = raw.train_test_split(test_size=0.05, seed=42)

def tokenize(batch):
    return tokenizer(
        batch["text"], truncation=True, max_length=128,
        return_special_tokens_mask=True,
    )

tokenized = splits.map(
    tokenize, batched=True, remove_columns=splits["train"].column_names
)
collator = DataCollatorForLanguageModeling(
    tokenizer=tokenizer, mlm=True, mlm_probability=0.15
)
args = TrainingArguments(
    output_dir="output/domain-adapted-bert",
    num_train_epochs=1,
    per_device_train_batch_size=16,
    per_device_eval_batch_size=16,
    learning_rate=5e-5,
    weight_decay=0.01,
    eval_strategy="epoch",
    save_strategy="epoch",
    report_to="none",
)
trainer = Trainer(
    model=model,
    args=args,
    train_dataset=tokenized["train"],
    eval_dataset=tokenized["test"],
    data_collator=collator,
    processing_class=tokenizer,
)
trainer.train()
trainer.save_model("output/domain-adapted-bert/final")
tokenizer.save_pretrained("output/domain-adapted-bert/final")
```

The collator creates masked inputs and labels dynamically; non-selected positions are ignored by the MLM loss. Hugging Face documents the `DataCollatorForLanguageModeling` options and trainer flow in its [data collator reference](https://huggingface.co/docs/transformers/en/main_classes/data_collator) and [training guide](https://huggingface.co/docs/transformers/main/training).

### Risks and evaluation

- **Catastrophic forgetting:** too much in-domain training can degrade general capabilities. Keep a general evaluation set if the model serves mixed-domain inputs.
- **Corpus leakage:** avoid using benchmark/test documents in continued pretraining when claiming held-out generalization.
- **Tokenizer mismatch:** new terms are split into existing subwords; replacing the tokenizer changes IDs and requires careful embedding initialization and training.
- **Objective mismatch:** lower MLM validation loss does not guarantee better classification. Evaluate downstream task metrics after supervised fine-tuning.
- **Data governance:** remove secrets and handle personal or restricted text according to applicable policies before training.

Compare at least the original checkpoint, the continued-pretrained model before task tuning, and the continued-pretrained model after task tuning. This separates gains from domain exposure and gains from label supervision.

## 5. Named-Entity Recognition

Named-entity recognition identifies spans of text and assigns each a type, such as person, organization, location, product, or date. Unlike sequence classification, NER predicts labels at token positions. It is often formulated as token classification: the encoder creates contextual states `h₁, …, hₙ`, and a classifier predicts a label distribution for each token.

The common **BIO/IOB2** scheme marks each token as `B-TYPE` (beginning an entity of that type), `I-TYPE` (inside an entity), or `O` (outside any entity). For example:

| Word | Label |
|---|---|
| Ada | `B-PER` |
| Lovelace | `I-PER` |
| visited | `O` |
| London | `B-LOC` |

BIO distinguishes adjacent entities of the same type because a new entity must begin with `B-`. Other schemes include BIOES/BILOU, which explicitly label single-token and final tokens. Choose one scheme, document it, and use the same conversion when training, decoding, and scoring.

### 5.1 Preparing Data for NER

NER annotation is usually word-aligned: each input sentence is a list of words and each word has one label. A subword tokenizer may split one word into several pieces, and it inserts special tokens such as `[CLS]` and `[SEP]`. The token sequence and label sequence must therefore be aligned before computing loss.

Two common subword strategies are:

1. **First-subword supervision:** assign the word's label to its first subword and use the ignore value (usually `-100`) for the remaining pieces and special tokens. This prevents a long split word from receiving excess weight.
2. **Propagate labels to all pieces:** copy the label to all pieces, usually converting a split `B-X` word's subsequent pieces to `I-X`. This gives all subwords direct supervision, but changes the weighting and decoding details.

Neither strategy is universally best; be consistent with your evaluation and inference pipeline. Fast tokenizers expose `word_ids()` to map each token back to the original word. Hugging Face's current [token classification guide](https://huggingface.co/docs/transformers/tasks/token_classification) demonstrates this alignment and the `-100` ignore convention.

```python
def align_labels_with_tokens(word_labels, word_ids):
    aligned = []
    previous_word_id = None
    for word_id in word_ids:
        if word_id is None:
            aligned.append(-100)  # special tokens do not contribute to loss
        elif word_id != previous_word_id:
            aligned.append(word_labels[word_id])  # first piece of a word
        else:
            aligned.append(-100)  # ignore continuation pieces
        previous_word_id = word_id
    return aligned
```

The key is that `word_labels` are indexed by original word IDs, while transformer inputs and output logits are indexed by subword positions. Padding positions also need to be ignored by the loss; a token-classification data collator handles batch padding consistently.

#### Data quality checks

- Confirm that each sentence has the same number of word labels as input words.
- Check that entity spans have valid BIO transitions; an `I-ORG` after `O` may be a labeling error or need normalization to `B-ORG`.
- Inspect rare entity types, punctuation, casing, abbreviations, and domain-specific spans.
- Define whether nested or overlapping entities are allowed. A single flat BIO sequence cannot represent arbitrary overlaps.
- Split by document/source and remove duplicates before training to avoid leakage.
- Decide how to handle long sentences. Truncation can cut an entity; use overlapping windows or document-level chunking with boundary-aware labels when necessary.

### 5.2 Fine-Tuning for NER

For flat NER, a token-classification head predicts a label at every input-token position. A standard objective is token-level cross-entropy over non-ignored positions:

`L = − Σᵢ Σₜ 1[yᵢₜ ≠ −100] log pθ(yᵢₜ | xᵢ) / Σᵢ Σₜ 1[yᵢₜ ≠ −100]`.

This treats token predictions independently given the encoder states. BIO constraints can be applied during decoding or via structured sequence models; the basic head itself may output an invalid sequence such as `I-PER` without a preceding person entity.

#### Hugging Face fine-tuning template

The example uses the `wnut_17` dataset, which contains word-level tokens and NER tags. It assumes compatible recent versions of `transformers`, `datasets`, `evaluate`, and `seqeval` are installed.

```python
import evaluate
import numpy as np
from datasets import load_dataset
from transformers import (
    AutoModelForTokenClassification,
    AutoTokenizer,
    DataCollatorForTokenClassification,
    Trainer,
    TrainingArguments,
)

raw = load_dataset("wnut_17")
checkpoint = "distilbert/distilbert-base-uncased"
tokenizer = AutoTokenizer.from_pretrained(checkpoint, use_fast=True)
label_names = raw["train"].features["ner_tags"].feature.names
label2id = {label: i for i, label in enumerate(label_names)}
id2label = {i: label for label, i in label2id.items()}

def tokenize_and_align(batch):
    encoded = tokenizer(
        batch["tokens"], is_split_into_words=True, truncation=True, max_length=128
    )
    aligned = []
    for row, word_labels in enumerate(batch["ner_tags"]):
        aligned.append(align_labels_with_tokens(word_labels, encoded.word_ids(row)))
    encoded["labels"] = aligned
    return encoded

tokenized = raw.map(
    tokenize_and_align,
    batched=True,
    remove_columns=raw["train"].column_names,
)
model = AutoModelForTokenClassification.from_pretrained(
    checkpoint,
    num_labels=len(label_names),
    id2label=id2label,
    label2id=label2id,
)
data_collator = DataCollatorForTokenClassification(tokenizer=tokenizer)
seqeval = evaluate.load("seqeval")

def compute_metrics(eval_pred):
    logits, labels = eval_pred
    if isinstance(logits, tuple):
        logits = logits[0]
    predictions = np.argmax(logits, axis=-1)
    true_predictions = [
        [label_names[p] for p, label in zip(pred, gold) if label != -100]
        for pred, gold in zip(predictions, labels)
    ]
    true_labels = [
        [label_names[label] for label in gold if label != -100]
        for gold in labels
    ]
    result = seqeval.compute(
        predictions=true_predictions, references=true_labels
    )
    return {
        "precision": result["overall_precision"],
        "recall": result["overall_recall"],
        "f1": result["overall_f1"],
        "accuracy": result["overall_accuracy"],
    }

args = TrainingArguments(
    output_dir="output/wnut-ner",
    learning_rate=2e-5,
    per_device_train_batch_size=16,
    per_device_eval_batch_size=16,
    num_train_epochs=3,
    weight_decay=0.01,
    eval_strategy="epoch",
    save_strategy="epoch",
    load_best_model_at_end=True,
    metric_for_best_model="f1",
    report_to="none",
)
trainer = Trainer(
    model=model,
    args=args,
    train_dataset=tokenized["train"],
    eval_dataset=tokenized["validation"],
    processing_class=tokenizer,
    data_collator=data_collator,
    compute_metrics=compute_metrics,
)
trainer.train()
trainer.evaluate(tokenized["test"])
```

The code scores entity spans with `seqeval`, not only token accuracy. The latter can appear high because `O` often dominates. Report entity-level precision, recall, and F1, and inspect per-type results. For an imbalanced task, macro or per-entity-type F1 may be more revealing than one aggregate number.

#### Classic structured decoding and newer alternatives

- **Token classifier + BIO decoding:** simple, fast, and widely used. A rule-based decoder can repair invalid BIO transitions.
- **Conditional Random Field (CRF):** models dependencies between adjacent labels and finds a high-scoring valid sequence. This adds structured decoding but increases implementation complexity and may not help every dataset.
- **Span-based models:** predict start/end boundaries and an entity type for each candidate span. They can represent nested/overlapping entities more naturally, at higher candidate/scoring cost.
- **Parameter-efficient tuning:** LoRA or adapters can reduce the number of updated encoder weights when adapting large encoders or maintaining several task variants. The token classifier and label alignment still need task-specific training.
- **Active learning:** send uncertain or diverse examples for annotation, then retrain. This can be more efficient than labeling random sentences, but uncertainty alone may over-sample outliers; include coverage and expert review.

The right choice depends on label format, entity structure, data volume, latency, and deployment constraints. If the task requires nested spans, do not force the annotations into flat BIO without explicitly deciding which layer of entities to retain.

## 6. Summary

- Supervised fine-tuning adds a task head and can update the full pretrained encoder. Cross-entropy trains class scores; choose the output/loss to match single-label, multi-label, ordinal, or sequence-labeling structure.
- Freezing layers creates a useful linear-probe baseline and can lower training cost, but limits domain adaptation. Compare head-only, partial, and full tuning on validation data.
- Few-shot results are sensitive to the support examples. Repeat support-set sampling and compare SetFit, frozen-feature classifiers, full fine-tuning, and PEFT under the same label budget.
- SetFit first adapts sentence embeddings contrastively using pairs derived from labels, then trains a classifier head. It is efficient, but generated pairs are not independent labels.
- Continued MLM pretraining adapts representations to unlabeled domain text; it does not directly train a class boundary. MLM loss and downstream classification quality are different measurements.
- NER is token classification with word-to-subword alignment. Ignore special and non-supervised subword positions, and evaluate entity spans with precision, recall, and F1.
- Keep held-out data clean, version label maps and tokenizers, and inspect errors by class/entity type and data source.

## 7. Further Reading

- Devlin et al., [BERT: Pre-training of Deep Bidirectional Transformers for Language Understanding](https://arxiv.org/abs/1810.04805), 2018.
- Tunstall et al., [Efficient Few-Shot Learning Without Prompts](https://arxiv.org/abs/2209.11055), 2022.
- Hugging Face, [Sequence classification](https://huggingface.co/docs/transformers/tasks/sequence_classification), [token classification](https://huggingface.co/docs/transformers/tasks/token_classification), and [SetFit quickstart](https://huggingface.co/docs/setfit/quickstart).
- Gururangan et al., [Don't Stop Pretraining: Adapt Language Models to Domains and Tasks](https://arxiv.org/abs/2004.10964), 2020.
