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

