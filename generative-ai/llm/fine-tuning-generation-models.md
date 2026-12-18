# Fine-Tuning Generation Models

> A practical guide to adapting autoregressive language models, from supervised instruction tuning and QLoRA to evaluation, reward modeling, and direct preference optimization.

## Contents

1. [The Three Training Steps](#1-the-three-training-steps)
2. [Supervised Fine-Tuning](#2-supervised-fine-tuning)
   - [Full Fine-Tuning](#21-full-fine-tuning)
   - [Parameter-Efficient Fine-Tuning](#22-parameter-efficient-fine-tuning)
3. [Instruction Tuning with QLoRA](#3-instruction-tuning-with-qlora)
   - [Templating Instruction Data](#31-templating-instruction-data)
   - [Model Quantization](#32-model-quantization)
   - [LoRA Configuration](#33-lora-configuration)
   - [Training Configuration and Training](#34-training-configuration-and-training)
   - [Saving and Merging Weights](#35-saving-and-merging-weights)
4. [Evaluating Generative Models](#4-evaluating-generative-models)
   - [Word-Level Metrics](#41-word-level-metrics)
   - [Benchmarks and Leaderboards](#42-benchmarks-and-leaderboards)
   - [Automated and Human Evaluation](#43-automated-and-human-evaluation)
5. [Preference Tuning and RLHF](#5-preference-tuning-and-rlhf)
6. [Automating Preference Evaluation with Reward Models](#6-automating-preference-evaluation-with-reward-models)
   - [Inputs, Outputs, and Training](#61-inputs-outputs-and-training)
   - [Training without a Reward Model](#62-training-without-a-reward-model)
7. [Preference Tuning with DPO](#7-preference-tuning-with-dpo)
8. [Summary](#8-summary)
9. [Further Reading](#9-further-reading)

---

## 1. The Three Training Steps

An autoregressive language model predicts the next token from its preceding context. A common development pipeline has three stages, although individual systems may omit or repeat stages.

| Stage | Typical data | Main objective |
|---|---|---|
| Pretraining | Large text corpora | Learn language and broad patterns by predicting tokens |
| Supervised fine-tuning (SFT) | Prompts paired with desired responses | Learn to follow instructions and produce task-appropriate responses |
| Preference tuning | Prompts with comparisons between responses | Increase the relative likelihood of preferred responses |

Pretraining is usually the most data-intensive stage. For tokens x₁, …, xₜ, the autoregressive likelihood factorizes as

P(x) = ∏ₜ P(xₜ | x₁, …, xₜ₋₁).

Training minimizes the negative log-likelihood of the observed tokens. This produces a general next-token predictor whose behavior reflects the training distribution. An instruction-tuned model then learns from examples of how a response should be structured for a prompt. Preference tuning uses judgments about alternative responses to shape behavior further.

**Intuition.** Pretraining builds broad linguistic and factual representations. SFT teaches the model to respond in the formats and styles demonstrated in examples. Preference tuning gives a comparative signal when several plausible responses differ in usefulness, accuracy, or adherence to the requested format.

The stages have different data requirements. A preference pair can be valuable even when neither response is an ideal demonstration. Conversely, high-quality demonstrations can improve instruction following without pairwise comparisons. The right sequence depends on the base checkpoint and the desired behavior.

## 2. Supervised Fine-Tuning

SFT trains on examples containing a prompt and a target completion. For prompt p and response y, a common objective is

L_SFT = −Σₜ log Pθ(yₜ | p, y₍<t₎).

The sum covers response tokens. Some training setups also include prompt tokens in the loss. This choice changes what the model is optimized to predict and should be explicit in the data pipeline.

During teacher forcing, the model receives the actual preceding target tokens at each position. The model generates its own preceding tokens at inference, so a low training loss does not guarantee equally good multi-step generation. Monitor validation loss and evaluate generated outputs on representative tasks.

### 2.1 Full Fine-Tuning

Full fine-tuning updates the pretrained model weights and any task-specific parameters. It offers the most freedom to adapt the model, with substantial memory and compute requirements. Training memory includes weights, gradients, optimizer states, and activations. The exact footprint depends on precision, optimizer, sequence length, batch size, and distributed strategy.

Practical choices include a small learning rate, gradient accumulation for a larger effective batch, gradient checkpointing to trade compute for memory, and mixed precision on supported hardware. Long sequences can dominate activation memory. Track validation loss and generation quality, since too many updates can overfit demonstrations or degrade capabilities outside the target task.

Full fine-tuning is appropriate when sufficient compute and representative data are available and broad parameter changes are useful. Compare it with a parameter-efficient baseline on the same held-out tasks before accepting the additional cost.

### 2.2 Parameter-Efficient Fine-Tuning

Parameter-efficient fine-tuning (PEFT) updates a small set of parameters while keeping most pretrained weights fixed. Common approaches include adapters, learned prompt parameters, and low-rank adaptation (LoRA). They differ in where trainable parameters are inserted and in inference and deployment requirements.

#### LoRA

For a pretrained linear projection W₀ ∈ ℝᵈˣᵏ, LoRA learns a low-rank update

W = W₀ + (α/r) BA,

where A ∈ ℝʳˣᵏ, B ∈ ℝᵈˣʳ, rank r is usually much smaller than d and k, and α controls scaling. The trainable parameter count for the update is r(d + k), compared with dk for a full matrix. W₀ stays frozen while gradients update A and B.

The low-rank constraint limits the kinds of changes the adapter can express. Higher rank increases capacity and memory use. Which projections receive adapters matters as well. Attention projections such as query and value are common starting points, while adapting more linear layers can improve capacity at additional cost.

LoRA adapters are small enough to store separately from the base model. The adapter depends on the exact base checkpoint and its architecture. Keep the base model revision, tokenizer, adapter configuration, and training settings together.

#### Other efficient approaches

- **Adapters** insert trainable modules into model layers. They can support multiple task variants with a shared base.
- **Prompt or prefix tuning** learns continuous parameters that influence the model through input or attention representations.
- **Rank-stabilized LoRA** changes the scaling rule as rank grows. **DoRA** separates weight magnitude and direction to expand the adaptation parameterization.
- **Quantized LoRA (QLoRA)** stores the frozen base in low precision and trains LoRA adapters. It is described in the next section.

PEFT reduces trainable parameters and often optimizer memory. The frozen base still participates in forward computation, and backpropagation through it can require activation memory. Measure actual memory, throughput, and task quality for the chosen configuration.
