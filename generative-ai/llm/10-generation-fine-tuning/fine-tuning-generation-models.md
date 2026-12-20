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

## 3. Instruction Tuning with QLoRA

QLoRA combines a frozen, quantized base model with trainable LoRA matrices. During the forward pass, quantized weights are used with a higher precision compute representation. Gradients flow through the model to update the adapters. The base weights remain frozen. This reduces the memory needed for the base and optimizer state, though activations and long sequences can still dominate memory.

The original QLoRA method uses 4-bit NormalFloat (NF4), double quantization of quantization constants, and paged optimizers to manage memory spikes. Results depend on model, data, hardware, and implementation. See the [QLoRA paper](https://arxiv.org/abs/2305.14314) and the [PEFT quantization guide](https://huggingface.co/docs/peft/developer_guides/quantization).

### 3.1 Templating Instruction Data

Instruction examples need a consistent representation of roles and turns. A conversational prompt-completion record can contain a user message and the desired assistant response. The tokenizer's chat template converts these structured messages into the model's expected control tokens.

Use the checkpoint's own template when available. Inspect a rendered example and confirm where the assistant response begins and ends. Duplicate beginning or end tokens can change behavior. For completion-only training, mask prompt tokens from the loss and include the desired response tokens. For multi-turn conversations, decide whether to train on all assistant turns or only the final completion.

Keep related examples in the same split. Remove low-quality or contradictory demonstrations and check that train and validation formats match inference. Length truncation can discard the answer, so inspect token lengths and examples near the limit.

~~~python
from datasets import Dataset
from transformers import AutoTokenizer

model_id = "Qwen/Qwen2.5-0.5B-Instruct"
tokenizer = AutoTokenizer.from_pretrained(model_id)
examples = Dataset.from_list([
    {
        "prompt": [{"role": "user", "content": "Summarize: The library closes at six."}],
        "completion": [{"role": "assistant", "content": "The library closes at 6 p.m."}],
    },
    {
        "prompt": [{"role": "user", "content": "Translate into French: Good morning."}],
        "completion": [{"role": "assistant", "content": "Bonjour."}],
    },
    {
        "prompt": [{"role": "user", "content": "List two primary colors."}],
        "completion": [{"role": "assistant", "content": "Red and blue."}],
    },
    {
        "prompt": [{"role": "user", "content": "Rewrite politely: Send the report."}],
        "completion": [{"role": "assistant", "content": "Could you please send the report?"}],
    },
])
rendered = tokenizer.apply_chat_template(
    examples[0]["prompt"] + examples[0]["completion"],
    tokenize=False,
)
print(rendered)
~~~

These four records demonstrate the format only. A useful model needs representative examples, a separate validation set, and evaluation on actual tasks.

### 3.2 Model Quantization

Quantization maps weights to a smaller set of representable values. Four-bit storage can substantially reduce base-weight memory, but it does not imply that every tensor or operation uses four bits. Computation often uses a higher precision dtype. NF4 uses a codebook designed for approximately normally distributed weights. Double quantization also compresses the scaling constants used by blockwise quantization.

The example below assumes a CUDA GPU and a compatible bitsandbytes installation. Choose a compute dtype supported by the hardware. Memory use also depends on sequence length, batch size, adapters, and optimizer state.

### 3.3 LoRA Configuration

Choose the adapter rank, scaling, dropout, and target modules. A rank of 16 is a starting point for experimentation. The Qwen attention projections in this example use the listed names. Check the module names when using another architecture.

The effective update in standard LoRA is scaled by alpha divided by rank. Raising rank increases the number of trainable weights. Dropout can regularize adaptation, while target module selection controls where updates are applied.

### 3.4 Training Configuration and Training

The current TRL integration accepts a quantization configuration and a PEFT configuration directly. The trainer loads the base model and prepares the adapter. The example uses completion-only loss on the conversational prompt-completion records above. Install compatible versions of PyTorch, Transformers, TRL, PEFT, Accelerate, Datasets, and bitsandbytes.

~~~python
import torch
from peft import LoraConfig
from transformers import BitsAndBytesConfig
from trl import SFTConfig, SFTTrainer

if not torch.cuda.is_available():
    raise RuntimeError("This QLoRA example requires a supported CUDA GPU.")

use_bf16 = torch.cuda.is_bf16_supported()
compute_dtype = torch.bfloat16 if use_bf16 else torch.float16
quantization = BitsAndBytesConfig(
    load_in_4bit=True,
    bnb_4bit_quant_type="nf4",
    bnb_4bit_use_double_quant=True,
    bnb_4bit_compute_dtype=compute_dtype,
)
adapter = LoraConfig(
    r=16,
    lora_alpha=32,
    lora_dropout=0.05,
    target_modules=["q_proj", "k_proj", "v_proj", "o_proj"],
    bias="none",
    task_type="CAUSAL_LM",
)
args = SFTConfig(
    output_dir="output/qwen-qlora",
    num_train_epochs=1,
    per_device_train_batch_size=1,
    gradient_accumulation_steps=4,
    learning_rate=2e-4,
    max_length=1024,
    completion_only_loss=True,
    gradient_checkpointing=True,
    bf16=use_bf16,
    fp16=not use_bf16,
    optim="paged_adamw_8bit",
    save_strategy="epoch",
    report_to="none",
)
trainer = SFTTrainer(
    model=model_id,
    args=args,
    train_dataset=examples,
    quantization_config=quantization,
    peft_config=adapter,
)
trainer.train()
trainer.save_model("output/qwen-qlora/adapter")
~~~

Gradient accumulation increases the number of examples contributing to an optimizer update. A larger effective batch can stabilize updates, while gradient checkpointing reduces activation storage by recomputing parts of the forward pass. Check validation generations and held-out loss as training progresses. For a real dataset, reserve a validation split and tune sequence length, learning rate, and the number of updates against it.

### 3.5 Saving and Merging Weights

An adapter checkpoint contains the learned adapter parameters and configuration. Loading it for inference requires the matching base model and tokenizer. Keep the base revision and chat template with the adapter artifacts.

For deployment systems that require a single weight set, a compatible LoRA adapter can often be merged into a higher precision copy of the base. This needs enough memory for that copy. The merged result can differ from inference with the quantized training base, so evaluate it before deployment. Quantizing the merged model is a separate step.

~~~python
import torch
from peft import PeftModel
from transformers import AutoModelForCausalLM, AutoTokenizer

base = AutoModelForCausalLM.from_pretrained(model_id, torch_dtype=torch.float16)
with_adapter = PeftModel.from_pretrained(base, "output/qwen-qlora/adapter")
merged = with_adapter.merge_and_unload()
merged.save_pretrained("output/qwen-qlora/merged")
AutoTokenizer.from_pretrained(model_id).save_pretrained("output/qwen-qlora/merged")
~~~

Keep the adapter separately if you need to switch between tasks or reproduce the original quantized inference setup. The [TRL PEFT integration guide](https://huggingface.co/docs/trl/peft_integration) and [SFT trainer guide](https://huggingface.co/docs/trl/sft_trainer) document the current configuration interfaces.

## 4. Evaluating Generative Models

Generated responses can be correct in many different ways. Evaluation should measure the properties that matter for the application, such as factual correctness, instruction adherence, clarity, completeness, and consistency. Define a held-out set of prompts and a rubric before comparing checkpoints. Keep the decoding settings and prompt template fixed across comparisons.

### 4.1 Word-Level Metrics

Exact match checks whether a normalized prediction equals a reference. It is useful for constrained answers with a clear canonical form. Token overlap metrics can credit partial matches, but they may miss a correct paraphrase or reward a fluent answer that changes an important fact.

- **Precision and recall** compare predicted and reference items. F1 is their harmonic mean, 2PR / (P + R). These metrics work well when output can be mapped to a set of items.
- **BLEU** combines modified n-gram precision with a brevity penalty. It is commonly used for translation, especially at corpus level.
- **ROUGE** measures overlap with reference summaries. ROUGE-L uses a longest common subsequence. Scores depend on reference coverage and tokenization.
- **Perplexity** summarizes next-token likelihood. For N evaluated tokens, perplexity is exp(−Σ log P(xₜ | x₍<t₎) / N). Compare it only under compatible tokenization and evaluation conventions. It measures predictive fit and can differ from perceived response quality.
- **Embedding-based similarity** can capture some paraphrases, but a high similarity score can hide factual errors or negation.

Use the metric that matches the task. For structured output, validate the schema and compare individual fields. For question answering, include factual checks and multiple accepted references where possible.

### 4.2 Benchmarks and Leaderboards

Benchmarks provide standardized tasks and scoring procedures. A leaderboard aggregates results across models, often with different task weights or evaluation settings. Inspect the underlying tasks, prompt formats, versions, and model settings before interpreting a rank.

Public benchmarks can be contaminated when training data contains evaluation examples or close variants. A strong public score also may not transfer to a specific domain. Maintain a private, representative evaluation set with source and time separation where possible. Record checkpoint revision, tokenizer, chat template, decoding parameters, and evaluation code so results can be reproduced. The [lm-evaluation-harness paper](https://arxiv.org/abs/2405.14782) discusses reproducible language-model evaluation.

### 4.3 Automated and Human Evaluation

Automated evaluation ranges from deterministic checks to model-based judges. Deterministic checks work well for exact calculations, required fields, and verifiable constraints. A model judge can score open-ended responses against a rubric or compare a pair of responses. Its scores may depend on answer order, length, style, or similarity to its own outputs.

Calibrate a judge against human ratings on representative examples. Randomize response order, test agreement across repeated judgments, and inspect disagreements. A single judge score cannot establish factual accuracy. Use source-backed checks or expert review where the task requires them.

Human evaluation can use independent ratings or pairwise preferences. Give raters a clear rubric, hide model identities, randomize order, and record ties or uncertainty. Report the number and distribution of examples, agreement between raters, and uncertainty in estimated differences. Evaluate important slices separately so an aggregate score does not hide regressions.

## 5. Preference Tuning and RLHF

Preference data typically contains a prompt x, a preferred response y⁺, and a less preferred response y⁻. The comparison can come from human annotators or a carefully validated model judge. Preferences depend on the rubric and population that produced them, so document collection and disagreement.

In a classical reinforcement learning from human feedback (RLHF) pipeline, an SFT model generates candidate responses, human comparisons train a reward model, and a policy is optimized to obtain higher predicted reward. A KL penalty can limit drift from a reference policy. PPO is one method used for the policy optimization stage.

An idealized objective is

J(π) = E[r(x, y)] − β E[D_KL(π(· | x) || π_ref(· | x))].

The expectation is over prompts and responses sampled from the policy. The coefficient β controls the penalty for departing from the reference. This formulation makes the trade-off explicit. A learned reward is an imperfect proxy for human preferences, and optimizing it too aggressively can exploit its errors.

RLHF needs generation, reward scoring, and policy updates during training. This adds compute and tuning complexity. Monitor response quality, divergence from the reference, and failure cases throughout training. [InstructGPT](https://arxiv.org/abs/2203.02155) provides a well-known example of the approach.

## 6. Automating Preference Evaluation with Reward Models

A reward model maps a prompt and response to a scalar score r(x, y). The score estimates how the response fits preferences represented in the training data. Its absolute value generally has no universal interpretation. Comparing two scores for the same prompt is often more meaningful.

### 6.1 Inputs, Outputs, and Training

A common reward model uses a transformer with a scalar output head. Given a chosen and rejected response for the same prompt, a Bradley–Terry model estimates the probability of the chosen response winning as

P(y⁺ ≻ y⁻ | x) = σ(rθ(x, y⁺) − rθ(x, y⁻)).

Here σ is the sigmoid function. Training minimizes

L_RM = −E[log σ(rθ(x, y⁺) − rθ(x, y⁻))].

Adding the same constant to both scores leaves the pairwise probability unchanged. Score scale and calibration also depend on training. Evaluate held-out pairwise accuracy and inspect errors by topic, response length, and annotator group.

The following example uses the TRL reward trainer with a small subset of a public preference dataset. The base checkpoint receives a scalar classification head. Use a held-out set of distinct prompts for a real experiment.

~~~python
from datasets import load_dataset
from trl import RewardConfig, RewardTrainer

preferences = load_dataset("trl-lib/ultrafeedback_binarized", split="train[:1200]")
splits = preferences.train_test_split(test_size=0.1, seed=42)
args = RewardConfig(
    output_dir="output/reward-model",
    num_train_epochs=1,
    per_device_train_batch_size=2,
    per_device_eval_batch_size=2,
    gradient_accumulation_steps=4,
    eval_strategy="epoch",
    save_strategy="epoch",
    report_to="none",
)
reward_trainer = RewardTrainer(
    model="Qwen/Qwen2.5-0.5B",
    args=args,
    train_dataset=splits["train"],
    eval_dataset=splits["test"],
)
reward_trainer.train()
reward_trainer.evaluate()
~~~

The random split illustrates the API. For meaningful evaluation, deduplicate prompts and split by source or prompt group before training. The [TRL reward modeling guide](https://huggingface.co/docs/trl/reward_trainer) describes accepted preference formats and metrics.

Reward models can rank candidates, provide feedback for policy optimization, or help prioritize human review. They can learn shortcuts such as favoring longer responses. Inspect examples where the score disagrees with people, and monitor whether optimizing the score changes the response distribution.

### 6.2 Training without a Reward Model

Some tasks have verifiable outcomes that can be scored directly, such as exact answers or a deterministic format check. Other workflows use human comparisons directly in a preference objective. Direct preference optimization is one such method. It avoids training a separate explicit reward model and avoids the online policy sampling loop used in classical RLHF.

Model-generated judgments can reduce annotation cost, sometimes called reinforcement learning from AI feedback when used in an RL pipeline. Their reliability depends on the judge and rubric. Validate against human judgments and retain a way to review disagreements.

## 7. Preference Tuning with DPO

Direct preference optimization (DPO) trains a policy on chosen and rejected responses relative to a reference model. It uses a classification-style loss derived from a KL-regularized reward objective. The reference is usually a frozen copy of the starting policy or an equivalent base policy when using adapters.

For a fixed reward function, the idealized optimal policy has the form

π*(y | x) = π_ref(y | x) exp(r(x, y) / β) / Z(x).

Z(x) normalizes the distribution. Substituting the implied reward into the pairwise preference model yields the DPO loss

L_DPO = −E[log σ(β((log πθ(y⁺ | x) − log π_ref(y⁺ | x)) − (log πθ(y⁻ | x) − log π_ref(y⁻ | x))))].

The policy is encouraged to increase the preferred response's log probability relative to the rejected response, measured against the reference. The reference helps define the baseline for the update. β affects the objective and should be tuned with held-out preferences and generation quality.

### 7.1 Templating Alignment Data

Each record needs a prompt, a chosen response, and a rejected response. Both responses must answer the same prompt. For conversations, preserve role boundaries and use the checkpoint's chat template consistently. Check that truncation leaves enough of each response to express the preference.

Collect comparisons with clear criteria and preserve ties or uncertainty for review. Avoid splitting responses from the same prompt across training and evaluation. Check for length and style shortcuts in the preference labels.

### 7.2 Model Quantization

DPO needs log probabilities under both policy and reference. This can increase memory and compute relative to SFT. PEFT and quantization can reduce the footprint. A quantized reference or a disabled policy adapter can be useful depending on the trainer configuration. Verify that the reference corresponds to the intended starting policy, especially when starting from an existing SFT adapter.

### 7.3 Training Configuration and Training

The example uses a small instruction checkpoint and a LoRA adapter with TRL. For a real alignment run, start from the intended SFT checkpoint and construct a prompt-disjoint evaluation set. The data slice below demonstrates the interface.

~~~python
from datasets import load_dataset
from peft import LoraConfig
from trl import DPOConfig, DPOTrainer

preferences = load_dataset("trl-lib/ultrafeedback_binarized", split="train[:1200]")
splits = preferences.train_test_split(test_size=0.1, seed=42)
args = DPOConfig(
    output_dir="output/qwen-dpo",
    beta=0.1,
    learning_rate=1e-5,
    num_train_epochs=1,
    per_device_train_batch_size=2,
    per_device_eval_batch_size=2,
    gradient_accumulation_steps=4,
    max_length=1024,
    eval_strategy="epoch",
    save_strategy="epoch",
    report_to="none",
)
trainer = DPOTrainer(
    model="Qwen/Qwen2.5-0.5B-Instruct",
    args=args,
    train_dataset=splits["train"],
    eval_dataset=splits["test"],
    peft_config=LoraConfig(
        r=16, lora_alpha=32, lora_dropout=0.05,
        target_modules=["q_proj", "v_proj"], task_type="CAUSAL_LM",
    ),
)
trainer.train()
trainer.save_model("output/qwen-dpo/adapter")
~~~

The [TRL DPO guide](https://huggingface.co/docs/trl/dpo_trainer) describes the reference policy and supported data formats. The example uses LoRA without quantization. To use QLoRA, add a compatible quantization configuration as in the SFT workflow and verify hardware support.

For a CUDA setup with bitsandbytes, the same trainer can receive a 4-bit configuration. This alternative uses the preferences and training arguments defined above.

~~~python
import torch
from transformers import BitsAndBytesConfig

if not torch.cuda.is_available():
    raise RuntimeError("This example requires a supported CUDA GPU.")

dtype = torch.bfloat16 if torch.cuda.is_bf16_supported() else torch.float16
quantization = BitsAndBytesConfig(
    load_in_4bit=True,
    bnb_4bit_quant_type="nf4",
    bnb_4bit_use_double_quant=True,
    bnb_4bit_compute_dtype=dtype,
)
quantized_trainer = DPOTrainer(
    model="Qwen/Qwen2.5-0.5B-Instruct",
    args=DPOConfig(output_dir="output/qwen-dpo-qlora", beta=0.1, report_to="none"),
    train_dataset=splits["train"],
    eval_dataset=splits["test"],
    quantization_config=quantization,
    peft_config=LoraConfig(
        r=16, lora_alpha=32, target_modules=["q_proj", "v_proj"],
        task_type="CAUSAL_LM",
    ),
)
~~~

This block constructs the trainer. Run its training method when ready. Check the reference policy and memory use with the installed TRL and PEFT versions.

DPO training can still overfit preference pairs or amplify biases in the comparisons. Monitor held-out preference accuracy, the chosen and rejected log probabilities, and generated responses. Compare against the starting SFT model with blinded human or calibrated judge evaluation. A better preference loss alone does not guarantee better responses.

## 8. Summary

- Pretraining learns next-token patterns. SFT learns from demonstrations. Preference tuning uses comparisons to shape response choices.
- Full fine-tuning updates the base weights. PEFT reduces the trainable parameter count through methods such as LoRA.
- QLoRA trains adapters on a frozen quantized base. Sequence length and activation memory remain important.
- Evaluate generated behavior using task-specific checks, representative benchmarks, and human judgments. Record the evaluation setup and inspect regressions.
- A reward model learns to rank responses from preference pairs. Classical RLHF can optimize a policy against its scores with a reference penalty.
- DPO directly optimizes a preference objective relative to a reference policy. Evaluate the resulting generations and the quality of the preference data.

## 9. Further Reading

- Ouyang et al., [Training language models to follow instructions with human feedback](https://arxiv.org/abs/2203.02155).
- Hu et al., [LoRA: Low-Rank Adaptation of Large Language Models](https://arxiv.org/abs/2106.09685).
- Dettmers et al., [QLoRA: Efficient Finetuning of Quantized LLMs](https://arxiv.org/abs/2305.14314).
- Rafailov et al., [Direct Preference Optimization](https://arxiv.org/abs/2305.18290).
- Biderman et al., [Lessons from the Trenches on Reproducible Evaluation of Language Models](https://arxiv.org/abs/2405.14782).
- Hugging Face [TRL documentation](https://huggingface.co/docs/trl) and [PEFT documentation](https://huggingface.co/docs/peft).
