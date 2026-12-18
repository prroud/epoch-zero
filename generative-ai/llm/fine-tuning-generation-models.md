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
