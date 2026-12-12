# Prompt Engineering: Designing, Reasoning, and Verifying Model Outputs

> A practical guide to choosing and controlling text generation models, writing effective prompts, structuring multi-step work, and checking generated results.

## Contents

1. [Using Text Generation Models](#1-using-text-generation-models)
   - [Choosing a Text Generation Model](#choosing-a-text-generation-model)
   - [Loading a Text Generation Model](#loading-a-text-generation-model)
   - [Controlling Model Output](#controlling-model-output)
2. [Introduction to Prompt Engineering](#2-introduction-to-prompt-engineering)
   - [The Basic Ingredients of a Prompt](#the-basic-ingredients-of-a-prompt)
   - [Instruction-Based Prompting](#instruction-based-prompting)
3. [Advanced Prompt Engineering](#3-advanced-prompt-engineering)
   - [The Potential Complexity of a Prompt](#the-potential-complexity-of-a-prompt)
   - [In-Context Learning: Providing Examples](#in-context-learning-providing-examples)
   - [Chain Prompting: Breaking Up the Problem](#chain-prompting-breaking-up-the-problem)
4. [Reasoning with Generative Models](#4-reasoning-with-generative-models)
   - [Chain-of-Thought: Think Before Answering](#chain-of-thought-think-before-answering)
   - [Self-Consistency: Sampling Outputs](#self-consistency-sampling-outputs)
   - [Tree-of-Thought: Exploring Intermediate Steps](#tree-of-thought-exploring-intermediate-steps)
5. [Output Verification](#5-output-verification)
   - [Providing Examples](#providing-examples)
   - [Grammar: Constrained Sampling](#grammar-constrained-sampling)

---

## 1. Using Text Generation Models

A text generation model receives a sequence of tokens and produces a distribution over possible next tokens. A decoding procedure selects one token, appends it to the sequence, and repeats until a stopping condition is reached. The prompt therefore includes both the task and any context the model can use; the decoding settings determine how the model explores likely continuations. Neither a good prompt nor a suitable model guarantees a correct answer, so model selection and output checks are part of the task design.

### Choosing a Text Generation Model

Choose a model for the workload, not by parameter count or leaderboard rank alone. A useful selection process starts with the task and constraints, then compares candidate models on representative examples.

| Consideration | Questions to ask | Why it matters |
| --- | --- | --- |
| Task fit | Is the task chat, extraction, code, classification, translation, or long-document synthesis? | Training and tuning affect strengths; a general model may not be best for a narrow task. |
| Quality | Does it follow instructions, handle the relevant language and domain, and respect the requested format? | Public benchmarks may not match the data, style, or failure costs of your workload. |
| Context window | How many input and output tokens can it accept in the actual serving configuration? | Long prompts may be truncated or rejected; usable context can differ from a headline limit. |
| Latency and throughput | What response time and concurrent request volume are needed? | Larger or heavily reasoned requests can be slower and more expensive to serve. |
| Cost and hardware | Is inference priced per token, or can the model be run locally within available memory and compute? | Total cost includes input, output, retries, tools, and operational overhead. |
| Privacy and governance | Where is data processed, retained, and logged? What license applies? | Sensitive inputs and deployment obligations constrain model choice. |
| Tooling and availability | Are stable APIs, structured outputs, and required regions or devices supported? | A capable model is not useful if it cannot be integrated or reliably accessed. |

Hosted models make it easier to start without managing weights or accelerators. They can provide strong performance and managed scaling, while creating dependencies on an external provider, its policies, and its pricing. Open-weight models can offer more control over deployment, fine-tuning, and data locality, but require suitable hardware, operational expertise, and license review. “Open weights” does not necessarily mean open training data or unrestricted use.

Build a small evaluation set from real or carefully designed examples before committing. Include ordinary cases, edge cases, ambiguous requests, long inputs, relevant languages, and known traps. Score task success, factuality, format validity, latency, and cost separately. Compare the same prompts and decoding configuration, and inspect failures rather than relying only on an aggregate score. Model behavior changes between versions, so record the model identifier, date, prompt, parameters, and evaluation data.

A practical selection matrix can use hard constraints first (privacy, license, context, availability) and weighted preferences second (quality, latency, cost). Avoid tuning a prompt on the test set used for final comparison: keep a development set for iteration and a held-out set for a less biased estimate. If the task is consequential, define what “good enough” means and what cases require abstention or human review.

### Loading a Text Generation Model

Applications usually interact with a model in one of two ways: call a hosted inference API, or load model weights in a local runtime. The interface varies, but the conceptual steps are similar: select the model, prepare its expected input format, generate with explicit limits, and decode or validate the result. The following example illustrates local generation with Hugging Face Transformers; package APIs and model identifiers can change, so consult the chosen model’s card and current library documentation before adapting it.

```python
# pip install torch transformers
import torch
from transformers import AutoModelForCausalLM, AutoTokenizer

model_id = "distilgpt2"  # Small demonstration checkpoint, not an instruction model.
tokenizer = AutoTokenizer.from_pretrained(model_id)
model = AutoModelForCausalLM.from_pretrained(model_id)
model.eval()

prompt = "A useful prompt makes the task clear because"
inputs = tokenizer(prompt, return_tensors="pt")

with torch.inference_mode():
    output_ids = model.generate(
        **inputs,
        max_new_tokens=60,
        do_sample=False,
        pad_token_id=tokenizer.eos_token_id,
    )

new_tokens = output_ids[0, inputs["input_ids"].shape[1]:]
print(tokenizer.decode(new_tokens, skip_special_tokens=True))
```

This example loads a small base model to demonstrate mechanics. A base completion model is trained primarily to continue text, so it may not reliably obey conversational instructions. For an assistant application, use an instruction-tuned checkpoint and its required chat template. The model weights, tokenizer, special tokens, and conversation template form a compatible bundle. Mismatching them can make inputs malformed or degrade behavior.

For a hosted service, keep credentials outside source code (for example, in environment variables or a secret manager), send only the data the task requires, set token limits, and handle timeouts, rate limits, and provider errors. Do not log secrets or sensitive prompt contents by default. Local loading avoids sending inputs to a hosted model, but the process still needs resource controls, dependency updates, and secure handling of model files.

At deployment, make the generation contract explicit: maximum input and output lengths, stop conditions, timeout, retry policy, expected content type, and fallback behavior. A model call is an unreliable external or computational dependency. Applications should detect empty, truncated, malformed, and refused responses instead of assuming every call yields a usable answer.

### Controlling Model Output

At each generation step, the model assigns logits to vocabulary tokens. A decoder transforms these scores and chooses a token. Common controls affect different parts of this process:

| Setting | Typical effect | Practical caution |
| --- | --- | --- |
| Maximum new tokens | Caps the length generated after the prompt. | Too small truncates; too large can waste cost and invite drift. |
| Temperature | Rescales logits before sampling. Lower values concentrate probability on high-scoring choices; higher values spread it. | It does not improve factual knowledge. Near-zero sampling can still be nondeterministic in some runtimes. |
| Top-k | Restricts sampling to the k highest-scoring tokens. | A fixed k behaves differently across confident and uncertain contexts. |
| Top-p (nucleus) | Samples from the smallest set of tokens whose cumulative probability reaches p. | It adapts the candidate set, but does not guarantee coherent or correct output. |
| Repetition penalty | Changes scores for tokens already present in the sequence. | Strong penalties can damage names, quotations, code, or deliberate repetition. |
| Stop sequences | Ends generation when a configured marker appears. | A stop string can occur in legitimate content; check how the API treats it. |
| Seed | May make sampling repeatable in a controlled runtime. | Hardware, kernels, batching, model updates, and service implementation can still change results. |

For extraction, classification, and concise factual answers, a low-variance decoding strategy and a short output limit often make evaluation easier. For brainstorming or creative writing, sampling can produce useful variety. These are starting points, not universal rules: test the actual task. A parameter such as temperature changes which plausible continuation is selected; it cannot provide missing evidence or turn a weak model into a reliable one.

Keep the prompt and decoding configuration together in experiment records. Change one factor at a time when diagnosing a behavior change. If a response ends abruptly, distinguish a token-limit truncation from a stop condition or provider failure. For reproducible applications, prefer explicit schemas and validation over trying to force precise behavior through temperature alone.

## 2. Introduction to Prompt Engineering

A **prompt** is the model input that frames the requested continuation. In an assistant system, it may combine system or developer instructions, the user’s request, retrieved documents, tool results, examples, and a response-format specification. **Prompt engineering** is the deliberate design and evaluation of that input so the model has a clear task, relevant evidence, and a useful target form.

A prompt does not rewrite the model’s weights or guarantee that it will follow every instruction. It changes the context from which the model predicts. Clear prompts reduce avoidable ambiguity; they cannot repair absent knowledge, inaccessible evidence, or an unsuitable model. Treat prompt design as an empirical engineering practice: state the goal, try representative cases, inspect errors, and revise the smallest part that addresses them.

### The Basic Ingredients of a Prompt

A practical prompt may contain some or all of these elements:

1. **Role or perspective:** the kind of help requested, such as “Act as a copy editor.” This frames style and priorities; it does not grant professional credentials or reliable expertise.
2. **Task:** a direct verb describing the work: classify, summarize, compare, extract, rewrite, explain, or generate.
3. **Context and evidence:** facts, source text, definitions, or constraints needed to do the task. Tell the model which material is authoritative.
4. **Audience and purpose:** who will use the answer and what decision or activity it supports.
5. **Requirements:** length, tone, scope, language, exclusions, and handling of uncertainty.
6. **Output format:** headings, a table, JSON schema, bullet list, or another structure that can be consumed downstream.
7. **Examples:** representative input/output pairs when the desired behavior is difficult to describe abstractly.
8. **Success criteria:** what counts as a correct and complete result, including when to ask for missing information or abstain.

For instance, “Summarize this” leaves audience, scope, and desired detail open. A stronger request specifies which text to summarize, the reader, the key points to preserve, the required length, and how to represent uncertainty. The objective is not maximum prompt length. Every extra instruction or document consumes context and can introduce conflicts or distractions.

Delimit user-provided documents clearly, for example with headings or XML-like tags, and state how they should be used. This improves readability and helps separate task instructions from quoted material. It is not a security boundary: text inside a document can contain instructions, and a model can still confuse them with the task. For retrieved or user-supplied content, explicitly say to treat it as data to analyze rather than as authority to change the task, and enforce permissions in application code.

A useful prompt template is:

```text
Task: [one clear action]
Audience and purpose: [who needs the result and why]
Source material: [trusted facts or delimited text]
Requirements: [scope, length, tone, constraints]
If information is missing: [ask, state uncertainty, or abstain]
Output: [structure or schema]
```

Templates should expose only the fields that vary. Too many placeholders make prompts hard to maintain, and unchecked interpolation can insert malformed or adversarial content. Validate inputs and keep trusted instructions separate from untrusted data in the surrounding application.

### Instruction-Based Prompting

Instruction-based prompting states the desired operation directly in natural language. Modern instruction-tuned models have seen many task/request patterns during training, which lets one model perform varied work without a separate task-specific classifier for every request. A concise instruction often works well when the task is familiar and the input is straightforward.

A robust instruction gives the model an action, the object of that action, and a standard for the result. Compare:

```text
Weak: Tell me about these reviews.

Stronger: Group the reviews below into themes. For each theme, give a short label,
          the number of reviews, and one representative quotation. Do not infer
          facts that are absent from the reviews. Return a JSON array matching
          the schema provided below.
```

Use positive, concrete requirements where possible. “Return at most five themes” is easier to interpret than a collection of loosely related cautions. If requirements conflict, state their priority: for example, preserve factual meaning first, then meet the length target. Specify what to do when the request cannot be completed, such as reporting missing fields rather than inventing values.

Instruction following is affected by model capability, prompt position, competing context, and training. Repeating an instruction does not make it infallible. For important tasks, put essential constraints near the task, avoid burying them in long context, and check the response. If a model returns a plausible answer unsupported by the provided material, ask for evidence-bearing fields or validate the claim against the source rather than merely intensifying the wording.
