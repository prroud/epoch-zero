# Multimodal Large Language Models

> A practical guide to models that connect images and language, from vision transformers and CLIP embeddings to BLIP-2, image captioning, and multimodal chat.

## Contents

1. [What Makes a Model Multimodal?](#1-what-makes-a-model-multimodal)
2. [Transformers for Vision](#2-transformers-for-vision)
3. [Multimodal Embedding Models](#3-multimodal-embedding-models)
4. [CLIP: Connecting Text and Images](#4-clip-connecting-text-and-images)
5. [How CLIP Generates Multimodal Embeddings](#5-how-clip-generates-multimodal-embeddings)
6. [OpenCLIP](#6-openclip)
7. [Making Text Generation Models Multimodal](#7-making-text-generation-models-multimodal)
8. [BLIP-2: Bridging the Modality Gap](#8-blip-2-bridging-the-modality-gap)
9. [Preprocessing Multimodal Inputs](#9-preprocessing-multimodal-inputs)
10. [Use Case 1: Image Captioning](#10-use-case-1-image-captioning)
11. [Use Case 2: Multimodal Chat-Based Prompting](#11-use-case-2-multimodal-chat-based-prompting)
12. [Summary](#12-summary)
13. [Further Reading](#13-further-reading)

---

## 1. What Makes a Model Multimodal?

A modality is a form of data, such as text, image, audio, or video. A multimodal model processes more than one modality and learns how information from those modalities relates. It might map an image and a caption into comparable vectors, generate a caption from pixels, answer a question about an image, or process a conversation containing text and image inputs.

“Multimodal” does not describe one architecture. A model may have separate encoders with a shared embedding space, a vision encoder connected to a language model, or a more integrated transformer that processes multiple token types. The task determines what the output means:

| Task | Typical output |
|---|---|
| Image classification | Scores over a fixed set of classes |
| Image-text retrieval | A ranking of candidate images or captions |
| Image captioning | A generated textual description |
| Visual question answering | A text answer conditioned on image and question |
| Multimodal chat | A response conditioned on a conversation and one or more modalities |

An image-text embedding model is not automatically a caption generator. CLIP is designed primarily to align image and text representations; a generative vision-language model learns to produce text conditioned on image features. They can be used together, but their objectives and outputs differ.

## 2. Transformers for Vision

### 2.1 Classical vision: convolutional neural networks

Before Vision Transformers became widespread, convolutional neural networks (CNNs) such as ResNet were the standard general-purpose image backbone. A convolution applies a learned filter to local neighborhoods, reusing the same weights across the image. This builds in a useful inductive bias: nearby pixels often form edges, textures, and objects, and a feature detector can be useful at many image positions. Downsampling layers build progressively coarser features.

CNNs remain effective and are still used in classification, detection, segmentation, mobile models, and multimodal systems. A transformer is not a universal replacement; architecture choice depends on data, resolution, latency, and task.

### 2.2 Vision Transformer (ViT)

A ViT turns an image into a sequence. Let an image have height `H`, width `W`, and `C` channels. Split it into non-overlapping square patches of side `P`. The number of patches is

`N = (H/P)(W/P) = HW/P²`,

assuming both dimensions are divisible by `P`. Flatten each patch and project it into a `d`-dimensional token vector. Add positional information, then pass the sequence through transformer encoder layers. A special class token or pooled patch representation can summarize the image for classification.

For example, a `224 × 224` image split into `16 × 16` patches produces `14 × 14 = 196` image tokens. Self-attention lets each patch incorporate information from other patches, which can model long-range relationships more directly than local convolutions.

The key intuition is to treat patches as visual “words.” The transformer itself does not know that the tokens came from a grid unless the architecture or positional representation supplies that structure. Patch size creates a trade-off: smaller patches preserve fine detail but increase token count and attention compute. Standard full self-attention has a term quadratic in sequence length, roughly `O(N²d)` for attention-score computation, so high-resolution images can be expensive.

ViT showed that a relatively plain transformer can work very well when trained with enough data and suitable pretraining ([Dosovitskiy et al., 2020](https://arxiv.org/abs/2010.11929)). CNNs often have stronger locality bias and can be data-efficient; ViT's global token interactions and scalability are useful in large-scale pretraining.

### 2.3 Hierarchical and efficient vision transformers

Not all vision transformers use one flat sequence with global attention at every layer. Swin Transformer uses local windows, shifts window boundaries between layers, and merges patches to build hierarchical feature maps. This supports dense prediction tasks such as detection and segmentation while controlling the cost associated with global attention ([Liu et al., 2021](https://arxiv.org/abs/2103.14030)). Other families use convolution/transformer hybrids, latent tokens, or adaptive-resolution processing.

These designs illustrate a general principle: image models need to manage spatial detail and compute. A classification model may compress the image into one vector; a segmentation model must preserve location-specific features; a multimodal chat model may need high-resolution crops or patches to read small text and objects.

### 2.4 Patch features and image understanding

A pretrained image encoder produces a feature representation, not a literal symbolic inventory. It may encode object identity, scene, style, text-like visual patterns, and correlations from its training set. A vector similarity score does not establish that a specific object is present. For safety-critical or fine-grained tasks, use a task-appropriate model and verify its predictions.

## 3. Multimodal Embedding Models

An embedding model maps an input into a vector. A multimodal embedding model maps different modalities into a shared or aligned space so that related text and image vectors can be compared.

Let `fᵢ(x)` encode an image and `fₜ(t)` encode text. After projection and usually normalization, both may lie in `ℝᵈ`. A similarity such as cosine is

`sim(x,t) = (fᵢ(x) · fₜ(t)) / (||fᵢ(x)||₂ ||fₜ(t)||₂)`.

If image and text encoders have been trained together, a high score can indicate that the caption is a better match for the image than other candidates. The score is a relative alignment signal, not a probability that the caption is true.

Common uses include:

- **Text-to-image retrieval:** embed a text query and search a precomputed image index.
- **Image-to-text retrieval:** embed an image and rank candidate captions or documents.
- **Zero-shot classification:** compare an image with text prompts representing candidate classes.
- **Clustering and deduplication:** group semantically similar images or image-caption pairs.

There are limits. A single global vector compresses spatial detail. Similar images can become close for background or style rather than the target object. Fine-grained attributes, text inside an image, counting, and relations among several objects may need a generative model or region-level features.

## 4. CLIP: Connecting Text and Images

CLIP (Contrastive Language-Image Pretraining) trains an image encoder and a text encoder using paired image-caption data. The learning signal is: among the examples in a minibatch, make each image representation align with its paired caption and distinguish it from captions paired with other images. The original paper used a large collection of web image-text pairs and showed that the resulting model transfers to new visual tasks using natural-language class descriptions ([Radford et al., 2021](https://arxiv.org/abs/2103.00020)).

### 4.1 Contrastive objective

For a batch of `B` matched image-caption pairs, encode images and texts:

`vᵢ = normalize(fᵢ(imageᵢ))`, `tⱼ = normalize(fₜ(textⱼ))`.

Compute scaled similarities `sᵢⱼ = τ · vᵢᵀtⱼ`, where `τ` is a learned or chosen logit scale. Each image should assign high probability to its paired text among the `B` candidates:

`Lᵢ→ₜ = -(1/B) Σᵢ log [ exp(sᵢᵢ) / Σⱼ exp(sᵢⱼ) ]`.

The reverse text-to-image loss is defined analogously. A common symmetric objective is

`L = (Lᵢ→ₜ + Lₜ→ᵢ) / 2`.

The diagonal of the similarity matrix corresponds to positive pairs; off-diagonal entries are in-batch negatives. Training increases diagonal scores relative to the competing candidates. The loss is related to cross-entropy classification: each image predicts the index of its matching text, and each text predicts the matching image.

**Intuition.** Imagine two lists—images and captions—and a score for every possible pairing. Training pushes correct pairs together and incorrect in-batch pairs apart. After training, a new text description can be compared against an image without training a new classifier for each label.

### 4.2 Zero-shot classification with text prompts

To classify an image among labels `c₁…cₖ`, create natural-language descriptions such as “a photo of a {label},” encode them as text vectors, encode the image, and apply softmax to the scaled similarities:

`p(cⱼ | x) = softmaxⱼ(τ · v(x)ᵀt(cⱼ))`.

This produces scores relative to the candidate set. If the correct class is missing, the model still distributes scores among the available candidates. Prompt wording and candidate granularity affect results. It is not a calibrated open-set detector unless specifically designed and evaluated for that purpose.

## 5. How CLIP Generates Multimodal Embeddings

A typical CLIP-style model has:

1. **Image preprocessing:** resize/crop and normalize pixels as expected by the checkpoint.
2. **Image encoder:** a ViT or CNN converts the image to a pooled representation.
3. **Text tokenizer and encoder:** tokens are encoded into a pooled text representation.
4. **Projection heads:** each modality is mapped into a common dimension.
5. **Normalization:** vectors are often L2-normalized before dot-product comparison.

The two encoders can be run separately at inference. This is what makes large-scale retrieval practical: precompute and store all corpus image vectors; at query time, encode the text once and perform nearest-neighbor search. Image-to-text retrieval can similarly precompute text vectors.

A common CLIP similarity matrix for a batch is

`S = τ · V Tᵀ`,

where `V ∈ ℝᴮˣᵈ` and `T ∈ ℝᴮˣᵈ` contain normalized image and text vectors. `Sᵢⱼ` is the scaled match score between image `i` and text `j`.

### What CLIP is and is not trained to do

CLIP learns cross-modal alignment, often from noisy web pairs. It is not necessarily trained to generate fluent captions, answer questions, perform OCR, count objects reliably, or reason about image geometry. Some capabilities emerge from broad training, but reliability varies by task and distribution. Use a generative model when you need open-ended language grounded in visual input; use CLIP-style models for fast alignment and retrieval.

## 6. OpenCLIP

OpenCLIP is an open-source implementation and ecosystem for CLIP-like models and checkpoints. It makes it possible to load a range of model architectures and weights, including models trained by community or research efforts. “Open” describes the implementation and availability of particular artifacts; it does not mean every training dataset, checkpoint license, or usage right is identical. Check the exact model card and license.

A basic image-text similarity example using the current `open_clip` package style:

```bash
pip install -U open_clip_torch pillow torch
```

```python
import torch
import open_clip
from PIL import Image

model, _, preprocess = open_clip.create_model_and_transforms(
    "ViT-B-32",
    pretrained="laion2b_s34b_b79k",
)
tokenizer = open_clip.get_tokenizer("ViT-B-32")
model.eval()

device = "cuda" if torch.cuda.is_available() else "cpu"
model = model.to(device)

image = preprocess(Image.open("example.jpg").convert("RGB")).unsqueeze(0).to(device)
texts = tokenizer([
    "a photo of a cat",
    "a photo of a dog",
    "a photo of a bicycle",
]).to(device)

with torch.inference_mode():
    image_features = model.encode_image(image)
    text_features = model.encode_text(texts)
    image_features = image_features / image_features.norm(dim=-1, keepdim=True)
    text_features = text_features / text_features.norm(dim=-1, keepdim=True)
    similarities = (100.0 * image_features @ text_features.T).softmax(dim=-1)

print(similarities.cpu())
```

The pretrained tag must exist for the selected architecture. Use the model's own preprocessing transform rather than applying a generic resize/normalization: image normalization statistics and crop behavior must match the checkpoint. OpenCLIP's [official repository](https://github.com/mlfoundations/open_clip) lists model loading and pretrained options.

### Replacing the class list is zero-shot transfer

The candidate prompts define the classes at inference time. This can avoid training a new classifier when the class set changes, but results depend on label wording, granularity, and which alternatives are included. Softmax scores are normalized over the candidate prompts only. Do not interpret them as calibrated probabilities that a class is present.

For a real zero-shot benchmark, create prompt templates and labels before evaluation, compare against a supervised baseline when possible, and inspect classes with high semantic overlap. Prompt ensembling—encoding several templates per class and averaging—can make results less sensitive to one wording, but should also be evaluated on held-out data.

## 7. Making Text Generation Models Multimodal

A text-only language model consumes token IDs. To use images, a system needs a pathway that turns pixels into representations the language model can condition on. A common high-level architecture is:

```text
image → vision encoder → visual features → connector/projector → language model
text prompt ────────────────────────────────────────────────────────────→
                                           language model → text response
```

The vision encoder may output a vector, a sequence of patch features, or features from multiple resolutions. A connector maps them into a space and format the language model can use. During training, the system aligns visual features with language generation using image-caption data, instruction data, or other objectives.

A generative multimodal model differs from CLIP: it conditions token generation on image features rather than only scoring image-text compatibility. Some systems use a frozen vision encoder and language model with a trainable connector; others jointly train more components or use a unified architecture. Newer vision-language chat models may support multiple images, crops/tiles for high-resolution detail, and additional modalities such as audio or video. Supported input formats and image token accounting vary by model.

## 8. BLIP-2: Bridging the Modality Gap

BLIP-2 (Bootstrapping Language-Image Pretraining) is a classic bridge architecture that connects a frozen pretrained vision encoder to a frozen large language model through a trainable **Q-Former** ([Li et al., 2023](https://proceedings.mlr.press/v202/li23q.html)). The Q-Former has learned query vectors that attend to the image features and produce a compact visual representation for the language model.

```text
image → frozen vision encoder → visual features
                                  ↕ cross-attention
learned query tokens → Q-Former → visual token outputs → projection → frozen LLM
text prompt ────────────────────────────────────────────────────────────→ LLM
```

Why use this design? A vision encoder may produce many patch features, while an LLM expects a sequence of language-model embeddings. Connecting every vision feature directly can be expensive or poorly aligned. The Q-Former learns a compact set of queries that extract information relevant for language. BLIP-2's training strategy uses two stages: vision-language representation learning with a frozen image encoder, followed by generative learning that connects the Q-Former to a frozen LLM. Only the bridge components need substantial adaptation, which can reduce training cost compared with end-to-end retraining.

The Q-Former is not a perfect lossless compressor. A fixed number of learned queries can miss fine detail, and the final answer still depends on the vision encoder, language model, data, and prompt. BLIP-2 is an important architectural pattern, while current multimodal assistants may use different connectors, higher-resolution tokenization, or joint multimodal transformers.

### Training intuition

During the representation stage, query tokens attend to frozen visual features and are trained with image-text objectives, encouraging them to extract language-relevant visual information. During generative bootstrapping, the projected query outputs condition a frozen language model to generate text. Freezing large pretrained components reduces the number of parameters that must be updated, while the Q-Former learns a bridge between modalities.

The phrase “frozen” means the component weights are not updated during this adaptation stage; it does not mean the component is inactive. The vision encoder and LLM still run during forward computation and still contribute to memory and latency.

## 9. Preprocessing Multimodal Inputs

Preprocessing is part of the model. A correct architecture with an incorrect image pipeline can perform poorly. Common steps include:

- decode image bytes and convert to RGB or the model's expected channel layout;
- resize, center-crop, pad, or tile to the model's supported resolution;
- rescale pixel values and normalize channels using checkpoint-specific means and standard deviations;
- create tensors with the correct shape, dtype, device, and batch dimensions;
- tokenize text with the matching tokenizer and prompt/chat template;
- preserve the association between each image and its prompt or caption.

| Input path | Typical processor | Why it matters |
|---|---|---|
| ViT/CLIP classification or retrieval | Image processor or model-specific transform | The checkpoint expects a particular crop, resolution, scale, and channel normalization. |
| BLIP-style captioning | Joint image/text processor | It prepares pixels and, when prompted, text tokens for the captioning checkpoint. |
| Multimodal chat LLM | Multimodal `Processor` plus chat template | It places image content in the correct message and may expand an image into multiple crops or visual tokens. |

Do not assume the same preprocessing works across checkpoints, even when both accept RGB images. A processor may return image tensors plus token IDs, attention masks, or additional fields. Let the model's processor create those values and pass its outputs through unchanged unless the model documentation says otherwise.

For a vision transformer, a processor handles the resize/crop and normalization expected by the model. Hugging Face's [`AutoImageProcessor`](https://huggingface.co/docs/transformers/image_processors) loads that configuration from the checkpoint. For multimodal chat models, an `AutoProcessor` often handles both image and text preparation, and the model's chat template may encode where image content belongs.

### Resolution, crops, and patch count

Higher resolution can preserve small objects or text, but it increases the number of patches and computation. Some models resize to one fixed resolution; others create multiple crops or patches for large images. A higher-resolution image can improve detail while increasing latency, memory, or per-request cost. Follow the specific model's documented limits and measure the actual preprocessed input size.

### Practical checks

- Inspect the decoded image and tensor dimensions.
- Use the matching processor; avoid double-rescaling or double-normalizing.
- Keep color channel order consistent (RGB versus BGR).
- Handle corrupt files, unsupported formats, and unusually large images.
- Treat OCR as a distinct capability; a general vision-language model may not read small text accurately.
- Avoid logging sensitive image contents or embeddings without a retention and access policy.

## 10. Use Case 1: Image Captioning

Image captioning generates a short description from an image. The task is usually open-ended: a model must select salient objects, actions, and relationships and express them in language. A caption is not a complete inventory of all visible details. The model may omit small objects or infer unsupported context.

### Caption an image with a pretrained BLIP model

Hugging Face Transformers provides a `image-to-text` / `image-text-to-text` pipeline path depending on the installed version and model class. The following explicit processor/model example uses BLIP's conditional-generation interface. The checkpoint may be downloaded the first time.

Captioning is a narrower task than multimodal chat: the former typically generates a short description without a user question, while the latter conditions on both image and conversational instruction and can answer different questions about the same image. Both can hallucinate; neither should be treated as a lossless conversion of image to facts.

```bash
pip install -U transformers torch pillow
```

```python
import torch
from PIL import Image
from transformers import BlipProcessor, BlipForConditionalGeneration

checkpoint = "Salesforce/blip-image-captioning-base"
processor = BlipProcessor.from_pretrained(checkpoint)
caption_model = BlipForConditionalGeneration.from_pretrained(checkpoint)
caption_model.eval()

device = "cuda" if torch.cuda.is_available() else "cpu"
caption_model = caption_model.to(device)
image = Image.open("example.jpg").convert("RGB")
inputs = processor(images=image, return_tensors="pt").to(device)

with torch.inference_mode():
    output_ids = caption_model.generate(**inputs, max_new_tokens=40)
caption = processor.decode(output_ids[0], skip_special_tokens=True)
print(caption)
```

For conditional captioning, you can provide a text prompt if the checkpoint supports that usage:

```python
inputs = processor(
    images=image,
    text="A photograph of",
    return_tensors="pt",
).to(device)
with torch.inference_mode():
    output_ids = caption_model.generate(**inputs, max_new_tokens=40)
print(processor.decode(output_ids[0], skip_special_tokens=True))
```

This is a classic captioning model example. For a newer instruction-following multimodal model, use its documented `AutoProcessor` and `AutoModelForImageTextToText` or pipeline interface. The model class is checkpoint-specific; confirm its model card and the [Transformers image-to-text documentation](https://huggingface.co/docs/transformers/model_doc/blip).

### Evaluate captions

Caption quality is not captured by one metric. BLEU, METEOR, ROUGE, and CIDEr compare generated captions with references, but valid captions may use different wording from a reference. Human review can assess factual correctness, coverage of salient content, relevance, and harmful or sensitive inferences. For grounded applications, penalize hallucinated objects and unsupported attributes.

## 11. Use Case 2: Multimodal Chat-Based Prompting

A multimodal chat request can combine a text instruction with an image. The processor prepares image pixels and text tokens in the format expected by the chosen checkpoint. Modern Transformers supports an `image-text-to-text` task and multimodal chat templates; the exact model ID and message schema depend on the checkpoint ([Transformers task guide](https://huggingface.co/docs/transformers/tasks/image_text_to_text)).

Unlike classic CLIP scoring, this call generates a sequence of text tokens. The model conditions on visual features and the text request, but the produced answer remains a prediction. A model's confidence or fluent explanation does not guarantee that it detected the right object, read text correctly, or understood spatial relationships.

An example using the documented `AutoProcessor` / `AutoModelForImageTextToText` interface:

```python
import torch
from PIL import Image
from transformers import AutoProcessor, AutoModelForImageTextToText

model_id = "HuggingFaceTB/SmolVLM2-500M-Video-Instruct"  # Example; check model card compatibility.
processor = AutoProcessor.from_pretrained(model_id)
vision_chat_model = AutoModelForImageTextToText.from_pretrained(
    model_id,
    torch_dtype="auto",
    device_map="auto",
)
image = Image.open("example.jpg").convert("RGB")

messages = [{
    "role": "user",
    "content": [
        {"type": "image", "image": image},
        {"type": "text", "text": "Describe the main visible objects and their relationship."},
    ],
}]

inputs = processor.apply_chat_template(
    messages,
    add_generation_prompt=True,
    tokenize=True,
    return_dict=True,
    return_tensors="pt",
).to(vision_chat_model.device)

with torch.inference_mode():
    generated_ids = vision_chat_model.generate(**inputs, max_new_tokens=120)
new_tokens = generated_ids[:, inputs["input_ids"].shape[1]:]
print(processor.batch_decode(new_tokens, skip_special_tokens=True)[0])
```

Check that the checkpoint supports the specified architecture, image input schema, and hardware. Some processors expect image URLs or file paths rather than a PIL object; consult the model card and current model-specific examples. In hosted APIs, image payloads may be URLs, uploaded assets, or encoded image blocks, each with different limits and privacy implications.

### Better prompts and reliable use

A focused prompt can ask for a description, OCR, comparison, or a bounded visual question. Request uncertainty when the image is ambiguous, and avoid asking the model to infer private attributes or facts that are not visible. Break complex work into observable tasks when appropriate—for example, first request a description of visible text, then verify the extracted text.

Multimodal models can miss objects, misread text, confuse left/right relationships, and hallucinate plausible details. They can also reflect dataset biases. For high-stakes tasks, use domain-specific evaluation, source images, human review, and explicit abstention policies. Do not treat an answer as proof that the model perceived the image correctly.

## 12. Summary

- Vision Transformers split an image into patch tokens; CNNs remain useful and encode strong locality biases.
- CLIP learns aligned image and text vectors with a symmetric contrastive objective, enabling retrieval and zero-shot classification.
- Similarity in a shared embedding space is a ranking signal, not a truth probability or a generated caption.
- OpenCLIP provides an ecosystem of implementations/checkpoints; verify the exact checkpoint, preprocessing, and license.
- Generative vision-language systems connect image features to a language model. BLIP-2 uses a Q-Former bridge between frozen vision and language models.
- Preprocessing must match the checkpoint. Resolution and patch count trade visual detail against compute and memory.
- Captioning and multimodal chat are generative tasks; inspect outputs for unsupported claims, omissions, and bias.

## 13. Further Reading

- [Dosovitskiy et al. (2020): Vision Transformer](https://arxiv.org/abs/2010.11929)
- [Liu et al. (2021): Swin Transformer](https://arxiv.org/abs/2103.14030)
- [Radford et al. (2021): Learning Transferable Visual Models From Natural Language Supervision](https://arxiv.org/abs/2103.00020)
- [OpenCLIP repository](https://github.com/mlfoundations/open_clip)
- [Li et al. (2023): BLIP-2](https://proceedings.mlr.press/v202/li23q.html)
- [Hugging Face: image processors](https://huggingface.co/docs/transformers/image_processors)
- [Hugging Face: image-text-to-text](https://huggingface.co/docs/transformers/tasks/image_text_to_text)
