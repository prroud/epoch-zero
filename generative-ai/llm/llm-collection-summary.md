# LLM Study Collection: A Practical Summary

This guide distills the Markdown lessons and notebooks in this directory. The guides explain concepts and trade-offs, while the numbered notebooks demonstrate related workflows. The file names below link directly to the material. The numbered order is a useful learning path, although some guides have no dedicated notebook and some notebooks require substantial downloads or hosted services.

## Reading the collection

Start with tokenization and the Transformer forward pass. Continue with classification and topic discovery, then study prompting, application workflows, retrieval, and multimodal models. The final lessons cover training and adaptation. Run notebooks selectively after reading their setup notes and checking resource requirements.

## Foundations

### Language models and representations

- [large-language-models-guide.md](01-foundations/large-language-models-guide.md) introduces language AI, attention, model families, training stages, scaling, applications, and responsible use. Focus on the next-token objective and the distinction between pretraining, instruction tuning, and preference optimization. Model size alone is a poor selection criterion.
- [tokens-and-embeddings-guide.md](01-foundations/tokens-and-embeddings-guide.md) explains tokenization, lookup vectors, contextual representations, text embeddings, Word2Vec, and recommendation embeddings. Pay attention to the training objective behind a vector space and to the difference between token IDs and meaningful similarity.
- [01-tokens-and-embeddings-demo.ipynb](01-foundations/01-tokens-and-embeddings-demo.ipynb) makes token IDs, vector lookup, similarity, and recommendation ranking visible with small examples. Compare the toy vectors with the tokenizer and generation examples. The toy similarities are illustrative.

### Inside the Transformer

- [looking-inside-large-language-models.md](01-foundations/looking-inside-large-language-models.md) follows token IDs through attention, feed-forward layers, logits, and decoding. It also covers KV caching, RoPE, efficient attention, and alternative architectures. Track which improvements reduce memory traffic, cache size, or computation.
- [02-looking-inside-transformer-demo.ipynb](01-foundations/02-looking-inside-transformer-demo.ipynb) inspects a small causal model, hidden states, logits, decoding settings, attention masks, and caching. Watch the tensor shapes and distinguish parallel processing of known tokens from sequential generation. The base model is a continuation model.

## Understanding and directing text

### Classification

- [text-classification-with-language-models.md](02-classification/text-classification-with-language-models.md) compares TF–IDF, task-specific encoders, embedding classifiers, zero-shot approaches, and generative labels. Define the label boundaries and error costs first. Examine per-class metrics and preserve a held-out evaluation set.
- [03-text-classification-demo.ipynb](02-classification/03-text-classification-demo.ipynb) compares methods on Rotten Tomatoes reviews, including a classical baseline, a pretrained classifier, embeddings, and optional generation. Compare on the same examples and inspect ambiguous reviews. Hosted inference is optional.

### Clustering and topics

- [text-clustering-and-topic-modeling.md](03-topic-modeling/text-clustering-and-topic-modeling.md) explains embeddings, dimensionality reduction, clustering, c-TF-IDF, and BERTopic representations. Check original documents and outliers before interpreting topic labels. A two-dimensional plot can distort distances.
- [04-text-clustering-and-topic-modeling-demo.ipynb](03-topic-modeling/04-text-clustering-and-topic-modeling-demo.ipynb) builds topics from arXiv abstracts with UMAP, HDBSCAN, and BERTopic, then explores representation refinement. Inspect cluster sizes and representative abstracts; generated labels are hypotheses to review.

### Prompt engineering

- [prompt-engineering-guide.md](04-prompting/prompt-engineering-guide.md) covers model selection, decoding, prompt components, examples, chains, reasoning methods, and structured output. Specify the task and evidence, then validate the result. Agreement among samples can repeat a shared error.
- [05-prompt-engineering-demo.ipynb](04-prompting/05-prompt-engineering-demo.ipynb) assembles prompts and demonstrates zero-shot and few-shot messages, staged processing, sampling, candidate exploration, and JSON checks. Local model loading is disabled by default; several exercises use synthetic fixtures.

## Building applications

### Generation workflows

- [advanced-text-generation-techniques-and-tools.md](05-generation-workflows/advanced-text-generation-techniques-and-tools.md) covers quantization, LangChain prompt chains, conversation state, and agents. Notice how weight memory differs from total runtime memory. Choose a fixed chain for known steps and an agent when tool selection is needed.
- [06-advanced-text-generation-demo.ipynb](05-generation-workflows/06-advanced-text-generation-demo.ipynb) shows model calls, prompt composition, history strategies, checkpointing, and a tool-using agent. Hosted calls need an API key, while local quantization depends on hardware and runtime support. Inspect tool calls and their results.

### Search and grounded answers

- [semantic-search-and-rag.md](06-rag/semantic-search-and-rag.md) explains lexical and dense retrieval, reranking, grounding, and evaluation. Look for failure points in parsing, chunking, retrieval, and generation. A citation needs to support the associated claim.
- [07-semantic-search-and-rag-demo.ipynb](06-rag/07-semantic-search-and-rag-demo.ipynb) compares BM25 and embeddings on a small corpus, adds reranking and grounded generation, and introduces rank fusion and retrieval metrics. The small example illustrates mechanics. Hosted Cohere calls require credentials and may incur costs.

### Images and language

- [multimodal-large-language-models.md](07-multimodal/multimodal-large-language-models.md) introduces vision tokens, CLIP and OpenCLIP, BLIP-2, captioning, and visual chat. Distinguish shared-space similarity from generated descriptions. Check preprocessing and image resolution against the checkpoint.
- [08-multimodal-models-demo.ipynb](07-multimodal/08-multimodal-models-demo.ipynb) compares image and text embeddings, then demonstrates captioning, visual questions, and a simple conversation. BLIP-2 can require substantial memory. Inspect captions for details unsupported by the image.

## Training and adaptation

### Text embeddings

- [creating-text-embedding-models.md](08-embedding-training/creating-text-embedding-models.md) explains contrastive learning, SBERT, loss selection, evaluation, Augmented SBERT, and TSDAE. Watch for false negatives and evaluate on held-out task data. Changing the encoder requires rebuilding stored vectors.
- [09-creating-text-embedding-models-demo.ipynb](08-embedding-training/09-creating-text-embedding-models-demo.ipynb) establishes an embedding baseline, prepares contrastive pairs, trains with in-batch negatives, and demonstrates teacher labels and denoising adaptation. Compare before and after on the same evaluation split.

### Representation models

- [fine-tuning-representation-models-for-classification.md](09-representation-fine-tuning/fine-tuning-representation-models-for-classification.md) covers full and frozen-encoder tuning, SetFit, continued masked-language-model training, and named-entity recognition. Check label alignment for subwords and assess entity spans as well as tokens.
- [10-fine-tuning-representation-models-demo.ipynb](09-representation-fine-tuning/10-fine-tuning-representation-models-demo.ipynb) adapts BERT to movie reviews, compares frozen layers and few-shot training, and prepares NER labels. Small training subsets make results sensitive to the selected examples.

### Generative models

- [fine-tuning-generation-models.md](10-generation-fine-tuning/fine-tuning-generation-models.md) distinguishes supervised instruction tuning, LoRA and QLoRA, reward modeling, and DPO. Pay attention to data formatting, preference quality, and evaluation of generated responses.
- [11-fine-tuning-generation-models-demo.ipynb](10-generation-fine-tuning/11-fine-tuning-generation-models-demo.ipynb) prepares instruction and preference data, trains and merges adapters, and inspects the DPO objective. Its QLoRA workflow requires a compatible CUDA setup and substantial download and training resources.

## Choosing a starting point

| Goal | Start with | What to inspect |
| --- | --- | --- |
| Understand generation | Tokenization and Transformer lessons | Token IDs, logits, causal masks, and decoding settings |
| Label text | Classification lessons | Label definitions, per-class errors, and a held-out split |
| Discover themes | Clustering and topic modeling | Representative documents, noise, and topic stability |
| Build an assistant | Prompting, generation workflows, and RAG | Prompt contracts, retrieved evidence, and output validity |
| Work with images | Multimodal lessons | Matching preprocessing and support for generated descriptions |
| Adapt a model | The three training lessons | Baselines, data splits, resource needs, and regressions |

## Lessons to carry forward

Start with a simple baseline and measure the outcome on representative examples. Embedding similarity, fluent text, and agreement between samples all require task-specific interpretation. Keep training and evaluation data separate, record model and library versions, and inspect failures alongside aggregate metrics. Notebook outputs can vary with hardware, model revisions, sampling, and service availability.

This summary covers the other Markdown guides and all numbered notebooks present in the directory. Read each guide for the full explanation and its notebook for the corresponding hands-on exercise.
