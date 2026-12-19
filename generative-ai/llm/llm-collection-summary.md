# LLM Study Collection: A Practical Summary

This guide distills the Markdown lessons and notebooks in this directory. The guides explain concepts and trade-offs, while the numbered notebooks demonstrate related workflows. The file names below link directly to the material. The numbered order is a useful learning path, although some guides have no dedicated notebook and some notebooks require substantial downloads or hosted services.

## Reading the collection

Start with tokenization and the Transformer forward pass. Continue with classification and topic discovery, then study prompting, application workflows, retrieval, and multimodal models. The final lessons cover training and adaptation. Run notebooks selectively after reading their setup notes and checking resource requirements.

## Foundations

### Language models and representations

- [large-language-models-guide.md](large-language-models-guide.md) introduces language AI, attention, model families, training stages, scaling, applications, and responsible use. Focus on the next-token objective and the distinction between pretraining, instruction tuning, and preference optimization. Model size alone is a poor selection criterion.
- [tokens-and-embeddings-guide.md](tokens-and-embeddings-guide.md) explains tokenization, lookup vectors, contextual representations, text embeddings, Word2Vec, and recommendation embeddings. Pay attention to the training objective behind a vector space and to the difference between token IDs and meaningful similarity.
- [01-tokens-and-embeddings-demo.ipynb](01-tokens-and-embeddings-demo.ipynb) makes token IDs, vector lookup, similarity, and recommendation ranking visible with small examples. Compare the toy vectors with the tokenizer and generation examples. The toy similarities are illustrative.

### Inside the Transformer

- [looking-inside-large-language-models.md](looking-inside-large-language-models.md) follows token IDs through attention, feed-forward layers, logits, and decoding. It also covers KV caching, RoPE, efficient attention, and alternative architectures. Track which improvements reduce memory traffic, cache size, or computation.
- [02-looking-inside-transformer-demo.ipynb](02-looking-inside-transformer-demo.ipynb) inspects a small causal model, hidden states, logits, decoding settings, attention masks, and caching. Watch the tensor shapes and distinguish parallel processing of known tokens from sequential generation. The base model is a continuation model.
