# Machine Learning & Generative AI

A project based learning repository that follows a path from classical machine learning to generative models, transformers, and LLM application frameworks. It collects Jupyter notebooks, small Python experiments, and concise guides used to study the ideas by implementing and inspecting them.

The repository has grown beyond a prospective roadmap: the folders below describe work that is already present. Most material is exploratory and organized as independent lessons rather than as one installable Python package or a single end to end application.

## Repository map

| Path | What you will find |
| --- | --- |
| [`classic-ml/`](classic-ml/) | Three standalone notebooks on Lasso regression, PCA with SVC, and XGBoost. |
| [`generative-ai/`](generative-ai/) | The largest study collection, organized by model family and application. Includes notebooks, LLM guides, and supporting images. |
| [`gpt-from-scratch/`](gpt-from-scratch/) | A character-level bigram baseline and a small GPT implementation, with an interactive development notebook and `input.txt` training text. |
| [`langchain-crash-course/`](langchain-crash-course/) | Python examples of model calls, tool use, retrieval, dynamic prompts and models, and custom agent middleware. |
| [`langgraph-crash-course/`](langgraph-crash-course/) | Python examples of stateful graphs, conditional edges, and routing. The `workspace/` directory has its own README. |
| [`requirements.txt`](requirements.txt) | Shared baseline dependencies for the notebooks. Some lessons require additional packages or services. |

### Generative modeling directories

| Directory | Focus |
| --- | --- |
| [autoencoders/](generative-ai/autoencoders/) | Autoencoders, VAEs, conditional models, U-Net losses, and image or anomaly-detection exercises in `practice/`. Diagrams live in `notebook-images/`. |
| [autoregressive-models/](generative-ai/autoregressive-models/) | RNN and LSTM notebooks alongside PixelCNN image modeling. |
| [generative-adversarial-networks/](generative-ai/generative-adversarial-networks/) | GAN training variants, conditioning, progressive and style-based generation, and vector quantization. Includes a latent-walk animation. |
| [normalizing-flows/](generative-ai/normalizing-flows/) | Numbered lessons on flow foundations, RealNVP, and other flow variants. |
| [diffusion-models/](generative-ai/diffusion-models/) | Three lessons covering the forward process, schedules and reverse process, then U-Net training and sampling. |
| [transformers/](generative-ai/transformers/) | Attention and transformer blocks, a mini GPT on wine reviews, scaling analysis, and T5. |
| [multimodal/](generative-ai/multimodal/) | CLIP, text-conditioned diffusion, and Flamingo-style vision-language modeling. |
| [music-generation/](generative-ai/music-generation/) | MuseGAN and transformer approaches to music generation. |
| [world-models/](generative-ai/world-models/) | Car racing rollouts, visual VAEs, and an MDN-RNN with a controller. |

## Generative AI topics

The `generative-ai` collection currently covers:

- **Autoencoders:** standard and convolutional autoencoders, VAEs, conditional VAEs, U-Net losses, and practice notebooks for image generation, denoising, and anomaly detection.
- **Autoregressive models:** RNNs, LSTMs, and PixelCNN.
- **Generative adversarial networks:** GANs, WGAN-GP, conditional GANs, ProGAN, StyleGAN, SAGAN/BigGAN, and VQGAN.
- **Normalizing flows:** foundations, RealNVP, and other flow variants.
- **Diffusion:** forward and reverse processes, noise schedules, U-Net training, and sampling.
- **Transformers and language models:** attention, a mini GPT trained on wine reviews, GPT scaling, T5, tokenization, embeddings, and transformer inspection.
- **Multimodal and creative models:** CLIP, text-conditioned diffusion, Flamingo-style vision-language modeling, music generation, and world models with a visual VAE and MDN-RNN.

The notebooks often include rendered outputs and supporting assets. Dataset and hardware needs vary by notebook, so start with the notebook itself before assuming every example can run with the shared environment alone.

## Getting started

Most lessons are Jupyter notebooks. From the repository root, create a virtual environment and install the shared dependencies:

```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install --upgrade pip
pip install -r requirements.txt
jupyter lab
```

On macOS or Linux, activate the environment with `source .venv/bin/activate`. Open a notebook from the folder you want to explore and run its cells in order. Some notebooks use datasets, pretrained weights, optional packages, or accelerator-specific features that are not covered by the shared requirements. Follow the imports and setup notes in that notebook, and adjust the PyTorch installation for your hardware where needed.

The repository also has a few runnable Python examples. Run them from their own directories when they use relative file paths, for example:

```powershell
cd gpt-from-scratch
python bigram.py
```

The GPT scripts read `input.txt` from the current directory. The LangChain and LangGraph examples use external model providers; configure the corresponding API credentials in a local `.env` file before running them. `.env` files are ignored by Git and should not be committed.

## LLM application examples

The two crash-course folders complement the modeling notebooks with application-level examples:

- `langchain-crash-course/` includes basic model interaction, a retrieval example with FAISS, multi-step examples, dynamic model and system prompt selection, and custom agent middleware.
- `langgraph-crash-course/` demonstrates a small stateful graph, conditional edges and routing. Its `workspace/` folder contains a separate workspace README.
- `gpt-from-scratch/` builds from a character-level bigram model to a small decoder-only GPT. `gpt-dev.ipynb` is the interactive counterpart to the Python implementation.

These examples are learning exercises and may depend on provider SDKs that are not in the shared `requirements.txt`. Check the imports in the individual script and install its additional dependencies in the same environment. Provider model names and APIs may also need updating over time.

## Suggested paths through the material

- **Start with classical ML:** explore `classic-ml/` for compact examples using familiar tabular datasets and scikit-learn tools.
- **Learn generative building blocks:** move through `generative-ai/autoencoders/`, then choose a model family such as GANs, flows, autoregressive models, or diffusion.
- **Study language models:** follow tokenization and embeddings in `generative-ai/llm/`, then attention and transformer notebooks in `generative-ai/transformers/`. Compare those with the character-level implementation in `gpt-from-scratch/`.
- **Explore applications:** continue with the LangChain and LangGraph examples after the underlying model and prompt concepts are familiar.

Folders are grouped by topic, but the notebooks are not guaranteed to form a strict sequence. Use filenames and the opening markdown cells to choose an entry point, and treat training times, dataset paths, and available accelerator support as notebook-specific.

## Project status

This is a personal, evolving study repository. Notebooks vary in completeness, compute requirements, and reproducibility; they are intended as practical notes and experiments rather than a supported library or a promise that every notebook runs unchanged in every environment. The README describes the current contents and can evolve as more experiments are added.
