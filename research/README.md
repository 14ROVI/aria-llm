# Aria LLM research

Aria is a small English language model to be trained from scratch on the Radeon RX 9070 XT. The first goal is to generate short story continuations and measure how well the model predicts the next token in held-out stories.

## Local setup

- **Ubuntu and WSL.** Ubuntu 26.04.1 LTS runs in WSL 2 mode. The installed Windows WSL package reports version 3.0.5.0. From the project directory in Windows, open Ubuntu with `wsl.exe -d Ubuntu`. [Microsoft WSL commands](https://learn.microsoft.com/en-us/windows/wsl/basic-commands)
- **GPU and ROCm.** The Radeon RX 9070 XT uses AMD Adrenalin 26.11.2 on Windows. The project's `.venv` contains AMD's ROCm 10.2.0 and PyTorch 2.15.0 wheels for `gfx1201`, the GPU's architecture target. The PyTorch wheel also required Ubuntu's `libgomp1` package. [AMD driver release notes](https://www.amd.com/en/resources/support-articles/release-notes/RN-RAD-WIN-26-11-2.html) · [AMD PyTorch installation guide](https://rocm.docs.amd.com/projects/ai-ecosystem/en/latest/frameworks/pytorch/install.html?rocm-ver=10.2.0)
- **Python and dependencies.** uv 0.13.10 installed Python 3.14.10. `.python-version` selects Python 3.14, `pyproject.toml` declares the dependencies and AMD package index, and `uv.lock` records the resolved versions. [Managing Python with uv](https://docs.astral.sh/uv/guides/install-python/)
- **GPU verification.** A PyTorch forward pass, backward pass, and AdamW weight update completed on the Radeon. ROCm reported that detailed GPU profiling was unavailable in this setup.

From the project directory in Ubuntu, sync the environment and check GPU detection:

```bash
uv sync --locked --managed-python
uv run --locked python -c 'import torch; print(torch.__version__); print(torch.cuda.get_device_name() if torch.cuda.is_available() else "GPU unavailable")'
```

PyTorch uses `torch.cuda` and `device="cuda"` for ROCm devices too. [PyTorch HIP semantics](https://docs.pytorch.org/docs/main/notes/hip.html)

## Training data

The full TinyStories dataset is saved under `data/tinystories/`. It contains about 2.12 million short English training stories. The four training Parquet files are under `train/` and the official validation file is under `validation/`. Together they occupy 1.00 GB. All five files matched the published SHA-256 checksums. Git ignores the dataset directory. [TinyStories dataset card](https://huggingface.co/datasets/roneneldan/TinyStories) · [Parquet files](https://huggingface.co/datasets/roneneldan/TinyStories/tree/refs%2Fconvert%2Fparquet/default)

## First training experiment

1. Take a reproducible sample of about 50,000 training stories and 1,000 stories from the official validation split. Record the sampling seed.
2. Fit a tokenizer on the training sample, then use it to encode both splits. Add an end-of-story token and check a few encode and decode examples.
3. Train a small decoder-only Transformer to predict the next token. For the sequence `Once upon a time`, the inputs can be `Once upon a` and the targets `upon a time`. Causal attention lets each prediction use tokens up through its input position. [Causal language modeling](https://huggingface.co/docs/transformers/tasks/language_modeling)
4. Track validation loss and generate continuations from the same held-out story openings at several checkpoints. Record the model size, number of tokens processed, runtime, and generated samples.

## Learning resources

1. Start with the TinyStories paper. Read the abstract and sample generations to see what the authors measured and what small models could produce. [Eldan and Li, TinyStories](https://arxiv.org/abs/2305.07759)
2. Work through byte-pair encoding by hand on a few words, then compare the result with the course example. [Hugging Face LLM Course on BPE](https://huggingface.co/learn/llm-course/en/chapter6/5)
3. Follow the GPT walkthrough from token batches through self-attention to text generation. [Andrej Karpathy's Build GPT from scratch](https://www.youtube.com/watch?v=kCc8FmEb1nY)
4. Use the PyTorch tutorial to trace how a loss becomes a weight update and how the validation loop measures progress. [PyTorch optimization tutorial](https://docs.pytorch.org/tutorials/beginner/basics/optimization_tutorial)

## Model architecture reading path

### Attention foundations

1. **Queries, keys, and values.** A token's query scores the available keys, and the resulting weights determine how much of each value contributes to the output. Start with Section 3.2 of the original paper, then look at how PyTorch applies the causal mask with `is_causal=True`. [Attention Is All You Need](https://arxiv.org/abs/1706.03762) · [PyTorch scaled dot product attention](https://docs.pytorch.org/docs/main/generated/torch.nn.functional.scaled_dot_product_attention.html)
2. **Position information.** Rotary position embeddings (RoPE) rotate queries and keys according to their positions, letting attention scores depend on the distance between tokens. [RoFormer paper](https://arxiv.org/abs/2104.09864)
3. **The key-value cache.** During generation, the model stores and reuses keys and values for earlier tokens. Learn how this saves computation and consumes memory as the sequence grows. [Hugging Face guide to caching](https://huggingface.co/docs/transformers/en/cache_explanation)
4. **Grouped-query attention.** Multiple query heads share a key-value head. Figure 1 compares multi-head, multi-query, and grouped-query attention. [GQA paper](https://arxiv.org/abs/2305.13245)

### Published lab architectures

Mixture of experts (MoE) adds a router that sends each token to a subset of the feed-forward networks in a layer. When comparing models, look for both the total parameter count and how many parameters are active per token. [Google's Switch Transformers paper](https://arxiv.org/abs/2101.03961)

- **Meta Llama 3.** Section 3.2 describes a dense decoder-only Transformer with grouped-query attention. Table 3 shows how depth, width, and head counts vary across model sizes. [The Llama 3 Herd of Models](https://arxiv.org/html/2407.21783)
- **OpenAI gpt-oss.** The model card describes MoE blocks and an attention pattern that alternates between a local window and attention across the full available context. [gpt-oss architecture](https://deploymentsafety.openai.com/gpt-oss/architecture)
- **DeepSeek-V3.** Section 2.1 shows how multi-head latent attention (MLA) compresses the keys and values stored for generation. It also describes how DeepSeek routes tokens to experts. [DeepSeek-V3 technical report](https://arxiv.org/html/2412.19437)
- **Alibaba Qwen3-Next.** The model card diagrams a hybrid that interleaves recurrent Gated DeltaNet layers with gated attention layers and uses MoE in both. [Qwen3-Next model card](https://huggingface.co/Qwen/Qwen3-Next-80B-A3B-Thinking)

### Experimental looped models

A looped Transformer can apply the same block of layers multiple times to refine its hidden states. Taking more passes increases computation while reusing the block's learned weights.

1. **Universal Transformers.** Start with Figure 1 to see how a shared transformation refines token representations over repeated passes. [Dehghani et al.](https://arxiv.org/abs/1807.03819)
2. **Recurrent depth in a language model.** Figure 1 shows how a pretrained model changes its results when allowed more passes through its recurrent block at inference time. [Geiping et al.](https://arxiv.org/abs/2502.05171)
3. **Loops with sparse experts.** This preprint studies how experts can change between loop passes and how early exits trade computation for quality. [Sparse Layers Are Critical to Scaling Looped Language Models](https://arxiv.org/abs/2605.09165)

For a later Aria experiment, compare a standard stack and a shared-block model on TinyStories. Keep the tokenizer and validation data fixed. Record parameter counts, validation loss, and generation time at different numbers of passes.

## Research log

**29 November 2026.** Set up the Ubuntu training environment, verified a GPU weight update, and downloaded TinyStories. The first data exercise is to inspect a few stories and measure how long they are in tokens.

For each new entry, record the date, the question or experiment, the source or settings, what you observed, and the next question.
