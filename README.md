# GPT from Scratch

This repository contains educational implementations of Generative Pre-trained Transformers (GPT) in PyTorch. It progresses from a basic character-level model to more advanced features like Byte Pair Encoding (BPE) and Key-Value (KV) caching.

## Setup

1. Install dependencies:
   ```bash
   pip install torch tiktoken requests
   ```

2. Download the dataset (Tiny Shakespeare):
   ```bash
   python prepare_data.py
   ```

## Files

- **`prepare_data.py`**: Downloads the Tiny Shakespeare dataset.
- **`model.py`**: A clean, standalone reference implementation of the GPT architecture.
- **`gpt_with_flash_attn.py`**: A character-level GPT model. Includes Flash Attention optimization.
- **`train_gpt_bpe.py`**: A GPT model using BPE tokenization (via `tiktoken`), similar to GPT-2.
- **`train_gpt_kv.py`**: A GPT model implementing Key-Value (KV) caching for efficient inference generation.

## Usage

To train a model, simply run the corresponding script, for example:

```bash
python gpt_with_flash_attn.py
```