# TurboQuant

Near-optimal vector quantization for LLM compression.

Implementation of **[TurboQuant: Online Vector Quantization with Near-optimal Distortion Rate](https://arxiv.org/abs/2504.19874)** by Zandieh, Daliri, Hadian & Mirrokni (Google Research / DeepMind, 2025).

## Results — Qwen3-4B (7.5 GB)

| Bit Width | Compressed Size | Ratio | Expected Quality Loss |
|-----------|----------------|-------|-----------------------|
| 4-bit | 2.5 GB | 3x | ~negligible |
| 2-bit | 1.6 GB | 4.7x | noticeable |

## How It Works

1. **Randomized Hadamard Rotation** — spreads weight information uniformly across coordinates so no single coordinate dominates quantization error
2. **Lloyd-Max Optimal Codebook** — computes optimal scalar quantization levels for the Beta distribution induced by rotation on the unit hypersphere
3. **Norm Preservation** — stores per-vector norms separately in fp32 for accurate reconstruction
4. **Block Quantization** — splits non-power-of-2 dimensions into blocks for efficient O(d log d) rotation

Two quantization modes:
- **TurboQuantMSE** (Algorithm 1) — minimizes reconstruction MSE
- **TurboQuantProd** (Algorithm 2) — unbiased inner-product preservation

## Install

```bash
pip install -e .

# With HuggingFace support
pip install -e ".[hf]"
```

## CLI Usage

```bash
# Compress a model
turboquant compress model.safetensors -o model.tqz -b 2

# Decompress
turboquant decompress model.tqz -o model_restored.safetensors

# Inspect compressed file
turboquant info model.tqz

# Benchmark
turboquant benchmark --dim 1024 --bits 2
```

## Python API

```python
from turboquant import TurboQuantMSE, compress_model, decompress_model

# Compress a safetensors file
stats = compress_model("model.safetensors", "model.tqz", bit_width=2, mode="mse")

# Decompress back to tensors
tensors = decompress_model("model.tqz")
```

## Custom .tqz Format

Compressed files use a binary format:
- **Header**: JSON metadata (tensor shapes, codebooks, offsets)
- **Body**: packed bit indices + codebooks + norms

## Requirements

- Python >= 3.10
- PyTorch >= 2.1
- numpy, safetensors, tqdm, click

## Paper

```
@article{zandieh2025turboquant,
  title={TurboQuant: Online Vector Quantization with Near-optimal Distortion Rate},
  author={Zandieh, Amir and Daliri, Amirhossein and Hadian, Ali and Mirrokni, Vahab},
  journal={arXiv preprint arXiv:2504.19874},
  year={2025}
}
```

## License

MIT
