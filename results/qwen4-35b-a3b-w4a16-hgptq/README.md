---
base_model: Qwen/Qwen4-35B-A3B
base_model_relation: quantized
license: apache-2.0
library_name: transformers
quantized_by: nchapman
tags:
- gptq
- hadamard
- w4a16
- moe
- compressed-tensors
- vllm
- warp34
---

# Qwen4-35B-A3B-W4A16-HGPTQ

A 4-bit quantized version of [Qwen/Qwen4-35B-A3B](https://huggingface.co/Qwen/Qwen4-35B-A3B), Qwen's 35B-A3B Mixture-of-Experts multimodal model (`40` hybrid GatedDeltaNet + QSA-Indexed-Attention layers, `256` routed experts, 4-stream hyper-connections, `20.5B`-parameter Layer-1 N-gram PLE table, vision tower, and built-in Multi-Token Prediction speculative drafter).

## Quickstart

Built and optimized for [**warp34**](https://github.com/nchapman/warp34) (1× 24 GB GPU with tiered MoE + `mmap` PLE or 2× 24 GB GPUs):

```bash
warp34 serve nchapman/Qwen4-35B-A3B-W4A16-HGPTQ
```

Also runs in **vLLM** (`0.34+`):

```bash
vllm serve nchapman/Qwen4-35B-A3B-W4A16-HGPTQ --trust-remote-code
```

## About this quant

- **`3.5×` smaller than BF16** (`30.24 GiB` safetensors total vs. `105.84 GiB` in BF16): `19.51 GiB` active model (`17.39 GiB` 40-layer MoE trunk + `1.44 GiB` embed/`W8_g64` head + `0.46 GiB` Native MTP + `0.22 GiB` vision) + `10.73 GiB` compressed 4-bit Layer-1 N-gram lookup table streamed via `mmap`.
- **Full-model 4-bit calibration:** Quantizes all 256 routed experts per layer, shared experts, attention/GDN layers, vision tower, Native MTP drafter, and the `41 GB` Layer-1 PLE N-gram table (`Custom-LUT4` `g32`, down to `10.73 GiB`).
- **Near-BF16 assistant & multimodal fidelity:** On assistant output tokens across `probe-v4` (`591k` tokens), perplexity shifts `2.6251 → 2.6385` (`+0.51%`) with `0.0600` mean KL and `93.50%` top-1 agreement (`95.36% / 94.70%` isolated/E2E vision top-1 on `vision-probe-v2` and `92.55%` isolated MTP top-1 agreement).
- **Optimized for [`warp34`](https://github.com/nchapman/warp34):** Includes pre-computed hot-expert cache rankings (`static_hot_cache_rankings.json`) and preserves Qwen4's native Python chat/tool encoder (`encoding_qwen4.py`, `processing_qwen4.py`, `tokenization_qwen4.py`).

*Benchmarks, evaluation receipts, and quantization details: [Technical Report](TECHNICAL.md) · [`warp34-quant-lab`](https://github.com/nchapman/warp34-quant-lab).*
