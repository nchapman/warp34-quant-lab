---
base_model:
- RadixArk/Qwen4-35B-A3B-Dflash2
- Qwen/Qwen4-35B-A3B
base_model_relation: quantized
license: apache-2.0
library_name: compressed-tensors
pipeline_tag: text-generation
inference: false
quantized_by: nchapman
tags:
- dflash2
- speculative-decoding
- block-diffusion
- draft-model
- compressed-tensors
- w4a16
- gptq
- hadamard
- warp34
---

# Qwen4-35B-A3B-Dflash2-W4A16-HGPTQ

A 4-bit quantized version of [RadixArk/Qwen4-35B-A3B-Dflash2](https://huggingface.co/RadixArk/Qwen4-35B-A3B-Dflash2), the 5-layer block-diffusion speculative drafter for `Qwen4-35B-A3B` (35B-A3B MoE). It proposes 7 upcoming tokens in parallel for the target model to verify in one pass.

## Quickstart

Built and optimized for [**warp34**](https://github.com/nchapman/warp34) (used alongside the target via `--draft-model`):

```bash
warp34 serve nchapman/Qwen4-35B-A3B-W4A16-HGPTQ \
  --draft-model nchapman/Qwen4-35B-A3B-Dflash2-W4A16-HGPTQ
```

> **Note:** vLLM is not yet supported for this checkpoint. Use `warp34` or Hugging Face `transformers` for now.

## About this quant

- **Only `0.38 GiB` in VRAM** (down from `0.74 GiB` in BF16, `1.94×` smaller) — negligible overhead alongside the target.
- **`3.51×` less memory bandwidth per draft step** (`145 MiB` vs. `510 MiB` of decoder weights read every 8-token block), keeping drafting overhead tiny.
- **Close to BF16 drafting behaviour:** `0.988` mean hidden-state cosine, `0.082` mean logit KL, `82.6%` top-1 agreement and `86.0%` top-16 candidate recall against the BF16 drafter, measured on live hidden states from the paired 4-bit target (`128` sequences, `896` drafted positions).
- **Candidate selector kept in BF16:** the `243 MiB` rank-256 / top-16 selector is preserved byte-for-byte, so candidate selection is untouched. Only the 45 decoder linears are 4-bit and the `fc` fusion projection is 8-bit.

**Pairs with:** [Qwen4-35B-A3B-W4A16-HGPTQ](https://huggingface.co/nchapman/Qwen4-35B-A3B-W4A16-HGPTQ).

> Acceptance length and end-to-end decode speedup were **not** measured for this quant; the numbers above are teacher-forced fidelity proxies, not serving benchmarks.

*Benchmarks, evaluation receipts, and quantization details: [Technical Report](TECHNICAL.md) · [`warp34-quant-lab`](https://github.com/nchapman/warp34-quant-lab).*
