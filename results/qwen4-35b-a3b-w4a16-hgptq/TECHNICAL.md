# Qwen4-35B-A3B W4A16-HGPTQ: H200 run

Quantized `Qwen/Qwen4-35B-A3B` revision `c06f0c19d9411aba77f8d5948f69ae825c7161cb` on one NVIDIA H200 NVL. The checkpoint, including its tokenizer and routing profiles, is **30.28 GiB** (51 safetensors files, 96,968 indexed tensors). Quantization took 39 min 56 s. No weights are stored in this repository.

The streaming pipeline used `data/calib-cascade-v1.jsonl` (999 samples, 4,096-token cap), group-64 GPTQ with a 64-wide Hadamard transform, and 4-bit Custom-LUT4 for all 128 n-gram embedding shards. The native Qwen4 Python processor was loaded from the pinned base. Its asset hashes are in [rot_receipt.json](rot_receipt.json); `template_sha` refers to the separate compatibility template, not the native encoder.

## Teacher-forced comparison against BF16

| Text set | Rows | Tokens | BF16 PPL | W4 PPL | PPL change | Mean KL | Weighted KL |
|---|---:|---:|---:|---:|---:|---:|---:|
| `probe-v4` | 378 | 844,884 | 11.9352 | 12.0187 | +0.699% | 0.239160 | 0.176326 |
| `probe-guard` | 76 | 20,390 | 64.1105 | 65.2091 | +1.714% | 0.242559 | 0.328535 |

| Component | Rows | Scored tokens | Isolated top-1 agreement | End-to-end top-1 agreement | End-to-end mean KL |
|---|---:|---:|---:|---:|---:|
| Native MTP | 32 | 11,776 | 92.55% | 76.60% | 0.324087 |
| `vision-probe-v2` | 96 | 302 | 95.36% | 94.70% | 0.198357 |
| `vision-guard-v2` | 48 | 135 | 91.11% | 86.67% | 0.606797 |

The main text perplexity shift is small, but it hides larger distribution shifts (e.g. mean KL of 0.829 on `conversational_agent`). Vision guard and end-to-end MTP are weaker than isolated component tests. MTP compares the draft branch on reference versus quantized trunk states with a common BF16 output head; top-1 agreement is **not** a speculative-decoding acceptance rate. These are streaming probe results, not generation benchmarks or a vLLM loading test. [Full metrics, including domain breakdowns](probe_results.json).

For role-separated text fidelity, BF16 parity controls, MTP draft-versus-target measurements and decoded vision guard checks, see the [follow-up investigation](diagnostics/FINDINGS.md). These measurements use the same weights and do not replace the original all-token receipts.

## Reproduce

Run `mise run setup` and `mise run setup-kernels` first. Materialize the vision datasets with `mise run build-vision-data` if needed. The native encoder requires the registered `qwen4-35b` key; the exported root processor also requires `trust_remote_code=True`.

```sh
out=out/Qwen4-35B-A3B-W4A16-HGPTQ
mise run quantize -- --model qwen4-35b --output-dir "$out"
mise run probe -- --model qwen4-35b --quant "$out" --eval-mtp \
  --eval-vision data/vision-probe-v2 --eval-vision-guard data/vision-guard-v2 \
  --output-json runs/qwen4-35b-release/probe_results.json
```
