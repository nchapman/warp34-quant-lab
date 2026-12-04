# Qwen4-35B-A3B-Dflash2-W4A16-HGPTQ — Technical Report

4-bit Hadamard + GPTQ (`W4A16`, group size 64) quantization of
[`RadixArk/Qwen4-35B-A3B-Dflash2`](https://huggingface.co/RadixArk/Qwen4-35B-A3B-Dflash2)
(revision `cb9d9b21871526620506c9a6fb4d3f5ffff1bdc7`), the 5-layer block-diffusion speculative
drafter for [`Qwen/Qwen4-35B-A3B`](https://huggingface.co/Qwen/Qwen4-35B-A3B), calibrated against
[`nchapman/Qwen4-35B-A3B-W4A16-HGPTQ`](https://huggingface.co/nchapman/Qwen4-35B-A3B-W4A16-HGPTQ).

It shrinks the drafter from **753.71 MiB to 389.18 MiB** (1.94×) and cuts the decoder weights read
on every 8-token draft block by **3.51×** (510.00 MiB → 145.47 MiB).

## Drafter architecture

`DFlash2DraftModel`, 395,158,784 parameters across 81 BF16 tensors (matches the upstream card).

| Property | Value |
| --- | --- |
| Draft layers | 5 causal GQA layers |
| Hidden size | 2048 |
| Query / KV heads | 16 / 2, `head_dim` 128 |
| Attention | sliding window 2048 |
| Verification width | 8 tokens (1 anchor + 7 proposals) |
| Dynamic convolution | 2 taps, group width 16 |
| Candidate selector | rank 256, top-16 |
| Auxiliary target layers | `[19, 23, 27, 31, 35]` (zero-based block IDs) |
| `mask_token_id` | 248077 |

The drafter has no embedding or output head of its own (`has_embed_tokens: false`); it reads the
target's token embedding and `lm_head`.

## Target conditioning: hyper-connection stream mean

Qwen4's text stack carries **4 hyper-connection residual streams** per position, laid out
HC-outer / HS-inner, so a completed block's output is `[..., 4 × 2048] = [..., 8192]`.
DFlash2 was trained on the **stream mean** of each completed zero-based block output, not the raw
stack. The five taps are reduced and concatenated to `5 × 2048 = 10240`, matching
`fc.weight` `[2048, 10240]`:

```python
h.unflatten(-1, (hc_count, hidden_size)).float().mean(dim=-2).to(h.dtype)
```

This matches SGLang's DFlash2 capture path
(`hidden_states.unflatten(-1, (hc_count, hidden_size)).mean(dim=-2)`, asserted against
`hc_count * hidden_size`), and the independent `stream_mean` reductions documented by kapitsa
(`dflash_config.target_hidden_reduction`) and ninferpro (`hyper_connection_stream_mean`).
Without the reduction the fused `fc` input would be 4× too wide (`40960` vs `10240`).

Because `fc` is followed by a plain RMSNorm, a uniform rescale of all taps (e.g. sum instead of
mean) is normalized away; what matters is the per-stream averaging and the block indexing.
Features are captured from the *completed* block residual (after both mixer and FFN additions),
which is HF `hidden_states[i + 1]` for block `i`.

## Calibration

- **Data:** `data/calib-cascade-qwenfinals.jsonl`, 128 sequences, `max_seq_length` 1024.
- **Target states:** live hidden states from the paired 4-bit target, captured by streaming the
  target layer-by-layer (`_stream_forward_qwen4_exp_states` with `aux_layer_ids`).
- **Recipe:** 64×64 Walsh–Hadamard input rotation + Cholesky GPTQ, `group_size=64`,
  `actorder="static"`, `dampening_frac=0.01`.

### Why streaming capture was required

The paired target stores its 20.5B-parameter Layer-1 N-gram PLE bank as `Custom-LUT4`
(`weight_packed` / `weight_scale` / `weight_lut`), which the generic compressed-tensors loader
cannot materialize. A full BF16 decompression of the target would also need ~105 GiB, which does
not fit alongside calibration on the 121 GiB GB10 used here. The streaming walk holds one decoder
layer at a time and gathers only the PLE rows each sequence needs; peak resident memory during
capture was **31 GiB**.

## Quantized modules

**45 decoder linears, `W4A16-HGPTQ`, `group_size=64`, `hadamard_block_size=64`, `actorder="static"`**
(470.00 MiB → 124.84 MiB, 3.76×):

- Per layer (×5): `self_attn.{q,k,v,o}_proj`, `mlp.{gate,up,down}_proj` — 35 modules.
- Per layer (×5): `attention_conv.kernel_projection` and `mlp_conv.kernel_projection`, both
  `[512, 2048]` — 10 modules. The base conv kernels `attention_conv.base_kernel` and
  `mlp_conv.base_kernel`, both `[2, 2, 2048]`, stay BF16.

**`fc.weight` `[2048, 10240]` → unrotated `W8_g64`** (40.00 MiB → 20.63 MiB), the 5-tap target
feature fusion projection.

**Preserved in BF16:**

- `candidate_selector.{hidden_projection.weight [256, 2048], predecessor_codebook [248320, 256],
  successor_codebook [248320, 256]}` — 243.50 MiB, verified **byte-identical** to the source and
  listed in `ignore: ["re:(?:^|.*\\.)candidate_selector\\..*$"]`.
- All norms, conv base kernels, and scalar parameters.

`_assert_packed_alignment` passed on the stamped checkpoint.

## Fidelity

BF16 vs quantized drafter on identical live target hidden states, `data/probe-v4.jsonl`,
128 sequences / 896 drafted positions (positions 1..7 of each block, i.e. the mask positions),
logits through the target's `lm_head`.

| Metric | Value |
| --- | --- |
| Hidden mean cosine | 0.988385 |
| Hidden min cosine | 0.951923 |
| Mean logit KL (BF16 ‖ W4) | 0.082346 |
| Top-1 agreement | 0.825893 |
| Top-16 recall | 0.860212 |

A 32-sequence run gave 0.987496 / 0.082135 / 0.84375 / 0.847935, confirming the estimate is stable.

### `fc` precision A/B

| Arm | Size (GiB) | Mean KL | Top-1 | Top-16 recall |
| --- | ---: | ---: | ---: | ---: |
| `fc` `W8_g64` (shipped) | 0.3801 | 0.082346 | 0.825893 | 0.860212 |
| `fc` BF16 | 0.3990 | 0.081766 | 0.830357 | 0.861328 |

Keeping `fc` in BF16 buys +0.45 pp top-1 for +19 MiB. The shipped arm keeps `fc` at `W8_g64` for
the smaller footprint, matching the recipe chosen for the sibling Flash-Next drafter.

### Feature-pipeline sanity check

The BF16 drafter's unary top-1 accuracy against the *true* continuation on 16 probe sequences was
0.25 / 0.50 / 0.19 / 0.13 / 0.19 / 0.25 / 0.25 across positions 1..7 (mean draft entropy 2.75 nats),
i.e. ~6×10⁴ above the 4×10⁻⁶ chance level — the captured features carry real predictive signal.
This unary path deliberately ignores the candidate selector, which is what produces the upstream
card's acceptance lengths.

## Caveats

- **Acceptance length and decode speedup were not measured.** All numbers above are teacher-forced
  fidelity proxies. The upstream card's AL figures (4.354 pooled at T=1.0) were measured on GB300
  against the NVFP4 target `RadixArk/Qwen4-35B-A3B-NVFP4` in SGLang, a different target build and
  serving stack.
- **Target build differs from training.** The drafter was trained against the NVFP4 target; this
  quant is calibrated and probed against our `W4A16-HGPTQ` target. Both arms of every comparison
  see identical features, so the reported deltas isolate drafter quantization error.
- **Harness differs from the `tau`-based sibling reports.** The `27B` and `Flash-Next` drafter
  reports quote acceptance length ($\tau$) from a separate ad-hoc harness over many blocks per
  sequence (`14,336` drafted tokens); those numbers are not directly comparable to the
  `probe-dflash2` metrics here. Under this probe's metric family the result sits in family with the
  `Ornith-1.5` DFlash drafters (hidden cos `0.9879` / top-1 `85.10%` and `0.9814` / `82.71%`).
  The Flash-Next harness's own unary KL for its shipped arm was `0.031` at `92.0%` top-1 over
  `45` linears with the same `g64-h64` recipe, so this drafter does appear somewhat more
  quantization-sensitive; calibration set size is not the cause (that run used 96 sequences).
- **vLLM is not yet supported** for the Qwen4 architecture; see the target model card.

## Reproduce

A clean re-run of the command below reproduced `model.safetensors` **byte-for-byte**
(SHA-256 `7be41f3dac6a33448b0d504dd03284512bb4c05cb414f19f5ba5b92190f12367`) and a
byte-identical `config.json`.

```bash
warp-quant quantize-dflash2 \
  --draft-model RadixArk/Qwen4-35B-A3B-Dflash2 \
  --target-model ./out/Qwen4-35B-A3B-W4A16-HGPTQ \
  --output-dir ./out/Qwen4-35B-A3B-Dflash2-W4A16-HGPTQ

warp-quant probe-dflash2 \
  --draft-model RadixArk/Qwen4-35B-A3B-Dflash2 \
  --target-model ./out/Qwen4-35B-A3B-W4A16-HGPTQ \
  --quant ./out/Qwen4-35B-A3B-Dflash2-W4A16-HGPTQ \
  --probe data/probe-v4.jsonl --limit 128
```

## Receipts

- `receipts/quant_receipt.json` — pipeline output receipt (module counts, recipe, sizes).
- `receipts/size_inventory.json` — per-component size/bandwidth inventory and checkpoint SHA-256.
- `receipts/probe_w4_fc_w8.json` — shipped-arm fidelity metrics (128 sequences).
- `receipts/probe_w4_fc_bf16.json` — `fc` BF16 A/B arm.
- `config.json` — the stamped checkpoint config.
