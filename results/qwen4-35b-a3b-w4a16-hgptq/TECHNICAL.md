# Qwen4-35B-A3B-W4A16-HGPTQ

4-bit Hadamard + GPTQ (`W4A16`, group size 64) and 4-bit `Custom-LUT4` Layer-1 PLE quantization of [Qwen/Qwen4-35B-A3B](https://huggingface.co/Qwen/Qwen4-35B-A3B) across Text, Layer-1 Per-Layer Embeddings, Vision, and the Native MTP speculative drafter. It compresses the 105.84 GiB (`113.65 GB`) BF16 checkpoint down to **30.24 GiB** (`3.50×` smaller) across 51 safetensors shards.

- **VRAM & shard breakdown:** 30.24 GiB safetensors total (`17.39 GiB` 40-layer text MoE + `1.44 GiB` embed/`W8_g64` head + `10.73 GiB` 4-bit LUT Layer-1 PLE + `0.46 GiB` Native MTP + `0.22 GiB` vision) across 30,970 text linears, 1 `W8_g64` LM head, 775 MTP linears, and 110 vision linears.
- **Quantization recipe:** 64×64 Walsh–Hadamard input rotation + MSE-initialized Cholesky GPTQ + 2-pass Hessian Coordinate Descent (`group_size=64`) on all 256 routed experts, shared experts, Attention/GDN, MTP, and Vision (`lm_head` in `W8_g64`), plus KV-projected HGPTQ + 2-pass H-CD + closed-form $W_{kv}$ MMSE compensation on the 20.5B-parameter Layer-1 PLE table.
- **Fidelity vs. BF16:** 0.1763 weighted KL (0.2392 mean KL, +0.70% PPL) across all `probe-v4` tokens — and **0.0600 mean KL (+0.51% PPL, `2.6251 → 2.6385`, 93.50% top-1 agreement) on the 591k assistant output tokens** — plus 0.2426 mean KL (0.3285 weighted KL, +1.71% PPL) on `probe-guard` (`0.0800` mean KL on assistant tokens), 92.55% / 76.60% isolated/E2E MTP top-1 agreement (`93.05%` on assistant positions), and 95.36% / 94.70% isolated/E2E vision top-1 agreement (91.11% / 86.67% on `vision-guard-v2`, with `100 / 135` exact gold tokens matching BF16).

## Quality vs. BF16 Base Model (`Qwen/Qwen4-35B-A3B`)

Teacher-forced evaluation comparing this checkpoint directly against the unquantized BF16 base model (`c06f0c19d9411aba77f8d5948f69ae825c7161cb`):

| Evaluation | BF16 Base (`Qwen/Qwen4-35B-A3B`) | **`Qwen4-35B-A3B-W4A16-HGPTQ`** | Notes |
|---|---:|---:|---|
| **Safetensors Size** | `105.84 GiB` (`113,646,722,552 B`) | **`30.24 GiB` (`32,471,051,280 B`)** | **`3.50×` compression** (`−75.60 GiB` across `51` shards) |
| **Text Perplexity (All Tokens)** (378 prompts, 845k tokens) ↓ | `11.9352` | **`12.0187` (`+0.70%`)** | Math (`0.0864` KL), science (`0.0799` KL), instruction following (`0.1390` KL), chat (`0.1518` KL) |
| **Text Perplexity (Assistant Tokens)** (`591,181` tokens) ↓ | `2.6251` | **`2.6385` (`+0.51%`)** | Assistant mean KL **`0.0600`**, Top-1 agreement **`93.50%`** |
| **Text Divergence vs. BF16** (weighted KL / token mean KL) ↓ | `0.0000` | **`0.1763` / `0.2392`** | `0.0600` on assistant tokens vs. `0.6591` on high-entropy prompt context (`411.97` BF16 PPL) |
| **General & Multilingual Holdout Perplexity** (76 prompts, 20k tokens) ↓ | `64.1105` | **`65.2091` (`+1.71%`)** | Token mean KL `0.2426` (weighted KL `0.3285`; assistant tokens: PPL `10.486 → 10.460`, KL `0.0800`) |
| **Native MTP (Speculative Drafter)** (11,776 positions) | `100.0%` Top-1 (`NLL 4.2038`) | **`92.55%` Top-1 (`NLL 4.2243`)** | Isolated MTP KL `0.0289` (end-to-end Top-1 `76.60%`, KL `0.3241`; `93.05%` Top-1 on assistant positions). Top-1 agreement is a teacher-forced proxy, not measured speculative-decoding acceptance |
| **Vision (VQA, Charts, Documents & OCR)** (96 images, 302 tokens) | `1.0000` cos sim · `100.0%` Top-1 | **`0.9900` cos sim · `95.36%` Top-1** | Isolated ViT KL `0.0674` (end-to-end Top-1 `94.70%`, KL `0.1984`) |
| **Vision (UI / ScreenSpot & Math OCR)** (48 images, 135 tokens) | `1.0000` cos sim · `100.0%` Top-1 | **`0.9936` cos sim · `91.11%` Top-1** | Isolated ViT KL `0.2051` (end-to-end Top-1 `86.67%`, KL `0.6068`; `100 / 135` exact gold tokens in both BF16 & W4) |

### Assistant vs. Prompt-Context Breakdown

Because `warp-quant probe` evaluates teacher-forced next-token logits across the full 4,096-token window (including unmasked system prompts, tool definitions, and reading passages), `Qwen4-35B-A3B`'s high native BF16 entropy on non-assistant context tokens (`411.97` BF16 PPL on `probe-v4` context; `2,612.58` on `conversational_agent`; `186.09` on `swe`) dominates the all-token KL (`30.0%` of tokens produce `82.5%` of total KL). Splitting the exact same probe runs by `Qwen4Tokenizer.render_tokens_and_labels` role masks:

| Split | Scored Tokens | BF16 PPL | W4 PPL | Mean KL | Top-1 Agreement |
|---|---:|---:|---:|---:|---:|
| `probe-v4` — **Assistant tokens** (reasoning + reply + tool calls) | `591,181` | `2.6251` | **`2.6385` (`+0.51%`)** | **`0.0600`** | **`93.50%`** |
| `probe-v4` — Prompt / context tokens | `253,703` | `411.9742` | `411.4425` (`−0.13%`) | `0.6591` | `75.20%` |
| `probe-guard` — **Assistant tokens** | `7,641` | `10.4860` | **`10.4600` (`−0.25%`)** | **`0.0800`** | **`89.35%`** |
| `probe-guard` — Prompt / context tokens | `12,749` | `187.8800` | `196.0300` (`+4.34%`) | `0.3445` | `78.69%` |

Raw per-domain sums behind this table are in [`receipts/role_split_receipt.json`](receipts/role_split_receipt.json).

## What Is Quantized

- **Text Trunk (`40` hybrid GatedDeltaNet + QSA-Indexed-Attention + 256-expert MoE layers, `17.388 GiB` + `1.444 GiB` embed/head):**
  - `130` attention projections (`linear_attn.in_proj_qkv`, `linear_attn.in_proj_z`, `linear_attn.out_proj`, `self_attn.q_proj`, `self_attn.k_proj`, `self_attn.v_proj`, `self_attn.o_proj`) quantized with online block-Hadamard rotation (`head_dim=64`) + MSE-initialized Cholesky GPTQ + 2-pass H-CD (`group_size=64`, `actorder="static"`).
  - `120` shared MoE expert projections (`40` layers × `3` projections: `mlp.shared_expert.{gate_proj,up_proj,down_proj}`) quantized with online block-Hadamard rotation (`head_dim=64`) + MSE-initialized Cholesky GPTQ + 2-pass H-CD (`group_size=64`, `actorder="static"`).
  - `30,720` routed MoE expert projections (`40` layers × `256` experts × `3` projections: `mlp.experts.0..255.{gate_proj,up_proj,down_proj}`) quantized with online block-Hadamard input rotation (`head_dim=64` on both $K_{\text{in}}=2048$ and $K_{\text{down}}=512$) + MSE-initialized Cholesky GPTQ + 2-pass H-CD (`group_size=64`, `actorder="static"`).
  - `1` untied output head (`lm_head`, `248320 × 2048`) quantized with unrotated 8-bit Cholesky GPTQ + MSE scale search (`W8_g64`).
- **Layer-1 N-Gram Per-Layer Embedding (`20.48B` parameters / `40.96 GB` BF16 → `10.729 GiB` across `8` shards `model-ple-000..007.safetensors`):**
  - All `128` n-gram embedding shards (`128,000,456` rows × `160` dim) quantized to 4-bit non-uniform `Custom-LUT4` (`group_size=32`, `90 B/row`: `80 B` packed 4-bit nibbles + `10 B` FP16 scales) using $\operatorname{diag}(H_m)$-weighted MSE scale search + exact downstream `W_kv`-HGPTQ error feedback ($H = W_k^\top W_k + W_v^\top W_v$) + 2-pass Gauss–Seidel H-CD + closed-form FP16 group scale refinement + population $W_{kv}$ MMSE bias/cross-covariance compensation folded into `layers.1.ple.{key_proj,value_proj}`.
  - Note on upstream indexing: `config.json` records `ple_layer_ids: [2]` (1-indexed convention in `Qwen4ExpTextConfig`), which corresponds to 0-indexed `model.language_model.layers.1.ple.*` in the safetensors weight map.
- **Native MTP (`775` linears, `0.456 GiB` in `model-mtp.safetensors`):**
  - `4` rotated `self_attn` projections (`head_dim=64`) + `3` rotated `mlp.shared_expert` projections (`head_dim=64`) + `768` rotated `group_size=64` routed MoE expert projections (`256` experts, `head_dim=64`).
- **Vision Tower (`110` rotated linears, `0.224 GiB` in `model-vision.safetensors`):**
  - `27` transformer blocks (`qkv`, `proj`, `linear_fc1`, `linear_fc2`) + `merger` (`linear_fc1`, `linear_fc2`) quantized with online block-Hadamard rotation + Cholesky GPTQ (`group_size=64`; `visual.blocks.*.mlp.linear_fc2` uses per-channel Cholesky GPTQ + `head_dim=16` online Hadamard `v_vision_fc2`).
- **Kept in BF16/FP32**:
  - `embed_tokens`, `hyper_connection_mixer`, `*.attn_hyper_connection.*`, `*.mlp_hyper_connection.*`, `*.linear_attn.{in_proj_a,in_proj_b,conv1d,A_log,dt_bias,norm}`, `*.self_attn.indexer.*`, `layers.1.ple.{key_proj,value_proj,norm_key,norm_query,norm_conv,conv1d}`, `*.mlp.{gate,shared_expert_gate}`, `mtp.{fc,pre_fc_norm_embedding,pre_fc_norm_hidden,norm,hyper_connection_mixer}`, `visual.patch_embed.proj`, norms, and biases.

## Shard Layout & Memory Tiering (`30.241 GiB` safetensors total)

| Component | Shards | Size | Format | Recommended Placement (`1x 24 GB GPU` or `2x 24 GB GPUs`) |
|---|---:|---:|---|---|
| Embed + LM Head (`W8_g64`) + Mixer | `model-embed-head.safetensors` | `1.444 GiB` | BF16 + `W8_g64` | GPU VRAM resident |
| 40 Target Layers (Attn + Shared MLP + HC + Norms + PLE Proj) | `model-layer-00..39.safetensors` | `~1.71 GiB` | W4A16-HGPTQ (`g64-h64`) + BF16 | GPU VRAM resident |
| 40 Target Layers Routed Experts (`40 × 256` experts) | `model-layer-00..39.safetensors` | `~15.68 GiB` | W4A16-HGPTQ (`g64-h64`) | GPU VRAM resident or Hot cache in VRAM + Cold experts in pinned DDR |
| Layer-1 PLE N-Gram Table (`128` shards, `20.5B` params) | `model-ple-000..007.safetensors` | `10.729 GiB` | 4-bit `Custom-LUT4` (`g32`, `90 B/row`) | Linux page cache (`mmap`) / CPU offload |
| Native MTP Layer (`256` experts + Shared MLP + QSA Attn) | `model-mtp.safetensors` | `0.456 GiB` | W4A16-HGPTQ (`g64-h64`) | GPU VRAM resident or tiered expert cache |
| Vision Tower (`27` blocks + merger) | `model-vision.safetensors` | `0.224 GiB` | W4A16-HGPTQ (`g64-h64` / `channel-h16`) | GPU VRAM resident (when multimodal enabled) |

## Static Expert Hot-Cache Rankings (`runtime/static_hot_cache_rankings.json`)

Both `runtime/static_hot_cache_rankings.json` and root `static_hot_cache_rankings.json` map layer indices `"0"` through `"39"` to global expert IDs (`0..255`) ordered from **most-frequently routed (hottest) to least-frequently routed**. Full per-layer activation counts, routing weight mass, and `mtp.0` rankings are provided in `runtime/expert_routing_profile.json` (`7,773,808` expert assignments per target layer):

| Layer | Active Experts | Top-5 Hottest Expert IDs | `top_16` Hit Rate | `top_32` Hit Rate | `top_64` Hit Rate | `top_88` Hit Rate | `top_128` Hit Rate |
|---|---:|---|---:|---:|---:|---:|---:|
| Layer `0` | `256 / 256` | `[54, 25, 120, 34, 18]` | `16.25%` | `27.62%` | `46.48%` | `58.33%` | `74.52%` |
| Layer `1` | `256 / 256` | `[74, 224, 190, 161, 226]` | `21.02%` | `31.97%` | `50.38%` | `62.06%` | `77.47%` |
| Layer `10` | `255 / 256` | `[212, 147, 50, 11, 63]` | `24.72%` | `35.77%` | `52.53%` | `62.42%` | `76.06%` |
| Layer `20` | `256 / 256` | `[195, 253, 79, 171, 72]` | `25.07%` | `36.71%` | `52.18%` | `61.44%` | `74.54%` |
| Layer `30` | `256 / 256` | `[242, 128, 70, 49, 100]` | `20.55%` | `32.85%` | `51.56%` | `63.14%` | `78.60%` |
| Layer `39` | `256 / 256` | `[29, 93, 11, 240, 36]` | `21.30%` | `33.00%` | `51.06%` | `61.87%` | `76.75%` |
| `mtp.0` | `256 / 256` | `[23, 59, 67, 131, 153]` | `19.86%` | `31.28%` | `49.24%` | `60.65%` | `75.90%` |
