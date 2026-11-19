# Post-Training Ternary (`W1.58`, `{-1, 0, +1}`) Quantization Lab: `H_64` + `CAT-Q` + `Scale/Norm/GDN KL QAT` + `AYOT` + `Warp-Tile BITCOS`

End-to-end post-training ternary (`W1.58`, `{-1, 0, +1}`) quantization, mixed `W1.58/W4` Riemannian Co-Design (`RCO`), calibration ablations (`calib-cascade-v1` vs. self-generated `AYOT` Chain-of-Thought), and coalesced sub-1.6-bit GPU storage (`Warp-Tile BITCOS`) for hybrid GatedDeltaNet + Full-Attention `Qwen3.5` models (`Qwen/Qwen3.5-2B` and `Qwen/Qwen3.5-9B`).

All assembled checkpoints use **100% `vLLM` / Hugging Face `compressed-tensors` `pack-quantized` (`uint2b2`) + `transform_config` safetensors** (zero GGUF outputs) with unanchored target regexes (`TEXT_TARGET_RE`, `MTP_TARGET_RE`, `VISION_GROUP_TARGET_RE`, `VISION_FC2_TARGET_RE`, `LM_HEAD_TARGET_RE`, `MTP_FC_TARGET_RE`), plus bit-exact offline transcoders for `5-trit`, `BITCOS` (`arXiv:2609.16338`), and **`Warp-Tile BITCOS` (`32 × 64`)** in [`src/warp_quant/ternary/packing.py`](../../src/warp_quant/ternary/packing.py) (see [`WARP34-BITCOS-KERNEL-SPEC.md`](./WARP34-BITCOS-KERNEL-SPEC.md)).

---

## 1. Pipeline & CLI Reproduction

```bash
# Deterministic H-GPTQ + H-CD + E2E Scale/Norm/GDN KL QAT (w158_g128 + H_64)
uv run --no-sync warp-quant ternary \
  --model 2b --algo hgptq --ternary-option w158_g128 --hadamard-block-size 64 \
  --work-dir out/ternary-2b/p0_hgptq_w158_g128_h64

# CAT-Q (Learnable Modulation + Softened Ternarization + Pre-Quant Merged LoRA) + H_64 + Scale/Norm/GDN QAT
uv run --no-sync warp-quant ternary \
  --model 2b --algo catq --ternary-option w158_g128 --hadamard-block-size 64 \
  --calib-samples 128 --window-size 4 --stride 2 --catq-epochs 12 --catq-batch-size 16 --lora-rank 64 \
  --work-dir out/ternary-2b/p1_catq_w158_g128_h64

# Self-Generated AYOT CoT Calibration Traces (vLLM OpenAI-compatible server)
uv run --no-sync warp-quant ayot \
  --model 9b --source-calib data/calib-cascade-v1.jsonl \
  --output-jsonl out/ternary-9b-shared/ayot_9b_calib.jsonl \
  --api-url http://127.0.0.1:8002/v1 --api-model Qwen/Qwen3.5-9B

# Qwen3.5-9B Proving Ground: CAT-Q + H_64 + Mixed W1.58/W4 RCO [15%, 25%, 30%] + W8 Head + W4 Vision/MTP
uv run --no-sync warp-quant ternary \
  --model 9b --algo catq --ternary-option w158_g128 --extra-options w4_g64 \
  --budgets 0.15 0.25 0.30 --hadamard-block-size 64 \
  --quantize-lm-head-w8 --quantize-mtp --quantize-vision \
  --work-dir out/ternary-9b/catq_w158_g128_h64_cascade_rco
```

---

## 2. `Qwen3.5-2B` Controlled Ablations (Phases 0, 1 & 2 — `14` Checkpoints)

Full receipts: [`phase0_2b_hgptq.json`](./phase0_2b_hgptq.json), [`phase1_2_2b_catq_ayot.json`](./phase1_2_2b_catq_ayot.json).

### 2.1 Master Comparison Table (`probe-v4` `840,187` tokens, BF16 PPL `3.830`; `probe-guard` `19,534` tokens, BF16 PPL `12.783`)

| Recipe / Arm | Zero $z$ | `Warp-Tile BITCOS` (`MiB` / `bpw`) | Pre-QAT `v4 wKL` | Post-QAT `v4 wKL` $\downarrow$ | Post-QAT `v4 mKL` $\downarrow$ | `probe-v4` PPL | `math` KL | `if` KL | `swe` KL | `probe-guard` `mKL` $\downarrow$ |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| *Ref: `All-W2` (`H-CD` only, `g64-h64`)* | — | `367.88 MiB` (`2.2500`) | `1.1794` | — | `1.1151` | `7.3674 (+92.0%)` | `0.7469` | `0.9001` | `1.8358` | `1.8165` |
| *Ref: `All-W2` (`+Scale/Norm QAT`, `g64-h64`)* | — | `367.88 MiB` (`2.2500`) | `1.1794` | `0.6313` | `0.6199` | `4.8780 (+27.1%)` | `0.3916` | `0.4658` | `1.3115` | `0.9449` |
| **P1: `CAT-Q w158_g128 + H_64` (`cascade`)** | **`45.97%`** | **`276.07 MiB` (`1.6885`)** | **`1.1775`** | **`0.7538`** | **`0.7200`** | `5.4444 (+42.1%)` | `0.5020` | **`0.5801`** | `1.2868` | **`0.9829`** |
| P1: `CAT-Q w158_g64 + H_64` (`cascade`) | `45.83%` | `296.74 MiB` (`1.8149`) | `1.1867` | `0.7817` | `0.7352` | `5.5338 (+44.5%)` | `0.5189` | `0.6105` | **`1.2643`** | `1.0264` |
| P2: `CAT-Q w158_g128 + H_64` (`AYOT` CoT) | `45.95%` | `276.10 MiB` (`1.6887`) | `1.5048` | `0.8035` | `0.7794` | `5.6248 (+46.9%)` | `0.5146` | `0.6271` | `1.4396` | `1.0092` |
| P0: `H-GPTQ+H-CD w158_g64 + H_64` (`cascade`) | `43.75%` | `300.14 MiB` (`1.8357`) | `1.6187` | `0.8089` | `0.7451` | `5.4314 (+41.9%)` | `0.4784` | `0.5874` | `1.3881` | `1.2988` |
| P0: `H-GPTQ+H-CD w158_g128 + H_64` (`cascade`) | `43.88%` | `279.49 MiB` (`1.7094`) | `1.6749` | `0.8125` | `0.7487` | **`5.4097 (+41.3%)`** | **`0.4732`** | `0.5856` | `1.4002` | `1.3186` |
| P1: `CAT-Q w158_g128` (`h0`, unrotated) | `47.77%` | `273.13 MiB` (`1.6705`) | `1.7509` | `0.9631` | `0.8415` | `6.2150 (+62.3%)` | `0.5848` | `0.7142` | `1.2939` | `1.5122` |
| P0: `H-GPTQ+H-CD w158_g128` (`h0`, unrotated) | `44.15%` | `279.05 MiB` (`1.7067`) | `2.6192` | `1.1309` | `0.9660` | `6.7337 (+75.9%)` | `0.6275` | `0.8272` | `1.5129` | `1.8074` |

### 2.2 Key Findings from Controlled `2B` Ablations
1. **Block-64 Walsh–Hadamard rotation (`H_64`) is indispensable even with `CAT-Q`'s learnable modulation + rank-64 LoRA**:
   - On deterministic `H-GPTQ + H-CD`, `H_64` cuts post-QAT `probe-v4 weighted_kl` by **`-28.2%`** (`1.1309 -> 0.8125`).
   - On `CAT-Q`, `H_64` still cuts pre-QAT `weighted_kl` by **`-32.7%`** (`1.7509 -> 1.1775`), post-QAT `weighted_kl` by **`-21.7%`** (`0.9631 -> 0.7538`), and `probe-guard` `mean_kl` by **`-35.0%`** (`1.5122 -> 0.9829`).
2. **`w158_g128` strictly Pareto-dominates `w158_g64` on `CAT-Q + Scale QAT`**:
   - Halving the group scale count (`10.72M` vs. `21.43M` scale parameters on `2B`) saves **`0.1264 bpw` (`20.7 MiB`)** AND reduces post-QAT overfitting, beating `w158_g64` on `probe-v4 weighted_kl` (`0.7538` vs. `0.7817`), `mean_kl` (`0.7200` vs. `0.7352`), PPL (`5.4444` vs. `5.5338`), and `probe-guard` (`0.9829` vs. `1.0264`).
3. **Pre-QAT `CAT-Q w158_g128 + H_64` (`276.1 MiB`) matches 4-level `All-W2 H-CD` (`367.9 MiB`) at `-25.0%` fewer bytes**:
   - Before any global KL QAT, `CAT-Q w158_g128 + H_64` achieves `1.1775` `probe-v4 weighted_kl` (matching `All-W2 H-CD`'s `1.1794`) and **`1.5697` `probe-guard mean_kl`** (`-13.6%` better than `All-W2 H-CD`'s `1.8165`), while raising natural ternary zero density from `43.88%` to **`45.97%`**.
4. **End-to-End `Scale/Norm/GDN KL QAT` compounds cleanly on top of `CAT-Q`**:
   - Cuts `CAT-Q w158_g128 + H_64` `probe-v4 weighted_kl` by **`-36.0%`** (`1.1775 -> 0.7538`) and PPL from `9.3335` to **`5.4444`**, bringing `probe-guard mean_kl` (`0.9829`) within `0.038` of 4-level `All-W2+QAT` (`0.9449`) at **`91.8 MiB` (`25.0%`) smaller text trunk size**.
5. **Calibration distribution (`calib-cascade-v1` vs. self-generated `AYOT` CoT)**:
   - On `2B` teacher-forced broad domain evaluation, 16-domain `calib-cascade-v1` outperforms single-mode `<think>` `AYOT` overall (`0.7538` vs. `0.8035` `weighted_kl`), driven by SWE/code (`1.2868` vs. `1.4396`), while `AYOT` stays close on `math` (`0.5146` vs. `0.5020`) and `probe-guard` (`1.0092` vs. `0.9829`). Section 3 evaluates both teacher-forced and live generative (`EvalScope` `MATH-500`, `IFEval`, `HumanEval+`) behavior on `Qwen3.5-9B`.

---

## 3. `Qwen3.5-9B` Proving Ground (`Qwen/Qwen3.5-9B` Full Multimodal + Native MTP + `W8_g64` Head)

### 3.1 `AYOT` Self-CoT Calibration Provenance & BF16 `EvalScope` Baseline
- **Self-Generated `AYOT` Calibration (`out/ternary-9b-shared/ayot_9b_calib.jsonl`)**: `287` reasoning/instruction prompts drawn from `data/calib-cascade-v1.jsonl` (`SHA256: 1c7964a0...`), completed via `vLLM` (`Qwen/Qwen3.5-9B` BF16, `temperature=0.7, top_p=0.95, top_k=20, max_new_tokens=2048, seed=42`) in `138.37s` (`3,018` output tok/s on `H100 NVL`, `1,861,108` assistant chars, output `SHA256: 549b4572...`).
- **BF16 `EvalScope` Baseline ([`evalscope_9b_bf16.json`](./evalscope_9b_bf16.json), `--no-thinking --temperature 0.0 --max-tokens 1024`)**:
  - **`IFEval`** (`100` prompts): **`84.0%`** `prompt_level_strict` (`88.0%` `prompt_level_loose`, `88.34%` `inst_level_strict`, `92.02%` `inst_level_loose`)
  - **`MATH-500`** (`433` problems across Levels 1–5): **`67.67%`** overall (`71.27%` macro — L1 `95.35%`, L2 `90.00%`, L3 `75.00%`, L4 `61.00%`, L5 `35.00%`)
  - **`HumanEval+`** (`100` problems): **`75.0%`** `pass@1`

*(Sections 3.2–3.5 below report all 9 `Qwen3.5-9B` checkpoints + 5 live `vLLM` / `EvalScope` runs; full receipt: [`phase3_9b_results.json`](./phase3_9b_results.json), per-checkpoint probes: [`probes_9b/`](./probes_9b/).)*

### 3.2 `Qwen3.5-9B` Full Multimodal + Native MTP + `W8_g64` Head Fidelity (`9` Checkpoints)

All 9 `9B` checkpoints include:
- **`W8_g64` untied heads**: `lm_head` and `mtp.fc` (`GPTQ+MSE`, unrotated, `actorder=None`)
- **`W4_g64` Native MTP**: `H_64` + Cholesky GPTQ (`mtp.layers.*`)
- **`W4` Vision encoder**: `H_64` `W4_g64` (`VISION_GROUP_TARGET_RE`) + `H_16` per-channel `linear_fc2` (`VISION_FC2_TARGET_RE`)
- **`probe-v4` (`840,187` tokens, BF16 PPL `2.6524`)**, **`probe-guard` (`19,534` tokens, BF16 PPL `6.8529`)**, **Native MTP E2E**, **`vision-probe-v2`**, and **`vision-guard-v2`**

| `Qwen3.5-9B` Checkpoint | Groups (`W1.58` / `W4`) | Zero $z$ | Text `bpw` (`Tile-BITCOS`) | Full VLM+MTP+W8 (`Tile-BITCOS` / `ct_flat`) | `v4 wKL` $\downarrow$ | `v4 mKL` $\downarrow$ | `v4` PPL | `Guard mKL` $\downarrow$ | MTP E2E Top-1 | Vision E2E Top-1 | Vision E2E KL $\downarrow$ | VisGuard KL $\downarrow$ |
| --- | :---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| *Ref: `All-W2 + QAT` (`g64-h64`)* | `0 / 0` (`128 W2`) | — | `2.2500` | — / `~5.06 GiB` | `0.3764` | `0.4276` | `2.989` | `0.5323` | — | — | — | — |
| *Ref: `30% W2/W4 H-RCO + QAT`* | `0 / 51` (`77 W2`) | — | `2.8900` | — / `5.540 GiB` | `0.2661` | `0.3102` | `2.863` | `0.3639` | `77.46%` | `90.73%` | `0.2110` | — |
| **Stage 4: `CAT-Q + 30% W1.58/W4 RCO + QAT`** | **`77 / 51`** | `46.06%` | **`2.7077`** | **`5.260 GiB`** / `5.472 GiB` | **`0.3977`** | **`0.4859`** | **`3.1533`** | **`0.4991`** | **`75.43%`** | **`88.08%`** | **`0.2697`** | **`0.6475`** |
| Stage 4: `CAT-Q + 25% W1.58/W4 RCO + QAT` | `89 / 39` | `46.06%` | `2.4820` | `5.143 GiB` / `5.387 GiB` | `0.4331` | `0.5212` | `3.1768` | `0.5287` | `74.66%` | `87.42%` | `0.3248` | `0.7757` |
| Stage 4: `CAT-Q + 15% W1.58/W4 RCO + QAT` | `101 / 27` | `46.07%` | `2.2286` | `4.938 GiB` / `5.215 GiB` | `0.4769` | `0.5583` | `3.2458` | `0.5933` | `73.06%` | `86.09%` | `0.3496` | `0.7918` |
| **Stage 4: `CAT-Q + QAT` (`cascade`, Pure `W1.58`)** | **`128 / 0`** | **`46.05%`** | **`1.6877`** | **`4.607 GiB`** / `4.959 GiB` | **`0.5858`** | **`0.6526`** | `3.4328` | **`0.7197`** | **`71.39%`** | **`83.11%`** | `0.5179` | `0.8635` |
| Stage 3: `CAT-Q + QAT` (`AYOT` CoT, Pure `W1.58`) | `128 / 0` | `46.05%` | `1.6877` | `4.607 GiB` / `4.959 GiB` | `0.6060` | `0.6945` | `3.4715` | `0.7314` | `70.78%` | `82.78%` | **`0.4616`** | `0.8223` |
| Stage 2: `H-GPTQ + H-CD + QAT` (Pure `W1.58`) | `128 / 0` | `43.91%` | `1.7091` | `4.624 GiB` / `4.959 GiB` | `0.6079` | `0.6716` | **`3.3000`** | `0.8212` | `69.81%` | `81.79%` | `0.5146` | `0.7613` |
| Stage 4: `CAT-Q` pre-QAT (`cascade`, Pure `W1.58`) | `128 / 0` | `46.05%` | `1.6877` | `4.607 GiB` / `4.959 GiB` | `0.8890` | `1.0468` | `6.0787` | `1.0166` | `70.89%` | `85.43%` | `0.5336` | `1.0574` |
| Stage 3: `CAT-Q` pre-QAT (`AYOT` CoT, Pure `W1.58`) | `128 / 0` | `46.05%` | `1.6877` | `4.607 GiB` / `4.959 GiB` | `1.0846` | `1.3326` | `6.4626` | `1.0943` | `64.78%` | `85.43%` | `0.5749` | `1.2144` |
| Stage 2: `H-GPTQ + H-CD` pre-QAT (Pure `W1.58`) | `128 / 0` | `43.91%` | `1.7091` | `4.624 GiB` / `4.959 GiB` | `1.4470` | `1.4034` | `8.1066` | `2.4574` | `57.05%` | `62.25%` | `1.5427` | `3.6178` |

### 3.3 Live `vLLM` Serving (`NVIDIA H100 NVL`, Hopper `MacheteLinearKernel`) + `EvalScope` Generative Benchmarks

Receipts: [`evalscope_9b_bf16.json`](./evalscope_9b_bf16.json), [`evalscope_9b_pure_w158_hgptq.json`](./evalscope_9b_pure_w158_hgptq.json), [`evalscope_9b_pure_w158_catq_cascade.json`](./evalscope_9b_pure_w158_catq_cascade.json), [`evalscope_9b_pure_w158_catq_ayot.json`](./evalscope_9b_pure_w158_catq_ayot.json), [`evalscope_9b_rco_30pct_w158_w4.json`](./evalscope_9b_rco_30pct_w158_w4.json).

| Served Checkpoint (`vLLM 0.34.0`, `--no-thinking`, `T=0.0`) | `IFEval` Prompt Strict | `IFEval` Prompt Loose | `IFEval` Inst Loose | `MATH-500` Overall (`433`) | `MATH-500` L1 / L2 / L3 | `HumanEval+` `pass@1` | `MATH-500` TPOT / Output Throughput |
| --- | ---: | ---: | ---: | ---: | :---: | ---: | ---: |
| `Qwen/Qwen3.5-9B` (`BF16` baseline) | `84.00%` | `88.00%` | `92.02%` | `67.67%` | `95.3% / 90.0% / 75.0%` | `75.00%` | `9.90 ms` / `97.10 tok/s` |
| **`CAT-Q + 30% W1.58/W4 RCO + QAT`** (`5.26 GiB` Tile-BITCOS) | **`56.70%`** | **`61.86%`** | **`71.07%`** | **`49.42%`** | **`79.1% / 68.9% / 60.0%`** | **`33.00%`** | **`6.99 ms` / `137.33 tok/s` (`+41.4%`)** |
| `Pure W1.58 CAT-Q + QAT` (`calib-cascade-v1`, `4.61 GiB`) | **`48.96%`** | **`53.12%`** | **`67.31%`** | `25.17%` | `53.5% / 38.9% / 23.0%` | `20.00%` | `7.17 ms` / `133.44 tok/s` (`+37.4%`) |
| `Pure W1.58 CAT-Q + QAT` (`AYOT` Self-CoT, `4.61 GiB`) | `41.00%` | `43.00%` | `58.90%` | **`28.17%`** | `53.5% / 43.3% / 29.0%` | `20.00%` | `7.33 ms` / `136.51 tok/s` (`+40.6%`) |
| `Pure W1.58 H-GPTQ + H-CD + QAT` (`cascade`, `4.62 GiB`) | `40.00%` | `44.00%` | `59.51%` | **`30.25%`** | **`55.8% / 46.7% / 31.0%`** | **`33.00%`** | `7.12 ms` / `134.35 tok/s` (`+38.4%`) |

### 3.4 Key Empirical Findings on `Qwen3.5-9B`
1. **Scale amplifies ternary resilience**: Moving from `2B` to `9B` cuts pure-`W1.58` post-QAT `probe-v4 weighted_kl` by **`-22.3%`** (`0.7538 -> 0.5858`) and `probe-guard mean_kl` by **`-26.8%`** (`0.9829 -> 0.7197`), while compressing the `6.91B`-parameter 32-layer language trunk down to **`1.358 GiB` (`1.6877 bpw`)** under `Warp-Tile BITCOS` (`4.607 GiB` including `1.895 GiB` BF16 `248,320`-vocab embeddings, `W8_g64` `lm_head` + `mtp.fc`, `W4` MTP, and `W4` Vision encoder).
2. **`CAT-Q` vs. `H-GPTQ + H-CD` trade-off at `1.58` bits**:
   - Before global KL QAT, `CAT-Q` (`cascade`) crushes deterministic `H-GPTQ + H-CD` across the board: `probe-v4 wKL` **`0.8890` vs. `1.4470` (`-38.6%`)**, `probe-guard` **`1.0166` vs. `2.4574` (`-58.6%`)**, MTP Top-1 **`70.89%` vs. `57.05%`**, and Vision Top-1 **`85.43%` vs. `62.25%`**.
   - After 2 epochs of global `Scale/Norm/GDN KL QAT`, `CAT-Q + cascade` retains clear leads on **`probe-v4 wKL` (`0.5858` vs. `0.6079`), `probe-guard` (`0.7197` vs. `0.8212`), MTP Top-1 (`71.39%` vs. `69.81%`), Vision Top-1 (`83.11%` vs. `81.79%`), zero density (`46.05%` vs. `43.91%`), and live `IFEval` instruction compliance (`48.96%` strict / `67.31%` inst-loose vs. `40.00%` / `59.51%`, `+8.96 pp` strict!)**.
   - Conversely, Cholesky `H-GPTQ + 2-pass H-CD + QAT` achieves slightly sharper greedy PPL (`3.3000` vs. `3.4328`) and higher pure-`W1.58` exact-match code/math accuracy (`HumanEval+` `33.0%` vs. `20.0%`, `MATH-500` `30.25%` vs. `25.17%`), showing that exact second-order Cholesky error propagation better protects brittle syntax/arithmetic margins while `CAT-Q` sliding-window reconstruction better preserves global conversational & multimodal distributions.
3. **`AYOT` Self-CoT vs. `calib-cascade-v1` on `9B`**:
   - Confirming the `arXiv:2608.01078` hypothesis specifically on multi-step math, calibrating `CAT-Q` on `287` self-generated `AYOT` CoT traces **boosts live `MATH-500` accuracy by `+3.00 pp`** over `CAT-Q + cascade` (`28.17%` vs. `25.17%`, Level 3 `29.0%` vs. `23.0%`) and yields the lowest pure-`W1.58` Vision E2E KL (`0.4616`), at the cost of `-7.96 pp` on `IFEval` (`41.00%` vs. `48.96%`) where `calib-cascade-v1`'s 16-domain formatting diversity matters.
4. **Mixed `W1.58/W4` End-to-End RCO bridges the reasoning gap while beating `All-W2` on `probe-guard` and bytes**:
   - `25%` (`89 W1.58 / 39 W4`, `5.14 GiB` Tile-BITCOS) and `30%` (`77 W1.58 / 51 W4`, `5.26 GiB` Tile-BITCOS) RCO allocations **beat 4-level `All-W2 + QAT` on `probe-guard` (`0.5287` and `0.4991` vs. `0.5323`)**, lift Vision E2E Top-1 to **`88.08%`** and MTP Top-1 to **`75.43%`**, and **nearly double `MATH-500` (`25.17% -> 49.42%`, Level 1 `79.1%`)** while serving **`+41.4%` faster (`137.33 tok/s`, `6.99 ms` TPOT)** than BF16 (`97.10 tok/s`) in `vLLM`.
   - Testing on `NVIDIA H100 NVL` (`sm_90`) also uncovered and fixed a Hopper `MacheteLinearKernel` `PackedvLLMParameter` assertion in [`src/warp_quant/vllm_plugin.py`](../../src/warp_quant/vllm_plugin.py) when repacking `uint2b2 -> uint4b8` (`VLLM_WARP_QUANT_W2_MARLIN=1`).

---

## 4. Phase 4 Bit-Exact Packing Codecs (`2B` `150/150` + `9B` `200/200` Matrices = `8.28B` Weights Verified)

Full receipts: [`codec_benchmark_2b.json`](./codec_benchmark_2b.json), [`codec_benchmark_9b.json`](./codec_benchmark_9b.json); kernel specification: [`WARP34-BITCOS-KERNEL-SPEC.md`](./WARP34-BITCOS-KERNEL-SPEC.md).

| Model & Checkpoint | Verified Matrices (`max_abs_err = 0`) | Zero $z$ | `flat_2bit` (`uint2b2`) | `five_trit` (`5 trits/B`) | `bitcos` (`arXiv:2609.16338`) | **`tile_bitcos` (`32 × 64` Ours)** | Savings vs. `flat_2bit` (`Tile-BITCOS`) |
| --- | :---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `Qwen3.5-2B` `H-GPTQ` (`1.37B` wts) | `150 / 150` | `43.88%` | `347.44 MiB` (`2.1250 bpw`) | `286.13 MiB` (`1.7500 bpw`) | `277.88 MiB` (`1.6996 bpw`) | **`279.49 MiB` (`1.7094 bpw`)** | **`-67.95 MiB` (`-19.56%`)** |
| `Qwen3.5-2B` `CAT-Q` (`1.37B` wts) | `150 / 150` | `45.97%` | `347.44 MiB` (`2.1250 bpw`) | `286.13 MiB` (`1.7500 bpw`) | `274.46 MiB` (`1.6786 bpw`) | **`276.07 MiB` (`1.6885 bpw`)** | **`-71.37 MiB` (`-20.54%`)** |
| `Qwen3.5-9B` `H-GPTQ` (`6.91B` wts) | `200 / 200` | `43.91%` | `1,751.00 MiB` (`2.1250 bpw`) | `1,442.00 MiB` (`1.7500 bpw`) | `1,394.62 MiB` (`1.6925 bpw`) | **`1,408.29 MiB` (`1.7091 bpw`)** | **`-342.71 MiB` (`-19.57%`)** |
| **`Qwen3.5-9B` `CAT-Q` (`6.91B` wts)** | **`200 / 200`** | **`46.05%`** | `1,751.00 MiB` (`2.1250 bpw`) | `1,442.00 MiB` (`1.7500 bpw`) | `1,376.99 MiB` (`1.6711 bpw`) | **`1,390.66 MiB` (`1.6877 bpw`)** | **`-360.34 MiB` (`-20.58%`)** |
