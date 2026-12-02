# Calibration A/B: `calib-qwen-strata-v1` vs `calib-cascade-v1` (`Qwen3.5-2B`, `W4A16-HGPTQ`) — 2026-12-02

Controlled validation of the hypothesis that the new stratified calibration corpus
(`out/calib/calib-qwen-strata-v1.jsonl`, formerly `calib-qwen-master-v1`, sha256
`a3fca0976c52d924a37cddceebab31c73a18fd27f6086a6d2ab7a0f07b0a20e0`) is a better calibration
set than the frozen `data/calib-cascade-v1.jsonl` (sha256 `1c7964a0…`) used by the champion
`W4A16-HGPTQ` recipe.

**Scope decision**: test on the standard pipeline already optimized for the rest of the
family (`g64-h64`, static actorder, Cholesky GPTQ + H-CD, MTP/Vision GPTQ, W8 `mtp.fc`) —
not on ternary-specific knobs (`H_2048`, rank-256 LoRA, STE schedules, etc.).

## 1. Design

Three arms, all on the same host (NVIDIA GB10), same code (`d0dfcd5` + working tree), same
base snapshot (`15852e8c16360a2fea060d615a32b45270f8a8fc`), same `template_sha`
(`e57684ba…`), and a single joint probe pass over all three arms so the BF16 reference is identical
(`probe-v4` PPL `3.8289`, `probe-guard` PPL `12.7882`):

| Arm | `--calib` | Samples × seq-len | Kept Hessian tokens |
| --- | --- | --- | ---: |
| A: `cascade-v1` | `data/calib-cascade-v1.jsonl` | 999 × 4096 (recipe default) | 2,630,868 (64.3% fill) |
| B: `strata-v1` | `out/calib/calib-qwen-strata-v1.jsonl` | 999 × 4096 | 1,653,998 (40.4% fill) |
| C: `cascade-v1-tokenmatched` | `data/calib-cascade-v1.jsonl` | 622 × 4096 | 1,656,070 (matches B) |

Arm C isolates **distribution** from **token budget**: strata rows are naturally shorter
(4096-native design), so at equal nominal budget it feeds ~37% fewer Hessian tokens.
Kept-token totals are recorded in the `token_budgets` section of
[`calib_set_audit.json`](./calib_set_audit.json) (re-derivable via `--budget PATH:N:L`).
All reported numbers come from the final joint probe pass; an earlier separate probe of
arm C was discarded because its BF16 base differed slightly (3.8372 vs 3.8289).
Receipts: [`rot_receipts/`](./rot_receipts/) — identical in every field except `calib`,
`num_samples` (arm C), and wall time.

## 2. Data-level audit (exact runner rendering + head window)

[`calib_set_audit.json`](./calib_set_audit.json), produced by
[`scripts/audit_calib_sets.py`](../../scripts/audit_calib_sets.py); first 512 rows at 2048.
Row states distinguish window truncation (`mid_think`) from source rows ending inside an
unclosed think (`unclosed_think`, 0% in all three sets):

| | cascade-v1 | qwenfinals | strata-v1 |
| --- | ---: | ---: | ---: |
| Cut mid-`think` (zero final-answer tokens) | 28.1% | 33.6% | **7.4%** |
| …math rows | 80.8% | 74.0% | **11.0%** |
| Rows reaching a final answer | 50.6% | 45.1% | **87.9%** |
| Budget spent on final answers | 14.7% | 8.9% | **43.9%** |
| Empty-think (`thinking=False`, EvalScope mode) | 6.6% | 0.2% | **41.0%** |
| SWE / multilingual / prose rows | 3 / 0 / 0 | 3 / 0 / 0 | **91 / 61 / 31** |

Reproduces the 2026-11-21 analysis exactly (28.1% / 80.8% / 33.6%). Corpus construction
audit (1,200 rows, modes, domains, decontamination): [`strata-corpus-audit.json`](./strata-corpus-audit.json).

## 3. Results

Full per-domain receipts: [`probe_comparison.json`](./probe_comparison.json).

### 3.1 Headline

| Metric | A: cascade 999 | C: cascade 622 (token-matched) | B: strata 999 |
| --- | ---: | ---: | ---: |
| `probe-v4` weighted KL ↓ | **0.0638** | 0.0662 | 0.0673 |
| `probe-v4` mean KL ↓ | **0.2373** | 0.2501 | 0.2446 |
| `probe-v4` PPL | **3.9124** | 3.9686 | 3.9167 |
| `probe-guard` mean KL ↓ | 0.0510 | 0.0510 | **0.0413** (−18.9%) |
| `probe-guard` weighted KL ↓ | 0.0664 | 0.0655 | **0.0494** (−25.7%) |

### 3.2 Per-domain `probe-v4` mean KL

| Domain | A: cascade 999 | C: cascade 622 | B: strata 999 | Winner |
| --- | ---: | ---: | ---: | --- |
| belebele_arb_Arab | 0.0874 | 0.1021 | **0.0626** | strata (−28%) |
| belebele_deu_Latn | 0.0690 | 0.0655 | **0.0448** | strata (−35%) |
| belebele_fra_Latn | 0.0543 | 0.0486 | **0.0403** | strata (−26%) |
| belebele_hin_Deva | 0.0829 | 0.0824 | **0.0559** | strata (−33%) |
| belebele_ita_Latn | 0.0556 | 0.0532 | **0.0484** | strata (−13%) |
| belebele_jpn_Jpan | 0.0718 | 0.0717 | **0.0590** | strata (−18%) |
| belebele_rus_Cyrl | 0.0635 | 0.0608 | **0.0453** | strata (−29%) |
| belebele_spa_Latn | 0.0507 | 0.0523 | **0.0400** | strata (−21%) |
| belebele_zho_Hans | 0.0670 | 0.0605 | **0.0523** | strata (−22%) |
| chat | **0.0349** | 0.0366 | 0.0405 | cascade (+16% strata) |
| conversational_agent | **0.2605** | 0.2629 | 0.3094 | cascade (+19% strata) |
| instruction_following | **0.0289** | 0.0292 | 0.0309 | cascade (+7% strata) |
| math | 0.0239 | **0.0233** | 0.0288 | cascade (+24% strata) |
| science | 0.0305 | **0.0302** | 0.0343 | cascade (+13% strata) |
| swe | **1.9144** | 2.0249 | 1.9509 | cascade full / strata at matched tokens |
| terminal_agent | 0.6441 | 0.7014 | **0.5979** | strata (−7%) |

`probe-guard`: strata improves **every** domain (belebele −11…−36%, `no_robots` −9.6%);
arm C ≈ arm A, so the guard gain is distribution-driven, not a token-budget artifact.

## 4. Verdict

1. **The structural hypothesis is validated where it predicted.** Strata's multilingual
   coverage and balanced domain mix deliver large, consistent belebele gains (−13…−35%)
   and a uniformly better OOD guard (−19% mean KL, −26% weighted KL). These persist at
   matched token budget → genuine distribution effects.
2. **Token budget explained most of the v4 headline gap.** Cascade's apparent v4 win
   (0.0638 vs 0.0673 weighted KL) shrinks to a near-tie at matched tokens (0.0662 vs
   0.0673), and strata wins mean KL (0.2446 vs 0.2501) and PPL (3.9167 vs 3.9686) per
   token. Strata is markedly more token-efficient: same fidelity class with 37% fewer
   Hessian tokens.
3. **Cascade's English math/chat/agent edge is also real, not just budget.** At matched
   tokens cascade still beats strata on math (0.0233 vs 0.0288), chat, science, and
   conversational_agent. Its long foreign-CoT traces — even truncated mid-`think` —
   excite reasoning directions that W4's 16 levels still benefit from. At W4 the
   coverage holes that explode at W1.58 are partially forgiven by the finer grid.
4. **Net**: strata is a genuine improvement for multilingual + OOD robustness and
   per-token efficiency, near-neutral on the weighted v4 headline, slightly worse on
   English math/chat KL. It is **not a uniform win at W4A16**; the stronger case for it
   remains low-bitrate (W1.58/W2), where uncalibrated directions blow up (controlled
   ternary A/B still pending).

### Candidate follow-ups (not yet run)

- **Blend arm**: cascade + strata concatenation (math/CoT coverage + multilingual/tool
  coverage) at matched token budget.
- **Strata extension**: add bounded-think math derivation rows to close the math gap
  without re-importing foreign-CoT truncation defects.
- **Controlled ternary A/B** (`CAT-Q w158_g128 + H_64`, only `--calib` differs) to test
  the low-bitrate hypothesis where the predicted effect size is largest.

## 5. Reproduction

```bash
# Data audit + exact arm token budgets (CPU)
HF_HUB_OFFLINE=1 uv run --no-sync python scripts/audit_calib_sets.py \
  --files data/calib-cascade-v1.jsonl out/calib/calib-qwen-strata-v1.jsonl \
          data/calib-cascade-qwenfinals.jsonl \
  --rows 769 --calib-rows 512 --lengths 2048 4096 \
  --budget data/calib-cascade-v1.jsonl:999:4096 \
           out/calib/calib-qwen-strata-v1.jsonl:999:4096 \
           data/calib-cascade-v1.jsonl:622:4096 \
  --out out/calib/calib_set_audit.json

# Arms (GB10: ~41 min A, ~26 min B, ~29 min C; probes ~4 min/arm)
HF_HUB_OFFLINE=1 uv run --no-sync warp-quant quantize --model 2b \
  --calib data/calib-cascade-v1.jsonl --output-dir out/w4a16-2b-calib-ab/cascade-v1
HF_HUB_OFFLINE=1 uv run --no-sync warp-quant quantize --model 2b \
  --calib out/calib/calib-qwen-strata-v1.jsonl --output-dir out/w4a16-2b-calib-ab/strata-v1
HF_HUB_OFFLINE=1 uv run --no-sync warp-quant quantize --model 2b \
  --calib data/calib-cascade-v1.jsonl --num-samples 622 \
  --output-dir out/w4a16-2b-calib-ab/cascade-v1-tokenmatched
HF_HUB_OFFLINE=1 uv run --no-sync warp-quant probe --model 2b \
  --quant out/w4a16-2b-calib-ab/cascade-v1 out/w4a16-2b-calib-ab/strata-v1 \
          out/w4a16-2b-calib-ab/cascade-v1-tokenmatched
```

Naming note: `calib-qwen-strata-v1` was renamed from `calib-qwen-master-v1` on 2026-12-02
(content byte-identical). Historical receipts (`out/ptq_*`, `out/w4a16-2b-master-v1/`)
retain the old name; lineage is recorded in `calib_set_audit.json`.