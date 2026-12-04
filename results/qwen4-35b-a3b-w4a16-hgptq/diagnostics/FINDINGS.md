# What drives the Qwen4-35B-A3B fidelity scores?

These are follow-up measurements on the **same** H200 checkpoint, base revision, frozen datasets, and native Qwen4 token IDs as the [original run](../TECHNICAL.md). Nothing was recalibrated. The original all-token results stand; splitting by role answers a different question.

## Most text divergence is on the supplied prompt

We used the pinned Python chat encoder's `render_tokens_and_labels` method (assistant training labels vs ignored context), asserted that its IDs exactly matched the original probe for every row, and shifted labels by one for next-token scoring. The table compares direct upstream Transformers BF16, one conversation per forward, against the W4 streaming probe. Assistant includes reasoning; context includes non-trainable protocol positions.

| Set / token type | Tokens | Upstream BF16 PPL | W4 PPL | Mean KL vs upstream | Top-1 agreement |
|---|---:|---:|---:|---:|---:|
| Main / assistant | 591,181 | 2.625 | 2.638 | 0.0600 | 93.50% |
| Main / context | 253,703 | 411.97 | 411.44 | 0.6591 | 75.20% |
| Guard / assistant | 7,641 | 10.486 | 10.460 | 0.0800 | 89.35% |
| Guard / context | 12,749 | 187.88 | 196.03 | 0.3445 | 78.69% |

Context accounts for **30.0% of main tokens but 82.5% of aggregate streamed BF16-vs-W4 KL**. Every one of the 65,520 scored SWE tokens was context: those 4,096-token prefixes never reach a scored assistant token. On `conversational_agent`, upstream BF16 PPL is 4,038 on the 68,953 context tokens and 2.36 on the 4,227 assistant tokens. [Full split by domain](role_fidelity.json).

A [role-swap control](role_swap.json) held the 960 scored BPE IDs fixed (positions 64–1023 of the first system message in main-probe rows 20 and 29, zero-based). The role and preceding prompt changed, not the measured text. On the agent policy, upstream BF16 PPL was 312 as system content, 319 as user content, and 4.98 as assistant content. On the SWE policy the corresponding values were 76.8, 60.2, and 1.81. This effect exists without quantization; it does not prove a particular training procedure or remove prompt tokens from the original metric.

## BF16 control and weight substitutions

On an 80-token chat, the streamed BF16 path matched upstream at every decoder layer input tested and in its logits. For the two 4,096-token agent/SWE inputs, [single-row controls](controls.json) likewise gave zero output KL and 100% top-1 agreement. When those rows were grouped with two other rows for hyper-connection/MLP operations (attention still per sequence), BF16-only KL against upstream rose to 0.844 / 0.563. Replacing fast attention with upstream attention did not remove the discrepancy. The control is not a number one can subtract from the quantized KL. A [first-layer trace](batch_trace.json) isolates the first observed difference on the agent row: the layer-0 attention input and linear-attention output match exactly, but the hyper-connection injection weights differ (0.57% relative L2), changing 6.8% of post-attention BF16 residual elements. On identical inputs, the tested router, grouped experts, shared MLP and PLE gather match. This locates the first discrepancy without claiming it accounts for every later divergence.

We reran the entire original probe, changing only the streamed text forward pass to use one sequence per hyper-connection/MLP operation rather than flattened token blocks. [Per-sequence results](perseq-probe.json): main mean KL 0.242 vs 0.239 originally; guard mean KL 0.243 vs 0.243. MTP top-1 77.57%, main vision 90.40%, vision guard 88.15%. Batching affects individual logits but does **not** explain away aggregate W4 drift.

[Weight substitution controls](attribution.json) used the first main-probe row with at least 2,200 tokens in each of chat, math, agent and SWE (rows 1, 8, 20, 29; 4,096 tokens each). Restoring the whole BF16 MLP or the BF16 attention blocks reduced KL on these four examples, but neither recovered the BF16 model. Restoring just the BF16 n-gram table (keeping candidate projection weights) or using the BF16 output head made little difference. These limited controls do not establish an optimal precision allocation.

## MTP: consistency with its own target vs agreement between drafts

On the original 32 MTP rows (512-token cap), **9,330 of 11,776 positions are context**. We compared each draft to its own target's next-token logits at the aligned position, using the respective model's output head and per-sequence execution. On the 2,446 assistant positions:

| Teacher-forced metric | BF16 | W4 |
|---|---:|---:|
| Draft and own target choose same top token | 85.94% | 85.08% |
| Mean probability overlap, sum of min(draft, target) | 85.12% | 84.58% |

BF16-vs-W4 draft top-1 agreement is 93.05% on assistant positions and 73.48% on context. The latter dominates the original headline. Neither top-1 agreement nor teacher-forced overlap is measured serving acceptance or throughput. [Raw sums and denominators](target_checks.json).

## Vision: exact-token agreement is sensitive to whitespace

Under per-sequence execution the BF16 and W4 trunks predicted **100/135 gold tokens each** on the vision guard, but disagreed on 16 individual predictions. Of the 40 one-token ScreenSpot proxy labels (`text` / `icon`), raw top-1 strings matched between models on 28/40. After stripping surrounding whitespace, they matched on **37/40**; BF16 got 22/40 classes right and W4 got 23/40. This is a small binary classification proxy, not the original localization benchmark.

On the separate 302-token main vision probe, BF16 got **248** gold tokens right and W4 **242**. Whitespace does not explain every loss, and the end-to-end probability distributions do shift. [Gold-label counts and individual ScreenSpot predictions](target_checks.json).

## Would restoring a component justify a new checkpoint?

Each control restores one component to BF16, leaving the other candidate weights unchanged. These are per-sequence, all-role comparisons against the BF16 reference, using the same 135 vision guard answer tokens and 11,776 MTP positions. The attention and MLP substitutions cover the main decoder, not the MTP layer. Lower KL is better.

| Candidate | Vision guard KL | Vision guard top-1 | MTP KL | MTP top-1 |
|---|---:|---:|---:|---:|
| Unmodified W4 | 0.5263 | 88.15% | 0.3181 | 77.57% |
| [BF16 vision encoder](arm-bfvision.json) | 0.6497 | 87.41% | 0.3181 | 77.57% |
| [BF16 decoder attention](arm-bfattention.json) | 0.5886 | 89.63% | 0.2906 | 79.28% |
| [BF16 decoder MLP, including experts](arm-bfexperts.json) | 0.4333 | 88.89% | 0.2652 | 79.75% |

Restoring the MLP yields the largest KL reduction of these controls on both branches. Restoring the vision encoder alone does not rescue the guard. The effects are not additive or estimates of real-world task accuracy.

**Decision:** retain the existing checkpoint. These measurements do not justify changing calibration data or rerunning the full quantization. If better fidelity is required, test selective higher-precision experts on held-out assistant output, measuring the size trade-off. Before deployment, separately validate serving load, generated outputs, and live MTP acceptance; none were tested here.
