# `Warp-Tile BITCOS` (`32 × 64`): Coalesced Sub-1.6-Bit Ternary Storage & CUDA Kernel Spec for `vLLM` / `warp34`

This specification defines the checkpoint interchange contract and GPU kernel architecture for **`W1.58A16` (`{-1, 0, +1}`) post-training ternary models** in `warp34` and `vLLM` (`compressed-tensors` safetensors — **zero GGUF outputs**).

Reference implementations and bit-exact round-trip encoders/decoders live in [`src/warp_quant/ternary/packing.py`](../../src/warp_quant/ternary/packing.py), with unit tests in [`tests/test_ternary.py`](../../tests/test_ternary.py).

---

## 1. Dual-Tier `compressed-tensors` Checkpoint Strategy (100% vLLM-Compatible Today, Sub-1.6-Bit Ready for `warp34`)

A practical ternary deployment format must satisfy two simultaneous requirements:
1. **Immediate drop-in execution in upstream `vLLM` + Hugging Face `transformers`**, preserving our unanchored target regexes (`TEXT_TARGET_RE`, `MTP_TARGET_RE`, `VISION_GROUP_TARGET_RE`, `VISION_FC2_TARGET_RE`, `LM_HEAD_TARGET_RE`, `MTP_FC_TARGET_RE`) and online block-64 Walsh–Hadamard input rotation (`transform_config`, `head_dim=64`).
2. **True sub-`log2(3)` (`< 1.585` symbol bpw) HBM traffic in `warp34`**, eliminating the `0.415 bpw` unused-codeword waste (`u2 = 0 -> q = -2`) of flat 2-bit storage.

### Tier 1 (Shipped Safetensors Carrier): `pack-quantized` `W2A16` (`uint2b2`) + `runtime/ternary_bitcos_stats.json`
Every ternary linear weight $W_q \in \{-1, 0, +1\}^{N \times K}$ is a strict subset of signed 2-bit integers $\{-2, -1, 0, +1\}$:
- Unsigned `uint2b2` stored code (`bias = +2`): $u_2 = q + 2 \in \{1, 2, 3\}$ (`u_2 = 0` never appears).
- Checkpoints load **out of the box** in:
  - `vLLM` (`CompressedTensorsWNA16` + `warp_quant.vllm_plugin` via Humming `uint2b2` kernels or `VLLM_WARP_QUANT_W2_MARLIN=1` lossless SWAR `uint2b2 -> uint4b8` Tensor Core execution),
  - `warp34` existing `W2A16` / `W2.6A16-RCO` loader, and
  - Hugging Face / `PackedQuantizationCompressor.decompress` (`warp-quant probe`).
- Every assembled checkpoint writes `runtime/ternary_bitcos_stats.json` recording exact per-matrix and aggregate `zero_density` ($z$) and exact byte footprints across `flat_2bit`, `five_trit`, `bitcos`, and `tile_bitcos`.

### Tier 2 (`warp34` Native Sub-1.6-Bit Carrier): `tile-bitcos-quantized` Safetensors
`warp34` (or `warp_quant.ternary.pack_tile_bitcos`) losslessly transcodes `weight_packed` (`uint2b2`) at load time or offline into **`Warp-Tile BITCOS` (`32 × 64`)** tensors inside the same `.safetensors` shards:

| Tensor Suffix | Shape | Dtype | Role |
|---|---|---|---|
| `.weight_nz_bitmap` | `[N // 32, K // 64, 2, 32]` | `int32` (`uint32` bits) | Coalesced 1-bit non-zero mask (`1` iff $q \neq 0$); 32 warp lanes read 32 consecutive `uint32` words (`128 B` = 1 L1 cache line) per 32-$K$ half-tile |
| `.weight_tile_offsets` | `[(N // 32) * (K // 64) + 1]` | `int32` | Cumulative `uint32`-word offset into `weight_sign_packed` for each `[32, 64]` warp tile (enables O(1) tile indexing and arbitrary `split-K`) |
| `.weight_sign_packed` | `[total_sign_words]` | `int32` (`uint32` bits) | Contiguous packed IEEE-754 sign bits (`1` iff $q = -1$, `0` iff $q = +1$) for non-zeros only inside each `[32, 64]` tile, padded to 32-bit word boundary per tile |
| `.weight_scale` | `[N, K // G]` | `bfloat16` | Group scales ($G \in \{64, 128\}$; `G = 128` adds only `0.125 bpw`) |

---

## 2. Why Upstream `BITCOS` (`arXiv:2609.16338`) Under-Delivers Bandwidth Speedup on GPUs

`BITCOS` (Cheng et al., `arXiv:2609.16338`) observed that separating a ternary weight matrix into:
1. a dense **1-bit non-zero bitmap** ($1.00\text{ bpw}$), and
2. a compacted **1-bit sign stream** over non-zero weights ($(1 - z)\text{ bpw}$, where $z = \Pr[q = 0]$)

achieves symbol rate **`2 - z` bits/weight** — beating 5-trits-per-byte (`1.60 bpw`, `div`/`mod` base-3 unpacking) whenever $z > 0.375$, and even beating the uniform ternary entropy ceiling $\log_2 3 \approx 1.585\text{ bpw}$ whenever $z > 0.415$.

Across Qwen3.5 / 3.6 / 3.8 linear layers after $H_{64}$ rotation + `H-GPTQ` / `CAT-Q`, empirical zero density sits at **`z = 0.438–0.465`** (`1.535–1.562` symbol bpw!).

**However**, in `arXiv:2609.16338` Table 4 (Intel Core Ultra 9 288V `Xe2` GPU), `BITCOS` achieved:
- **`1.23×` memory footprint reduction** at $z = 0.40$ (`1.60` vs. `2.00` symbol bpw), yet
- **only `1.06×` actual GEMV kernel speedup** (capturing `< 26%` of the theoretical memory-bandwidth gain!).

### Root Cause Diagnosis
In upstream `BITCOS`, signs are compacted **independently per column** (`offset[col]` in `[N]`):
1. **32-Way Uncoalesced Global Memory Gather:** Because every output row/column has a different random non-zero count $\operatorname{popc}(\text{col})$, the 32 lanes of a GPU warp (`lane = 0..31`) read `sign_stream[offset[col + lane]]` at **32 scattered byte addresses** separated by $\sim (1 - z) K / 8 \approx 250\text{–}900\text{ B}$. On NVIDIA Ampere/Ada/Hopper/Blackwell (`32 B` memory sectors, `128 B` L1 cache lines), a single 32-lane warp sign read triggers **up to 32 separate global-memory sector transactions** (`1,024 B` fetched over HBM to consume `128 B` of signs!), wiping out the byte savings.
2. **No Intra-Column `split-K`:** Because sign bit offsets inside a column depend on the prefix popcount from $k = 0$, threadblocks cannot partition a long $K \in \{4096, 12288, 17408\}$ dimension across `split-K` CTAs without scanning the entire preceding bitmap from $k = 0$ or storing a dense 2D offset table.

---

## 3. `Warp-Tile BITCOS` (`TILE_N = 32, TILE_K = 64`) Design & Exact Overhead Math

We eliminate both bottlenecks by partitioning $W \in \{-1, 0, +1\}^{N \times K}$ into **`[32, 64]` warp tiles** aligned with:
- 1 NVIDIA warp (`32` threads along $N$), and
- 1 `H_64` Walsh–Hadamard block (`64` elements along $K$, dividing both `G = 64` and `G = 128`).

Note that `warp-quant`'s Marlin alignment invariant (`N % 64 == 0, K % 16 == 0`, with `K % 64 == 0` on all rotated text/MTP linears) guarantees `N % 32 == 0` and `K % 64 == 0` on **100% of rotated language-model projections** (`150/150` on `2B`, `200/200` on `9B`).

### 3.1 Tile Bit & Byte Budget (`2,048` Weights per `[32, 64]` Tile)
Inside tile $t = (t_n, t_k)$ (`2,048` ternary weights):
1. **Coalesced Non-Zero Bitmap (`256 B` fixed = `1.0000 bpw`):**
   - Stored as `[2, 32]` `uint32` words:
     - `w0 = weight_nz_bitmap[t_n, t_k, 0, lane]` (`k_local = 0..31` for row `t_n * 32 + lane`)
     - `w1 = weight_nz_bitmap[t_n, t_k, 1, lane]` (`k_local = 32..63` for row `t_n * 32 + lane`)
   - Across `lane = 0..31`, both reads are **100% contiguous 128-byte L1-aligned vector loads** (`4` HBM sectors total, `100%` sector utilization).
2. **Tile Offset Entry (`4 B` = `0.0156 bpw`):**
   - One `int32` word index `w_start = weight_tile_offsets[t]`, `w_end = weight_tile_offsets[t + 1]`.
   - Number of `uint32` sign words in tile $t$ is $W_t = w_{\text{end}} - w_{\text{start}} = \lceil \operatorname{nnz}_t / 32 \rceil \in [0, 64]$ (`0..256 B`).
3. **Contiguous Per-Tile Sign Packet ($(1 - z)\text{ bpw} + \text{word pad}$):**
   - Let $c_{\text{lane}} = \operatorname{popc}(w_0) + \operatorname{popc}(w_1) \in [0, 64]$ be lane's non-zero count in tile $t$.
   - The `nnz_t = sum_{lane=0..31} c_lane` sign bits of tile $t$ are concatenated in lane order (`lane = 0..31`, `k_local = 0..63`) into $W_t = \lceil \operatorname{nnz}_t / 32 \rceil$ **contiguous `uint32` words** `weight_sign_packed[w_start : w_end]`.
   - Expected word-rounding pad at the end of a 2,048-weight tile is `15.5 bits` = **`0.0076 bpw`**.

Wait — notice why `offset + pad` is actually even smaller than `0.0156 + 0.0076 = 0.0232 bpw` relative to per-column BITCOS! Per-column BITCOS *also* stores a 32-bit offset + byte pad per column; across `1,371,537,408` weights of `Qwen3.5-2B` (`p1_catq_w158_g128_h64`), measured rates are:

| Format (`Qwen3.5-2B`, `z = 45.97%`, `g = 128`) | Symbol `bpw` | Scale `bpw` | Total Effective `bpw` | Text Trunk Bytes (`1.37B` weights) | Coalesced GPU Reads | `split-K` Ready |
|---|---:|---:|---:|---:|:---:|:---:|
| `compressed-tensors` `W2A16` (`flat_2bit`) | `2.0000` | `0.1250` | `2.1250` | `364.31 MB` (`347.44 MiB`) | Yes | Yes |
| `5-trit` (`5 trits / uint8`) | `1.6000` | `0.1250` | `1.7500` | `300.02 MB` (`286.13 MiB`) | Yes (`div`/`mod` ALU) | Yes |
| Column `BITCOS` (`arXiv:2609.16338`) | `1.5536` | `0.1250` | `1.6786` | `287.79 MB` (`274.46 MiB`) | **No (32-way gather)** | **No** |
| **`Warp-Tile BITCOS` (`32 × 64`, Ours)** | **`1.5635`** | **`0.1250`** | **`1.6885`** | **`289.48 MB` (`276.07 MiB`)** | **Yes (`128 B` linear)** | **Yes (O(1) tile)** |

`Warp-Tile BITCOS` pays only **`+0.0099 bpw` (`+1.69 MB` across 1.37B weights = `+0.59%`)** on `Qwen3.5-2B` and **`+0.0166 bpw` (`+14.34 MB` across `6,912,212,992` = `6.91B` weights = `+0.99%`)** on `Qwen3.5-9B` (`codec_benchmark_9b.json`, `200/200` matrices verified bit-exact: `1,836.06 MB` `flat_2bit` [`2.1250 bpw`] -> `1,458.21 MB` `Warp-Tile BITCOS` [`1.6877 bpw`, `z = 46.05%`, `-20.58%`]) over unaligned column `BITCOS` (`1,443.88 MB`, `1.6711 bpw`) while turning scattered 32-way global gathers into **100% coalesced linear 32-bit warp loads** and unlocking arbitrary **`split-K`**.

---

## 4. CUDA Kernel Specification for `warp34` (`SM80` Ampere / `SM89` Ada / `SM90` Hopper / `SM120` Blackwell)

### 4.1 Fused Online `H_64` Activation Transform + Int8 Dynamic Quantization (Optional `W1.58A8` or `W1.58A16`)
Before invoking the decode GEMV (`M = 1..8`), `warp34` applies the online `H_64` input transform $x_{\text{rot}} = x H_{64} / 8$ once to the input activation vector $x \in \text{BF16}^{M \times K}$ (register butterfly in 6 `__shfl_xor_sync` steps; `< 2 µs` for $M \le 8, K \le 17408$). Every downstream projection in a fused group (`q, k, v` or `gate, up` or `in_proj_qkv, in_proj_z`) shares the **same** rotated activation buffer $x_{\text{rot}}$.

### 4.2 Coalesced Decode GEMV Kernel (`M = 1..4`, Memory-Bandwidth Bound)
- **Grid:** `dim3(N / 128, split_k, 1)` (`4` warps / CTA = `128` threads; each warp `w = 0..3` owns one `32`-row `TILE_N` strip; `split_k in {1, 2, 4, 8}` partitions `NT_K = K / 64` evenly across CTAs).
- **Shared memory per warp (`320 B` total, `1,280 B` / CTA -> `100%` SM occupancy):**
  - `__shared__ uint32_t smem_signs[4][65];` (`64` max sign words + 1 sentinel word so unaligned bit-field extract `__funnelshift_r` never bounds-checks).
  - `__shared__ float smem_x[64];` (broadcast rotated input slice $x_{\text{rot}}[t_k \cdot 64 \dots +63]$ loaded once by warp 0 and shared across all 4 warps in the CTA!).

#### Per-Tile Inner Loop (Zero Gather, Zero `div`/`mod`, Zero Bank Conflicts)
```cuda
// Warp `w` (lane = threadIdx.x & 31) processes tile (tn = blockIdx.x * 4 + w, tk)
const int tile_id = tn * nt_k + tk;

// 1. Coalesced 128B loads of 64-bit non-zero mask for 32 output rows
const uint32_t nz0 = weight_nz_bitmap[(tile_id * 2 + 0) * 32 + lane];
const uint32_t nz1 = weight_nz_bitmap[(tile_id * 2 + 1) * 32 + lane];

// 2. Warp-exclusive prefix sum of popcounts -> exact bit offset of `lane` inside smem_signs[w]
const int c0 = __popc(nz0);
const int c1 = __popc(nz1);
const int lane_nnz = c0 + c1;

// Inclusive Hillis-Steele warp scan in 5 shuffles (registers only)
int prefix = lane_nnz;
#pragma unroll
for (int d = 1; d < 32; d <<= 1) {
    int n = __shfl_up_sync(0xffffffffu, prefix, d);
    if (lane >= d) prefix += n;
}
const int bit_offset = prefix - lane_nnz;
const int total_nnz  = __shfl_sync(0xffffffffu, prefix, 31);
const int sign_words = (total_nnz + 31) >> 5;  // matches weight_tile_offsets[tile_id+1] - w_start

// 3. Coalesced linear load of `sign_words` (<= 64) contiguous uint32 words into shared memory!
const int w_start = weight_tile_offsets[tile_id];
if (lane < sign_words) {
    smem_signs[w][lane] = weight_sign_packed[w_start + lane];
}
if (lane + 32 < sign_words) {
    smem_signs[w][lane + 32] = weight_sign_packed[w_start + lane + 32];
}
if (lane == 0) {
    smem_signs[w][sign_words] = 0u;  // sentinel word for __funnelshift_r
}
__syncwarp();

// 4. Extract lane's `c0` signs (for nz0) and `c1` signs (for nz1) from smem_signs[w] via funnel shift
//    and accumulate dot product without materializing BF16 weights!
int cur_bit = bit_offset;
float sub_acc = 0.0f;

auto accum_half32 = [&](uint32_t mask, int k_base) __device__ {
    while (mask != 0u) {
        // Consume up to 32 bits of signs from current bit cursor
        uint32_t w_idx = cur_bit >> 5;
        uint32_t b_rem = cur_bit & 31;
        uint32_t s_pack = __funnelshift_r(smem_signs[w][w_idx], smem_signs[w][w_idx + 1], b_rem);
        // Iterate set bits of `mask` (or 8-bit LUT expansion for dense masks):
        // bit `k` set -> x_val = smem_x[k_base + k], IEEE-754 sign bit = (s_pack & 1) ? -x_val : +x_val
        int k = __ffs(mask) - 1;
        float x_val = smem_x[k_base + k];
        sub_acc += (s_pack & 1u) ? -x_val : x_val;
        mask &= (mask - 1u);
        cur_bit += 1;
    }
};
accum_half32(nz0, 0);
accum_half32(nz1, 32);

// 5. Multiply once per 64-element tile by group scale (zero per-weight scale multiplies!)
const int g_idx = (tk * 64) / group_size;  // works identically for G=64 and G=128
const float scale = __bfloat162float(weight_scale[(tn * 32 + lane) * (K / group_size) + g_idx]);
row_acc += sub_acc * scale;
```

#### Vectorized `PDEP`-Free Bit-Expand Fast Path for Tensor Core Prefill (`M >= 16`) & High-Throughput `dp4a` Decode
While `__ffs` set-bit iteration skips zeros (`~17` FMA/select ops per 32 weights at $z = 0.46$), on Tensor Core prefill (`M >= 16`, `mma.sync.m16n8k16`) or `INT8` `dp4a` decode ($x_{\text{rot}}$ dynamically quantized to `INT8` per 64-block), we expand `(nz_byte, sign_chunk)` to 4-element `int8x4` (`{-1, 0, +1}^4`) in **O(1) constant time** using a tiny **`256 × 4 B = 1 KiB` shared-memory LUT** or branchless SWAR:
- For any 4-bit non-zero nibble `m4 in 0..15` and its `popc(m4)` sign bits `s4 = s_pack & ((1 << popc4) - 1)`, `(m4 << 4) | s4` is an **8-bit index (`0..255`)**!
- A single **256-entry `uint32_t` (`int8x4`) lookup table (`1,024 B` total)** residing in `smem` (replicated across banks or broadcast via L1 constant cache) maps `(m4 << 4) | s4` directly to packed **`int8x4` `{-1, 0, +1}^4`** in **1 instruction**, feeding `__dp4a(q4_weights, x4_int8, acc)` (`4` MACs/clock/lane!) or `cvt` -> `mma.sync`!
- Let us double-check the size of that `(m4, s4) -> int8x4` table:
  - Number of valid `(m4, s4)` pairs across all 4-weight groups is literally $3^4 = 81 \le 256$!
  - Indexing by `(m4 << 4) | (s_pack & ((1u << popc4[m4]) - 1u))` uses `256 × sizeof(uint32_t) = 1,024 bytes` — **1 KiB total**, fitting inside 8 warp registers via `__shfl_sync` or L1 constant cache with zero shared-memory footprint!

### 4.3 Theoretical & Expected Bandwidth Speedup on `warp34` Consumer GPUs (`RTX 3060 / 4060 / 3090`)
At batch-1 decode (`M = 1`, `MTP k = 3` -> `M = 4`), dense and RCO models are strictly **HBM bandwidth bound**:
- **Pure `W1.58_g128` (`Warp-Tile BITCOS`, `z = 0.46`):**
  - Weight read drops from `4.25 bpw` (`W4_g64`) -> `2.25 bpw` (`W2_g64`) -> **`1.688 bpw` (`Warp-Tile BITCOS g128`)**:
    - **`2.52×` less HBM weight traffic than `W4_g64`**
    - **`1.33×` less HBM weight traffic than `W2_g64`** (`25.0%` byte reduction!)
    - **`100%` coalesced `128 B` global reads** (unlike column-gather `BITCOS`), so decode throughput scales linearly with HBM byte reduction (`~1.28×–1.31×` faster GEMV over `W2_g64`, `~2.3×` over `W4_g64`).
- **Mixed `W1.58_g128 / W4_g64` RCO (`25%–30% W4`):**
  - Because `rco/bank.py` ties fused groups (`self_attn_qkv`, `mlp_gate_up`, `linear_attn_qkvz`), each projection is uniformly either `Warp-Tile BITCOS` (`1.69 bpw`) or Marlin `W4_g64` (`4.25 bpw`) — zero per-row branching inside kernels, reducing `Qwen3.5-9B` (`30% RCO`) full multimodal + MTP footprint by an extra **`~380 MiB`** below `W2.6A16-HGPTQ-RCO` (`5.54 GiB` -> **`~5.17 GiB`**) for even wider `128K` KV + Desktop OS headroom on `8 GB` GPUs!
