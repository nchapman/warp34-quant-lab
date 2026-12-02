"""Unit tests for PrismML Ternary Bonsai importer and warp_quant_input_signs."""

from __future__ import annotations

import torch

from warp_quant.hadamard_gptq import _hadamard_rotate_last_dim
from warp_quant.rco.options import pack_candidate
from warp_quant.ternary.import_bonsai import (
    apply_prism_fwht_last_dim,
    pack_5trit_ptq1,
    unpack_5trit_ptq1,
    unpack_mlx_2bit_ternary,
    unpack_mlx_4bit_affine,
)


def _pack_mlx_2bit(codes_i8: torch.Tensor) -> torch.Tensor:
    q = (codes_i8 + 1).to(torch.int64)
    n_out, k_in = q.shape
    shifts = torch.arange(0, 32, 2, dtype=torch.int64)
    words = (q.view(n_out, k_in // 16, 16) << shifts).sum(dim=-1)
    return words.to(torch.uint32)


def test_unpack_mlx_2bit_ternary_exact() -> None:
    torch.manual_seed(0)
    n_out, k_in, g = 64, 256, 128
    codes = torch.randint(-1, 2, (n_out, k_in), dtype=torch.int8)
    scales = torch.rand((n_out, k_in // g), dtype=torch.float16).clamp(min=0.05)
    biases = -scales
    w_u32 = _pack_mlx_2bit(codes)

    c_out, s_out = unpack_mlx_2bit_ternary(w_u32, scales, biases)
    assert torch.equal(c_out, codes)
    assert s_out.dtype == torch.float16
    assert torch.equal(s_out, scales)

    # Verify lossless repack into compressed-tensors W2A16 uint2b2
    packed = pack_candidate(c_out, s_out, num_bits=2)
    assert packed["weight_packed"].shape == (n_out, k_in // 16)
    assert packed["weight_scale"].shape == (n_out, k_in // g)


def test_sign_folding_rmsnorm_up_proj_and_lm_head_equivalence() -> None:
    torch.manual_seed(1)
    bsz, hidden, inter, block = 3, 256, 512, 64
    x = torch.randn(bsz, hidden, dtype=torch.float32)
    gamma = torch.rand(hidden, dtype=torch.float32) + 0.5
    signs_h = torch.where(torch.randn(hidden) >= 0, 1.0, -1.0)
    signs_inter = torch.where(torch.randn(inter) >= 0, 1.0, -1.0)

    # Reference PrismML path: RMSNorm(x; gamma) -> fwht(·, block, signs_h) -> linear
    rms = torch.rsqrt(x.pow(2).mean(-1, keepdim=True) + 1e-6)
    h_ref = x * rms * gamma
    h_rot_ref = apply_prism_fwht_last_dim(h_ref, block, signs_h, inverse=False)

    # Sign-folded HF path: Qwen3_5RMSNorm(x; gamma * signs_h - 1) -> plain H_block
    hf_w = gamma * signs_h - 1.0
    h_hf = x * rms * (1.0 + hf_w)
    h_rot_hf = _hadamard_rotate_last_dim(h_hf, block, compute_dtype=torch.float32)
    assert torch.allclose(h_rot_ref, h_rot_hf, atol=1e-5)

    # MLP up_proj trit sign-folding equivalence
    w_gate = torch.randn(inter, hidden) / (hidden**0.5)
    up_codes = torch.randint(-1, 2, (inter, hidden), dtype=torch.int8)
    up_scales = torch.rand(inter, hidden // 128).clamp(min=0.05) / (hidden**0.5)
    w_up = (up_codes.float().view(inter, -1, 128) * up_scales.unsqueeze(-1)).view(inter, hidden)
    w_down = torch.randn(hidden, inter) / (inter**0.5)

    # Reference: silu(gate) * up -> fwht(·, block, signs_inter) @ w_down^T
    act_ref = torch.nn.functional.silu(h_rot_ref @ w_gate.T) * (h_rot_ref @ w_up.T)
    y_ref = apply_prism_fwht_last_dim(act_ref, block, signs_inter, inverse=False) @ w_down.T

    # Folded: flip up_codes rows by signs_inter, then plain H_block before down_proj
    up_codes_fold = up_codes * signs_inter.to(torch.int8).unsqueeze(1)
    w_up_fold = (up_codes_fold.float().view(inter, -1, 128) * up_scales.unsqueeze(-1)).view(inter, hidden)
    act_fold = torch.nn.functional.silu(h_rot_hf @ w_gate.T) * (h_rot_hf @ w_up_fold.T)
    y_fold = _hadamard_rotate_last_dim(act_fold, block, compute_dtype=torch.float32) @ w_down.T
    assert torch.allclose(y_ref, y_fold, rtol=1e-4, atol=1e-3)

    # lm_head un-rotation equivalence: fwht(h) @ W_rot^T == h @ (fwht_inv(W_rot))^T
    w_lm_rot = torch.randn(32, hidden)
    logits_ref = apply_prism_fwht_last_dim(h_ref, block, signs_h, inverse=False) @ w_lm_rot.T
    w_lm_unrot = apply_prism_fwht_last_dim(w_lm_rot, block, signs_h, inverse=True)
    logits_unrot = h_ref @ w_lm_unrot.T
    assert torch.allclose(logits_ref, logits_unrot, rtol=1e-4, atol=1e-3)


def test_unpack_mlx_4bit_affine_exact() -> None:
    torch.manual_seed(2)
    n_out, k_in, g = 32, 128, 32
    q = torch.randint(0, 16, (n_out, k_in), dtype=torch.int64)
    scales = torch.rand((n_out, k_in // g), dtype=torch.float16).clamp(min=0.01)
    biases = torch.randn((n_out, k_in // g), dtype=torch.float16)
    shifts = torch.arange(0, 32, 4, dtype=torch.int64)
    w_u32 = (q.view(n_out, k_in // 8, 8) << shifts).sum(dim=-1).to(torch.uint32)

    w_out = unpack_mlx_4bit_affine(w_u32, scales, biases)
    expected = (
        q.float().view(n_out, k_in // g, g) * scales.float().unsqueeze(-1) + biases.float().unsqueeze(-1)
    ).view(n_out, k_in)
    assert torch.allclose(w_out, expected, atol=1e-6)


def test_vllm_plugin_input_signs_tp1_and_tp2(monkeypatch) -> None:
    import types

    from warp_quant.vllm_plugin import fast_block_hadamard

    torch.manual_seed(3)
    block_size = 64
    full_width = 256
    signs = torch.where(torch.randn(full_width) >= 0, 1.0, -1.0)
    x_full = torch.randn(2, full_width, dtype=torch.bfloat16)

    # Reference: fast_block_hadamard(x * signs, block_size)
    ref_full = fast_block_hadamard(x_full * signs.to(x_full.dtype), block_size)

    # Simulate _ht_forward sign-slice logic for TP=1 and TP=2
    for tp_size in (1, 2):
        part_len = full_width // tp_size
        parts = []
        for tp_rank in range(tp_size):
            x_part = x_full[:, tp_rank * part_len : (tp_rank + 1) * part_len]
            s_slice = (
                signs if signs.numel() == part_len else signs[tp_rank * part_len : (tp_rank + 1) * part_len]
            )
            y_part = fast_block_hadamard(x_part * s_slice.to(x_part.dtype), block_size)
            parts.append(y_part)
        out = torch.cat(parts, dim=-1)
        assert torch.allclose(out, ref_full, atol=1e-3)
    del monkeypatch, types


def test_ternary_embedding_w2_matches_prism_fwht_inverse() -> None:
    import types

    from warp_quant.hadamard_gptq import _TernaryEmbeddingW2
    from warp_quant.vllm_plugin import _WarpQuantTernaryEmbeddingMethod

    torch.manual_seed(4)
    vocab, hidden, g, block = 32, 256, 128, 64
    codes = torch.randint(-1, 2, (vocab, hidden), dtype=torch.int8)
    scales = torch.rand((vocab, hidden // g), dtype=torch.bfloat16).clamp(min=0.05)
    signs = torch.where(torch.randn(hidden) >= 0, 1.0, -1.0)
    packed = pack_candidate(codes, scales, num_bits=2)

    ids = torch.tensor([[0, 5, 17, 31], [3, 11, 2, 8]], dtype=torch.long)

    # Reference: dequantize ternary -> inverse Prism FWHT
    w_rot = (codes.float().view(vocab, -1, g) * scales.float().unsqueeze(-1)).view(vocab, hidden)
    ref_table = apply_prism_fwht_last_dim(w_rot, block, signs, inverse=True).to(torch.bfloat16)
    expected = ref_table[ids]

    # HF _TernaryEmbeddingW2
    hf_emb = _TernaryEmbeddingW2(
        packed["weight_packed"],
        packed["weight_scale"],
        group_size=g,
        hadamard_block_size=block,
        signs=signs,
    )
    out_hf = hf_emb(ids)
    assert torch.allclose(out_hf.float(), expected.float(), atol=2e-2, rtol=1e-2)

    # vLLM _WarpQuantTernaryEmbeddingMethod
    vllm_method = _WarpQuantTernaryEmbeddingMethod(
        group_size=g,
        hadamard_block_size=block,
        signs=[int(x) for x in signs.tolist()],
    )
    dummy_layer = types.SimpleNamespace(
        weight_packed=packed["weight_packed"],
        weight_scale=packed["weight_scale"],
    )
    out_vllm = vllm_method.embedding(dummy_layer, ids)
    assert torch.allclose(out_vllm.float(), expected.float(), atol=2e-2, rtol=1e-2)


def test_pack_unpack_5trit_ptq1_bit_exact() -> None:
    torch.manual_seed(5)
    codes = torch.randint(-1, 2, (16, 256), dtype=torch.int8)
    scales = torch.rand((16, 2), dtype=torch.float16).clamp(min=0.05)
    packed = pack_5trit_ptq1(codes, scales)
    assert packed["weight_5trit"].shape == (16, 2, 26)
    assert packed["weight_5trit"].dtype == torch.uint8
    assert packed["weight_scale"].shape == (16, 2)
    assert packed["weight_shape"].tolist() == [16, 256]
    assert packed["weight_shape"].dtype == torch.int64
    rec = unpack_5trit_ptq1(packed["weight_5trit"])
    assert torch.equal(rec, codes)
