"""CPU unit tests for DFlash2DraftModel and W4A16-HGPTQ regex/codec helpers."""

from __future__ import annotations

import re

import pytest
import torch

from warp_quant.dflash2 import (
    DFLASH2_FC_TARGET_RE,
    DFLASH2_W4_TARGET_RE,
    DFlash2DraftModel,
    DFlashGroupedConv,
    _dequantize_packed_w,
    extract_target_features,
)
from warp_quant.hadamard_gptq import _hadamard_rotate_weight, _pack_w4_tensor


def test_dflash2_target_regexes():
    w4_pat = re.compile(DFLASH2_W4_TARGET_RE.removeprefix("re:"))
    fc_pat = re.compile(DFLASH2_FC_TARGET_RE.removeprefix("re:"))

    for name in (
        "layers.0.self_attn.q_proj",
        "layers.4.self_attn.o_proj",
        "layers.2.mlp.down_proj",
        "layers.1.attention_conv.kernel_projection",
        "layers.3.mlp_conv.kernel_projection",
    ):
        assert w4_pat.search(name), f"W4 regex missed {name}"
        assert not fc_pat.search(name), f"FC regex unexpectedly matched {name}"

    assert fc_pat.search("fc")
    assert not w4_pat.search("fc")
    for excluded in (
        "candidate_selector.hidden_projection",
        "candidate_selector.predecessor_codebook",
        "candidate_selector.successor_codebook",
        "layers.0.attention_conv.base_kernel",
    ):
        assert not w4_pat.search(excluded)
        assert not fc_pat.search(excluded)


def test_dflash2_grouped_conv_identity_and_model_forward():
    conv = DFlashGroupedConv(hidden_size=64, block_size=8, taps=2, group_size=16)
    with torch.no_grad():
        conv.kernel_projection.weight.zero_()
    x = torch.randn(1, 8, 64)
    y_in, delta = conv.prepare(x)
    assert torch.allclose(y_in, x, atol=1e-6)
    y_out = conv.finish(y_in, delta)
    assert torch.allclose(y_out, x, atol=1e-6)

    cfg = {
        "hidden_size": 64,
        "intermediate_size": 128,
        "num_hidden_layers": 2,
        "num_attention_heads": 4,
        "num_key_value_heads": 2,
        "head_dim": 16,
        "rms_norm_eps": 1e-6,
        "rope_parameters": {"rope_theta": 10000.0},
        "dflash_config": {
            "block_size": 8,
            "conv_kernel_size": 2,
            "conv_group_size": 16,
            "target_layer_ids": [0, 1],
            "mask_token_id": 0,
        },
        "target_feature_sources": [0, 1, "final_postnorm"],
    }
    model = DFlash2DraftModel(cfg)
    hs = tuple(torch.randn(1, 12, 64) for _ in range(4))
    th = extract_target_features(hs, cfg["target_feature_sources"])
    assert th.shape == (1, 12, 192)
    out = model(th, torch.randn(1, 8, 64))
    assert out.shape == (1, 8, 64)


def test_extract_target_features_averages_hyper_connection_streams():
    """DFlash2 drafters read the HC stream mean of each completed block, not the raw stack.

    Qwen4Exp / Qwen4Moe carry hc_count residual streams (HC outer, HS inner). Without
    the reduction the fused `fc` input would be hc_count times too wide.
    """
    torch.manual_seed(0)
    hc_count, hidden_size, seq = 4, 8, 5
    sources = [1, 3]
    # hidden_states[0] is the embedding boundary; block i lives at index i + 1.
    hs = tuple(torch.randn(1, seq, hc_count * hidden_size) for _ in range(5))

    th = extract_target_features(hs, sources, hc_count=hc_count, hidden_size=hidden_size)

    assert th.shape == (1, seq, len(sources) * hidden_size)
    for slot, block in enumerate(sources):
        want = hs[block + 1].unflatten(-1, (hc_count, hidden_size)).float().mean(dim=-2)
        got = th[..., slot * hidden_size : (slot + 1) * hidden_size].float()
        torch.testing.assert_close(got, want, rtol=1e-2, atol=1e-2)


def test_extract_target_features_hc_geometry_is_validated_and_final_postnorm_not_reduced():
    hc_count, hidden_size, seq = 4, 8, 3
    hs = tuple(torch.randn(1, seq, hc_count * hidden_size) for _ in range(3))
    hs = (*hs, torch.randn(1, seq, hidden_size))  # final_postnorm is already combined

    th = extract_target_features(hs, [0, "final_postnorm"], hc_count=hc_count, hidden_size=hidden_size)
    assert th.shape == (1, seq, 2 * hidden_size)
    torch.testing.assert_close(th[..., hidden_size:].float(), hs[-1].float())

    with pytest.raises(ValueError, match="hidden_size is required"):
        extract_target_features(hs, [0], hc_count=hc_count)
    with pytest.raises(ValueError, match="hc_count\\*hidden_size"):
        extract_target_features(hs, [0], hc_count=hc_count, hidden_size=hidden_size + 1)

    # Non-hyper-connected targets keep the plain concatenation behaviour.
    plain = tuple(torch.randn(1, seq, hidden_size) for _ in range(4))
    assert extract_target_features(plain, [0, 1]).shape == (1, seq, 2 * hidden_size)


def test_dflash2_dequantize_hadamard_roundtrip():
    torch.manual_seed(0)
    w = torch.randn(64, 128, dtype=torch.float32)
    w_rot = _hadamard_rotate_weight(w, 64)
    packed = _pack_w4_tensor(w_rot.to(torch.bfloat16), strategy="group", group_size=64)
    w_rec = _dequantize_packed_w(
        packed["weight_packed"],
        packed["weight_scale"],
        packed["weight_shape"].tolist(),
        hadamard_block_size=64,
    )
    cos = torch.nn.functional.cosine_similarity(w.flatten(), w_rec.float().flatten(), dim=0).item()
    assert cos > 0.99


def test_dflash_v1_no_conv_forward():
    cfg = {
        "hidden_size": 64,
        "intermediate_size": 128,
        "num_hidden_layers": 2,
        "num_attention_heads": 4,
        "num_key_value_heads": 2,
        "head_dim": 16,
        "rms_norm_eps": 1e-6,
        "rope_theta": 10_000_000.0,
        "dflash_config": {
            "block_size": 16,
            "mask_token_id": 248077,
            "target_layer_ids": [1, 5, 9],
        },
    }
    model = DFlash2DraftModel(cfg).to(torch.bfloat16)
    assert not model.layers[0].has_conv
    assert not hasattr(model.layers[0], "attention_conv")
    th = torch.randn(1, 20, 3 * 64, dtype=torch.bfloat16)
    noise = torch.randn(1, 16, 64, dtype=torch.bfloat16)
    y = model(th, noise)
    assert y.shape == (1, 16, 64)
    assert torch.isfinite(y).all()
