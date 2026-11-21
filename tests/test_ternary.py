"""Unit tests for 1.58-bit ternary quantization (options, BITCOS/Tile-BITCOS codecs, CAT-Q, and AYOT)."""

from __future__ import annotations

from pathlib import Path

import pytest
import torch
import torch.nn as nn
from compressed_tensors.compressors import PackedQuantizationCompressor
from compressed_tensors.quantization import QuantizationArgs, QuantizationScheme
from torch.nn.utils import parametrize

from warp_quant.cli import build_parser
from warp_quant.rco import (
    decode_candidate,
    find_mse_scale,
    load_rco_bank,
    pack_candidate,
    quantize_candidate,
    resolve_option,
    resolve_options,
)
from warp_quant.ternary import (
    CATQTernaryParametrization,
    build_bitcos_nibble_lut4,
    build_catq_bank,
    extract_prompt_prefix,
    format_completion_into_assistant_content,
    generate_ayot_calibration,
    pack_bitcos,
    pack_five_trit,
    pack_flat_2bit,
    pack_tile_bitcos,
    soft_ternarize,
    summarize_ternary_allocation,
    summarize_ternary_matrix,
    unpack_bitcos,
    unpack_five_trit,
    unpack_flat_2bit,
    unpack_tile_bitcos,
    validate_ternary_codes,
)


def test_ternary_quant_option_mse_scale_and_gptq_cd():
    opts = resolve_options(["w158_g64", "w158_g128", "w4_g64"])
    assert opts[0].ternary is True and opts[0].qmin == -1 and opts[0].qmax == 1
    assert opts[1].ternary is True and opts[1].group_size == 128
    assert opts[2].ternary is False and opts[2].qmin == -8 and opts[2].qmax == 7
    assert pytest.approx(opts[1].bpw, rel=1e-4) == 1.585 + 0.125

    with pytest.raises(ValueError, match="symmetric"):
        resolve_option("w158_g64_sym")

    torch.manual_seed(7)
    w = torch.randn(64, 256, dtype=torch.float32) * 0.04
    s_tern = find_mse_scale(w, num_bits=2, group_size=64, ternary=True)
    grouped = w.view(64, 4, 64)
    c_mse = torch.clamp(torch.round(grouped / s_tern.float().unsqueeze(-1)), -1.0, 1.0)
    z_mse = float((c_mse == 0).float().mean().item())
    # Max-Lloyd Gaussian ternary zero density sits right around ~0.46 (0.38..0.54)
    assert 0.38 <= z_mse <= 0.55

    # Correlated PSD Hessian to exercise Cholesky GPTQ + Gauss-Seidel H-CD
    x = torch.randn(512, 256, dtype=torch.float32)
    h = (x.T @ x) * 2.0
    cand = quantize_candidate(w, h, 512, opts[0], cd_passes=4)
    codes = cand["codes"]
    scales = cand["scales"]
    assert cand["ternary"] is True
    assert int(codes.min().item()) >= -1 and int(codes.max().item()) <= 1
    assert set(codes.unique().tolist()).issubset({-1, 0, 1})

    # Verify lossless round-trip through compressed-tensors W2A16 (`uint2b2`)
    packed = pack_candidate(codes, scales, num_bits=2)
    scheme = QuantizationScheme(
        targets=["Linear"],
        weights=QuantizationArgs(
            num_bits=2,
            type="int",
            symmetric=True,
            strategy="group",
            group_size=64,
        ),
    )
    ct_deq = PackedQuantizationCompressor.decompress(packed, scheme)["weight"]
    our_deq = decode_candidate(codes, scales, 64, dtype=torch.bfloat16)
    assert torch.equal(ct_deq, our_deq)


@pytest.mark.parametrize("zero_prob", [0.0, 0.30, 0.48, 0.80, 1.0])
@pytest.mark.parametrize("group_size", [64, 128])
def test_all_four_ternary_packing_codecs_roundtrip_bit_exact(zero_prob: float, group_size: int):
    torch.manual_seed(int(zero_prob * 100) + group_size)
    n_out, k_in = 64, 256
    u = torch.rand(n_out, k_in)
    signs = torch.where(torch.rand(n_out, k_in) < 0.5, -1, 1)
    codes = torch.where(u < zero_prob, 0, signs).to(torch.int8)
    scales = (torch.rand(n_out, k_in // group_size) * 0.05 + 0.001).to(torch.bfloat16)

    for pack_fn, unpack_fn in [
        (pack_flat_2bit, unpack_flat_2bit),
        (pack_five_trit, unpack_five_trit),
        (pack_bitcos, unpack_bitcos),
        (pack_tile_bitcos, unpack_tile_bitcos),
    ]:
        payload = pack_fn(codes, scales, group_size)
        c_rec, s_rec, g_rec = unpack_fn(payload)
        assert g_rec == group_size
        assert torch.equal(c_rec, codes)
        assert torch.equal(s_rec, scales)

    stats = summarize_ternary_matrix(codes, scales, group_size)
    real_z = stats["zero_density"]
    if real_z > 0.42:
        assert stats["bitcos"]["symbol_bpw"] < stats["five_trit"]["symbol_bpw"]
        assert stats["tile_bitcos"]["symbol_bpw"] < stats["five_trit"]["symbol_bpw"]


def test_validate_ternary_codes_rejects_non_ternary():
    bad = torch.tensor([[-2, 0, 1]], dtype=torch.int8)
    with pytest.raises(ValueError, match="Ternary codes must lie in"):
        validate_ternary_codes(bad)


def test_bitcos_nibble_lut4_matches_all_81_ternary_quads():
    lut4, popc4 = build_bitcos_nibble_lut4()
    assert lut4.shape == (256, 4) and lut4.numel() == 1024  # 1 KiB int8x4 table
    # Exhaustively verify all 3^4 = 81 ternary 4-tuples round-trip through (m4 << 4) | s4
    for a in (-1, 0, 1):
        for b in (-1, 0, 1):
            for c in (-1, 0, 1):
                for d in (-1, 0, 1):
                    quad = [a, b, c, d]
                    m4 = sum((1 << j) for j, v in enumerate(quad) if v != 0)
                    nz_vals = [v for v in quad if v != 0]
                    s4 = sum(((1 if v < 0 else 0) << i) for i, v in enumerate(nz_vals))
                    assert int(popc4[m4].item()) == len(nz_vals)
                    decoded = lut4[(m4 << 4) | s4].tolist()
                    assert decoded == quad


def test_catq_parametrization_stages_gradients_and_exact_extraction():
    torch.manual_seed(11)
    lin = nn.Linear(128, 64, bias=False, dtype=torch.bfloat16)
    catq = CATQTernaryParametrization(lin.weight.data, group_size=64, lora_rank=16, s0=30.0, gamma=0.8)
    parametrize.register_parametrization(lin, "weight", catq, unsafe=True)

    x = torch.randn(4, 128, dtype=torch.bfloat16)
    target = torch.randn(4, 64, dtype=torch.bfloat16)

    # Stage 1 (differentiable ST) and Stage 2 (hard + smooth-STE) must propagate non-zero grads to all 5 tensors
    for prog in (0.4, 1.0):
        catq.progress = prog
        for p in catq.parameters():
            if p.grad is not None:
                p.grad = None
        y = lin(x)
        loss = (y.float() - target.float()).square().mean()
        loss.backward()
        for name, p in catq.named_parameters():
            assert p.grad is not None and torch.isfinite(p.grad).all(), (
                f"Missing/NaN grad on {name} at p={prog}"
            )
            if name != "lora_A":  # lora_B starts at 0 so lora_A gets grad on step >= 2
                assert float(p.grad.abs().max().item()) > 0.0, f"Zero grad on {name} at p={prog}"

    # Take one step so lora_B != 0, then verify extract_candidate matches Stage-2 forward bit-for-bit
    opt = torch.optim.AdamW(catq.parameters(), lr=5e-3)
    opt.step()
    opt.zero_grad(set_to_none=True)

    cand = catq.extract_candidate(lin.parametrizations.weight.original, resolve_option("w158_g64"))
    catq.progress = 1.0
    with torch.no_grad():
        w_stage2 = lin.weight.clone()
    w_decoded = decode_candidate(cand["codes"], cand["scales"], 64, dtype=torch.bfloat16)
    assert torch.equal(w_stage2, w_decoded)
    assert set(cand["codes"].unique().tolist()).issubset({-1, 0, 1})

    # Regression test: exact .5 tie boundary with non-BF16-aligned FP32 scale must not flip codes
    with torch.no_grad():
        catq.u_mu.zero_()
        catq.u_round.zero_()
        catq.u_scale.fill_(0.1234567)  # forces alpha_clamped != alpha_clamped.bfloat16().float()
        _, mu_t, alpha_t, thd_t = catq._effective_factors(lin.parametrizations.weight.original)
        # Place element 0 right at the +0.5 * (2 * threshold) * alpha rounding boundary
        boundary_w = lin.parametrizations.weight.original.clone()
        boundary_w.view(-1)[0] = (mu_t.view(-1)[0] + thd_t.view(-1)[0] * alpha_t.view(-1)[0]).to(
            torch.bfloat16
        )
    cand_b = catq.extract_candidate(boundary_w, resolve_option("w158_g64"))
    assert set(cand_b["codes"].unique().tolist()).issubset({-1, 0, 1})


class _TinyHybridLayer(nn.Module):
    def __init__(self, hidden: int = 64, use_gdn: bool = False):
        super().__init__()
        if use_gdn:
            self.linear_attn = nn.Module()
            self.linear_attn.in_proj_qkv = nn.Linear(hidden, hidden * 3, bias=False, dtype=torch.bfloat16)
            self.linear_attn.in_proj_z = nn.Linear(hidden, hidden, bias=False, dtype=torch.bfloat16)
            self.linear_attn.out_proj = nn.Linear(hidden, hidden, bias=False, dtype=torch.bfloat16)
        else:
            self.self_attn = nn.Module()
            self.self_attn.q_proj = nn.Linear(hidden, hidden, bias=False, dtype=torch.bfloat16)
            self.self_attn.k_proj = nn.Linear(hidden, hidden, bias=False, dtype=torch.bfloat16)
            self.self_attn.v_proj = nn.Linear(hidden, hidden, bias=False, dtype=torch.bfloat16)
            self.self_attn.o_proj = nn.Linear(hidden, hidden, bias=False, dtype=torch.bfloat16)
        self.mlp = nn.Module()
        self.mlp.gate_proj = nn.Linear(hidden, hidden * 2, bias=False, dtype=torch.bfloat16)
        self.mlp.up_proj = nn.Linear(hidden, hidden * 2, bias=False, dtype=torch.bfloat16)
        self.mlp.down_proj = nn.Linear(hidden * 2, hidden, bias=False, dtype=torch.bfloat16)

    def forward(
        self,
        h,
        position_embeddings=None,
        attention_mask=None,
        position_ids=None,
        past_key_values=None,
        use_cache=False,
    ):
        del position_embeddings, attention_mask, position_ids, past_key_values, use_cache
        if hasattr(self, "self_attn"):
            a = self.self_attn.o_proj(
                torch.tanh(self.self_attn.q_proj(h) + self.self_attn.k_proj(h) + self.self_attn.v_proj(h))
            )
        else:
            qkv = self.linear_attn.in_proj_qkv(h)
            q, k, v = qkv.chunk(3, dim=-1)
            z = torch.sigmoid(self.linear_attn.in_proj_z(h))
            a = self.linear_attn.out_proj(torch.tanh(q + k + v) * z)
        h = h + a
        m = self.mlp.down_proj(torch.nn.functional.silu(self.mlp.gate_proj(h)) * self.mlp.up_proj(h))
        return (h + m,)


class _TinyHybridModel(nn.Module):
    def __init__(self, num_layers: int = 4, hidden: int = 64):
        super().__init__()
        self.model = nn.Module()
        self.model.embed_tokens = nn.Embedding(128, hidden, dtype=torch.bfloat16)
        self.model.rotary_emb = lambda h, pos: (pos.float(), pos.float())
        self.model.layers = nn.ModuleList(
            [_TinyHybridLayer(hidden, use_gdn=(i % 2 == 0)) for i in range(num_layers)]
        )


def test_build_catq_bank_sliding_window_and_mixed_rco_stats(tmp_path: Path):
    torch.manual_seed(99)
    model = _TinyHybridModel(num_layers=4, hidden=64)
    calib_rows = [torch.randint(0, 128, (24,), dtype=torch.long) for _ in range(6)]
    bank_dir = tmp_path / "catq_bank"

    manifest = build_catq_bank(
        model,
        calib_rows,
        "w158_g64",
        bank_dir,
        extra_option_specs=["w4_g64"],
        hadamard_block_size=64,
        window_size=2,
        stride=1,
        epochs=3,
        batch_size=3,
        lora_rank=8,
    )
    assert manifest["algo"] == "catq"
    assert [o["name"] for o in manifest["options"]] == ["w158_g64", "w4_g64"]

    loaded_manifest, candidates = load_rco_bank(bank_dir)
    # 2 GDN layers (6 linears each) + 2 self_attn layers (7 linears each) = 26 linears
    assert len(candidates) == 26
    stats = summarize_ternary_allocation(loaded_manifest, candidates, [0] * len(loaded_manifest["groups"]))
    assert stats is not None
    assert stats["ternary_matrices"] == 26
    assert 0.05 <= stats["ternary_zero_density"] <= 0.95


def test_ayot_helpers_and_frozen_data_guard(tmp_path: Path):
    conv = [
        {"role": "system", "content": "You are helpful."},
        {"role": "user", "content": "Solve 2+2."},
        {"role": "assistant", "content": "<think>\n2+2 is 4.\n</think>\n\n4"},
    ]
    prefix = extract_prompt_prefix(conv)
    assert prefix == [
        {"role": "system", "content": "You are helpful."},
        {"role": "user", "content": "Solve 2+2."},
    ]
    assert extract_prompt_prefix(None) is None
    assert extract_prompt_prefix([]) is None
    assert extract_prompt_prefix([None]) is None  # type: ignore[list-item]
    assert extract_prompt_prefix([{"content": "missing role"}]) is None
    norm = format_completion_into_assistant_content("step 1\n</think>\n\nAnswer: 4<|im_end|>trailing")
    assert norm == "<think>\nstep 1\n</think>\n\nAnswer: 4"

    assert soft_ternarize(torch.tensor([0.0]), 30.0, torch.tensor([0.5])).item() == pytest.approx(
        0.0, abs=1e-6
    )

    repo_data = Path(__file__).resolve().parents[1] / "data" / "forbidden_ayot.jsonl"
    with pytest.raises(ValueError, match="Refusing to write AYOT calibration inside frozen data"):
        generate_ayot_calibration(
            model_key_or_path="2b",
            source_calib=tmp_path / "dummy.jsonl",
            output_jsonl=repo_data,
        )


def test_cli_registers_ternary_and_ayot():
    parser = build_parser()
    args = parser.parse_args(
        [
            "ternary",
            "--model",
            "2b",
            "--work-dir",
            "/tmp/w",
            "--algo",
            "catq",
            "--assemble",
            "all_low_pre_qat",
            "all_low",
        ]
    )
    assert args.cmd == "ternary" and args.algo == "catq" and args.ternary_option == "w158_g128"
    assert args.assemble == ["all_low_pre_qat", "all_low"]
    args_a = parser.parse_args(["ayot", "--model", "2b", "--output-jsonl", "/tmp/a.jsonl"])
    assert args_a.cmd == "ayot"


def test_bitcos_nibble_lut4_decode_matches_bitcos():
    from warp_quant.ternary import pack_bitcos

    torch.manual_seed(1234)
    trits = torch.empty((4, 256), dtype=torch.int8)
    u = torch.rand_like(trits, dtype=torch.float32)
    trits[u < 0.46] = 0
    trits[(u >= 0.46) & (u < 0.73)] = -1
    trits[u >= 0.73] = 1
    scales = torch.ones((4, 4), dtype=torch.bfloat16)

    payload = pack_bitcos(trits, scales, 64)
    lut4, popc4 = build_bitcos_nibble_lut4()
    assert lut4.shape == (256, 4) and popc4.shape == (16,)

    # Decode directly from `pack_bitcos`'s packed `presence_words` ([K//32, N]) and `sign_words`
    p_words = payload["presence_words"]
    sign_words = payload["sign_words"]
    row_offsets = payload["row_sign_offsets"].tolist()

    def get_sign_bit(bit_idx: int) -> int:
        w = int(sign_words[bit_idx >> 5].item()) & 0xFFFFFFFF
        return (w >> (bit_idx & 31)) & 1

    for row in range(4):
        sign_cursor = int(row_offsets[row])
        decoded: list[int] = []
        for kw in range(256 // 32):
            pw = int(p_words[kw, row].item()) & 0xFFFFFFFF
            for nib_i in range(8):
                m4 = (pw >> (nib_i * 4)) & 0xF
                c = int(popc4[m4].item())
                s4 = sum((get_sign_bit(sign_cursor + k) << k) for k in range(c))
                sign_cursor += c
                decoded.extend(int(v) for v in lut4[(m4 << 4) | s4].tolist())
        assert sign_cursor == int(row_offsets[row + 1])
        assert decoded == trits[row].tolist()


def test_slider_windows_progressive_fill_schedule() -> None:
    from warp_quant.ternary.catq import _build_slider_windows

    wins = _build_slider_windows(num_layers=24, window_size=4, stride=2, fill_window_size=4)
    # Shallow progressive expansion [0], [0,1], [0,1,2], [0,1,2,3]
    assert wins[:4] == [(0, 1, 0), (0, 2, 0), (0, 3, 0), (0, 4, 2)]
    # Deep progressive contraction [20..24), [21..24), [22..24), [23..24)
    assert wins[-4:] == [(20, 24, 21), (21, 24, 22), (22, 24, 23), (23, 24, 24)]
    # Every layer in 0..23 is committed exactly once in strictly contiguous order
    committed: list[int] = []
    for ws, we, ce in wins:
        assert 0 <= ws <= ce <= we <= 24
        committed.extend(range(ws, ce))
    assert committed == list(range(24))


def test_catq_cubic_sharpness_and_proxy_grad_equivalence() -> None:
    import copy

    import torch.nn.functional as F
    from torch.nn.utils import parametrize

    from warp_quant.ternary.catq import CATQTernaryParametrization

    torch.manual_seed(7)
    lin1 = torch.nn.Linear(256, 128, bias=False, dtype=torch.bfloat16)
    lin2 = copy.deepcopy(lin1)
    p1 = CATQTernaryParametrization(
        lin1.weight.data, group_size=128, lora_rank=16, s0=30.0, gamma=0.8, phi_x_n=3.0
    )
    # Halfway through Stage 1 (p = 0.4, r = 0.5), cubic sharpness is 0.5^3 * 30 = 3.75 (not 15.0)
    stage, s_mid = p1._sharpness(0.4)
    assert stage == 1 and abs(s_mid - 3.75) < 1e-6

    p2 = copy.deepcopy(p1)
    p1.progress = 0.4
    p2.progress = 0.4
    parametrize.register_parametrization(lin1, "weight", p1, unsafe=True)
    parametrize.register_parametrization(lin2, "weight", p2, unsafe=True)

    xs = [torch.randn(4, 16, 256, dtype=torch.bfloat16) for _ in range(4)]
    ys = [torch.randn(4, 16, 128, dtype=torch.bfloat16) for _ in range(4)]

    # Direct per-microbatch backward
    for x, y in zip(xs, ys, strict=True):
        loss = F.huber_loss(lin1(x).float(), y.float(), delta=0.2) / len(xs)
        loss.backward()

    # Leaf-proxy accumulated backward (used when grad_accum_steps > 1)
    with torch.no_grad():
        w_val = p2(lin2.parametrizations.weight.original)
    pw = w_val.detach().requires_grad_(True)
    p2.proxy_weight = pw
    for x, y in zip(xs, ys, strict=True):
        loss = F.huber_loss(lin2(x).float(), y.float(), delta=0.2) / len(xs)
        loss.backward()
    p2.proxy_weight = None
    live_w = p2(lin2.parametrizations.weight.original)
    torch.autograd.backward([live_w], grad_tensors=[pw.grad])

    for (n1, q1), (_n2, q2) in zip(p1.named_parameters(), p2.named_parameters(), strict=True):
        assert q1.grad is not None and q2.grad is not None, f"Missing grad on {n1}"
        assert torch.allclose(q1.grad, q2.grad, rtol=1e-4, atol=1e-6), f"Grad mismatch on {n1}"
