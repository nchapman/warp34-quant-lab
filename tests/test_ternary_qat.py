"""Unit tests for pure-W1.58 ternary LSQ/STE QAT, packed corpus isolation, and checkpoint assembly."""

from __future__ import annotations

import json
from pathlib import Path

import pytest
import torch
import torch.nn as nn
from compressed_tensors.transform import (
    TransformArgs,
    TransformConfig,
    TransformScheme,
    apply_transform_config,
)
from safetensors.torch import save_file

from warp_quant.hadamard_gptq import _hadamard_rotate_last_dim, fuse_quant_model_for_generation
from warp_quant.rco.assemble import assemble_rco_checkpoint
from warp_quant.rco.hidden_teacher import hidden_kl
from warp_quant.rco.options import decode_candidate, find_mse_scale
from warp_quant.ternary.qat import (
    LatentTernaryParam,
    _lr_multiplier,
    _TernaryLSQFn,
    build_packed_qat_corpus,
    build_ragged_microbatches,
    fast_hadamard_last_dim,
    fast_hidden_kl,
)


def test_fast_hidden_kl_matches_reference() -> None:
    torch.manual_seed(42)
    head = nn.Linear(64, 256, bias=False, dtype=torch.bfloat16)
    head.requires_grad_(False)
    t_h = torch.randn(2, 13, 64, dtype=torch.bfloat16)
    s1 = torch.randn(2, 13, 64, dtype=torch.bfloat16, requires_grad=True)
    s2 = s1.detach().clone().requires_grad_(True)

    l_ref = hidden_kl(s1, t_h, head, token_chunk_size=7, checkpointed=True)
    l_ref.backward()
    l_fast = fast_hidden_kl(s2, t_h, head, token_chunk_size=7)
    l_fast.backward()

    assert torch.allclose(l_ref, l_fast, atol=1e-5, rtol=1e-5)
    assert s1.grad is not None and s2.grad is not None
    assert torch.allclose(s1.grad.float(), s2.grad.float(), atol=2e-3, rtol=2e-2)


def test_fast_hadamard_matches_reference() -> None:
    torch.manual_seed(0)
    x = torch.randn(3, 17, 512, dtype=torch.float32)
    for bs in (64, 512):
        y_fast = fast_hadamard_last_dim(x, bs, compute_dtype=torch.float32)
        y_ref = _hadamard_rotate_last_dim(x, bs, compute_dtype=torch.float32)
        assert torch.allclose(y_fast, y_ref, atol=1e-5, rtol=1e-5)


def test_ternary_lsq_forward_and_gradients() -> None:
    torch.manual_seed(7)
    n_out, k_in, group_size = 8, 64, 32
    u = torch.randn(n_out, k_in, dtype=torch.float32, requires_grad=True)
    alpha = torch.full((n_out, k_in // group_size), 0.95, dtype=torch.float32, requires_grad=True)
    s0 = torch.full((n_out, k_in // group_size), 0.25, dtype=torch.float32)

    w_hat = _TernaryLSQFn.apply(u, alpha, s0, group_size, 1.5, 0.05, torch.float32)
    s_bf16 = (alpha.detach() * s0).to(torch.bfloat16).to(torch.float32)
    r = u.detach().view(n_out, -1, group_size) / alpha.detach().unsqueeze(-1)
    expected_q = r.round().clamp(-1.0, 1.0)
    expected_w = (expected_q * s_bf16.unsqueeze(-1)).view(n_out, k_in)
    assert torch.equal(w_hat, expected_w)

    target = torch.randn_like(w_hat)
    loss = 0.5 * (w_hat - target).pow(2).sum()
    loss.backward()

    assert u.grad is not None and alpha.grad is not None
    assert torch.isfinite(u.grad).all()
    assert torch.isfinite(alpha.grad).all()

    # Outside [-1.5, 1.5], clipped STE must zero latent gradient
    saturated = (r.abs() > 1.5).view(n_out, k_in)
    assert (u.grad[saturated] == 0).all()

    # Verify analytical LSQ formula against differentiable surrogate
    u2 = u.detach().clone().requires_grad_(True)
    a2 = alpha.detach().clone().requires_grad_(True)
    r2 = u2.view(n_out, -1, group_size) / a2.unsqueeze(-1)
    rc2 = r2.clamp(-1.5, 1.5)
    q_ste = rc2 + (r2.round().clamp(-1.0, 1.0) - rc2).detach()
    s2 = a2 * s0
    s2_ste = s2 + (s2.to(torch.bfloat16).to(torch.float32) - s2).detach()
    w2 = (q_ste * s2_ste.unsqueeze(-1)).view(n_out, k_in)
    loss2 = 0.5 * (w2 - target).pow(2).sum()
    loss2.backward()
    assert torch.allclose(u.grad, u2.grad, atol=2e-3, rtol=2e-2)
    assert torch.allclose(alpha.grad, a2.grad, atol=2e-3, rtol=2e-2)


def test_discrete_trit_qat_beats_frozen_trit_scale_qat() -> None:
    """Verify Stage C (train_trits=True) flips trits and achieves strictly lower activation MSE than Stage B."""
    import math

    torch.manual_seed(123)
    n_out, k_in, group_size = 32, 128, 64
    w_teacher = torch.randn(n_out, k_in) * 0.05
    # Correlated feature subspace (off-diagonal Hessian) where cross-column trit flips cancel error
    mix = torch.randn(16, k_in)
    x = torch.randn(1024, 16) @ mix + 0.1 * torch.randn(1024, k_in)
    y_teacher = x @ w_teacher.T

    s0 = find_mse_scale(w_teacher, num_bits=2, group_size=group_size, ternary=True)
    u0 = (w_teacher.view(n_out, -1, group_size) / s0.unsqueeze(-1)).view(n_out, k_in)

    def _fit(train_trits: bool) -> tuple[float, dict[str, float]]:
        lin = nn.Linear(k_in, n_out, bias=False)
        lt = LatentTernaryParam(
            u_init=u0,
            s0=s0,
            group_size=group_size,
            out_dtype=torch.float32,
            train_trits=train_trits,
            train_scales=True,
        )
        nn.utils.parametrize.register_parametrization(lin, "weight", lt)
        base_lr = 4e-3
        opt = torch.optim.AdamW(lt.parameters(), lr=base_lr, betas=(0.9, 0.98))
        steps = 200
        for step in range(steps):
            mult = 0.02 + 0.98 * 0.5 * (1.0 + math.cos(math.pi * step / steps))
            for pg in opt.param_groups:
                pg["lr"] = base_lr * mult
            opt.zero_grad()
            pred = lin(x)
            loss = (pred - y_teacher).pow(2).mean()
            loss.backward()
            opt.step()
        with torch.no_grad():
            final_loss = float((lin(x) - y_teacher).pow(2).mean().item())
            codes, scales = lt.export_codes_and_scales()
            decoded = decode_candidate(codes, scales, group_size, dtype=torch.float32)
            assert torch.allclose(lin.weight, decoded, atol=0.0, rtol=0.0)
        return final_loss, lt.stats()

    loss_frozen, stats_frozen = _fit(train_trits=False)
    loss_discrete, stats_discrete = _fit(train_trits=True)

    assert stats_frozen["flips"] == 0.0
    assert stats_discrete["flips"] > 0.0
    assert loss_discrete < loss_frozen * 0.25


def test_packed_qat_corpus_document_isolation(tmp_path: Path) -> None:
    class _DummyTokenizer:
        eos_token_id = 999999

        def apply_chat_template(self, msgs: list[dict], tokenize: bool = False) -> str:
            return " ".join(m["content"] for m in msgs)

        def encode(self, text: str, add_special_tokens: bool = False) -> list[int]:
            doc_id = int(text.split()[0])
            return [doc_id * 1000 + j for j in range(40)]

    p = tmp_path / "docs.jsonl"
    rows = [
        {
            "conversations": [
                {"role": "user", "content": f"{doc_id} hello"},
                {"role": "assistant", "content": "ok"},
            ]
        }
        for doc_id in range(1, 21)
    ]
    p.write_text("\n".join(json.dumps(r) for r in rows) + "\n")

    train_chunks, val_chunks, meta = build_packed_qat_corpus(
        _DummyTokenizer(),
        [p],
        seq_len=32,
        val_docs=4,
        seed=42,
    )
    assert meta["train_docs"] == 16
    assert meta["val_docs"] == 4
    assert len(train_chunks) > 0 and len(val_chunks) > 0

    def _doc_ids(chunks: list[torch.Tensor]) -> set[int]:
        out: set[int] = set()
        for c in chunks:
            for tok in c.tolist():
                if tok != 999999:
                    out.add(tok // 1000)
        return out

    assert _doc_ids(train_chunks).isdisjoint(_doc_ids(val_chunks))


def test_fuse_quant_model_supports_h512_and_code_overrides(tmp_path: Path) -> None:
    torch.manual_seed(9)
    # 1. Verify fuse_quant_model_for_generation handles head_dim=512
    seq = nn.Sequential(nn.Linear(512, 64, bias=False, dtype=torch.bfloat16))
    x = torch.randn(2, 512, dtype=torch.bfloat16)
    tcfg = TransformConfig(
        config_groups={
            "v": TransformScheme(
                type="hadamard",
                head_dim=512,
                precision=torch.float32,
                randomize=False,
                requires_grad=False,
                apply=[TransformArgs(targets=["Linear"], location="input", inverse=False)],
            )
        }
    )
    apply_transform_config(seq, tcfg)
    y_before = seq(x).clone()
    fused = fuse_quant_model_for_generation(seq)
    assert fused == 1
    y_after = seq(x)
    assert torch.allclose(y_before.float(), y_after.float(), atol=2e-2, rtol=2e-2)

    # 2. Verify assemble_rco_checkpoint applies code_overrides cleanly
    base_dir = tmp_path / "base"
    bank_dir = tmp_path / "bank"
    (bank_dir / "layers").mkdir(parents=True)
    base_dir.mkdir()
    m_name = "model.language_model.layers.0.self_attn.o_proj"
    save_file(
        {
            f"{m_name}.weight": torch.randn(64, 128, dtype=torch.bfloat16),
            "model.language_model.norm.weight": torch.ones(128, dtype=torch.bfloat16),
        },
        str(base_dir / "model.safetensors"),
    )
    (base_dir / "config.json").write_text(
        json.dumps({"architectures": ["Qwen3_5ForConditionalGeneration"], "tie_word_embeddings": True})
    )
    (base_dir / "tokenizer_config.json").write_text(
        json.dumps({"chat_template": "{{ messages[0]['content'] }}"})
    )

    orig_codes = torch.zeros((64, 128), dtype=torch.int8)
    new_codes = torch.ones((64, 128), dtype=torch.int8)
    scales = torch.full((64, 2), 0.125, dtype=torch.bfloat16)
    torch.save(
        {
            m_name: [
                {
                    "option": "w158_g64",
                    "num_bits": 2,
                    "group_size": 64,
                    "code_offset": 0.0,
                    "ternary": True,
                    "shape": (64, 128),
                    "codes": orig_codes,
                    "scales": scales,
                    "bytes": 2304,
                    "hessian_loss": 0.0,
                    "gptq_loss": 0.0,
                    "weight_mse": 0.0,
                    "rel_mse": 0.0,
                }
            ]
        },
        bank_dir / "layers" / "layer_000.pt",
    )
    (bank_dir / "manifest.json").write_text(
        json.dumps(
            {
                "num_layers": 1,
                "hadamard_block_size": 64,
                "options": [{"name": "w158_g64", "num_bits": 2, "group_size": 64, "ternary": True}],
                "groups": [
                    {"group_idx": 0, "layer_idx": 0, "stage": "attn", "kind": "o", "members": [m_name]}
                ],
                "costs": [[2304]],
                "all_low_bytes": 2304,
                "all_high_bytes": 2304,
            }
        )
    )

    out_dir = tmp_path / "ckpt"
    assemble_rco_checkpoint(
        base_dir,
        bank_dir,
        [0],
        out_dir,
        code_overrides={m_name: new_codes},
    )
    from safetensors import safe_open

    with safe_open(str(out_dir / "model.safetensors"), framework="pt", device="cpu") as f:
        packed = f.get_tensor(f"{m_name}.weight_packed")
        # Signed +1 in 2-bit offset-binary (+2) => unsigned lane 3 => 0xFFFFFFFF = -1 in int32!
        assert (packed == -1).all()


def test_gapless_latent_init_preserves_codes_without_boundary_moat() -> None:
    torch.manual_seed(11)
    u_cont = torch.tensor(
        [
            [-1.80, -0.52, -0.49, 0.0, 0.49, 0.52, 1.80, 0.20],
            [0.65, -0.65, 0.15, -0.15, 0.48, -0.48, 0.90, -0.90],
        ],
        dtype=torch.float32,
    )
    # Row 0: exact rounding match except col 7 (0.20 forced to +1); Row 1: mixed flipped codes
    c_ref = torch.tensor(
        [
            [-1, -1, 0, 0, 0, 1, 1, 1],
            [0, 0, 1, -1, 0, 0, 1, -1],
        ],
        dtype=torch.int8,
    )
    c_cont = u_cont.round().clamp(-1.0, 1.0).to(torch.int8)
    matched = c_cont == c_ref
    fallback = torch.where(
        c_ref > 0,
        0.54 + 0.30 * torch.sigmoid(2.0 * (u_cont - 0.25)),
        torch.where(
            c_ref < 0,
            -0.54 - 0.30 * torch.sigmoid(-2.0 * (u_cont + 0.25)),
            0.46 * torch.tanh(u_cont),
        ),
    )
    u_init = torch.where(matched, u_cont, fallback)

    # 1. Step-0 quantized trits at alpha=1.0 match c_ref 100%
    q0 = u_init.round().clamp(-1.0, 1.0).to(torch.int8)
    assert torch.equal(q0, c_ref)

    # 2. Boundary coordinates (+/-0.49) retain exact continuous distance (zero artificial moat)
    assert torch.isclose(u_init[0, 2], torch.tensor(-0.49))
    assert torch.isclose(u_init[0, 4], torch.tensor(0.49))
    assert torch.isclose(u_init[0, 6], torch.tensor(1.80))

    # 3. Shrinking alpha from 1.0 -> 0.95 recruits +/-0.49 across +/-0.50 into +/-1
    q_shrunk = (u_init / 0.95).round().clamp(-1.0, 1.0).to(torch.int8)
    assert int(q_shrunk[0, 2].item()) == -1
    assert int(q_shrunk[0, 4].item()) == 1

    # 4. lock_discrete_codes() freezes current discrete trits even if alpha changes drastically later
    lt = LatentTernaryParam(
        u_init=u_init,
        s0=torch.full((2, 1), 0.25, dtype=torch.float32),
        group_size=8,
        out_dtype=torch.float32,
        train_trits=True,
        train_scales=True,
        init_codes_ref=c_ref,
    )
    with torch.no_grad():
        lt.alpha.fill_(0.95)
    codes_before_lock, _ = lt.export_codes_and_scales()
    lt.lock_discrete_codes()
    assert lt.trits_locked and not lt.u.requires_grad
    with torch.no_grad():
        lt.alpha.fill_(2.50)  # Even >2.0x scale change cannot alter locked trits
    codes_after_lock, s_after = lt.export_codes_and_scales()
    assert torch.equal(codes_before_lock, codes_after_lock)
    w_fwd = lt(torch.empty(0))
    assert torch.equal(w_fwd, codes_after_lock.float() * s_after.float())


def test_fast_hidden_kl_ragged_valid_lens_and_microbatches() -> None:
    torch.manual_seed(99)
    head = nn.Linear(64, 256, bias=False, dtype=torch.bfloat16)
    head.requires_grad_(False)
    valid_lens = torch.tensor([5, 11, 8], dtype=torch.long)
    t_h = torch.randn(3, 16, 64, dtype=torch.bfloat16)
    s_raw = torch.randn(3, 16, 64, dtype=torch.bfloat16)
    # Put huge garbage values in padded positions (>= valid_len) to prove they are completely ignored
    for b, vl in enumerate(valid_lens.tolist()):
        t_h[b, vl:] = 100.0
        s_raw[b, vl:] = -100.0

    s_pad = s_raw.clone().requires_grad_(True)
    denom = 50.0
    l_ragged = fast_hidden_kl(s_pad, t_h, head, token_chunk_size=6, valid_lens=valid_lens, denom_tokens=denom)
    l_ragged.backward()

    # Compare against exact unpadded row-by-row hidden_kl
    s_rows = [s_raw[b : b + 1, :vl].clone().requires_grad_(True) for b, vl in enumerate(valid_lens.tolist())]
    l_ref = sum(
        hidden_kl(s_rows[b], t_h[b : b + 1, :vl], head, token_chunk_size=6, checkpointed=True)
        * (float(vl - 1) / denom)
        for b, vl in enumerate(valid_lens.tolist())
    )
    l_ref.backward()

    assert torch.allclose(l_ragged, l_ref, atol=1e-5, rtol=1e-5)
    assert s_pad.grad is not None
    for b, vl in enumerate(valid_lens.tolist()):
        assert torch.allclose(
            s_pad.grad[b, : vl - 1].float(), s_rows[b].grad[0, : vl - 1].float(), atol=2e-3, rtol=2e-2
        )
        assert (s_pad.grad[b, vl - 1 :] == 0).all()

    # Also check build_ragged_microbatches packs all rows cleanly without loss
    seqs = [torch.zeros(ln, dtype=torch.long) for ln in (900, 15900, 1800, 4100, 1950, 7800, 3900)]
    mbs = build_ragged_microbatches(seqs, max_micro_tokens=16384, max_micro_batch_size=8, pad_multiple=64)
    flat = [i for mb in mbs for i in mb]
    assert sorted(flat) == list(range(len(seqs)))
    for mb in mbs:
        max_l = max(int(seqs[i].numel()) for i in mb)
        pad_l = ((max_l + 63) // 64) * 64
        if len(mb) > 1:
            assert len(mb) * pad_l <= 16384


def test_fast_hidden_kl_token_weights_and_wsd_schedule() -> None:
    torch.manual_seed(123)
    head = nn.Linear(32, 128, bias=False, dtype=torch.bfloat16)
    head.requires_grad_(False)
    t_h = torch.randn(2, 10, 32, dtype=torch.bfloat16)
    s_raw = torch.randn(2, 10, 32, dtype=torch.bfloat16)
    valid_lens = torch.tensor([10, 8], dtype=torch.long)
    w = torch.zeros(2, 9, dtype=torch.float32)
    w[0, 4:9] = 1.0
    w[1, 0:3] = 0.1
    w[1, 3:7] = 1.0

    s_w = s_raw.clone().requires_grad_(True)
    loss_w = fast_hidden_kl(s_w, t_h, head, token_chunk_size=4, valid_lens=valid_lens, token_weights=w)
    loss_w.backward()

    assert s_w.grad is not None
    assert (s_w.grad[0, :4] == 0).all()
    assert (s_w.grad[1, 7:] == 0).all()
    assert (s_w.grad[0, 4:9].abs().sum() > 0).item()

    with torch.no_grad():
        lp = (t_h[:, :-1] @ head.weight.T).float().log_softmax(dim=-1)
        lq = (s_raw[:, :-1] @ head.weight.T).float().log_softmax(dim=-1)
        kl_tok = (lp.exp() * (lp - lq)).sum(dim=-1)
        w_eff = w.clone()
        w_eff[1, 7:] = 0.0
        ref = (kl_tok * w_eff).sum() / w_eff.sum()
    assert torch.allclose(loss_w, ref, atol=1e-4, rtol=1e-4)

    assert _lr_multiplier(
        0, 100, warmup_frac=0.1, min_lr_frac=0.05, lr_schedule="wsd", wsd_decay_frac=0.2
    ) == pytest.approx(0.1)
    assert _lr_multiplier(
        20, 100, warmup_frac=0.1, min_lr_frac=0.05, lr_schedule="wsd", wsd_decay_frac=0.2
    ) == pytest.approx(1.0)
    assert _lr_multiplier(
        79, 100, warmup_frac=0.1, min_lr_frac=0.05, lr_schedule="wsd", wsd_decay_frac=0.2
    ) == pytest.approx(1.0)
    assert _lr_multiplier(
        90, 100, warmup_frac=0.1, min_lr_frac=0.05, lr_schedule="wsd", wsd_decay_frac=0.2
    ) == pytest.approx(0.525)
    assert _lr_multiplier(
        100, 100, warmup_frac=0.1, min_lr_frac=0.05, lr_schedule="wsd", wsd_decay_frac=0.2
    ) == pytest.approx(0.05)
