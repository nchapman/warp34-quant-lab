"""End-to-end pure-W1.58 discrete-trit LSQ/STE QAT with teacher forward-KL distillation."""

from __future__ import annotations

import json
import math
import random
import time
from collections.abc import Callable
from pathlib import Path
from typing import Any

import torch
import torch.distributed as dist
import torch.nn as nn
import torch.nn.functional as F
from torch.nn.utils import parametrize

from warp_quant.hadamard_gptq import _hadamard_rotate_weight
from warp_quant.lablog import log_event
from warp_quant.rco.bank import discover_text_groups, get_text_model
from warp_quant.rco.hidden_teacher import hidden_kl
from warp_quant.rco.options import find_mse_scale

_HADAMARD_CACHE: dict[tuple[int, str, torch.dtype], torch.Tensor] = {}


def get_cached_hadamard(block_size: int, device: torch.device, dtype: torch.dtype) -> torch.Tensor:
    """Return cached symmetric orthonormal Walsh-Hadamard matrix H_b / sqrt(b) on (device, dtype)."""
    if block_size <= 0 or (block_size & (block_size - 1)) != 0:
        raise ValueError(f"hadamard block_size must be a positive power of 2, got {block_size}")
    key = (block_size, str(device), dtype)
    mat = _HADAMARD_CACHE.get(key)
    if mat is None:
        h = torch.tensor([[1.0]], dtype=torch.float32, device=device)
        while h.shape[0] < block_size:
            h = torch.cat([torch.cat([h, h], dim=1), torch.cat([h, -h], dim=1)], dim=0)
        mat = (h * (block_size**-0.5)).to(dtype=dtype).contiguous()
        _HADAMARD_CACHE[key] = mat
    return mat


def fast_hadamard_last_dim(
    x: torch.Tensor,
    block_size: int,
    *,
    compute_dtype: torch.dtype | None = None,
) -> torch.Tensor:
    """Apply blockwise orthonormal Walsh-Hadamard transform along last dim via a single GEMM."""
    if block_size <= 1:
        return x
    dt = compute_dtype if compute_dtype is not None else x.dtype
    h_mat = get_cached_hadamard(block_size, x.device, dt)
    x_work = x if x.dtype == dt else x.to(dt)
    y = F.linear(x_work.reshape(-1, block_size), h_mat).view(x.shape)
    return y if y.dtype == x.dtype else y.to(x.dtype)


def attach_fast_hadamard_hooks(
    model: nn.Module,
    groups: list[dict],
    hadamard_block_size: int,
    *,
    compute_dtype: torch.dtype | None = None,
) -> list:
    """Attach Tensor-Core-friendly online H_b input pre-hooks to all group Linear modules."""
    if hadamard_block_size <= 1:
        return []
    handles = []
    for grp in groups:
        for member_name in grp["members"]:
            mod = model.get_submodule(member_name)
            handles.append(
                mod.register_forward_pre_hook(
                    lambda _m, args, bs=hadamard_block_size, dt=compute_dtype: (
                        fast_hadamard_last_dim(args[0], bs, compute_dtype=dt),
                        *args[1:],
                    )
                )
            )
    return handles


class _TernaryLSQFn(torch.autograd.Function):
    """Memory-free ternary {-1, 0, +1} quantizer with clipped latent STE and exact LSQ scale gradient.

    Forward:
        s_raw = alpha.clamp_min(min_alpha) * s0              [N, G]
        s_bf16 = s_raw.to(bfloat16).to(float32)              [N, G]  (deployment-exact BF16 scale)
        r = u.view(N, G, g) / s_raw.unsqueeze(-1)            [N, G, g]
        q = round(r).clamp(-1, 1)                            [N, G, g]
        w_hat = (q * s_bf16.unsqueeze(-1)).view(N, K).to(out_dtype)

    Backward (recomputed on the fly so zero [N, K] intermediate tensors are saved across layers):
        Inside active mask M = (|r| <= clip_val):
            d(w_hat)/d(u)     = (s_bf16 / s_raw) * s0 * M   (~= s0 * M)
            d(w_hat)/d(alpha) = sum_g grad_w * s0 * (q - r * M) * I(alpha >= min_alpha)
    """

    @staticmethod
    def forward(
        ctx: Any,
        u: torch.Tensor,
        alpha: torch.Tensor,
        s0: torch.Tensor,
        group_size: int,
        clip_val: float,
        min_alpha: float,
        out_dtype: torch.dtype,
        trits_locked: bool = False,
    ) -> torch.Tensor:
        n_out, k_in = u.shape
        n_groups = k_in // group_size
        ctx.save_for_backward(u, alpha, s0)
        ctx.group_size = group_size
        ctx.clip_val = clip_val
        ctx.min_alpha = min_alpha
        ctx.trits_locked = trits_locked

        a_clamped = alpha.clamp_min(min_alpha)
        s_raw = a_clamped * s0
        s_bf16 = s_raw.to(torch.bfloat16).to(torch.float32)
        if trits_locked:
            q = u.view(n_out, n_groups, group_size).round().clamp(-1.0, 1.0)
        else:
            r = u.view(n_out, n_groups, group_size) / a_clamped.unsqueeze(-1)
            q = r.round().clamp(-1.0, 1.0)
        return (q * s_bf16.unsqueeze(-1)).view(n_out, k_in).to(out_dtype)

    @staticmethod
    def backward(
        ctx: Any,
        grad_out: torch.Tensor,
    ) -> tuple[torch.Tensor | None, ...]:
        u, alpha, s0 = ctx.saved_tensors
        group_size: int = ctx.group_size
        clip_val: float = ctx.clip_val
        min_alpha: float = ctx.min_alpha
        trits_locked: bool = ctx.trits_locked

        n_out, k_in = u.shape
        n_groups = k_in // group_size
        gw = grad_out.to(torch.float32).view(n_out, n_groups, group_size)

        a_clamped = alpha.clamp_min(min_alpha)
        if trits_locked:
            q = u.view(n_out, n_groups, group_size).round().clamp(-1.0, 1.0)
            r = q
            active = torch.zeros_like(q)
        else:
            r = u.view(n_out, n_groups, group_size) / a_clamped.unsqueeze(-1)
            q = r.round().clamp(-1.0, 1.0)
            active = (r.abs() <= clip_val).to(torch.float32)

        grad_u = None
        if ctx.needs_input_grad[0] and not trits_locked:
            s_bf16 = (a_clamped * s0).to(torch.bfloat16).to(torch.float32)
            scale_u = (s_bf16 / a_clamped).unsqueeze(-1)
            grad_u = (gw * scale_u * active).view(n_out, k_in)

        grad_alpha = None
        if ctx.needs_input_grad[1]:
            lsq_term = q - r * active if (ctx.needs_input_grad[0] and not trits_locked) else q
            a_mask = (alpha >= min_alpha).to(torch.float32)
            grad_alpha = (gw * lsq_term).sum(dim=-1) * s0 * a_mask

        return grad_u, grad_alpha, None, None, None, None, None, None


class LatentTernaryParam(nn.Module):
    """Dimensionless latent-weight + group-scale parametrization for pure W1.58 ternary QAT."""

    def __init__(
        self,
        u_init: torch.Tensor,
        s0: torch.Tensor,
        group_size: int,
        *,
        out_dtype: torch.dtype = torch.bfloat16,
        train_trits: bool = True,
        train_scales: bool = True,
        clip_val: float = 1.5,
        min_alpha: float = 0.05,
        init_codes_ref: torch.Tensor | None = None,
    ) -> None:
        super().__init__()
        n_out, k_in = u_init.shape
        if k_in % group_size != 0:
            raise ValueError(f"k_in={k_in} must be divisible by group_size={group_size}")
        if s0.shape != (n_out, k_in // group_size):
            raise ValueError(f"Expected s0 shape {(n_out, k_in // group_size)}, got {tuple(s0.shape)}")

        self.group_size = int(group_size)
        self.out_dtype = out_dtype
        self.clip_val = float(clip_val)
        self.min_alpha = float(min_alpha)
        self.trits_locked = not bool(train_trits)

        s0_clean = s0.detach().to(torch.float32).clamp_min(1e-6).contiguous()
        self.register_buffer("s0", s0_clean)

        u_f32 = u_init.detach().to(torch.float32).contiguous()
        if train_trits:
            self.u = nn.Parameter(u_f32)
        else:
            self.register_buffer("u", u_f32.round().clamp(-1.0, 1.0))

        alpha_init = torch.ones_like(s0_clean)
        if train_scales:
            self.alpha = nn.Parameter(alpha_init)
        else:
            self.register_buffer("alpha", alpha_init)

        with torch.no_grad():
            ref_c = (
                init_codes_ref.detach().to(torch.int8).contiguous()
                if init_codes_ref is not None
                else u_f32.round().clamp(-1.0, 1.0).to(torch.int8).contiguous()
            )
        self.register_buffer("init_codes", ref_c)

    def forward(self, _unused: torch.Tensor) -> torch.Tensor:
        return _TernaryLSQFn.apply(
            self.u,
            self.alpha,
            self.s0,
            self.group_size,
            self.clip_val,
            self.min_alpha,
            self.out_dtype,
            self.trits_locked,
        )

    @torch.no_grad()
    def lock_discrete_codes(self) -> None:
        """Freeze current discrete trits {-1, 0, +1} in-place for exact continuous scale/norm polish."""
        if self.trits_locked:
            return
        codes, _ = self.export_codes_and_scales()
        self.u.data.copy_(codes.to(torch.float32))
        self.u.requires_grad_(False)
        self.trits_locked = True

    @torch.no_grad()
    def export_codes_and_scales(self) -> tuple[torch.Tensor, torch.Tensor]:
        """Export exact deployment int8 codes in {-1, 0, +1} and BF16 group scales [N, G]."""
        n_out, k_in = self.u.shape
        n_groups = k_in // self.group_size
        a_clamped = self.alpha.clamp_min(self.min_alpha)
        s_bf16 = (a_clamped * self.s0).to(torch.bfloat16).contiguous()
        if self.trits_locked:
            codes = self.u.round().clamp(-1.0, 1.0).to(torch.int8).view(n_out, k_in).contiguous()
        else:
            r = self.u.view(n_out, n_groups, self.group_size) / a_clamped.unsqueeze(-1)
            codes = r.round().clamp(-1.0, 1.0).to(torch.int8).view(n_out, k_in).contiguous()
        return codes, s_bf16

    @torch.no_grad()
    def stats(self) -> dict[str, float]:
        """Compute current zero density, trit flip fraction vs init_codes, and mean scale ratio."""
        codes, _ = self.export_codes_and_scales()
        n = float(codes.numel())
        zeros = float((codes == 0).sum().item())
        flips = float((codes != self.init_codes).sum().item())
        mean_alpha = float(self.alpha.clamp_min(self.min_alpha).mean().item())
        return {
            "numel": n,
            "zeros": zeros,
            "flips": flips,
            "mean_alpha": mean_alpha,
        }


class _ChunkedHiddenKLFn(torch.autograd.Function):
    """Single-pass memory-bounded KL(teacher || student) computing exact dL/d(student_h) on the fly.

    Avoids torch.utils.checkpoint re-evaluating both 248k-vocab teacher and student lm_head projections
    a second time during backward (cutting 248k-vocab GEMMs from 5x to 3x and FP32 softmaxes from 4x to 2x).
    Supports optional per-row `valid_lens` so right-padded positions never run `lm_head` or receive gradient.
    """

    @staticmethod
    def forward(
        ctx: Any,
        student_h: torch.Tensor,
        teacher_h: torch.Tensor,
        head_weight: torch.Tensor,
        chunk_size: int,
        valid_lens: torch.Tensor | None = None,
        denom_tokens: float | None = None,
        token_weights: torch.Tensor | None = None,
    ) -> torch.Tensor:
        bsz, seq_len, hdim = student_h.shape
        pred_len = seq_len - 1
        x_all = student_h[:, :-1].reshape(-1, hdim)
        ref_all = teacher_h[:, :-1].reshape(-1, hdim)

        w_flat: torch.Tensor | None = None
        if token_weights is not None:
            w_flat = token_weights.to(device=student_h.device, dtype=torch.float32).reshape(-1)
            if w_flat.numel() != bsz * pred_len:
                raise ValueError(
                    f"token_weights must have {bsz * pred_len} elements ([B, L-1]), got {w_flat.numel()}"
                )

        flat_idx: torch.Tensor | None = None
        if valid_lens is not None:
            pos = torch.arange(pred_len, device=student_h.device).unsqueeze(0)
            target_lens = (valid_lens.to(device=student_h.device, dtype=torch.long) - 1).clamp(
                min=0, max=pred_len
            )
            valid_mask = (pos < target_lens.unsqueeze(1)).reshape(-1)
            if w_flat is not None:
                valid_mask = valid_mask & (w_flat > 0.0)
            flat_idx = valid_mask.nonzero(as_tuple=False).squeeze(-1)
            x = x_all.index_select(0, flat_idx)
            ref = ref_all.index_select(0, flat_idx)
            w_sel = w_flat.index_select(0, flat_idx) if w_flat is not None else None
        elif w_flat is not None:
            flat_idx = (w_flat > 0.0).nonzero(as_tuple=False).squeeze(-1)
            x = x_all.index_select(0, flat_idx)
            ref = ref_all.index_select(0, flat_idx)
            w_sel = w_flat.index_select(0, flat_idx)
        else:
            x = x_all
            ref = ref_all
            w_sel = None

        n_tok = int(x.shape[0])
        if n_tok == 0:
            ctx.has_grad = False
            return student_h.new_zeros((), dtype=torch.float32)

        if denom_tokens is not None:
            denom = float(denom_tokens)
        elif w_sel is not None:
            denom = max(float(w_sel.sum().item()), 1e-12)
        else:
            denom = float(n_tok)

        need_grad = bool(ctx.needs_input_grad[0])
        grad_valid = torch.empty_like(x) if need_grad else None
        total_kl = student_h.new_zeros((), dtype=torch.float32)

        for start in range(0, n_tok, chunk_size):
            end = min(start + chunk_size, n_tok)
            lp = F.linear(ref[start:end].to(head_weight.dtype), head_weight).float().log_softmax(dim=-1)
            lq = F.linear(x[start:end].to(head_weight.dtype), head_weight).float().log_softmax(dim=-1)
            p = lp.exp()
            if w_sel is not None:
                wc = w_sel[start:end].unsqueeze(-1)
                total_kl = total_kl + (wc * p * (lp - lq)).sum()
                if grad_valid is not None:
                    dlogits = (lq.exp().sub_(p)).mul_(wc).div_(denom).to(head_weight.dtype)
                    grad_valid[start:end] = (dlogits @ head_weight).to(student_h.dtype)
            else:
                total_kl = total_kl + (p * (lp - lq)).sum()
                if grad_valid is not None:
                    # d/d(z_s) [sum_v p_v (log p_v - log q_v)] = q - p
                    dlogits = (lq.exp().sub_(p)).div_(denom).to(head_weight.dtype)
                    grad_valid[start:end] = (dlogits @ head_weight).to(student_h.dtype)

        ctx.seq_shape = student_h.shape
        if grad_valid is not None:
            if flat_idx is not None:
                grad_x = x_all.new_zeros(x_all.shape)
                grad_x.index_copy_(0, flat_idx, grad_valid)
            else:
                grad_x = grad_valid
            ctx.save_for_backward(grad_x)
        ctx.has_grad = grad_valid is not None
        return total_kl / denom

    @staticmethod
    def backward(ctx: Any, grad_out: torch.Tensor) -> tuple[torch.Tensor | None, ...]:
        if not ctx.has_grad:
            return None, None, None, None, None, None, None
        (grad_x,) = ctx.saved_tensors
        bsz, seq_len, hdim = ctx.seq_shape
        out = grad_x.new_zeros((bsz, seq_len, hdim))
        out[:, :-1] = grad_x.view(bsz, seq_len - 1, hdim) * grad_out.to(grad_x.dtype)
        return out, None, None, None, None, None, None


def fast_hidden_kl(
    student: torch.Tensor,
    teacher: torch.Tensor,
    head: nn.Module,
    *,
    token_chunk_size: int = 2048,
    valid_lens: torch.Tensor | None = None,
    denom_tokens: float | None = None,
    token_weights: torch.Tensor | None = None,
) -> torch.Tensor:
    """Fast single-pass full-vocabulary KL(teacher || student) matching hidden_kl."""
    if any(p.requires_grad for p in head.parameters()) or getattr(head, "bias", None) is not None:
        if valid_lens is None and denom_tokens is None and token_weights is None:
            return hidden_kl(student, teacher, head, token_chunk_size=token_chunk_size, checkpointed=True)
        bsz, seq_len, _ = student.shape
        lens = (
            [seq_len] * bsz
            if valid_lens is None
            else [max(0, min(int(v), seq_len)) for v in valid_lens.tolist()]
        )
        total_toks = sum(max(0, ln - 1) for ln in lens)
        if total_toks == 0:
            return student.new_zeros((), dtype=torch.float32)
        denom = float(denom_tokens) if denom_tokens is not None else float(total_toks)
        acc = student.new_zeros((), dtype=torch.float32)
        for b, ln in enumerate(lens):
            if ln >= 2:
                acc = acc + hidden_kl(
                    student[b : b + 1, :ln],
                    teacher[b : b + 1, :ln],
                    head,
                    token_chunk_size=token_chunk_size,
                    checkpointed=True,
                ) * (float(ln - 1) / denom)
        return acc
    return _ChunkedHiddenKLFn.apply(
        student, teacher.detach(), head.weight, token_chunk_size, valid_lens, denom_tokens, token_weights
    )


def _padded_seq_len(
    max_len: int,
    *,
    pad_multiple: int = 64,
    bucket_tiers: tuple[int, ...] | None = None,
) -> int:
    if bucket_tiers:
        for tier in bucket_tiers:
            if max_len <= tier:
                return int(tier)
    return ((max_len + pad_multiple - 1) // pad_multiple) * pad_multiple


def build_ragged_microbatches(
    sequences: list[torch.Tensor],
    *,
    max_micro_tokens: int = 16384,
    max_micro_batch_size: int = 8,
    pad_multiple: int = 64,
    bucket_tiers: tuple[int, ...] | None = None,
) -> list[list[int]]:
    """Group variable-length sequences by ascending length into tight micro-batches."""
    if max_micro_tokens < 2 or max_micro_batch_size < 1 or pad_multiple < 1:
        raise ValueError(
            f"Invalid ragged batch params: max_micro_tokens={max_micro_tokens}, "
            f"max_micro_batch_size={max_micro_batch_size}, pad_multiple={pad_multiple}"
        )
    ordered = sorted(range(len(sequences)), key=lambda i: (int(sequences[i].numel()), i))
    microbatches: list[list[int]] = []
    cur: list[int] = []
    cur_tier: int | None = None
    for idx in ordered:
        seq_len = int(sequences[idx].numel())
        if seq_len < 2:
            continue
        padded_len = _padded_seq_len(seq_len, pad_multiple=pad_multiple, bucket_tiers=bucket_tiers)
        tier_changed = bucket_tiers is not None and cur_tier is not None and padded_len != cur_tier
        if cur and (
            tier_changed or len(cur) >= max_micro_batch_size or (len(cur) + 1) * padded_len > max_micro_tokens
        ):
            microbatches.append(cur)
            cur = [idx]
            cur_tier = padded_len
        else:
            cur.append(idx)
            cur_tier = padded_len
    if cur:
        microbatches.append(cur)
    return microbatches


def _collate_right_padded(
    sequences: list[torch.Tensor],
    idxs: list[int],
    *,
    pad_token_id: int,
    pad_multiple: int,
    bucket_tiers: tuple[int, ...] | None = None,
    device: torch.device,
    assistant_masks: list[torch.Tensor] | None = None,
    prompt_loss_weight: float = 0.1,
) -> tuple[torch.Tensor, torch.Tensor, int, torch.Tensor | None]:
    """Right-pad `sequences[idxs]` to target tier / `pad_multiple`."""
    lens = [int(sequences[i].numel()) for i in idxs]
    max_len = max(lens)
    padded_len = _padded_seq_len(max_len, pad_multiple=pad_multiple, bucket_tiers=bucket_tiers)

    w_dev: torch.Tensor | None = None
    if assistant_masks is not None:
        w_cpu = torch.zeros((len(idxs), padded_len - 1), dtype=torch.float32)
        pw = float(prompt_loss_weight)
        for loc_i, r_idx in enumerate(idxs):
            rl = lens[loc_i]
            if rl >= 2:
                m_target = assistant_masks[r_idx][1:rl].to(dtype=torch.bool)
                w_cpu[loc_i, : rl - 1] = torch.where(
                    m_target,
                    torch.ones(rl - 1, dtype=torch.float32),
                    torch.full((rl - 1,), pw, dtype=torch.float32),
                )
        w_dev = w_cpu.to(device=device, non_blocking=True)

    if min(lens) == max_len and max_len == padded_len:
        inp = torch.stack([sequences[i] for i in idxs], dim=0).to(device=device, dtype=torch.long)
        valid_lens = torch.full((len(idxs),), max_len, device=device, dtype=torch.long)
        return inp, valid_lens, len(idxs) * (max_len - 1), w_dev
    inp_cpu = torch.full((len(idxs), padded_len), int(pad_token_id), dtype=torch.long)
    for loc_i, r_idx in enumerate(idxs):
        rl = lens[loc_i]
        inp_cpu[loc_i, :rl] = sequences[r_idx]
    valid_lens = torch.tensor(lens, device=device, dtype=torch.long)
    target_toks = sum(rl - 1 for rl in lens)
    return inp_cpu.to(device=device, non_blocking=True), valid_lens, target_toks, w_dev


def _lr_multiplier(
    step: int,
    total_steps: int,
    *,
    warmup_frac: float,
    min_lr_frac: float,
    lr_schedule: str = "cosine",
    wsd_decay_frac: float = 0.20,
) -> float:
    warmup_steps = max(1.0, warmup_frac * total_steps)
    if step < warmup_steps:
        return (step + 1) / warmup_steps
    if lr_schedule == "wsd":
        decay_steps = max(1.0, wsd_decay_frac * total_steps)
        decay_start = max(warmup_steps, total_steps - decay_steps)
        if step < decay_start:
            return 1.0
        prog = min(1.0, (step - decay_start) / max(1.0, total_steps - decay_start))
        return min_lr_frac + (1.0 - min_lr_frac) * 0.5 * (1.0 + math.cos(math.pi * prog))
    prog = min(1.0, (step - warmup_steps) / max(1.0, total_steps - warmup_steps))
    return min_lr_frac + (1.0 - min_lr_frac) * 0.5 * (1.0 + math.cos(math.pi * prog))


class _FP32MasterParam(nn.Module):
    """FP32 master weight parametrization casting down to target dtype on forward."""

    def __init__(self, init_tensor: torch.Tensor) -> None:
        super().__init__()
        self.out_dtype = init_tensor.dtype
        self.master = nn.Parameter(init_tensor.detach().to(torch.float32).clone())

    def forward(self, _unused: torch.Tensor) -> torch.Tensor:
        return self.master.to(self.out_dtype)


def build_packed_qat_corpus(
    tokenizer: Any,
    jsonl_paths: list[Path | str] | tuple[Path | str, ...],
    *,
    seq_len: int = 2048,
    val_docs: int = 64,
    max_train_chunks: int | None = None,
    seed: int = 42,
) -> tuple[list[torch.Tensor], list[torch.Tensor], dict[str, Any]]:
    """Tokenize JSONL conversation files, hold out documents cleanly, and pack dense [seq_len] chunks.

    Splitting happens strictly at the document level BEFORE packing so no document ever straddles
    train and val. Packing eliminates padding waste during QAT.
    """
    if seq_len < 16:
        raise ValueError(f"seq_len must be >= 16, got {seq_len}")
    from warp_quant.data import render_conversation

    docs: list[list[int]] = []
    eos_id = getattr(tokenizer, "eos_token_id", None)
    for p in jsonl_paths:
        path = Path(p)
        with path.open("r", encoding="utf-8") as fh:
            for line in fh:
                line = line.strip()
                if not line:
                    continue
                obj = json.loads(line)
                msgs = obj.get("conversations") or obj.get("messages")
                if not msgs:
                    continue
                txt = render_conversation(
                    tokenizer,
                    msgs,
                    tools=obj.get("tools"),
                    thinking_mode=obj.get("thinking_mode"),
                    reasoning_effort=obj.get("reasoning_effort"),
                )
                ids = tokenizer.encode(txt, add_special_tokens=False)
                if len(ids) >= 8:
                    docs.append(ids)

    if len(docs) <= val_docs:
        raise ValueError(f"Need more than val_docs={val_docs} documents, got {len(docs)}")

    rng = random.Random(seed)
    indices = list(range(len(docs)))
    rng.shuffle(indices)
    val_idx_set = set(indices[:val_docs])
    val_doc_list = [docs[i] for i in indices[:val_docs]]
    train_doc_list = [docs[i] for i in indices[val_docs:]]

    def _pack_docs(doc_list: list[list[int]]) -> list[torch.Tensor]:
        stream: list[int] = []
        for d in doc_list:
            stream.extend(d)
            if eos_id is not None and (not d or d[-1] != eos_id):
                stream.append(int(eos_id))
        n_full = len(stream) // seq_len
        return [
            torch.tensor(stream[i * seq_len : (i + 1) * seq_len], dtype=torch.long) for i in range(n_full)
        ]

    val_chunks = _pack_docs(val_doc_list)
    train_chunks = _pack_docs(train_doc_list)
    if max_train_chunks is not None and len(train_chunks) > max_train_chunks:
        rng.shuffle(train_chunks)
        train_chunks = train_chunks[:max_train_chunks]

    meta = {
        "total_docs": len(docs),
        "train_docs": len(train_doc_list),
        "val_docs": len(val_idx_set),
        "seq_len": seq_len,
        "train_chunks": len(train_chunks),
        "val_chunks": len(val_chunks),
        "train_tokens": len(train_chunks) * seq_len,
        "val_tokens": len(val_chunks) * seq_len,
    }
    return train_chunks, val_chunks, meta


def run_e2e_ternary_qat(
    student_model: nn.Module,
    teacher_model: nn.Module,
    train_chunks: list[torch.Tensor],
    val_chunks: list[torch.Tensor],
    *,
    group_size: int = 128,
    hadamard_block_size: int = 512,
    hadamard_compute_dtype: torch.dtype = torch.bfloat16,
    bank_candidates: dict[str, list[dict]] | None = None,
    candidate_choice_idx: int = 0,
    latent_init_mode: str = "voronoi",
    voronoi_margin: float = 0.02,
    blend_bank_codes: float = 0.0,
    train_trits: bool = True,
    train_scales: bool = True,
    train_norms: bool = True,
    train_gdn_gates: bool = True,
    train_gdn_state: bool = True,
    num_epochs: int = 1,
    max_steps: int | None = None,
    batch_size: int = 8,
    micro_batch_size: int = 4,
    latent_lr: float = 8.0e-4,
    scale_lr: float = 8.0e-3,
    norm_lr: float = 2.0e-4,
    backbone_anchor_wd: float = 0.02,
    freeze_trits_warmup_steps: int = 0,
    freeze_trits_tail_steps: int = 0,
    warmup_frac: float = 0.06,
    min_lr_frac: float = 0.05,
    lr_schedule: str = "cosine",
    wsd_decay_frac: float = 0.20,
    train_assistant_masks: list[torch.Tensor] | None = None,
    prompt_loss_weight: float = 0.1,
    clip_val: float = 1.5,
    grad_clip: float = 1.0,
    kl_chunk_size: int = 512,
    ragged_max_micro_tokens: int = 16384,
    pad_multiple: int = 64,
    bucket_tiers: tuple[int, ...] | None = (128, 256, 512, 1024, 2048, 4096, 8192, 16384),
    pad_token_id: int | None = None,
    grad_checkpoint_min_seq_len: int = 0,
    eval_every_steps: int = 0,
    checkpoint_every_steps: int = 0,
    checkpoint_callback: Callable[[int, int, Callable[[], tuple[dict, dict, dict]]], None] | None = None,
    log_every_steps: int = 25,
    seed: int = 42,
) -> dict[str, Any]:
    """Train pure W1.58 ternary weights + group scales + norms/GDN against live BF16 teacher KL.

    - When `train_trits=False` and `bank_candidates` is provided, trits are frozen to the bank's
      discrete codes (`Stage B`: continuous scale + norm/GDN ceiling).
    - When `train_trits=True`, dimensionless latent coordinates `u` and scale ratios `alpha` are
      jointly optimized via clipped STE + exact LSQ (`Stage C`: true discrete-trit QAT).
    - `blend_bank_codes` in `[0.0, 1.0]` interpolates initial latent coordinates between exact
      continuous rotated teacher weights (`0.0`) and discrete bank codes (`1.0`).
    """
    if not train_chunks or not val_chunks:
        raise ValueError("train_chunks and val_chunks must both be non-empty")
    if latent_init_mode not in ("voronoi", "blend", "gapless"):
        raise ValueError(
            f"latent_init_mode must be 'voronoi', 'blend', or 'gapless', got {latent_init_mode!r}"
        )
    if not (0.0 < voronoi_margin < 0.45):
        raise ValueError(f"voronoi_margin must be in (0, 0.45), got {voronoi_margin}")
    if not (0.0 <= blend_bank_codes <= 1.0):
        raise ValueError(f"blend_bank_codes must be in [0, 1], got {blend_bank_codes}")
    if batch_size < 1 or micro_batch_size < 1 or batch_size < micro_batch_size:
        raise ValueError(f"Invalid batch_size={batch_size}, micro_batch_size={micro_batch_size}")
    if lr_schedule not in ("cosine", "wsd"):
        raise ValueError(f"lr_schedule must be 'cosine' or 'wsd', got {lr_schedule!r}")
    if train_assistant_masks is not None and len(train_assistant_masks) != len(train_chunks):
        raise ValueError(
            f"train_assistant_masks length ({len(train_assistant_masks)}) != train_chunks ({len(train_chunks)})"
        )

    is_dist = dist.is_available() and dist.is_initialized() and dist.get_world_size() > 1
    rank = dist.get_rank() if is_dist else 0
    world_size = dist.get_world_size() if is_dist else 1
    is_main = rank == 0

    student_model.eval()
    teacher_model.eval()
    for p in student_model.parameters():
        p.requires_grad_(False)
    for p in teacher_model.parameters():
        p.requires_grad_(False)

    device = next(student_model.parameters()).device
    s_text, s_pref = get_text_model(student_model)
    t_text, _ = get_text_model(teacher_model)
    groups = discover_text_groups(student_model)

    latent_modules: dict[str, tuple[nn.Module, LatentTernaryParam]] = {}
    offloaded_orig: dict[str, tuple[torch.Tensor, torch.device]] = {}
    backbone_orig: dict[str, torch.Tensor] = {}
    fp32_param_wrappers: dict[str, tuple[nn.Module, str, _FP32MasterParam]] = {}
    direct_fp32_params: dict[str, nn.Parameter] = {}
    had_hooks: list = []

    latent_params: list[nn.Parameter] = []
    scale_params: list[nn.Parameter] = []
    backbone_params: list[nn.Parameter] = []
    backbone_inits: list[torch.Tensor] = []

    try:
        # 1. Parameterize all trunk linear matrices as rotated pure W1.58 ternary
        for grp in groups:
            for m_name in grp["members"]:
                mod = student_model.get_submodule(m_name)
                w_orig = mod.weight.detach()
                offloaded_orig[m_name] = (w_orig.cpu(), w_orig.device)
                w_rot = (
                    _hadamard_rotate_weight(
                        w_orig.to(device=device, dtype=torch.float32), hadamard_block_size
                    )
                    if hadamard_block_size > 1
                    else w_orig.to(device=device, dtype=torch.float32)
                )
                n_out, k_in = w_rot.shape

                cand = bank_candidates[m_name][candidate_choice_idx] if bank_candidates is not None else None
                if cand is not None:
                    s0 = cand["scales"].to(device=device, dtype=torch.float32).clamp_min(1e-6)
                    c_ref = cand["codes"].to(device=device, dtype=torch.int8)
                else:
                    s0 = find_mse_scale(w_rot, num_bits=2, group_size=group_size, ternary=True).to(
                        device=device, dtype=torch.float32
                    )
                    c_ref = (
                        (w_rot.view(n_out, -1, group_size) / s0.clamp_min(1e-6).unsqueeze(-1))
                        .round()
                        .clamp(-1.0, 1.0)
                        .to(torch.int8)
                        .view(n_out, k_in)
                    )

                u_cont = (w_rot.view(n_out, -1, group_size) / s0.unsqueeze(-1)).view(n_out, k_in)
                if not train_trits:
                    u_init = c_ref.to(torch.float32)
                elif cand is not None and latent_init_mode == "gapless":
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
                elif cand is not None and latent_init_mode == "voronoi":
                    lo = torch.where(
                        c_ref > 0,
                        0.5 + voronoi_margin,
                        torch.where(c_ref < 0, -1.5 + voronoi_margin, -0.5 + voronoi_margin),
                    )
                    hi = torch.where(
                        c_ref > 0,
                        1.5 - voronoi_margin,
                        torch.where(c_ref < 0, -0.5 - voronoi_margin, 0.5 - voronoi_margin),
                    )
                    u_init = torch.minimum(torch.maximum(u_cont, lo), hi)
                elif blend_bank_codes > 0.0:
                    u_init = (1.0 - blend_bank_codes) * u_cont + blend_bank_codes * c_ref.to(torch.float32)
                else:
                    u_init = u_cont

                lt = LatentTernaryParam(
                    u_init=u_init,
                    s0=s0,
                    group_size=group_size,
                    out_dtype=w_orig.dtype,
                    train_trits=train_trits,
                    train_scales=train_scales,
                    clip_val=clip_val,
                    init_codes_ref=c_ref,
                ).to(device)
                parametrize.register_parametrization(mod, "weight", lt, unsafe=True)
                mod.parametrizations.weight.original.data = torch.empty(0, dtype=w_orig.dtype, device=device)
                latent_modules[m_name] = (mod, lt)
                if isinstance(lt.u, nn.Parameter):
                    latent_params.append(lt.u)
                if isinstance(lt.alpha, nn.Parameter):
                    scale_params.append(lt.alpha)

        # 2. Parameterize full-precision norms and GDN state path
        for sub_name, sub_mod in s_text.named_modules():
            if not sub_name:
                continue
            leaf = sub_name.rsplit(".", 1)[-1]
            full_mod_name = f"{s_pref}.{sub_name}"

            # RMSNorms (excluding linear_attn.norm which is handled under GDN state if float32)
            is_rmsnorm = (
                hasattr(sub_mod, "eps")
                and not isinstance(sub_mod, nn.Linear)
                and "linear_attn.norm" not in sub_name
            )
            is_gdn_gate = leaf in ("in_proj_a", "in_proj_b") and isinstance(sub_mod, nn.Linear)
            is_gdn_conv = leaf == "conv1d" and isinstance(sub_mod, nn.Conv1d)
            is_gdn_norm = sub_name.endswith("linear_attn.norm")

            if (
                (train_norms and is_rmsnorm)
                or (train_gdn_gates and is_gdn_gate)
                or (train_gdn_state and (is_gdn_conv or is_gdn_norm))
            ):
                w = getattr(sub_mod, "weight", None)
                if isinstance(w, nn.Parameter):
                    full_k = f"{full_mod_name}.weight"
                    backbone_orig[full_k] = w.detach().cpu().clone()
                    if w.dtype == torch.float32:
                        w.requires_grad_(True)
                        direct_fp32_params[full_k] = w
                        backbone_params.append(w)
                        backbone_inits.append(w.detach().clone())
                    else:
                        wrap = _FP32MasterParam(w).to(device)
                        parametrize.register_parametrization(sub_mod, "weight", wrap)
                        fp32_param_wrappers[full_k] = (sub_mod, "weight", wrap)
                        backbone_params.append(wrap.master)
                        backbone_inits.append(wrap.master.detach().clone())

            if train_gdn_state and leaf == "linear_attn":
                for attr in ("A_log", "dt_bias"):
                    p_attr = getattr(sub_mod, attr, None)
                    if isinstance(p_attr, nn.Parameter):
                        full_k = f"{full_mod_name}.{attr}"
                        backbone_orig[full_k] = p_attr.detach().cpu().clone()
                        if p_attr.dtype == torch.float32:
                            p_attr.requires_grad_(True)
                            direct_fp32_params[full_k] = p_attr
                            backbone_params.append(p_attr)
                            backbone_inits.append(p_attr.detach().clone())
                        else:
                            wrap = _FP32MasterParam(p_attr).to(device)
                            parametrize.register_parametrization(sub_mod, attr, wrap)
                            fp32_param_wrappers[full_k] = (sub_mod, attr, wrap)
                            backbone_params.append(wrap.master)
                            backbone_inits.append(wrap.master.detach().clone())

        # 3. Attach online Hadamard hooks matching deployment (FP32 during eval, configurable during train)
        had_hooks = attach_fast_hadamard_hooks(
            student_model,
            groups,
            hadamard_block_size,
            compute_dtype=hadamard_compute_dtype,
        )

        param_groups: list[dict[str, Any]] = []
        if latent_params and latent_lr > 0:
            param_groups.append(
                {
                    "name": "latent",
                    "params": latent_params,
                    "lr": latent_lr,
                    "base_lr": latent_lr,
                    "weight_decay": 0.0,
                }
            )
        if scale_params and scale_lr > 0:
            param_groups.append(
                {
                    "name": "scale",
                    "params": scale_params,
                    "lr": scale_lr,
                    "base_lr": scale_lr,
                    "weight_decay": 0.0,
                }
            )
        if backbone_params and norm_lr > 0:
            param_groups.append(
                {
                    "name": "backbone",
                    "params": backbone_params,
                    "lr": norm_lr,
                    "base_lr": norm_lr,
                    "weight_decay": 0.0,
                }
            )
        if not param_groups:
            raise ValueError("No trainable parameters active in run_e2e_ternary_qat")

        all_trainable = [p for pg in param_groups for p in pg["params"]]
        optimizer = torch.optim.AdamW(param_groups, betas=(0.9, 0.95), fused=(device.type == "cuda"))

        def _global_ternary_stats() -> dict[str, float]:
            tot_n = 0.0
            tot_z = 0.0
            tot_f = 0.0
            alpha_sum = 0.0
            for _, lt in latent_modules.values():
                st = lt.stats()
                tot_n += st["numel"]
                tot_z += st["zeros"]
                tot_f += st["flips"]
                alpha_sum += st["mean_alpha"] * st["numel"]
            return {
                "zero_density": tot_z / max(tot_n, 1.0),
                "flip_rate": tot_f / max(tot_n, 1.0),
                "mean_alpha": alpha_sum / max(tot_n, 1.0),
            }

        @torch.no_grad()
        def _eval_val_kl() -> float:
            # Evaluate with exact FP32 Hadamard matching compressed-tensors TransformScheme(precision=float32)
            for h in had_hooks:
                h.remove()
            eval_hooks = attach_fast_hadamard_hooks(
                student_model,
                groups,
                hadamard_block_size,
                compute_dtype=torch.float32,
            )
            try:
                if not is_ragged_val:
                    kls: list[float] = []
                    val_bsz = micro_batch_size
                    for b0 in range(0, len(val_chunks), val_bsz):
                        batch = torch.stack(val_chunks[b0 : b0 + val_bsz], dim=0).to(
                            device=device, dtype=torch.long
                        )
                        h_t = t_text(input_ids=batch, use_cache=False, return_dict=True).last_hidden_state
                        h_s = s_text(input_ids=batch, use_cache=False, return_dict=True).last_hidden_state
                        kl = fast_hidden_kl(
                            h_s,
                            h_t,
                            student_model.lm_head,
                            token_chunk_size=kl_chunk_size,
                        )
                        kls.append(float(kl.item()) * batch.shape[0])
                    return sum(kls) / len(val_chunks)

                total_val_toks = float(sum(max(0, int(c.numel()) - 1) for c in val_chunks))
                kl_sum = 0.0
                for mb in val_mbs:
                    inp, v_lens, _, _ = _collate_right_padded(
                        val_chunks,
                        mb,
                        pad_token_id=eff_pad_id,
                        pad_multiple=pad_multiple,
                        bucket_tiers=bucket_tiers,
                        device=device,
                    )
                    h_t = t_text(input_ids=inp, use_cache=False, return_dict=True).last_hidden_state
                    h_s = s_text(input_ids=inp, use_cache=False, return_dict=True).last_hidden_state
                    kl_part = fast_hidden_kl(
                        h_s,
                        h_t,
                        student_model.lm_head,
                        token_chunk_size=kl_chunk_size,
                        valid_lens=v_lens,
                        denom_tokens=total_val_toks,
                    )
                    kl_sum += float(kl_part.item())
                return kl_sum
            finally:
                for h in eval_hooks:
                    h.remove()
                had_hooks.clear()
                had_hooks.extend(
                    attach_fast_hadamard_hooks(
                        student_model,
                        groups,
                        hadamard_block_size,
                        compute_dtype=hadamard_compute_dtype,
                    )
                )

        def _snapshot_best() -> tuple[
            dict[str, torch.Tensor], dict[str, torch.Tensor], dict[str, torch.Tensor]
        ]:
            codes_out: dict[str, torch.Tensor] = {}
            scales_out: dict[str, torch.Tensor] = {}
            for m_name, (_, lt) in latent_modules.items():
                c_i8, s_bf16 = lt.export_codes_and_scales()
                codes_out[m_name] = c_i8.cpu()
                scales_out[m_name] = s_bf16.cpu()
            bf16_out: dict[str, torch.Tensor] = {}
            for full_k, (_m, _attr, wrap) in fp32_param_wrappers.items():
                bf16_out[full_k] = wrap.master.detach().to(wrap.out_dtype).cpu().clone()
            for full_k, p in direct_fp32_params.items():
                bf16_out[full_k] = p.detach().to(torch.float32).cpu().clone()
            return codes_out, scales_out, bf16_out

        cfg_obj = getattr(student_model, "config", None)
        tcfg_obj = getattr(cfg_obj, "text_config", None)
        raw_pad = (
            pad_token_id
            if pad_token_id is not None
            else (
                getattr(cfg_obj, "eos_token_id", None)
                or getattr(tcfg_obj, "eos_token_id", None)
                or getattr(cfg_obj, "pad_token_id", None)
                or getattr(tcfg_obj, "pad_token_id", None)
                or 0
            )
        )
        eff_pad_id = int(raw_pad[0] if isinstance(raw_pad, (list, tuple)) else raw_pad)

        train_lens = [int(c.numel()) for c in train_chunks]
        val_lens = [int(c.numel()) for c in val_chunks]
        is_ragged_train = min(train_lens) != max(train_lens)
        is_ragged_val = min(val_lens) != max(val_lens)

        val_mbs: list[list[int]] = (
            build_ragged_microbatches(
                val_chunks,
                max_micro_tokens=ragged_max_micro_tokens,
                max_micro_batch_size=micro_batch_size,
                pad_multiple=pad_multiple,
                bucket_tiers=bucket_tiers,
            )
            if is_ragged_val
            else []
        )
        train_mbs: list[list[int]] = (
            build_ragged_microbatches(
                train_chunks,
                max_micro_tokens=ragged_max_micro_tokens,
                max_micro_batch_size=micro_batch_size,
                pad_multiple=pad_multiple,
                bucket_tiers=bucket_tiers,
            )
            if is_ragged_train
            else []
        )
        micros_per_step = max(1, batch_size // micro_batch_size)

        def _seq_weight_sum(idx: int) -> float:
            ln = int(train_chunks[idx].numel())
            if ln < 2:
                return 0.0
            if train_assistant_masks is None:
                return float(ln - 1)
            m = train_assistant_masks[idx][1:ln].to(dtype=torch.bool)
            n_asst = int(m.sum().item())
            return float(n_asst) + float(prompt_loss_weight) * float((ln - 1) - n_asst)

        seq_weight_sums = [_seq_weight_sum(i) for i in range(len(train_chunks))]

        init_val_kl = _eval_val_kl() if is_main else 0.0
        init_tstats = _global_ternary_stats()
        best_val_kl = init_val_kl
        best_codes, best_scales, best_bf16 = _snapshot_best() if is_main else ({}, {}, {})
        best_step = 0

        if is_ragged_train:
            steps_per_epoch = len(train_mbs) // micros_per_step
            if steps_per_epoch < 1:
                raise ValueError(f"Need len(train_mbs)={len(train_mbs)} >= micros_per_step={micros_per_step}")
        else:
            steps_per_epoch = len(train_chunks) // batch_size
            if steps_per_epoch < 1:
                raise ValueError(f"Need len(train_chunks)={len(train_chunks)} >= batch_size={batch_size}")
        planned_steps = num_epochs * steps_per_epoch
        total_steps = min(planned_steps, max_steps) if max_steps is not None else planned_steps

        if is_main:
            log_event(
                "TERNARY_QAT_START",
                train_trits=train_trits,
                train_chunks=len(train_chunks),
                val_chunks=len(val_chunks),
                seq_len=max(train_lens),
                min_seq_len=min(train_lens),
                ragged=is_ragged_train,
                total_steps=total_steps,
                batch_size=batch_size,
                micro_batch_size=micro_batch_size,
                world_size=world_size,
                lr_schedule=lr_schedule,
                assistant_masked=train_assistant_masks is not None,
                prompt_loss_weight=prompt_loss_weight if train_assistant_masks is not None else 1.0,
                hadamard=hadamard_block_size,
                group_size=group_size,
                latent_scalars=sum(p.numel() for p in latent_params),
                scale_scalars=sum(p.numel() for p in scale_params),
                backbone_scalars=sum(p.numel() for p in backbone_params),
                init_val_kl=round(init_val_kl, 6),
                init_zero_density=round(init_tstats["zero_density"], 4),
            )

        rng = torch.Generator().manual_seed(seed)
        step = 0
        toks_done = 0
        t0 = time.time()
        history: list[dict[str, Any]] = []
        recent_losses: list[float] = []

        for epoch in range(1, num_epochs + 1):
            if step >= total_steps:
                break
            if is_ragged_train:
                mb_perm = torch.randperm(len(train_mbs), generator=rng).tolist()
                outer_count = steps_per_epoch
            else:
                perm = torch.randperm(len(train_chunks), generator=rng).tolist()
                outer_count = steps_per_epoch

            for step_in_epoch in range(outer_count):
                if step >= total_steps:
                    break
                lr_mult = _lr_multiplier(
                    step,
                    total_steps,
                    warmup_frac=warmup_frac,
                    min_lr_frac=min_lr_frac,
                    lr_schedule=lr_schedule,
                    wsd_decay_frac=wsd_decay_frac,
                )

                if (
                    train_trits
                    and freeze_trits_tail_steps > 0
                    and step == (total_steps - freeze_trits_tail_steps)
                ):
                    for _mn, (_, lt) in latent_modules.items():
                        lt.lock_discrete_codes()
                    if is_main:
                        tstats_lock = _global_ternary_stats()
                        log_event(
                            "TERNARY_QAT_LOCK_TAIL",
                            step=step,
                            zero_density=round(tstats_lock["zero_density"], 4),
                            flip_rate=round(tstats_lock["flip_rate"], 4),
                            mean_alpha=round(tstats_lock["mean_alpha"], 4),
                        )

                in_trit_phase = step >= freeze_trits_warmup_steps and step < (
                    total_steps - freeze_trits_tail_steps
                )
                trit_span = max(1, total_steps - freeze_trits_warmup_steps - freeze_trits_tail_steps)
                if in_trit_phase:
                    trit_mult = _lr_multiplier(
                        step - freeze_trits_warmup_steps,
                        trit_span,
                        warmup_frac=0.10 if lr_schedule == "cosine" else warmup_frac,
                        min_lr_frac=min_lr_frac,
                        lr_schedule=lr_schedule,
                        wsd_decay_frac=wsd_decay_frac,
                    )
                else:
                    trit_mult = 0.0

                for pg in optimizer.param_groups:
                    pg["lr"] = pg["base_lr"] * (trit_mult if pg["name"] == "latent" else lr_mult)

                optimizer.zero_grad(set_to_none=True)
                step_loss = 0.0
                if is_ragged_train:
                    mb_start = step_in_epoch * micros_per_step
                    step_mbs = [train_mbs[mb_perm[j]] for j in range(mb_start, mb_start + micros_per_step)]
                    step_weight_denom = max(sum(seq_weight_sums[i] for mb in step_mbs for i in mb), 1e-12)
                    step_raw_toks = sum(int(train_chunks[i].numel()) - 1 for mb in step_mbs for i in mb)
                    rank_mbs = step_mbs[rank::world_size] if is_dist else step_mbs
                    for mb in rank_mbs:
                        inp, v_lens, _, tok_w = _collate_right_padded(
                            train_chunks,
                            mb,
                            pad_token_id=eff_pad_id,
                            pad_multiple=pad_multiple,
                            bucket_tiers=bucket_tiers,
                            device=device,
                            assistant_masks=train_assistant_masks,
                            prompt_loss_weight=prompt_loss_weight,
                        )
                        use_gc = (
                            grad_checkpoint_min_seq_len > 0
                            and inp.shape[1] >= grad_checkpoint_min_seq_len
                            and hasattr(s_text, "gradient_checkpointing_enable")
                        )
                        if use_gc:
                            s_text.gradient_checkpointing_enable(
                                gradient_checkpointing_kwargs={"use_reentrant": False}
                            )
                        try:
                            with torch.no_grad():
                                h_t = t_text(
                                    input_ids=inp, use_cache=False, return_dict=True
                                ).last_hidden_state.detach()
                            h_s = s_text(input_ids=inp, use_cache=False, return_dict=True).last_hidden_state
                        finally:
                            if use_gc and hasattr(s_text, "gradient_checkpointing_disable"):
                                s_text.gradient_checkpointing_disable()
                        loss = fast_hidden_kl(
                            h_s,
                            h_t,
                            student_model.lm_head,
                            token_chunk_size=kl_chunk_size,
                            valid_lens=v_lens,
                            denom_tokens=step_weight_denom,
                            token_weights=tok_w,
                        )
                        loss.backward()
                        step_loss += float(loss.item())
                    toks_done += step_raw_toks
                else:
                    b0 = step_in_epoch * batch_size
                    batch_idxs = perm[b0 : b0 + batch_size]
                    all_mbs = [
                        batch_idxs[m0 : m0 + micro_batch_size]
                        for m0 in range(0, len(batch_idxs), micro_batch_size)
                    ]
                    step_weight_denom = max(sum(seq_weight_sums[i] for i in batch_idxs), 1e-12)
                    rank_mbs = all_mbs[rank::world_size] if is_dist else all_mbs
                    for m_idxs in rank_mbs:
                        inp, v_lens, _, tok_w = _collate_right_padded(
                            train_chunks,
                            m_idxs,
                            pad_token_id=eff_pad_id,
                            pad_multiple=1,
                            bucket_tiers=None,
                            device=device,
                            assistant_masks=train_assistant_masks,
                            prompt_loss_weight=prompt_loss_weight,
                        )
                        with torch.no_grad():
                            h_t = t_text(
                                input_ids=inp, use_cache=False, return_dict=True
                            ).last_hidden_state.detach()
                        h_s = s_text(input_ids=inp, use_cache=False, return_dict=True).last_hidden_state
                        if tok_w is not None:
                            loss = fast_hidden_kl(
                                h_s,
                                h_t,
                                student_model.lm_head,
                                token_chunk_size=kl_chunk_size,
                                valid_lens=v_lens,
                                denom_tokens=step_weight_denom,
                                token_weights=tok_w,
                            )
                        else:
                            weight = len(m_idxs) / len(batch_idxs)
                            loss = (
                                fast_hidden_kl(
                                    h_s,
                                    h_t,
                                    student_model.lm_head,
                                    token_chunk_size=kl_chunk_size,
                                )
                                * weight
                            )
                        loss.backward()
                        step_loss += float(loss.item())
                    toks_done += batch_size * int(train_chunks[0].numel())

                if is_dist:
                    loss_t = torch.tensor(step_loss, device=device, dtype=torch.float32)
                    dist.all_reduce(loss_t, op=dist.ReduceOp.SUM)
                    step_loss = float(loss_t.item())
                    for p in all_trainable:
                        if p.grad is None:
                            p.grad = torch.zeros_like(p)
                        dist.all_reduce(p.grad, op=dist.ReduceOp.SUM)

                if grad_clip > 0:
                    torch.nn.utils.clip_grad_norm_(all_trainable, grad_clip)
                optimizer.step()

                if backbone_anchor_wd > 0 and backbone_params and norm_lr > 0:
                    with torch.no_grad():
                        a_rate = (norm_lr * lr_mult) * backbone_anchor_wd
                        for bp, bp0 in zip(backbone_params, backbone_inits, strict=True):
                            bp.sub_(bp - bp0, alpha=a_rate)

                step += 1
                recent_losses.append(step_loss)
                if len(recent_losses) > 25:
                    recent_losses.pop(0)

                if is_main and (
                    step == 1 or (log_every_steps > 0 and step % log_every_steps == 0) or step == total_steps
                ):
                    avg_train = sum(recent_losses) / len(recent_losses)
                    elapsed = max(time.time() - t0, 1e-6)
                    ts = _global_ternary_stats()
                    log_event(
                        "TERNARY_QAT_STEP",
                        epoch=epoch,
                        step=step,
                        total_steps=total_steps,
                        lr_mult=round(lr_mult, 4),
                        trit_mult=round(trit_mult, 4),
                        train_kl=round(avg_train, 5),
                        zero_density=round(ts["zero_density"], 4),
                        flip_rate=round(ts["flip_rate"], 4),
                        mean_alpha=round(ts["mean_alpha"], 4),
                        tok_per_s=round(toks_done / elapsed, 1),
                        elapsed_s=round(elapsed, 1),
                    )

                if (
                    checkpoint_callback is not None
                    and checkpoint_every_steps > 0
                    and step % checkpoint_every_steps == 0
                    and step < total_steps
                ):
                    if is_main:
                        checkpoint_callback(step, toks_done, _snapshot_best)
                    if is_dist:
                        dist.barrier()

                if eval_every_steps > 0 and step % eval_every_steps == 0 and step < total_steps:
                    if is_main:
                        v_kl = _eval_val_kl()
                        ts = _global_ternary_stats()
                        rec = {
                            "epoch": epoch,
                            "step": step,
                            "train_kl": sum(recent_losses) / len(recent_losses),
                            "val_kl": v_kl,
                            "zero_density": ts["zero_density"],
                            "flip_rate": ts["flip_rate"],
                            "mean_alpha": ts["mean_alpha"],
                            "elapsed_s": round(time.time() - t0, 2),
                        }
                        history.append(rec)
                        log_event(
                            "TERNARY_QAT_VAL",
                            step=step,
                            train_kl=round(rec["train_kl"], 5),
                            val_kl=round(v_kl, 5),
                            zero_density=round(ts["zero_density"], 4),
                            flip_rate=round(ts["flip_rate"], 4),
                            mean_alpha=round(ts["mean_alpha"], 4),
                            elapsed_s=rec["elapsed_s"],
                        )
                        if v_kl <= best_val_kl:
                            best_val_kl = v_kl
                            best_step = step
                            best_codes, best_scales, best_bf16 = _snapshot_best()
                    if is_dist:
                        dist.barrier()

            # End-of-epoch validation
            if is_main:
                v_kl = _eval_val_kl()
                ts = _global_ternary_stats()
                rec = {
                    "epoch": epoch,
                    "step": step,
                    "train_kl": sum(recent_losses) / max(len(recent_losses), 1),
                    "val_kl": v_kl,
                    "zero_density": ts["zero_density"],
                    "flip_rate": ts["flip_rate"],
                    "mean_alpha": ts["mean_alpha"],
                    "elapsed_s": round(time.time() - t0, 2),
                }
                history.append(rec)
                log_event(
                    "TERNARY_QAT_EPOCH",
                    epoch=epoch,
                    step=step,
                    train_kl=round(rec["train_kl"], 5),
                    val_kl=round(v_kl, 5),
                    zero_density=round(ts["zero_density"], 4),
                    flip_rate=round(ts["flip_rate"], 4),
                    mean_alpha=round(ts["mean_alpha"], 4),
                    elapsed_s=rec["elapsed_s"],
                )
                if v_kl <= best_val_kl:
                    best_val_kl = v_kl
                    best_step = step
                    best_codes, best_scales, best_bf16 = _snapshot_best()
            if is_dist:
                dist.barrier()

        return {
            "init_val_kl": init_val_kl,
            "best_val_kl": best_val_kl,
            "best_step": best_step,
            "total_steps": step,
            "init_ternary_stats": init_tstats,
            "final_ternary_stats": _global_ternary_stats(),
            "history": history,
            "code_overrides": best_codes if train_trits else {},
            "scale_overrides": best_scales,
            "bf16_overrides": best_bf16,
        }
    finally:
        for h in had_hooks:
            h.remove()
        for m_name, (mod, _) in latent_modules.items():
            if parametrize.is_parametrized(mod, "weight"):
                parametrize.remove_parametrizations(mod, "weight", leave_parametrized=False)
            if m_name in offloaded_orig:
                w_cpu, w_dev = offloaded_orig[m_name]
                mod.weight.data = w_cpu.to(device=w_dev)
        for full_k, (sub_mod, attr, _) in fp32_param_wrappers.items():
            if parametrize.is_parametrized(sub_mod, attr):
                parametrize.remove_parametrizations(sub_mod, attr, leave_parametrized=False)
            if full_k in backbone_orig:
                getattr(sub_mod, attr).data.copy_(backbone_orig[full_k].to(getattr(sub_mod, attr).device))
        for full_k, p in direct_fp32_params.items():
            p.requires_grad_(False)
            if full_k in backbone_orig:
                p.data.copy_(backbone_orig[full_k].to(p.device))
