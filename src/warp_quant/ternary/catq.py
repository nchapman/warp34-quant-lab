"""CAT-Q (`arXiv:2606.26650`, ICML 2026 Oral) post-training ternarization for hybrid Qwen3.5 models.

Couples:
1. Learnable Modulation (LM): per-group learnable shift `delta_mu`, scale `delta_alpha`, and threshold
   `delta_Delta` with `drop_quant_mu=True` so exported weights remain pure `W_g = s_g * T_g` (`T_g in {-1,0,+1}`).
2. Pre-quantization Merged LoRA (`W_eff = W_0 + B @ A`): low-rank weight adaptation folded prior to hard
   ternarization with zero runtime overhead.
3. Softened Ternarization (ST): smooth `tanh` transition ramping sharpness `0 -> s0` over `[0, gamma]`,
   relaying into exact hard ternarization with terminal-`s0` smooth surrogate gradients on `(gamma, 1]`.
4. Sliding-Layer Reconstruction (`SliderQuant`): overlapping multi-layer window Huber reconstruction supporting
   both `self_attn` and `GatedDeltaNet` (`linear_attn`) layers, optional `H_64` Walsh-Hadamard rotation, and
   direct output into an RCO-compatible candidate bank (`manifest.json` + `layers/layer_XXX.pt`).
"""

from __future__ import annotations

import functools
import json
import math
import time
from pathlib import Path

import torch
import torch.nn as nn
import torch.nn.functional as F
from llmcompressor.modifiers.gptq.helpers import accumulate_hessian, make_empty_hessian
from torch.nn.utils import parametrize
from torch.utils.checkpoint import checkpoint

from warp_quant.hadamard_gptq import _hadamard_rotate_weight
from warp_quant.lablog import log_event
from warp_quant.rco.bank import discover_text_groups, get_text_model
from warp_quant.rco.options import (
    QuantOption,
    decode_candidate,
    find_mse_scale,
    packed_byte_cost,
    quantize_candidate,
    resolve_option,
    resolve_options,
)
from warp_quant.ternary.qat import attach_fast_hadamard_hooks


def soft_ternarize(w_hat: torch.Tensor, sharpness: float, threshold: torch.Tensor) -> torch.Tensor:
    """Smooth symmetric ternarization transition function `f(W_hat; s, Delta)` (`arXiv:2606.26650` Eq. 5)."""
    s = max(float(sharpness), 1e-3)
    denom = 2.0 * math.tanh(s)
    return (torch.tanh(s * (w_hat - threshold)) + torch.tanh(s * (w_hat + threshold))) / denom


torch._dynamo.config.recompile_limit = max(torch._dynamo.config.recompile_limit, 64)


@torch.compile
def _compiled_catq_step(
    base_weight: torch.Tensor,
    lora_A: torch.Tensor | None,
    lora_B: torch.Tensor | None,
    lora_scaling: float,
    u_mu: torch.Tensor | None,
    u_scale: torch.Tensor | None,
    u_round: torch.Tensor | None,
    init_mu: torch.Tensor,
    init_scale: torch.Tensor,
    st_buf: torch.Tensor,
    group_size: int,
    scale_mode_code: int,
    shift_mu: bool,
    init_round_thd: float,
    stage: int,
) -> torch.Tensor:
    n_out, k_in = base_weight.shape
    num_groups = n_out * (k_in // group_size)
    w_eff = base_weight.to(dtype=torch.float32)
    if lora_A is not None and lora_B is not None:
        w_eff = w_eff + (lora_B @ lora_A) * lora_scaling
    grouped = w_eff.reshape(num_groups, group_size)

    if scale_mode_code == 0:
        mu0 = init_mu
        alpha0 = init_scale
    else:
        mu0 = grouped.mean(dim=-1, keepdim=True) if shift_mu else grouped.new_zeros((num_groups, 1))
        absmean_src = grouped if scale_mode_code == 2 else (grouped - mu0)
        alpha0 = absmean_src.abs().mean(dim=-1, keepdim=True) + 1e-6

    mu = mu0 + (2.0 * torch.sigmoid(u_mu) - 1.0) * alpha0 if u_mu is not None else mu0
    alpha = (2.0 * torch.sigmoid(u_scale)).clamp(min=1e-4) * alpha0 if u_scale is not None else alpha0
    alpha_clamped = alpha.clamp(min=1e-6)
    alpha_bf16_f32 = alpha_clamped.detach().to(torch.bfloat16).to(torch.float32) + (
        alpha_clamped - alpha_clamped.detach()
    )

    threshold = torch.full_like(init_scale, init_round_thd)
    if u_round is not None:
        threshold = threshold * (2.0 * torch.sigmoid(u_round)).clamp(min=0.05)

    if stage == 0:
        q_grouped = grouped
    else:
        w_hat = (grouped - mu) / alpha_bf16_f32.clamp(min=1e-7)
        s = st_buf[0]
        inv_denom = st_buf[1]
        if stage == 1:
            t_soft = (torch.tanh(s * (w_hat - threshold)) + torch.tanh(s * (w_hat + threshold))) * inv_denom
            q_grouped = t_soft * alpha_bf16_f32
        elif stage == 2:
            s_ste = st_buf[2]
            inv_denom_ste = st_buf[3]
            t_hard = torch.clamp(torch.round(w_hat / (2.0 * threshold).clamp(min=1e-6)), -1.0, 1.0)
            t_surr = (
                torch.tanh(s_ste * (w_hat - threshold)) + torch.tanh(s_ste * (w_hat + threshold))
            ) * inv_denom_ste
            t_val = t_hard + (t_surr - t_surr.detach())
            q_grouped = t_val * alpha_bf16_f32
        else:
            t_hard = torch.clamp(torch.round(w_hat / (2.0 * threshold).clamp(min=1e-6)), -1.0, 1.0)
            q_grouped = t_hard * alpha_bf16_f32
    return q_grouped.reshape(n_out, k_in).to(dtype=base_weight.dtype)


class CATQTernaryParametrization(nn.Module):
    """Learnable Modulation + Softened Ternarization + Pre-Quant LoRA parametrization for `nn.Linear.weight`."""

    def __init__(
        self,
        init_weight: torch.Tensor,
        group_size: int = 128,
        *,
        lora_rank: int = 64,
        lora_alpha: float = 1.0,
        init_scale_mode: str = "absmean",
        shift_mu: bool = True,
        init_round_thd: float = 0.5,
        s0: float = 30.0,
        ste_sharpness: float = 0.0,
        gamma: float = 0.8,
        phi_x_n: float = 3.0,
        learnable_mu: bool = True,
        learnable_scale: bool = True,
        learnable_round: bool = True,
    ) -> None:
        super().__init__()
        if init_weight.ndim != 2:
            raise ValueError(f"Expected 2D linear weight, got shape={tuple(init_weight.shape)}")
        n_out, k_in = init_weight.shape
        if k_in % group_size != 0:
            raise ValueError(f"in_features={k_in} not divisible by group_size={group_size}")
        if not (0.0 < gamma <= 1.0):
            raise ValueError(f"gamma must be in (0, 1], got {gamma}")

        self.n_out = n_out
        self.k_in = k_in
        self.group_size = int(group_size)
        self.num_groups = n_out * (k_in // self.group_size)
        self.lora_rank = int(lora_rank)
        self.lora_scaling = float(lora_alpha) / max(self.lora_rank, 1)
        self.init_scale_mode = str(init_scale_mode)
        self.shift_mu = bool(shift_mu)
        self.init_round_thd = float(init_round_thd)
        self.s0 = float(s0)
        self.ste_sharpness = float(ste_sharpness) if float(ste_sharpness) > 0.0 else float(s0)
        self.gamma = float(gamma)
        self.phi_x_n = float(phi_x_n)
        self.learnable_mu = bool(learnable_mu)
        self.learnable_scale = bool(learnable_scale)
        self.learnable_round = bool(learnable_round)

        self.progress: float = 1.0
        self.bypass_to_clean: bool = False
        self.proxy_weight: torch.Tensor | None = None
        dev = init_weight.device
        self.out_dtype = init_weight.dtype

        w_f32 = init_weight.detach().to(dtype=torch.float32)
        grouped = w_f32.reshape(self.num_groups, self.group_size)
        mu0 = (
            grouped.mean(dim=-1, keepdim=True)
            if self.shift_mu
            else torch.zeros((self.num_groups, 1), device=dev)
        )
        if init_scale_mode == "mse":
            s_mse = find_mse_scale(w_f32, num_bits=2, group_size=self.group_size, ternary=True)
            alpha0 = s_mse.to(dtype=torch.float32).reshape(self.num_groups, 1).clamp(min=1e-6)
        elif init_scale_mode == "absmean":
            alpha0 = (grouped - mu0).abs().mean(dim=-1, keepdim=True) + 1e-6
        elif init_scale_mode == "absmean_raw":
            alpha0 = grouped.abs().mean(dim=-1, keepdim=True) + 1e-6
        else:
            raise ValueError(
                f"Unsupported init_scale_mode={init_scale_mode!r}; expected 'absmean', 'absmean_raw', or 'mse'"
            )

        self.register_buffer("init_mu", mu0.contiguous())
        self.register_buffer("init_scale", alpha0.contiguous())
        self.register_buffer("_st_buf", torch.zeros(4, device=dev, dtype=torch.float32), persistent=False)
        self._scale_mode_code = (
            0 if init_scale_mode == "mse" else (2 if init_scale_mode == "absmean_raw" else 1)
        )

        if self.learnable_mu and self.shift_mu:
            self.u_mu = nn.Parameter(torch.zeros((self.num_groups, 1), dtype=torch.float32, device=dev))
        else:
            self.register_parameter("u_mu", None)

        if self.learnable_scale:
            self.u_scale = nn.Parameter(torch.zeros((self.num_groups, 1), dtype=torch.float32, device=dev))
        else:
            self.register_parameter("u_scale", None)

        if self.learnable_round:
            self.u_round = nn.Parameter(torch.zeros((self.num_groups, 1), dtype=torch.float32, device=dev))
        else:
            self.register_parameter("u_round", None)

        if self.lora_rank > 0:
            self.lora_A = nn.Parameter(torch.empty((self.lora_rank, k_in), dtype=torch.float32, device=dev))
            nn.init.kaiming_uniform_(self.lora_A, a=math.sqrt(5))
            self.lora_B = nn.Parameter(torch.zeros((n_out, self.lora_rank), dtype=torch.float32, device=dev))
        else:
            self.register_parameter("lora_A", None)
            self.register_parameter("lora_B", None)

    def lm_parameters(self) -> list[nn.Parameter]:
        return [p for p in (self.u_mu, self.u_scale, self.u_round) if p is not None]

    def lora_parameters(self) -> list[nn.Parameter]:
        return [p for p in (self.lora_A, self.lora_B) if p is not None]

    def _effective_factors(
        self, base_weight: torch.Tensor
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        w_eff = base_weight.to(dtype=torch.float32)
        if self.lora_A is not None and self.lora_B is not None:
            w_eff = w_eff + (self.lora_B @ self.lora_A) * self.lora_scaling
        grouped = w_eff.reshape(self.num_groups, self.group_size)

        if self.init_scale_mode in {"absmean", "absmean_raw"}:
            mu0 = (
                grouped.mean(dim=-1, keepdim=True)
                if self.shift_mu
                else grouped.new_zeros((self.num_groups, 1))
            )
            absmean_src = grouped if self.init_scale_mode == "absmean_raw" else (grouped - mu0)
            alpha0 = absmean_src.abs().mean(dim=-1, keepdim=True) + 1e-6
        else:
            mu0 = self.init_mu
            alpha0 = self.init_scale

        mu = mu0
        if self.u_mu is not None:
            delta_mu = 2.0 * torch.sigmoid(self.u_mu) - 1.0
            mu = mu + delta_mu * alpha0

        alpha = alpha0
        if self.u_scale is not None:
            delta_alpha = (2.0 * torch.sigmoid(self.u_scale)).clamp(min=1e-4)
            alpha = delta_alpha * alpha
        alpha_clamped = alpha.clamp(min=1e-7)
        # Straight-through BF16 rounding so Stage 2 matches extracted BF16 group scales bit-for-bit.
        # Parenthesize `(alpha_clamped - alpha_clamped.detach())` so IEEE-754 evaluates `b + 0.0 == b`
        # rather than `(b + a) - a`, which can round 1 FP32 ULP at `.5` tie boundaries.
        alpha_bf16_f32 = alpha_clamped.to(torch.bfloat16).to(torch.float32) + (
            alpha_clamped - alpha_clamped.detach()
        )

        threshold = torch.full_like(self.init_scale, self.init_round_thd)
        if self.u_round is not None:
            delta_thd = (2.0 * torch.sigmoid(self.u_round)).clamp(min=0.05)
            threshold = threshold * delta_thd
        return grouped, mu, alpha_bf16_f32, threshold

    def _sharpness(self, p: float) -> tuple[int, float]:
        if p <= 0.0:
            return 0, 1.0
        if p <= self.gamma and self.gamma < 1.0:
            r = p / self.gamma
            return 1, max((r**self.phi_x_n) * self.s0, 1e-3)
        if p < 1.0 and self.gamma == 1.0:
            return 1, max((p**self.phi_x_n) * self.s0, 1e-3)
        return 2, max(self.s0, 1e-3)

    def forward(self, base_weight: torch.Tensor) -> torch.Tensor:
        if self.bypass_to_clean:
            return base_weight
        if self.proxy_weight is not None:
            return self.proxy_weight
        stage, s = self._sharpness(float(self.progress))
        s_ste = max(self.ste_sharpness, 1e-3)
        if base_weight.is_cuda and torch.is_grad_enabled():
            with torch.no_grad():
                self._st_buf[0] = s
                self._st_buf[1] = 1.0 / (2.0 * math.tanh(max(s, 1e-3)))
                self._st_buf[2] = s_ste
                self._st_buf[3] = 1.0 / (2.0 * math.tanh(s_ste))
            return _compiled_catq_step(
                base_weight,
                self.lora_A,
                self.lora_B,
                self.lora_scaling,
                self.u_mu,
                self.u_scale,
                self.u_round,
                self.init_mu,
                self.init_scale,
                self._st_buf,
                self.group_size,
                self._scale_mode_code,
                self.shift_mu,
                self.init_round_thd,
                stage,
            )
        grouped, mu, alpha, threshold = self._effective_factors(base_weight)
        w_hat = (grouped - mu) / alpha.clamp(min=1e-7)
        if stage == 0:
            q_grouped = grouped
        elif stage == 1:
            t_soft = soft_ternarize(w_hat, s, threshold)
            q_grouped = t_soft * alpha
        else:
            # Stage 2: exact hard ternarization in forward + smooth surrogate in backward
            t_hard = torch.clamp(torch.round(w_hat / (2.0 * threshold).clamp(min=1e-6)), -1.0, 1.0)
            if torch.is_grad_enabled():
                t_surr = soft_ternarize(w_hat, s_ste, threshold)
                t_val = t_hard + (t_surr - t_surr.detach())
            else:
                t_val = t_hard
            q_grouped = t_val * alpha
        return q_grouped.reshape(self.n_out, self.k_in).to(dtype=base_weight.dtype)

    @torch.no_grad()
    def extract_candidate(self, base_weight: torch.Tensor, option: QuantOption) -> dict:
        """Extract exact `(codes_i8, scales_bf16)` and verify bit-identical match with Stage-2 forward."""
        prev_p = self.progress
        self.progress = 1.0
        try:
            grouped, mu, alpha, threshold = self._effective_factors(base_weight)
            scales_bf16 = (
                alpha.to(torch.bfloat16).reshape(self.n_out, self.k_in // self.group_size).contiguous()
            )
            scales_f32 = scales_bf16.to(torch.float32).reshape(self.num_groups, 1)
            w_hat = (grouped - mu) / scales_f32.clamp(min=1e-7)
            codes_f32 = torch.clamp(torch.round(w_hat / (2.0 * threshold).clamp(min=1e-6)), -1.0, 1.0)
            codes_i8 = codes_f32.reshape(self.n_out, self.k_in).to(torch.int8).contiguous()

            decoded = decode_candidate(codes_i8, scales_bf16, self.group_size, dtype=base_weight.dtype)
            fwd_hard = self.forward(base_weight)
            if not torch.equal(decoded, fwd_hard):
                max_diff = float((decoded.float() - fwd_hard.float()).abs().max().item())
                if max_diff > 0.0:
                    raise AssertionError(
                        f"Extracted CAT-Q ternary tensor differs from Stage-2 forward (max_diff={max_diff})"
                    )

            w_orig_f32 = base_weight.detach().to(torch.float32)
            diff = w_orig_f32 - decoded.to(torch.float32)
            w_norm_sq = float(w_orig_f32.square().sum().item())
            z_density = float((codes_i8 == 0).float().mean().item())
            return {
                "option": option.name,
                "num_bits": option.num_bits,
                "group_size": option.group_size,
                "code_offset": 0.0,
                "ternary": True,
                "zero_density": z_density,
                "shape": (self.n_out, self.k_in),
                "codes": codes_i8.cpu(),
                "scales": scales_bf16.cpu(),
                "bytes": packed_byte_cost((self.n_out, self.k_in), option),
                "hessian_loss": float(diff.square().sum().item()),
                "gptq_loss": 0.0,
                "weight_mse": float(diff.square().mean().item()),
                "rel_mse": float(diff.square().sum().item() / max(w_norm_sq, 1e-12)),
            }
        finally:
            self.progress = prev_p


def _build_slider_windows(
    num_layers: int,
    window_size: int,
    stride: int,
    fill_window_size: int = 0,
) -> list[tuple[int, int, int]]:
    """Build `(w_start, w_end, commit_end)` windows matching SliderQuant (`sliderquant.py:437-466`)."""
    if fill_window_size > 0 and num_layers >= max(2 * fill_window_size, window_size + 1):
        fw = int(fill_window_size)
        start_sched = [(0, i + 1) for i in range(fw)]
        start_len = max(fw - stride, 0)
        end_sched = [(num_layers - fw + i, num_layers) for i in range(fw)]
        end_len = max(fw - stride, 0)
        mid_len = num_layers - start_len - end_len
        mid_sched: list[tuple[int, int]] = []
        if mid_len > 0:
            mid_rounds = max(math.ceil((mid_len - window_size) / stride) + 1, 1)
            for r in range(mid_rounds):
                s = r * stride + start_len
                e = min(s + window_size, num_layers)
                if s < num_layers:
                    mid_sched.append((s, e))
        raw = start_sched + mid_sched + end_sched
        # Filter any duplicate consecutive ranges while preserving monotonic `w_start`
        dedup: list[tuple[int, int]] = []
        for seg in raw:
            if not dedup or seg != dedup[-1]:
                dedup.append(seg)
        windows: list[tuple[int, int, int]] = []
        for idx, (ws, we) in enumerate(dedup):
            commit_to = dedup[idx + 1][0] if idx + 1 < len(dedup) else num_layers
            commit_to = max(ws, min(commit_to, we))
            windows.append((ws, we, commit_to))
        return windows

    windows = []
    w0 = 0
    while w0 < num_layers:
        w1 = min(w0 + window_size, num_layers)
        commit_to = num_layers if w1 == num_layers else min(w0 + stride, w1)
        windows.append((w0, w1, commit_to))
        if w1 == num_layers:
            break
        w0 = commit_to
    return windows


def build_catq_bank(
    model: nn.Module,
    calib_rows: list[torch.Tensor],
    ternary_option_spec: str | QuantOption,
    bank_dir: Path | str,
    *,
    extra_option_specs: list[str | QuantOption] | tuple[str | QuantOption, ...] = (),
    hadamard_block_size: int = 64,
    window_size: int = 4,
    stride: int = 2,
    fill_window_size: int = 4,
    epochs: int = 20,
    batch_size: int = 4,
    grad_accum_steps: int = 1,
    lora_rank: int = 64,
    lm_lr: float = 0.0135,
    lora_lr: float = 0.0027,
    overlap_lr_mult: float = 1.0,
    init_scale_mode: str = "absmean",
    init_round_thd: float = 0.5,
    s0: float = 30.0,
    ste_sharpness: float = 0.0,
    gamma: float = 0.8,
    phi_x_n: float = 3.0,
    loss_function: str = "huber",
    huber_loss_max: float = 0.9,
    grad_clip: float = 1.0,
    dampening_frac: float = 0.01,
    seed: int = 42,
    sens_lr_mult: float = 1.0,
    sens_rank_mult: int = 1,
    coopt_bf16: bool = False,
    coopt_lr: float = 1e-3,
    cos_loss_weight: float = 0.0,
    commit_loss_weight: float = 0.0,
) -> dict:
    """Run CAT-Q sliding-layer ternarization across all decoder layers and emit an RCO candidate bank.

    If `extra_option_specs` (e.g. `["w4_g64"]`) is non-empty, each finalized layer also accumulates its
    activation Hessian on upstream quantized hidden states and solves those higher-bit options against
    the clean pre-LoRA rotated base weight so RCO mixed-precision search works directly on `bank_dir`.
    """
    tern_opt = resolve_option(ternary_option_spec)
    if not tern_opt.ternary:
        raise ValueError(f"Primary CAT-Q option must be ternary (e.g. 'w158_g128'), got {tern_opt.name}")
    extra_opts = resolve_options(extra_option_specs) if extra_option_specs else ()
    all_options: tuple[QuantOption, ...] = (tern_opt, *extra_opts)

    if window_size < 1 or stride < 1 or stride > window_size:
        raise ValueError(f"Invalid sliding window (window_size={window_size}, stride={stride})")
    if epochs < 1:
        raise ValueError(f"epochs must be >= 1, got {epochs}")

    bank_dir = Path(bank_dir)
    layers_dir = bank_dir / "layers"
    layers_dir.mkdir(parents=True, exist_ok=True)

    torch.manual_seed(seed)
    model.eval()
    model.requires_grad_(False)
    device = next(model.parameters()).device
    text_model, _ = get_text_model(model)
    groups = discover_text_groups(model)
    num_layers = len(text_model.layers)

    # 1. Pre-rotate eligible weights by H_b^T / sqrt(b) if requested (online H_b pre-hooks cancel it)
    if hadamard_block_size > 0:
        for grp in groups:
            for m_name in grp["members"]:
                mod = model.get_submodule(m_name)
                mod.weight.data = _hadamard_rotate_weight(mod.weight.data, hadamard_block_size)

    # 2. Capture initial embeddings for both quantized trajectory (`quant_rows`) and FP trajectory (`fp_rows`)
    quant_rows: list[torch.Tensor] = []
    total_tokens = 0
    with torch.no_grad():
        for ids in calib_rows:
            inp = ids.to(device=device, dtype=torch.long)
            if inp.ndim == 1:
                inp = inp.unsqueeze(0)
            if inp.shape[1] < 2:
                continue
            emb = text_model.embed_tokens(inp).detach().to(torch.bfloat16).cpu()
            quant_rows.append(emb)
            total_tokens += int(inp.shape[1])

    if not quant_rows:
        raise ValueError("No valid calibration sequences with length >= 2")
    n_seqs = len(quant_rows)
    row_lens = [int(t.shape[1]) for t in quant_rows]

    hidden_bytes = sum(t.numel() * t.element_size() for t in quant_rows)
    keep_on_gpu = device.type == "cuda" and torch.cuda.mem_get_info(device)[0] > (
        hidden_bytes * 3 + 24 * (1024**3)
    )
    store_dev = device if keep_on_gpu else torch.device("cpu")
    if keep_on_gpu:
        quant_rows = [t.to(device=device, non_blocking=True) for t in quant_rows]
    fp_rows: list[torch.Tensor] = [t.clone() for t in quant_rows]

    rotary_cache: dict[tuple[int, int], tuple[tuple[torch.Tensor, torch.Tensor], torch.Tensor]] = {}

    def _get_pos(seq_len: int, bsz: int, hidden_sample: torch.Tensor):
        key = (seq_len, bsz)
        cached = rotary_cache.get(key)
        if cached is None:
            pos_3d = torch.arange(seq_len, device=device).view(1, 1, -1).expand(3, bsz, -1)
            text_pos = torch.arange(seq_len, device=device).view(1, -1).expand(bsz, -1)
            with torch.no_grad():
                pos_emb = text_model.rotary_emb(hidden_sample, pos_3d)
            cached = (pos_emb, text_pos)
            rotary_cache[key] = cached
        return cached

    _cuda_tiers = (256, 512, 1024, 2048, 4096, 8192, 16384)

    def _pack_rows(rows_src: list[torch.Tensor], idxs: list[int]) -> tuple[torch.Tensor, torch.Tensor | None]:
        lens = [row_lens[i] for i in idxs]
        s_max = max(lens)
        s_pad = s_max
        if device.type == "cuda" and s_max <= _cuda_tiers[-1]:
            for tier in _cuda_tiers:
                if s_max <= tier:
                    s_pad = tier
                    break
        if len(idxs) == 1 and s_pad == s_max:
            return rows_src[idxs[0]].to(device=device, non_blocking=True), None
        if min(lens) == s_max and s_pad == s_max:
            return torch.cat([rows_src[i].to(device=device, non_blocking=True) for i in idxs], dim=0), None
        h_dim = rows_src[idxs[0]].shape[-1]
        h_pad = torch.zeros((len(idxs), s_pad, h_dim), dtype=torch.bfloat16, device=device)
        mask = torch.zeros((len(idxs), s_pad), dtype=torch.bool, device=device)
        for loc_i, r_idx in enumerate(idxs):
            rl = lens[loc_i]
            h_pad[loc_i, :rl] = rows_src[r_idx][0].to(device=device, non_blocking=True)
            mask[loc_i, :rl] = True
        return h_pad, mask

    @torch.no_grad()
    def _run_layers_on_rows(rows_src: list[torch.Tensor], l_start: int, l_end: int) -> list[torch.Tensor]:
        out_rows: list[torch.Tensor] = [torch.empty(0) for _ in range(n_seqs)]
        eval_bsz = max(batch_size * 2, 8) if device.type == "cuda" else max(batch_size, 1)
        sorted_i = sorted(range(n_seqs), key=lambda i: row_lens[i])
        for b0 in range(0, n_seqs, eval_bsz):
            b_idxs = sorted_i[b0 : b0 + eval_bsz]
            h, _ = _pack_rows(rows_src, b_idxs)
            pos_emb, text_pos = _get_pos(h.shape[1], h.shape[0], h)
            for l_i in range(l_start, l_end):
                res = text_model.layers[l_i](
                    h,
                    position_embeddings=pos_emb,
                    attention_mask=None,
                    position_ids=text_pos,
                    past_key_values=None,
                    use_cache=False,
                )
                h = res[0] if isinstance(res, tuple) else res
            h_cast = h.detach().to(dtype=torch.bfloat16, device=store_dev)
            for loc_i, r_idx in enumerate(b_idxs):
                rl = row_lens[r_idx]
                out_rows[r_idx] = h_cast[loc_i : loc_i + 1, :rl].contiguous()
        return out_rows

    # Build sliding windows covering [0, num_layers)
    windows = _build_slider_windows(
        num_layers=num_layers,
        window_size=window_size,
        stride=stride,
        fill_window_size=fill_window_size,
    )

    had_hooks = attach_fast_hadamard_hooks(model, groups, hadamard_block_size)
    text_model_ref, text_prefix = get_text_model(model)
    sensitive_suffixes = ("in_proj_z", "out_proj", "v_proj", "k_proj")
    clean_bf16_params: dict[str, tuple[nn.Parameter, torch.Tensor]] = {}
    if coopt_bf16:
        for l_idx in range(num_layers):
            for pn, p in text_model_ref.layers[l_idx].named_parameters():
                if any(k in pn for k in ("norm", "A_log", "dt_bias", "conv1d", "in_proj_a", "in_proj_b")):
                    full_k = f"{text_prefix}.layers.{l_idx}.{pn}"
                    clean_bf16_params[full_k] = (p, p.data.detach().cpu().clone())
    active_params: dict[int, dict[str, tuple[nn.Linear, CATQTernaryParametrization, torch.Tensor]]] = {}
    group_costs: list[tuple[int, ...]] = [() for _ in groups]
    matrix_summaries: dict[str, list[dict]] = {}
    window_logs: list[dict] = []
    rng = torch.Generator().manual_seed(seed)

    t0 = time.time()
    try:
        for win_idx, (w_start, w_end, commit_end) in enumerate(windows):
            wt0 = time.time()
            # 2a. Compute clean FP target hidden states at `w_end` with any active CAT-Q layers bypassed to clean weights.
            for l_map in active_params.values():
                for _lin, catq_p, _cw in l_map.values():
                    catq_p.bypass_to_clean = True
            active_bf16_saved: list[tuple[nn.Parameter, torch.Tensor]] = []
            if coopt_bf16:
                for l_idx in range(w_start, w_end):
                    pref = f"{text_prefix}.layers.{l_idx}."
                    for fk, (p, orig_cpu) in clean_bf16_params.items():
                        if fk.startswith(pref):
                            active_bf16_saved.append((p, p.data.detach().clone()))
                            p.data.copy_(orig_cpu.to(device=p.device, dtype=p.dtype))
            try:
                if commit_end > w_start and commit_end < w_end:
                    fp_commit_rows: list[torch.Tensor] | None = _run_layers_on_rows(
                        fp_rows, w_start, commit_end
                    )
                    fp_target_rows = _run_layers_on_rows(fp_commit_rows, commit_end, w_end)
                    if commit_end < num_layers:
                        fp_rows = fp_commit_rows
                else:
                    fp_commit_rows = None
                    fp_target_rows = _run_layers_on_rows(fp_rows, w_start, w_end)
            finally:
                for p, cur_val in active_bf16_saved:
                    p.data.copy_(cur_val)
                for l_map in active_params.values():
                    for _lin, catq_p, _cw in l_map.values():
                        catq_p.bypass_to_clean = False

            # 2b. Register CATQTernaryParametrization on newly-entering layers `[l for l in range(w_start, w_end)]`
            fresh_layers: set[int] = set()
            for l_idx in range(w_start, w_end):
                if l_idx in active_params:
                    continue
                fresh_layers.add(l_idx)
                l_map: dict[str, tuple[nn.Linear, CATQTernaryParametrization, torch.Tensor]] = {}
                l_groups = [g for g in groups if g["layer_idx"] == l_idx]
                for grp in l_groups:
                    for m_name in grp["members"]:
                        lin = model.get_submodule(m_name)
                        clean_w_cpu = lin.weight.data.detach().cpu().clone()
                        is_sens = m_name.endswith(sensitive_suffixes) or l_idx == 0
                        eff_rank = int(lora_rank) * (int(sens_rank_mult) if is_sens else 1)
                        catq_p = CATQTernaryParametrization(
                            lin.weight.data,
                            group_size=tern_opt.group_size,
                            lora_rank=eff_rank,
                            init_scale_mode=init_scale_mode,
                            init_round_thd=init_round_thd,
                            s0=s0,
                            ste_sharpness=ste_sharpness,
                            gamma=gamma,
                            phi_x_n=phi_x_n,
                        )
                        parametrize.register_parametrization(lin, "weight", catq_p, unsafe=True)
                        l_map[m_name] = (lin, catq_p, clean_w_cpu)
                active_params[l_idx] = l_map

            # 2c. Build AdamW parameter groups (official SliderQuant applies 1.0x LR across active sub_layers)
            opt_groups: list[dict] = []
            for l_idx in range(w_start, w_end):
                lr_mult = 1.0 if l_idx in fresh_layers else float(overlap_lr_mult)
                for m_name, (_lin, catq_p, _cw) in active_params[l_idx].items():
                    for p in catq_p.parameters():
                        p.requires_grad_(True)
                    is_sens = m_name.endswith(sensitive_suffixes) or l_idx == 0
                    m_mult = lr_mult * (float(sens_lr_mult) if is_sens else 1.0)
                    lm_ps = list(catq_p.lm_parameters())
                    lora_ps = list(catq_p.lora_parameters())
                    if lm_ps and lm_lr > 0.0:
                        opt_groups.append(
                            {
                                "params": lm_ps,
                                "lr": lm_lr * m_mult,
                                "base_lr": lm_lr * m_mult,
                                "weight_decay": 0.0,
                            }
                        )
                    if lora_ps and lora_lr > 0.0:
                        opt_groups.append(
                            {
                                "params": lora_ps,
                                "lr": lora_lr * m_mult,
                                "base_lr": lora_lr * m_mult,
                                "weight_decay": 0.0,
                            }
                        )
                if coopt_bf16 and coopt_lr > 0.0:
                    pref = f"{text_prefix}.layers.{l_idx}."
                    bf16_ps = [p for fk, (p, _orig) in clean_bf16_params.items() if fk.startswith(pref)]
                    for p in bf16_ps:
                        p.requires_grad_(True)
                    if bf16_ps:
                        opt_groups.append(
                            {
                                "params": bf16_ps,
                                "lr": coopt_lr * lr_mult,
                                "base_lr": coopt_lr * lr_mult,
                                "weight_decay": 0.0,
                            }
                        )

            all_trainable = [p for pg in opt_groups for p in pg["params"]]
            optimizer = (
                torch.optim.AdamW(opt_groups, betas=(0.9, 0.999), eps=1e-12, fused=(device.type == "cuda"))
                if opt_groups
                else None
            )
            # Scale backward loss by 1e4 so small-norm shallow layers (|grad| ~ 1e-11 on Qwen3.5-2B L0)
            # stay cleanly above AdamW's eps=1e-12 and FP32 v_t=g^2 subnormal range.
            loss_scale = 1e4

            # Wrap window layers in gradient checkpointing only when VRAM headroom is tight (<16 GiB free)
            free_gib = (
                torch.cuda.mem_get_info(device)[0] / (1024**3)
                if device.type == "cuda" and torch.cuda.is_available()
                else 0.0
            )
            use_ckpt = (w_end - w_start) > 1 and free_gib < 16.0
            orig_fwds = []
            for l_idx in range(w_start, w_end):
                lyr = text_model.layers[l_idx]
                orig_fn = lyr.forward
                orig_fwds.append((lyr, orig_fn))

                def _ckpt_fwd(*args, _orig=orig_fn, _use_ckpt=use_ckpt, **kwargs):
                    if torch.is_grad_enabled() and _use_ckpt:
                        return checkpoint(functools.partial(_orig, **kwargs), *args, use_reentrant=False)
                    return _orig(*args, **kwargs)

                lyr.forward = _ckpt_fwd

            sorted_by_len = sorted(range(n_seqs), key=lambda i: (row_lens[i], i))
            tight_batches = [sorted_by_len[b0 : b0 + batch_size] for b0 in range(0, n_seqs, batch_size)]
            eff_accum = max(1, min(int(grad_accum_steps), len(tight_batches)))
            steps_per_epoch = math.ceil(len(tight_batches) / eff_accum)
            total_steps = max(epochs * steps_per_epoch, 1)
            global_step = 0
            last_loss_t: torch.Tensor | None = None
            first_loss: float | None = None
            huber_delta = 0.1 + (win_idx / max(len(windows), 1)) * float(huber_loss_max)
            win_pairs = [
                (lin, catq_p)
                for l_idx in range(w_start, w_end)
                for lin, catq_p, _cw in active_params[l_idx].values()
            ]

            use_commit_loss = (
                float(commit_loss_weight) > 0.0
                and fp_commit_rows is not None
                and commit_end > w_start
                and commit_end < w_end
            )
            # Pre-pack window input/target microbatches once instead of re-concatenating every epoch
            win_cache_gpu = device.type == "cuda" and (
                torch.cuda.mem_get_info(device)[0]
                > (hidden_bytes * (3 if use_commit_loss else 2) + 18 * (1024**3))
            )
            win_batches: list[
                tuple[torch.Tensor, torch.Tensor, torch.Tensor | None, torch.Tensor | None]
            ] = []
            for b_idxs in tight_batches:
                hq_b, vm_b = _pack_rows(quant_rows, b_idxs)
                ht_b, _ = _pack_rows(fp_target_rows, b_idxs)
                hc_b = (
                    _pack_rows(fp_commit_rows, b_idxs)[0]
                    if (use_commit_loss and fp_commit_rows is not None)
                    else None
                )
                if not win_cache_gpu and device.type == "cuda":
                    hq_b = hq_b.cpu().pin_memory()
                    ht_b = ht_b.cpu().pin_memory()
                    if hc_b is not None:
                        hc_b = hc_b.cpu().pin_memory()
                    vm_b = vm_b.cpu().pin_memory() if vm_b is not None else None
                win_batches.append((hq_b, ht_b, hc_b, vm_b))
            del fp_target_rows

            def _pointwise_loss(
                pred_t: torch.Tensor, targ_t: torch.Tensor, _hd: float = huber_delta
            ) -> torch.Tensor:
                if loss_function == "mse":
                    val = F.mse_loss(pred_t, targ_t)
                elif loss_function == "huber":
                    val = F.huber_loss(pred_t, targ_t, delta=_hd)
                else:
                    raise ValueError(f"Unsupported loss_function={loss_function!r}")
                if cos_loss_weight > 0.0:
                    cos_pen = (1.0 - F.cosine_similarity(pred_t, targ_t, dim=-1)).mean()
                    val = val + float(cos_loss_weight) * cos_pen
                return val

            try:
                for _ep in range(epochs):
                    b_order = torch.randperm(len(tight_batches), generator=rng).tolist()
                    for g0 in range(0, len(b_order), eff_accum):
                        sub_b_idxs = b_order[g0 : g0 + eff_accum]
                        n_sub = len(sub_b_idxs)
                        global_step += 1
                        prog = global_step / total_steps
                        lr_scale = max(1.0 - (global_step - 1) / max(total_steps, 1), 0.0)
                        if optimizer is not None:
                            for pg in optimizer.param_groups:
                                pg["lr"] = pg["base_lr"] * lr_scale
                            optimizer.zero_grad(set_to_none=True)

                        for l_idx in range(w_start, w_end):
                            l_prog = prog if l_idx in fresh_layers else 1.0
                            for _lin, catq_p, _cw in active_params[l_idx].values():
                                catq_p.progress = l_prog

                        use_proxy = n_sub > 1 and optimizer is not None and len(win_pairs) > 0
                        proxies: list[torch.Tensor] = []
                        if use_proxy:
                            for lin, catq_p in win_pairs:
                                catq_p.proxy_weight = None
                                with torch.no_grad():
                                    w_val = catq_p(lin.parametrizations.weight.original)
                                pw = w_val.detach().requires_grad_(True)
                                catq_p.proxy_weight = pw
                                proxies.append(pw)

                        step_loss_acc: torch.Tensor | None = None
                        try:
                            for b_i in sub_b_idxs:
                                hq_src, ht_src, hc_src, vm_src = win_batches[b_i]
                                h_q = (
                                    hq_src
                                    if hq_src.device == device
                                    else hq_src.to(device=device, non_blocking=True)
                                )
                                h_t = (
                                    ht_src
                                    if ht_src.device == device
                                    else ht_src.to(device=device, non_blocking=True)
                                )
                                h_c_targ = (
                                    None
                                    if hc_src is None
                                    else (
                                        hc_src
                                        if hc_src.device == device
                                        else hc_src.to(device=device, non_blocking=True)
                                    )
                                )
                                vmask = (
                                    vm_src
                                    if (vm_src is None or vm_src.device == device)
                                    else vm_src.to(device=device, non_blocking=True)
                                )
                                pos_emb, text_pos = _get_pos(h_q.shape[1], h_q.shape[0], h_q)

                                h_cur = h_q
                                h_commit_pred: torch.Tensor | None = None
                                for l_idx in range(w_start, w_end):
                                    res = text_model.layers[l_idx](
                                        h_cur,
                                        position_embeddings=pos_emb,
                                        attention_mask=None,
                                        position_ids=text_pos,
                                        past_key_values=None,
                                        use_cache=False,
                                    )
                                    h_cur = res[0] if isinstance(res, tuple) else res
                                    if use_commit_loss and (l_idx + 1) == commit_end:
                                        h_commit_pred = h_cur

                                if vmask is not None:
                                    pred_f32 = h_cur[vmask].float()
                                    targ_f32 = h_t[vmask].float()
                                else:
                                    pred_f32 = h_cur.float()
                                    targ_f32 = h_t.float()

                                mb_loss = _pointwise_loss(pred_f32, targ_f32)
                                if use_commit_loss and h_commit_pred is not None and h_c_targ is not None:
                                    if vmask is not None:
                                        c_pred_f32 = h_commit_pred[vmask].float()
                                        c_targ_f32 = h_c_targ[vmask].float()
                                    else:
                                        c_pred_f32 = h_commit_pred.float()
                                        c_targ_f32 = h_c_targ.float()
                                    c_loss = _pointwise_loss(c_pred_f32, c_targ_f32)
                                    w_c = float(commit_loss_weight)
                                    mb_loss = (1.0 - w_c) * mb_loss + w_c * c_loss

                                unscaled_loss = mb_loss / n_sub
                                if optimizer is not None:
                                    (unscaled_loss * loss_scale).backward()
                                step_loss_acc = (
                                    unscaled_loss.detach()
                                    if step_loss_acc is None
                                    else (step_loss_acc + unscaled_loss.detach())
                                )
                        finally:
                            if use_proxy:
                                for _lin, catq_p in win_pairs:
                                    catq_p.proxy_weight = None

                        if use_proxy:
                            live_ws: list[torch.Tensor] = []
                            live_gs: list[torch.Tensor] = []
                            for (lin, catq_p), pw in zip(win_pairs, proxies, strict=True):
                                if pw.grad is not None:
                                    live_ws.append(catq_p(lin.parametrizations.weight.original))
                                    live_gs.append(pw.grad)
                            if live_ws:
                                torch.autograd.backward(live_ws, grad_tensors=live_gs)
                            del proxies, live_ws, live_gs

                        if optimizer is not None:
                            if grad_clip > 0.0 and all_trainable:
                                torch.nn.utils.clip_grad_norm_(all_trainable, grad_clip * loss_scale)
                            optimizer.step()

                        if step_loss_acc is not None:
                            if first_loss is None:
                                first_loss = float(step_loss_acc.item())
                            last_loss_t = step_loss_acc
            finally:
                for _lin, catq_p in win_pairs:
                    catq_p.proxy_weight = None
                for lyr, orig_fn in orig_fwds:
                    lyr.forward = orig_fn

            last_loss = float(last_loss_t.item()) if last_loss_t is not None else 0.0
            del win_batches
            if optimizer is not None:
                del optimizer

            # 2d. Advance clean `fp_rows` from `w_start` to `commit_end` BEFORE modifying committed layers!
            committed_extracted: dict[int, dict[str, dict]] = {}
            for l_idx in range(w_start, commit_end):
                l_ext: dict[str, dict] = {}
                for m_name, (lin, catq_p, _clean_w_cpu) in active_params[l_idx].items():
                    base_w = lin.parametrizations.weight.original
                    l_ext[m_name] = catq_p.extract_candidate(base_w, tern_opt)
                    parametrize.remove_parametrizations(lin, "weight", leave_parametrized=False)
                committed_extracted[l_idx] = l_ext

            # Now `[w_start, commit_end)` has exact clean pre-LoRA rotated base weights -> advance `fp_rows`!
            if commit_end > w_start and commit_end < num_layers:
                if fp_commit_rows is not None:
                    if coopt_bf16:
                        for l_idx in range(w_start, commit_end):
                            pref = f"{text_prefix}.layers.{l_idx}."
                            for fk, (p, _orig_cpu) in clean_bf16_params.items():
                                if fk.startswith(pref):
                                    p.requires_grad_(False)
                    fp_rows = fp_commit_rows
                    fp_commit_rows = None
                else:
                    committed_bf16_saved: list[tuple[nn.Parameter, torch.Tensor]] = []
                    if coopt_bf16:
                        for l_idx in range(w_start, commit_end):
                            pref = f"{text_prefix}.layers.{l_idx}."
                            for fk, (p, orig_cpu) in clean_bf16_params.items():
                                if fk.startswith(pref):
                                    p.requires_grad_(False)
                                    committed_bf16_saved.append((p, p.data.detach().clone()))
                                    p.data.copy_(orig_cpu.to(device=p.device, dtype=p.dtype))
                    try:
                        fp_rows = _run_layers_on_rows(fp_rows, w_start, commit_end)
                    finally:
                        for p, cur_val in committed_bf16_saved:
                            p.data.copy_(cur_val)
            elif coopt_bf16 and commit_end > w_start:
                for l_idx in range(w_start, commit_end):
                    pref = f"{text_prefix}.layers.{l_idx}."
                    for fk, (p, _orig_cpu) in clean_bf16_params.items():
                        if fk.startswith(pref):
                            p.requires_grad_(False)
            del fp_commit_rows

            # Finalize each committed layer sequentially (`l_idx` in `w_start .. commit_end - 1`)
            for l_idx in range(w_start, commit_end):
                l_groups = [g for g in groups if g["layer_idx"] == l_idx]
                l_ext = committed_extracted[l_idx]
                layer_bundle: dict[str, list[dict]] = {}

                if extra_opts:
                    # Accumulate stagewise Hessians on `quant_rows` just like `build_rco_bank`
                    attn_groups = [g for g in l_groups if g["stage"] == "attn"]
                    mlp_groups = [g for g in l_groups if g["stage"] == "mlp"]
                    eval_bsz = max(batch_size * 2, 8) if device.type == "cuda" else max(batch_size, 1)
                    sorted_i = sorted(range(n_seqs), key=lambda i: row_lens[i])

                    for _st_name, st_groups in [("attn", attn_groups), ("mlp", mlp_groups)]:
                        st_members = [m for g in st_groups for m in g["members"]]
                        hessians = {m: make_empty_hessian(model.get_submodule(m), device) for m in st_members}
                        nsamples = {m: torch.zeros(1, device=device, dtype=torch.int64) for m in st_members}
                        mask_holder: dict[str, torch.Tensor | int | None] = {"mask": None, "bsz": 1}
                        st_hooks = []
                        for m_name in st_members:
                            mod = model.get_submodule(m_name)

                            def _mk_hook(k: str, ref: nn.Linear, hm=hessians, nm=nsamples, mh=mask_holder):
                                def _hk(_mod, args):
                                    with torch.amp.autocast("cuda", enabled=False):
                                        vm = mh["mask"]
                                        if vm is None:
                                            accumulate_hessian(args[0], ref, hm[k], nm[k])
                                        else:
                                            xv = args[0][vm].to(device=hm[k].device, dtype=torch.float32)
                                            hm[k].addmm_(xv.T, xv, beta=1.0, alpha=2.0)
                                            nm[k].add_(int(mh["bsz"]))

                                return _hk

                            st_hooks.append(mod.register_forward_pre_hook(_mk_hook(m_name, mod)))

                        try:
                            with torch.no_grad():
                                for b0 in range(0, n_seqs, eval_bsz):
                                    b_idxs = sorted_i[b0 : b0 + eval_bsz]
                                    h_in, vm = _pack_rows(quant_rows, b_idxs)
                                    mask_holder["mask"] = vm
                                    mask_holder["bsz"] = len(b_idxs)
                                    pos_emb, text_pos = _get_pos(h_in.shape[1], h_in.shape[0], h_in)
                                    _ = text_model.layers[l_idx](
                                        h_in,
                                        position_embeddings=pos_emb,
                                        attention_mask=None,
                                        position_ids=text_pos,
                                        past_key_values=None,
                                        use_cache=False,
                                    )
                        finally:
                            for hk in st_hooks:
                                hk.remove()

                        for grp in st_groups:
                            g_costs = [0] * len(all_options)
                            for m_name in grp["members"]:
                                mod = model.get_submodule(m_name)
                                c_tern = l_ext[m_name]
                                m_opts = [c_tern]
                                g_costs[0] += int(c_tern["bytes"])
                                h_rot = hessians.pop(m_name)
                                n_smp = nsamples.pop(m_name)
                                for k_opt, ex_opt in enumerate(extra_opts, start=1):
                                    c_ex = quantize_candidate(
                                        mod.weight.data,
                                        h_rot,
                                        n_smp,
                                        ex_opt,
                                        dampening_frac=dampening_frac,
                                    )
                                    m_opts.append(c_ex)
                                    g_costs[k_opt] += int(c_ex["bytes"])
                                del h_rot, n_smp
                                layer_bundle[m_name] = m_opts
                                matrix_summaries[m_name] = [
                                    {
                                        "option": all_options[idx].name,
                                        "num_bits": all_options[idx].num_bits,
                                        "group_size": all_options[idx].group_size,
                                        "code_offset": float(all_options[idx].code_offset),
                                        "ternary": bool(all_options[idx].ternary),
                                        "zero_density": float(m_opts[idx].get("zero_density", 0.0)),
                                        "bytes": int(m_opts[idx]["bytes"]),
                                        "hessian_loss": float(m_opts[idx]["hessian_loss"]),
                                        "gptq_loss": float(m_opts[idx]["gptq_loss"]),
                                        "weight_mse": float(m_opts[idx]["weight_mse"]),
                                        "rel_mse": float(m_opts[idx]["rel_mse"]),
                                    }
                                    for idx in range(len(all_options))
                                ]
                                # Install CAT-Q ternary weight on `mod` so MLP stage / next layer sees real ternary output
                                mod.weight.data.copy_(
                                    decode_candidate(
                                        c_tern["codes"].to(device),
                                        c_tern["scales"].to(device),
                                        tern_opt.group_size,
                                        dtype=mod.weight.dtype,
                                    )
                                )
                            group_costs[grp["group_idx"]] = tuple(g_costs)
                else:
                    for grp in l_groups:
                        g_cost = 0
                        for m_name in grp["members"]:
                            mod = model.get_submodule(m_name)
                            c_tern = l_ext[m_name]
                            layer_bundle[m_name] = [c_tern]
                            g_cost += int(c_tern["bytes"])
                            matrix_summaries[m_name] = [
                                {
                                    "option": tern_opt.name,
                                    "num_bits": tern_opt.num_bits,
                                    "group_size": tern_opt.group_size,
                                    "code_offset": 0.0,
                                    "ternary": True,
                                    "zero_density": float(c_tern["zero_density"]),
                                    "bytes": int(c_tern["bytes"]),
                                    "hessian_loss": float(c_tern["hessian_loss"]),
                                    "gptq_loss": 0.0,
                                    "weight_mse": float(c_tern["weight_mse"]),
                                    "rel_mse": float(c_tern["rel_mse"]),
                                }
                            ]
                            mod.weight.data.copy_(
                                decode_candidate(
                                    c_tern["codes"].to(device),
                                    c_tern["scales"].to(device),
                                    tern_opt.group_size,
                                    dtype=mod.weight.dtype,
                                )
                            )
                        group_costs[grp["group_idx"]] = (g_cost,)

                # Advance `quant_rows` through finalized layer `l_idx`
                if l_idx + 1 < num_layers:
                    quant_rows = _run_layers_on_rows(quant_rows, l_idx, l_idx + 1)

                torch.save(layer_bundle, layers_dir / f"layer_{l_idx:03d}.pt")
                del active_params[l_idx]

            if device.type == "cuda":
                torch.cuda.empty_cache()

            if committed_extracted:
                avg_z = sum(
                    c["zero_density"] for l_ext in committed_extracted.values() for c in l_ext.values()
                ) / max(sum(len(l_ext) for l_ext in committed_extracted.values()), 1)
                committed_str = f"{w_start}..{commit_end - 1}"
            else:
                z_vals: list[float] = []
                with torch.no_grad():
                    for l_idx in range(w_start, w_end):
                        for lin, catq_p, _cw in active_params[l_idx].values():
                            bw = lin.parametrizations.weight.original
                            grouped, mu, alpha, thd = catq_p._effective_factors(bw)
                            wh = (grouped - mu) / alpha.clamp(min=1e-7)
                            tc = torch.clamp(torch.round(wh / (2.0 * thd).clamp(min=1e-6)), -1.0, 1.0)
                            z_vals.append(float((tc == 0).float().mean().item()))
                avg_z = sum(z_vals) / max(len(z_vals), 1)
                committed_str = "none"

            wlog = {
                "window": win_idx,
                "layers": f"{w_start}..{w_end - 1}",
                "committed": committed_str,
                "first_loss": round(first_loss or 0.0, 6),
                "last_loss": round(last_loss, 6),
                "mean_zero_density": round(avg_z, 4),
                "elapsed_s": round(time.time() - wt0, 2),
            }
            window_logs.append(wlog)
            log_event(
                "CATQ_WINDOW_DONE",
                window=win_idx,
                total_windows=len(windows),
                layers=wlog["layers"],
                committed=committed_str,
                first_loss=wlog["first_loss"],
                last_loss=wlog["last_loss"],
                mean_zero_density=wlog["mean_zero_density"],
                elapsed_s=wlog["elapsed_s"],
            )
    finally:
        for l_map in list(active_params.values()):
            for lin, _catq_p, _cw in l_map.values():
                if parametrize.is_parametrized(lin, "weight"):
                    parametrize.remove_parametrizations(lin, "weight", leave_parametrized=False)
        for hk in had_hooks:
            hk.remove()
        if coopt_bf16 and clean_bf16_params:
            bf16_overrides_out = {
                fk: p.data.detach().cpu().clone() for fk, (p, _orig) in clean_bf16_params.items()
            }
            torch.save(bf16_overrides_out, bank_dir / "catq_bf16_overrides.pt")
            for p, _orig in clean_bf16_params.values():
                p.requires_grad_(False)

    manifest = {
        "schema_version": 1,
        "algo": "catq",
        "catq_config": {
            "window_size": window_size,
            "stride": stride,
            "fill_window_size": fill_window_size,
            "epochs": epochs,
            "batch_size": batch_size,
            "grad_accum_steps": grad_accum_steps,
            "lora_rank": lora_rank,
            "lm_lr": lm_lr,
            "lora_lr": lora_lr,
            "overlap_lr_mult": overlap_lr_mult,
            "init_scale_mode": init_scale_mode,
            "init_round_thd": init_round_thd,
            "s0": s0,
            "ste_sharpness": ste_sharpness,
            "gamma": gamma,
            "phi_x_n": phi_x_n,
            "loss_function": loss_function,
            "huber_loss_max": huber_loss_max,
            "commit_loss_weight": commit_loss_weight,
        },
        "window_logs": window_logs,
        "options": [
            {
                "name": o.name,
                "num_bits": o.num_bits,
                "group_size": o.group_size,
                "code_offset": float(o.code_offset),
                "ternary": bool(o.ternary),
                "mse_scale": o.mse_scale,
                "actorder": o.actorder,
                "bpw": o.bpw,
            }
            for o in all_options
        ],
        "hadamard_block_size": hadamard_block_size,
        "dampening_frac": dampening_frac,
        "propagate_option_idx": 0,
        "calib_rows": n_seqs,
        "calib_tokens": total_tokens,
        "num_layers": num_layers,
        "groups": groups,
        "costs": [list(c) for c in group_costs],
        "all_low_bytes": sum(min(c) for c in group_costs),
        "all_high_bytes": sum(max(c) for c in group_costs),
        "matrices": matrix_summaries,
        "elapsed_s": round(time.time() - t0, 2),
    }
    (bank_dir / "manifest.json").write_text(json.dumps(manifest, indent=2) + "\n")
    return manifest
