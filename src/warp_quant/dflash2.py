"""W4A16-HGPTQ (g64-h64 + W8_g64 fc) quantization and fidelity probing for DFlash2 draft models."""

from __future__ import annotations

import argparse
import json
import math
import shutil
from pathlib import Path
from typing import Any

import torch
import torch.nn as nn
import torch.nn.functional as F
from safetensors.torch import load_file, save_file

from warp_quant.cachepath import resolve_snapshot
from warp_quant.hadamard_gptq import (
    _assert_packed_alignment,
    _from_pretrained_kwargs,
    _gptq_pack_tensor,
    _hadamard_rotate_weight,
    load_quant_model_with_transforms,
)
from warp_quant.lablog import log_event, run_done
from warp_quant.models import model_class, resolve

DFLASH2_W4_TARGET_RE = (
    r"re:(?:^|.*\.)layers\.\d+\."
    r"(?:self_attn\.(?:q_proj|k_proj|v_proj|o_proj)"
    r"|mlp\.(?:gate_proj|up_proj|down_proj)"
    r"|(?:attention_conv|mlp_conv)\.kernel_projection)$"
)
DFLASH2_FC_TARGET_RE = r"re:(?:^|.*\.)fc$"


def _rmsnorm(x: torch.Tensor, weight: torch.Tensor, eps: float = 1e-6) -> torch.Tensor:
    xf = x.float()
    y = xf * torch.rsqrt(xf.pow(2).mean(-1, keepdim=True) + eps)
    return (y * weight.float()).to(x.dtype)


def _rotate_half(x: torch.Tensor) -> torch.Tensor:
    h = x.shape[-1] // 2
    return torch.cat((-x[..., h:], x[..., :h]), dim=-1)


def _apply_rope(x: torch.Tensor, cos: torch.Tensor, sin: torch.Tensor) -> torch.Tensor:
    # x: (B, H, T, D), cos/sin: (1, 1, T, D)
    return (x * cos) + (_rotate_half(x) * sin)


def _build_rope_cache(
    seq_len: int,
    head_dim: int,
    theta: float,
    device: torch.device,
    dtype: torch.dtype,
) -> tuple[torch.Tensor, torch.Tensor]:
    inv_freq = 1.0 / (theta ** (torch.arange(0, head_dim, 2, device=device, dtype=torch.float32) / head_dim))
    pos = torch.arange(seq_len, device=device, dtype=torch.float32)
    freqs = torch.outer(pos, inv_freq)
    emb = torch.cat((freqs, freqs), dim=-1)
    cos = emb.cos().to(dtype=dtype)[None, None, :, :]
    sin = emb.sin().to(dtype=dtype)[None, None, :, :]
    return cos, sin


class DFlashGroupedConv(nn.Module):
    """Grouped dynamic causal depthwise convolution within each DFlash2 proposal block."""

    def __init__(self, hidden_size: int, block_size: int, taps: int, group_size: int) -> None:
        super().__init__()
        self.hidden_size = int(hidden_size)
        self.block_size = int(block_size)
        self.taps = int(taps)
        self.group_size = int(group_size)
        self.num_groups = self.hidden_size // self.group_size
        base = torch.zeros(2, self.taps, self.hidden_size)
        base[:, 0] = 1.0
        self.base_kernel = nn.Parameter(base)
        self.kernel_projection = nn.Linear(self.hidden_size, 2 * self.taps * self.num_groups, bias=False)

    def _convolve(self, hidden_states: torch.Tensor, delta: torch.Tensor, *, side: int) -> torch.Tensor:
        bsz, seq_len, hdim = hidden_states.shape
        if seq_len % self.block_size != 0:
            raise ValueError(f"seq_len={seq_len} must be divisible by block_size={self.block_size}")
        n_blocks = seq_len // self.block_size
        x = hidden_states.view(bsz, n_blocks, self.block_size, self.num_groups, self.group_size)
        d = delta.view(bsz, n_blocks, self.block_size, self.taps, self.num_groups)
        base = self.base_kernel[side].view(1, 1, 1, self.taps, self.num_groups, self.group_size)
        coeffs = (base.float() + d.float().unsqueeze(-1)).to(hidden_states.dtype)

        out = torch.zeros_like(x)
        for tap in range(self.taps):
            if tap == 0:
                shifted = x
            else:
                pad = torch.zeros(
                    bsz, n_blocks, tap, self.num_groups, self.group_size, device=x.device, dtype=x.dtype
                )
                shifted = torch.cat((pad, x[:, :, :-tap]), dim=2)
            out = out + coeffs[:, :, :, tap] * shifted
        return out.reshape(bsz, seq_len, hdim)

    def prepare(self, hidden_states: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        coeff = self.kernel_projection(hidden_states).view(
            *hidden_states.shape[:-1], 2, self.taps, self.num_groups
        )
        return self._convolve(hidden_states, coeff[..., 0, :, :], side=0), coeff[..., 1, :, :]

    def finish(self, hidden_states: torch.Tensor, delta: torch.Tensor) -> torch.Tensor:
        return self._convolve(hidden_states, delta, side=1)


class DFlash2Attention(nn.Module):
    def __init__(self, cfg: dict[str, Any]) -> None:
        super().__init__()
        self.hidden_size = int(cfg["hidden_size"])
        self.num_heads = int(cfg["num_attention_heads"])
        self.num_kv_heads = int(cfg["num_key_value_heads"])
        self.head_dim = int(cfg["head_dim"])
        self.rms_eps = float(cfg.get("rms_norm_eps", 1e-6))
        self.q_proj = nn.Linear(self.hidden_size, self.num_heads * self.head_dim, bias=False)
        self.k_proj = nn.Linear(self.hidden_size, self.num_kv_heads * self.head_dim, bias=False)
        self.v_proj = nn.Linear(self.hidden_size, self.num_kv_heads * self.head_dim, bias=False)
        self.o_proj = nn.Linear(self.num_heads * self.head_dim, self.hidden_size, bias=False)
        self.q_norm = nn.Parameter(torch.ones(self.head_dim))
        self.k_norm = nn.Parameter(torch.ones(self.head_dim))

    def forward(
        self,
        hidden_states: torch.Tensor,
        target_hidden: torch.Tensor,
        cos: torch.Tensor,
        sin: torch.Tensor,
    ) -> torch.Tensor:
        bsz, b_len, _ = hidden_states.shape
        ctx_len = target_hidden.shape[1]
        kv_in = torch.cat((target_hidden, hidden_states), dim=1)
        tot_len = ctx_len + b_len

        q = self.q_proj(hidden_states).view(bsz, b_len, self.num_heads, self.head_dim)
        k = self.k_proj(kv_in).view(bsz, tot_len, self.num_kv_heads, self.head_dim)
        v = self.v_proj(kv_in).view(bsz, tot_len, self.num_kv_heads, self.head_dim)

        q = _rmsnorm(q, self.q_norm, self.rms_eps).transpose(1, 2)
        k = _rmsnorm(k, self.k_norm, self.rms_eps).transpose(1, 2)
        v = v.transpose(1, 2)

        q = _apply_rope(q, cos[:, :, ctx_len:tot_len, :], sin[:, :, ctx_len:tot_len, :])
        k = _apply_rope(k, cos[:, :, :tot_len, :], sin[:, :, :tot_len, :])

        n_rep = self.num_heads // self.num_kv_heads
        if n_rep > 1:
            k = k.repeat_interleave(n_rep, dim=1)
            v = v.repeat_interleave(n_rep, dim=1)

        out = F.scaled_dot_product_attention(q, k, v, is_causal=False)
        out = out.transpose(1, 2).contiguous().view(bsz, b_len, self.num_heads * self.head_dim)
        return self.o_proj(out)


class DFlash2MLP(nn.Module):
    def __init__(self, hidden_size: int, intermediate_size: int) -> None:
        super().__init__()
        self.gate_proj = nn.Linear(hidden_size, intermediate_size, bias=False)
        self.up_proj = nn.Linear(hidden_size, intermediate_size, bias=False)
        self.down_proj = nn.Linear(intermediate_size, hidden_size, bias=False)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.down_proj(F.silu(self.gate_proj(x)) * self.up_proj(x))


class DFlash2DecoderLayer(nn.Module):
    def __init__(self, cfg: dict[str, Any]) -> None:
        super().__init__()
        h = int(cfg["hidden_size"])
        inter = int(cfg["intermediate_size"])
        dcfg = cfg["dflash_config"]
        self.rms_eps = float(cfg.get("rms_norm_eps", 1e-6))
        self.input_layernorm = nn.Parameter(torch.ones(h))
        self.post_attention_layernorm = nn.Parameter(torch.ones(h))
        self.self_attn = DFlash2Attention(cfg)
        self.mlp = DFlash2MLP(h, inter)
        self.has_conv = "conv_kernel_size" in dcfg
        if self.has_conv:
            self.attention_conv = DFlashGroupedConv(
                h, int(dcfg["block_size"]), int(dcfg["conv_kernel_size"]), int(dcfg["conv_group_size"])
            )
            self.mlp_conv = DFlashGroupedConv(
                h, int(dcfg["block_size"]), int(dcfg["conv_kernel_size"]), int(dcfg["conv_group_size"])
            )

    def forward(
        self,
        hidden_states: torch.Tensor,
        target_hidden: torch.Tensor,
        cos: torch.Tensor,
        sin: torch.Tensor,
    ) -> torch.Tensor:
        residual = hidden_states
        h = _rmsnorm(hidden_states, self.input_layernorm, self.rms_eps)
        if self.has_conv:
            h, attn_delta = self.attention_conv.prepare(h)
        h = self.self_attn(h, target_hidden, cos, sin)
        if self.has_conv:
            h = self.attention_conv.finish(h, attn_delta)
        hidden_states = residual + h

        residual = hidden_states
        h = _rmsnorm(hidden_states, self.post_attention_layernorm, self.rms_eps)
        if self.has_conv:
            h, mlp_delta = self.mlp_conv.prepare(h)
        h = self.mlp(h)
        if self.has_conv:
            h = self.mlp_conv.finish(h, mlp_delta)
        return residual + h


class DFlash2DraftModel(nn.Module):
    """Standalone PyTorch implementation of DFlash / DFlash2 draft models for GPTQ calibration and probing."""

    def __init__(self, cfg: dict[str, Any]) -> None:
        super().__init__()
        self.cfg = cfg
        h = int(cfg["hidden_size"])
        self.rms_eps = float(cfg.get("rms_norm_eps", 1e-6))
        self.rope_theta = float(
            cfg.get("rope_parameters", {}).get("rope_theta", cfg.get("rope_theta", 10_000_000.0))
        )
        self.head_dim = int(cfg["head_dim"])
        self.block_size = int(cfg["dflash_config"]["block_size"])
        self.mask_token_id = int(cfg["dflash_config"]["mask_token_id"])
        sources = cfg.get("target_feature_sources") or cfg["dflash_config"]["target_layer_ids"]
        self.target_feature_sources = list(sources)
        self.fc = nn.Linear(len(self.target_feature_sources) * h, h, bias=False)
        self.hidden_norm = nn.Parameter(torch.ones(h))
        self.layers = nn.ModuleList([DFlash2DecoderLayer(cfg) for _ in range(int(cfg["num_hidden_layers"]))])
        self.norm = nn.Parameter(torch.ones(h))

    def load_safetensors(self, weights_path: Path, device: str | torch.device = "cpu") -> None:
        raw = load_file(str(weights_path), device="cpu")
        sd: dict[str, torch.Tensor] = {}
        for k, v in raw.items():
            if k.startswith("candidate_selector."):
                continue
            # Parameter names in our wrapper match checkpoint keys except RMSNorm weights
            mapped = k
            for suffix in (
                "hidden_norm.weight",
                "norm.weight",
                "input_layernorm.weight",
                "post_attention_layernorm.weight",
                "q_norm.weight",
                "k_norm.weight",
            ):
                if mapped.endswith(suffix):
                    mapped = mapped.removesuffix(".weight")
                    break
            sd[mapped] = v
        missing, unexpected = self.load_state_dict(sd, strict=True)
        if missing or unexpected:
            raise RuntimeError(f"DFlash2 state_dict mismatch: missing={missing}, unexpected={unexpected}")
        self.to(device=device, dtype=torch.bfloat16)

    def forward(self, target_hidden: torch.Tensor, noise_embedding: torch.Tensor) -> torch.Tensor:
        th = _rmsnorm(self.fc(target_hidden), self.hidden_norm, self.rms_eps)
        tot_len = th.shape[1] + noise_embedding.shape[1]
        cos, sin = _build_rope_cache(
            tot_len, self.head_dim, self.rope_theta, noise_embedding.device, noise_embedding.dtype
        )
        h = noise_embedding
        for layer in self.layers:
            h = layer(h, th, cos, sin)
        return _rmsnorm(h, self.norm, self.rms_eps)


def _load_target_processor(target_dir: Path, model_type: str):
    """Load the target processor, honouring Qwen4's pinned Python chat encoder."""
    from transformers import AutoProcessor

    from warp_quant.data import _has_native_qwen4_encoder

    fp_kw = _from_pretrained_kwargs(target_dir)
    if model_type in ("qwen4_moe", "qwen4_exp"):
        fp_kw = {**fp_kw, "trust_remote_code": True}
    processor = AutoProcessor.from_pretrained(str(target_dir), **fp_kw)
    if model_type == "qwen4_moe" and not _has_native_qwen4_encoder(processor):
        raise ValueError("Qwen4 target did not load its pinned native tokenizer")
    return processor


def _stream_target_features(
    target_dir: Path,
    ctx_ids_list: list[torch.Tensor],
    sources: list[int],
    device: torch.device,
) -> tuple[list[torch.Tensor], torch.Tensor, nn.Linear]:
    """Capture DFlash2 target features by streaming the target layer-by-layer.

    Qwen4-family targets store the PLE bank as `Custom-LUT4` (`weight_packed`/`weight_lut`),
    which the generic compressed-tensors loader cannot materialize, and a full BF16
    decompression of a 35B-A3B target does not fit alongside calibration. The streaming
    walk holds one decoder layer at a time and gathers only the PLE rows it needs.

    Returns per-sequence concatenated features (CPU), the target token embedding, and
    the (dequantized) target `lm_head`.

    Host RAM scales with `num_samples * max_seq_length * len(sources) * hidden_size * 2`
    bytes (~2.7 GiB at 128 x 1024 x 5 x 2048); lower `--num-samples` or `--max-seq-length`
    if that does not fit.
    """
    from transformers import AutoConfig

    from warp_quant.streaming_moe import (
        _load_shard_map,
        _load_top_level_module_tensors,
        _stream_forward_qwen4_exp_states,
    )

    cfg = AutoConfig.from_pretrained(str(target_dir), trust_remote_code=True)
    text_cfg = getattr(cfg, "text_config", cfg)
    if not ctx_ids_list:
        raise ValueError(
            "no target sequences survived length filtering; "
            "check the calibration/probe file and --max-seq-length"
        )
    aux: dict[int, list[torch.Tensor]] = {}
    _final, _pre_mixer, lm_head = _stream_forward_qwen4_exp_states(
        Path(target_dir),
        text_cfg,
        ctx_ids_list,
        device,
        aux_layer_ids=list(sources),
        aux_out=aux,
    )
    missing = [s for s in sources if s not in aux]
    if missing:
        raise RuntimeError(f"streaming capture missed target layers {missing}")
    feats = [torch.cat([aux[s][i] for s in sources], dim=-1) for i in range(len(ctx_ids_list))]
    shard_map, _ = _load_shard_map(Path(target_dir))
    embed_raw = _load_top_level_module_tensors(
        Path(target_dir), shard_map, "model.language_model.embed_tokens."
    )
    embed_w = embed_raw["model.language_model.embed_tokens.weight"].to(device=device, dtype=torch.bfloat16)
    del embed_raw
    return feats, embed_w, lm_head


def _target_hc_geometry(target_dir: Path) -> tuple[int, int | None]:
    """Return `(hc_count, hidden_size)` of a target's text stack (1, None when not hyper-connected)."""
    t_cfg = json.loads((Path(target_dir) / "config.json").read_text())
    text_cfg = t_cfg.get("text_config") or t_cfg
    hc = int(text_cfg.get("hc_count", 1) or 1)
    return hc, int(text_cfg["hidden_size"]) if hc > 1 else None


def extract_target_features(
    hidden_states: tuple[torch.Tensor, ...],
    sources: list[int | str],
    *,
    hc_count: int = 1,
    hidden_size: int | None = None,
) -> torch.Tensor:
    """Concatenate target virtual-layer hidden states per `target_feature_sources`.

    Hyper-connected targets (`Qwen4Exp` / `Qwen4Moe`) carry `hc_count` residual streams
    per position, laid out HC-outer / HS-inner. DFlash2 drafters are trained on the
    *stream mean* of each completed zero-based block output, so reduce
    `[..., hc_count * hidden_size] -> [..., hidden_size]` before concatenating.
    `final_postnorm` is already stream-combined by the mixer and is never reduced.
    """
    parts: list[torch.Tensor] = []
    for src in sources:
        if src == "final_postnorm":
            parts.append(hidden_states[-1])
            continue
        # hidden_states[0] is embed_tokens; hidden_states[idx + 1] is output of virtual layer idx
        h = hidden_states[int(src) + 1]
        if hc_count > 1:
            if hidden_size is None:
                raise ValueError("hidden_size is required to reduce hyper-connection streams")
            if h.shape[-1] != hc_count * hidden_size:
                raise ValueError(
                    f"target layer {src} hidden dim {h.shape[-1]} != hc_count*hidden_size "
                    f"({hc_count}*{hidden_size}={hc_count * hidden_size})"
                )
            # Mean in FP32 (the streams are accumulated at high precision), then round back.
            h = h.unflatten(-1, (hc_count, hidden_size)).float().mean(dim=-2).to(h.dtype)
        parts.append(h)
    return torch.cat(parts, dim=-1)


def _dequantize_packed_w(
    wp: torch.Tensor, ws: torch.Tensor, shape: list[int], hadamard_block_size: int = 0
) -> torch.Tensor:
    n, k = int(shape[0]), int(shape[1])
    bits = (wp.shape[1] * 32) // k
    mask = (1 << bits) - 1
    zp = 1 << (bits - 1)
    shifts = torch.arange(0, 32, bits, device=wp.device, dtype=torch.int32)
    q = (((wp.unsqueeze(-1) >> shifts) & mask).reshape(n, k) - zp).float()
    g = k // ws.shape[1]
    w = (q.view(n, -1, g) * ws.float().unsqueeze(-1)).reshape(n, k)
    if hadamard_block_size > 0:
        # Inverse of right-multiply by H_b is right-multiply by H_b (orthogonal symmetric)
        w = _hadamard_rotate_weight(w, hadamard_block_size)
    return w.to(torch.bfloat16)


def quantize_dflash2(
    *,
    draft_dir: Path,
    target_dir: Path,
    output_dir: Path,
    calib_path: Path,
    num_samples: int = 128,
    max_seq_length: int = 1024,
    group_size: int = 64,
    hadamard_block_size: int = 64,
    dampening_frac: float = 0.01,
    quantize_fc_w8: bool = True,
    device: str = "cuda:0",
) -> dict[str, Any]:
    """Quantize a DFlash2 draft checkpoint using real target hidden states."""
    from compressed_tensors.quantization import QuantizationArgs, QuantizationScheme
    from llmcompressor.modifiers.gptq.helpers import accumulate_hessian, make_empty_hessian

    from warp_quant.data import get_calibration_dataset

    if output_dir.exists():
        raise ValueError(f"output_dir already exists: {output_dir}")
    # Created only once calibration succeeds, so a failed run leaves no dir blocking a retry.

    cfg = json.loads((draft_dir / "config.json").read_text())
    draft = DFlash2DraftModel(cfg)
    draft.load_safetensors(draft_dir / "model.safetensors", device=device)
    draft.eval()

    # Load target model (quantized or BF16) to generate authentic calibration hidden states
    t_cfg = json.loads((target_dir / "config.json").read_text())
    processor = _load_target_processor(target_dir, t_cfg.get("model_type", ""))
    stream_target = t_cfg.get("model_type") in ("qwen4_moe", "qwen4_exp")
    target = None
    if not stream_target:
        if t_cfg.get("quantization_config"):
            target = load_quant_model_with_transforms(target_dir, device=device)
        else:
            target = model_class(str(target_dir)).from_pretrained(
                str(target_dir),
                dtype=torch.bfloat16,
                device_map={"": device},
                **_from_pretrained_kwargs(target_dir),
            )
        target.eval()

    # Collect calibration token sequences via canonical warp_quant.data loader
    ds = get_calibration_dataset(
        processor, str(calib_path), num_samples=num_samples, max_seq_length=max_seq_length
    )
    mask_id = draft.mask_token_id
    block_size = draft.block_size
    target_hc_count, target_hidden_size = _target_hc_geometry(target_dir)

    ctx_rows: list[torch.Tensor] = []
    for row in ds:
        ids = torch.tensor(row["input_ids"], dtype=torch.long)
        if ids.ndim == 1:
            ids = ids.unsqueeze(0)
        if ids.shape[1] < block_size + 4:
            continue
        ctx_rows.append(ids[:, :-block_size])

    dev = torch.device(device)
    stream_feats: list[torch.Tensor] | None = None
    embed_w: torch.Tensor | None = None
    if stream_target:
        srcs = draft.target_feature_sources
        if any(not isinstance(s, int) for s in srcs):
            raise ValueError(f"streaming target capture requires integer layer sources, got {srcs}")
        log_event("DFLASH2_TARGET_STREAM_START", target=str(target_dir), sequences=len(ctx_rows))
        stream_feats, embed_w = _stream_target_features(target_dir, ctx_rows, list(srcs), dev)[:2]
        embed_layer = None
    else:
        embed_layer = target.model.language_model.embed_tokens

    # Identify all target Linear modules in DFlash2
    w4_mods: dict[str, nn.Linear] = {}
    for name, mod in draft.named_modules():
        if isinstance(mod, nn.Linear) and name.startswith("layers."):
            w4_mods[name] = mod

    fc_mod = draft.fc if quantize_fc_w8 else None
    all_mods: dict[str, tuple[nn.Linear, int]] = {
        name: (mod, hadamard_block_size) for name, mod in w4_mods.items()
    }
    if fc_mod is not None:
        all_mods["fc"] = (fc_mod, 0)

    hessians: dict[str, torch.Tensor] = {}
    num_tokens: dict[str, torch.Tensor] = {}
    hooks = []
    for name, (mod, had_b) in all_mods.items():
        hessians[name] = make_empty_hessian(mod, device)
        num_tokens[name] = torch.zeros(1, device=device, dtype=torch.int64)

        def _make_hook(m_name: str, m_ref: nn.Linear, hb: int):
            def _pre(_mod: nn.Module, inputs: tuple[torch.Tensor, ...]):
                with torch.amp.autocast("cuda", enabled=False):
                    x = inputs[0]
                    if hb > 0:
                        x = _hadamard_rotate_weight(x.reshape(-1, x.shape[-1]), hb).view_as(x)
                    accumulate_hessian(x, m_ref, hessians[m_name], num_tokens[m_name])
                return None

            return _pre

        hooks.append(mod.register_forward_pre_hook(_make_hook(name, mod, had_b)))

    log_event(
        "DFLASH2_CALIB_START",
        samples=len(ctx_rows),
        w4_modules=len(w4_mods),
        fc_w8=quantize_fc_w8,
        streamed_target=stream_target,
    )
    used_samples = 0
    try:
        with torch.no_grad():
            for i, ctx_ids_cpu in enumerate(ctx_rows):
                ctx_ids = ctx_ids_cpu.to(dev)
                anchor_id = ctx_ids[:, -1:]
                if stream_feats is not None:
                    th = stream_feats[i].to(dev)
                else:
                    out = target.model.language_model(
                        input_ids=ctx_ids, use_cache=False, output_hidden_states=True
                    )
                    th = extract_target_features(
                        out.hidden_states,
                        draft.target_feature_sources,
                        hc_count=target_hc_count,
                        hidden_size=target_hidden_size,
                    )
                noise_ids = torch.full((1, block_size), mask_id, device=dev, dtype=torch.long)
                noise_ids[:, 0] = anchor_id[:, 0]
                noise_emb = F.embedding(noise_ids, embed_w) if embed_w is not None else embed_layer(noise_ids)
                _ = draft(th, noise_emb)
                used_samples += 1
    finally:
        for h in hooks:
            h.remove()

    if used_samples == 0 or any(int(t.item()) == 0 for t in num_tokens.values()):
        raise RuntimeError(
            f"DFlash2 calibration collected zero tokens (used_samples={used_samples}); check {calib_path}"
        )

    # Release target from VRAM before GPTQ packing
    del target, stream_feats, embed_w
    torch.cuda.empty_cache()

    raw_weights = load_file(str(draft_dir / "model.safetensors"), device="cpu")
    out_tensors: dict[str, torch.Tensor] = {}
    packed_count = 0

    for k, v in raw_weights.items():
        if k.endswith(".weight"):
            prefix = k.removesuffix(".weight")
            if prefix in w4_mods:
                w_rot = (
                    _hadamard_rotate_weight(v.to(device=device, dtype=torch.float32), hadamard_block_size)
                    if hadamard_block_size > 0
                    else v.to(device=device, dtype=torch.float32)
                )
                packed = _gptq_pack_tensor(
                    w_rot.to(torch.bfloat16),
                    hessians.pop(prefix),
                    num_tokens.pop(prefix),
                    num_bits=4,
                    strategy="group",
                    group_size=group_size,
                    actorder="static",
                    dampening_frac=dampening_frac,
                )
                for sk, sv in packed.items():
                    out_tensors[f"{prefix}.{sk}"] = sv.cpu()
                packed_count += 1
                continue
            if prefix == "fc" and quantize_fc_w8:
                packed = _gptq_pack_tensor(
                    v.to(device=device, dtype=torch.bfloat16),
                    hessians.pop("fc"),
                    num_tokens.pop("fc"),
                    num_bits=8,
                    strategy="group",
                    group_size=group_size,
                    actorder=None,
                    dampening_frac=dampening_frac,
                )
                for sk, sv in packed.items():
                    out_tensors[f"fc.{sk}"] = sv.cpu()
                packed_count += 1
                continue
        out_tensors[k] = v

    output_dir.mkdir(parents=True, exist_ok=False)
    save_file(out_tensors, str(output_dir / "model.safetensors"))

    # Stamp compressed-tensors quantization_config into config.json
    w4_scheme = QuantizationScheme(
        targets=[DFLASH2_W4_TARGET_RE],
        format="pack-quantized",
        weights=QuantizationArgs(
            num_bits=4,
            type="int",
            symmetric=True,
            strategy="group",
            group_size=group_size,
            actorder="static",
        ),
    )
    config_groups: dict[str, Any] = {"group_0": w4_scheme.model_dump(mode="json")}
    if quantize_fc_w8:
        w8_scheme = QuantizationScheme(
            targets=[DFLASH2_FC_TARGET_RE],
            format="pack-quantized",
            weights=QuantizationArgs(
                num_bits=8,
                type="int",
                symmetric=True,
                strategy="group",
                group_size=group_size,
                actorder=None,
            ),
        )
        config_groups["w8_fc"] = w8_scheme.model_dump(mode="json")

    transform_config: dict[str, Any] = {}
    if hadamard_block_size > 0:
        transform_config = {
            "config_groups": {
                "v": {
                    "type": "hadamard",
                    "head_dim": hadamard_block_size,
                    "precision": "bfloat16",
                    "randomize": False,
                    "requires_grad": False,
                    "apply": [
                        {
                            "targets": [DFLASH2_W4_TARGET_RE],
                            "ignore": [],
                            "location": "input",
                            "inverse": False,
                        }
                    ],
                }
            }
        }

    cfg["quantization_config"] = {
        "config_groups": config_groups,
        "format": "pack-quantized",
        "quant_method": "compressed-tensors",
        "quantization_status": "compressed",
        "ignore": [
            "re:(?:^|.*\\.)candidate_selector\\..*$",
            *([] if quantize_fc_w8 else [DFLASH2_FC_TARGET_RE]),
        ],
        "transform_config": transform_config,
    }
    (output_dir / "config.json").write_text(json.dumps(cfg, indent=2) + "\n")
    for fname in ("LICENSE",):
        if (draft_dir / fname).is_file():
            shutil.copy2(draft_dir / fname, output_dir / fname)

    _assert_packed_alignment(output_dir)
    total_bytes = sum(t.numel() * t.element_size() for t in out_tensors.values())
    receipt = {
        "draft_src": str(draft_dir),
        "target_src": str(target_dir),
        "output_dir": str(output_dir),
        "packed_modules": packed_count,
        "w4_modules": len(w4_mods),
        "fc_w8": quantize_fc_w8,
        "group_size": group_size,
        "hadamard_block_size": hadamard_block_size,
        "total_bytes": total_bytes,
        "total_gib": round(total_bytes / (1024**3), 4),
    }
    (output_dir / "warp_quant_receipt.json").write_text(json.dumps(receipt, indent=2) + "\n")
    log_event("DFLASH2_QUANT_DONE", **receipt)
    return receipt


@torch.no_grad()
def probe_dflash2(
    *,
    bf16_draft_dir: Path,
    quant_draft_dir: Path,
    target_dir: Path,
    probe_path: Path,
    limit: int = 32,
    max_seq_length: int = 1024,
    device: str = "cuda:0",
) -> dict[str, float]:
    """Compare BF16 vs quantized DFlash2 draft outputs on real target hidden states."""
    from warp_quant.data import load_batches

    cfg = json.loads((bf16_draft_dir / "config.json").read_text())
    q_cfg = json.loads((quant_draft_dir / "config.json").read_text())
    had_b = int(
        q_cfg.get("quantization_config", {})
        .get("transform_config", {})
        .get("config_groups", {})
        .get("v", {})
        .get("head_dim", 0)
    )

    bf16_draft = DFlash2DraftModel(cfg)
    bf16_draft.load_safetensors(bf16_draft_dir / "model.safetensors", device=device)
    bf16_draft.eval()

    # Load quantized draft by dequantizing packed weights back into DFlash2DraftModel
    q_draft = DFlash2DraftModel(cfg)
    q_raw = load_file(str(quant_draft_dir / "model.safetensors"), device="cpu")
    deq_sd: dict[str, torch.Tensor] = {}
    packed_bases = {k.removesuffix(".weight_packed") for k in q_raw if k.endswith(".weight_packed")}
    for base in sorted(packed_bases):
        hb = had_b if base.startswith("layers.") else 0
        deq_sd[f"{base}.weight"] = _dequantize_packed_w(
            q_raw[f"{base}.weight_packed"],
            q_raw[f"{base}.weight_scale"],
            q_raw[f"{base}.weight_shape"].tolist(),
            hadamard_block_size=hb,
        )
    for k, v in q_raw.items():
        if k.startswith("candidate_selector.") or k.endswith(
            (".weight_packed", ".weight_scale", ".weight_shape")
        ):
            continue
        mapped = k
        for suffix in (
            "hidden_norm.weight",
            "norm.weight",
            "input_layernorm.weight",
            "post_attention_layernorm.weight",
            "q_norm.weight",
            "k_norm.weight",
        ):
            if mapped.endswith(suffix):
                mapped = mapped.removesuffix(".weight")
                break
        deq_sd[mapped] = v
    q_draft.load_state_dict(deq_sd, strict=True)
    q_draft.to(device=device, dtype=torch.bfloat16).eval()

    t_cfg = json.loads((target_dir / "config.json").read_text())
    processor = _load_target_processor(target_dir, t_cfg.get("model_type", ""))
    stream_target = t_cfg.get("model_type") in ("qwen4_moe", "qwen4_exp")
    target = None
    if not stream_target:
        if t_cfg.get("quantization_config"):
            target = load_quant_model_with_transforms(target_dir, device=device)
        else:
            target = model_class(str(target_dir)).from_pretrained(
                str(target_dir),
                dtype=torch.bfloat16,
                device_map={"": device},
                **_from_pretrained_kwargs(target_dir),
            )
    if target is not None:
        target.eval()

    batches = load_batches(processor, str(probe_path), limit=limit)
    probe_rows: list[torch.Tensor] = []
    for _dom, ids_cpu in batches:
        ids = ids_cpu[:, :max_seq_length]
        if ids.shape[1] < bf16_draft.block_size + 4:
            continue
        probe_rows.append(ids[:, : -bf16_draft.block_size])

    if not probe_rows:
        raise ValueError(
            f"no probe sequences survived length filtering; check {probe_path} and --max-seq-length"
        )

    dev = torch.device(device)
    stream_feats: list[torch.Tensor] | None = None
    embed_w: torch.Tensor | None = None
    if stream_target:
        srcs = bf16_draft.target_feature_sources
        if any(not isinstance(s, int) for s in srcs):
            raise ValueError(f"streaming target capture requires integer layer sources, got {srcs}")
        log_event("DFLASH2_PROBE_TARGET_STREAM_START", sequences=len(probe_rows))
        stream_feats, embed_w, lm_head = _stream_target_features(target_dir, probe_rows, list(srcs), dev)
        embed_layer = None
    else:
        embed_layer = target.model.language_model.embed_tokens
        lm_head = target.lm_head
    target_hc_count, target_hidden_size = _target_hc_geometry(target_dir)

    cos_vals: list[float] = []
    kl_vals: list[float] = []
    top1_hits = 0
    top16_overlap: list[float] = []
    total_pos = 0

    for i, ctx_ids_cpu in enumerate(probe_rows):
        ctx_ids = ctx_ids_cpu.to(dev)
        if stream_feats is not None:
            th = stream_feats[i].to(dev)
        else:
            out = target.model.language_model(input_ids=ctx_ids, use_cache=False, output_hidden_states=True)
            th = extract_target_features(
                out.hidden_states,
                bf16_draft.target_feature_sources,
                hc_count=target_hc_count,
                hidden_size=target_hidden_size,
            )
        noise_ids = torch.full(
            (1, bf16_draft.block_size), bf16_draft.mask_token_id, device=dev, dtype=torch.long
        )
        noise_ids[:, 0] = ctx_ids[:, -1]
        noise_emb = F.embedding(noise_ids, embed_w) if embed_w is not None else embed_layer(noise_ids)

        h_ref = bf16_draft(th, noise_emb)
        h_q = q_draft(th, noise_emb)
        cos = F.cosine_similarity(h_ref.float(), h_q.float(), dim=-1).mean().item()
        cos_vals.append(cos)

        # Evaluate positions 1..block_size-1 (the drafted mask positions)
        l_ref = lm_head(h_ref[:, 1:, :]).float()
        l_q = lm_head(h_q[:, 1:, :]).float()
        p_ref = F.softmax(l_ref, dim=-1)
        log_p_ref = F.log_softmax(l_ref, dim=-1)
        log_p_q = F.log_softmax(l_q, dim=-1)
        kl = (p_ref * (log_p_ref - log_p_q)).sum(dim=-1).mean().item()
        kl_vals.append(kl)

        top1_hits += int((l_ref.argmax(dim=-1) == l_q.argmax(dim=-1)).sum().item())
        total_pos += int(l_ref.shape[1])

        t16_ref = l_ref.topk(16, dim=-1).indices[0]
        t16_q = l_q.topk(16, dim=-1).indices[0]
        for pos in range(t16_ref.shape[0]):
            s_ref = set(t16_ref[pos].tolist())
            s_q = set(t16_q[pos].tolist())
            top16_overlap.append(len(s_ref & s_q) / 16.0)

    metrics = {
        "samples": len(cos_vals),
        "positions": total_pos,
        "hidden_mean_cosine": round(sum(cos_vals) / max(len(cos_vals), 1), 6),
        "hidden_min_cosine": round(min(cos_vals) if cos_vals else math.nan, 6),
        "logit_mean_kl": round(sum(kl_vals) / max(len(kl_vals), 1), 6),
        "top1_agreement": round(top1_hits / max(total_pos, 1), 6),
        "top16_recall": round(sum(top16_overlap) / max(len(top16_overlap), 1), 6),
    }
    log_event("DFLASH2_PROBE_DONE", **metrics)
    return metrics


def run_quantize_dflash2(args: argparse.Namespace) -> None:
    draft_id = args.draft_model
    if not Path(draft_id).exists():
        draft_id = resolve_snapshot(draft_id)
    target_id, info = resolve(args.target_model)
    if not Path(target_id).exists():
        target_id = resolve_snapshot(target_id, revision=info.get("hub_revision"))
    receipt = quantize_dflash2(
        draft_dir=Path(draft_id),
        target_dir=Path(target_id),
        output_dir=Path(args.output_dir).resolve(),
        calib_path=Path(args.calib),
        num_samples=args.num_samples,
        max_seq_length=args.max_seq_length,
        group_size=args.group_size,
        hadamard_block_size=args.hadamard_block_size,
        dampening_frac=args.dampening_frac,
        quantize_fc_w8=not args.keep_fc_bf16,
    )
    run_done(**receipt)


def run_probe_dflash2(args: argparse.Namespace) -> None:
    draft_id = args.draft_model
    if not Path(draft_id).exists():
        draft_id = resolve_snapshot(draft_id)
    target_id, info = resolve(args.target_model)
    if not Path(target_id).exists():
        target_id = resolve_snapshot(target_id, revision=info.get("hub_revision"))
    metrics = probe_dflash2(
        bf16_draft_dir=Path(draft_id),
        quant_draft_dir=Path(args.quant).resolve(),
        target_dir=Path(target_id),
        probe_path=Path(args.probe),
        limit=args.limit,
        max_seq_length=args.max_seq_length,
    )
    if args.json_out:
        out = Path(args.json_out)
        out.parent.mkdir(parents=True, exist_ok=True)
        out.write_text(json.dumps(metrics, indent=2) + "\n")
    run_done(**metrics)
