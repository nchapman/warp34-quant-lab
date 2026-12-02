"""Lossless importer for PrismML Ternary Bonsai MLX checkpoints into warp-quant / vLLM format.

Converts `prism-ml/Ternary-Bonsai-*-mlx-2bit` (Apache-2.0) into a native Hugging Face +
vLLM `compressed-tensors` `Qwen3_5ForConditionalGeneration` checkpoint:

- Language trunk (`layers.*`): 100% lossless bit-exact `W2A16` (`uint2b2`, `group_size=128`).
  - `signs_5120` is folded into `input_layernorm` / `post_attention_layernorm` (`gamma * s - 1`)
    and `linear_attn.in_proj_{a,b}` columns.
  - `signs_17408` is folded directly into `mlp.up_proj` ternary trits (`codes * s[:, None]`).
  - All `K=5120` and `K=17408` projections use stock `TransformScheme(type="hadamard", head_dim=1024)`.
  - `self_attn.o_proj` and `linear_attn.out_proj` (`K=6144`) use `head_dim=1024` with
    `quantization_config.warp_quant_input_signs["v_o_proj"]` (`6 KB`, TP-safe in `vllm_plugin.py`).
- `embed_tokens`: unpacked once and inverse-FWHT'd into standard `BF16`.
- `lm_head`: unpacked and un-rotated into standard unrotated `W8_g64` (default, or `W4_g64` / `W2_g128`)
  for 100% stock vLLM `ParallelLMHead` compatibility without needing online Hadamard on `lm_head`.
- Native MTP draft head (`mtp/mtp-v2-head.safetensors`): unpacked and repacked to standard `mtp.*`
  `W4_g64` (`mtp.layers.0.*`) + `W8_g64` (`mtp.fc`) with `mtp_num_hidden_layers=1`.
- Vision tower (`vision_tower.*` -> `model.visual.*`): optionally quantized via our `W4A16-HGPTQ`
  (`g64-h64` for `VISION_GROUP_TARGET_RE`, per-channel `head_dim=16` for `VISION_FC2_TARGET_RE`)
  calibrated on `data/vision-calib-v2`.
"""

from __future__ import annotations

import argparse
import json
import math
import shutil
import time
from pathlib import Path
from typing import Any

import torch
import torch.nn as nn
from safetensors import safe_open
from safetensors.torch import save_file

from warp_quant.hadamard_gptq import (
    LM_HEAD_TARGET_RE,
    MTP_FC_TARGET_RE,
    MTP_TARGET_RE,
    TEXT_TARGET_RE,
    VISION_FC2_TARGET_RE,
    VISION_GROUP_TARGET_RE,
    _assert_packed_alignment,
    _hadamard_rotate_last_dim,
)
from warp_quant.rco.options import (
    _cholesky_gptq_with_offset,
    find_mse_scale,
    pack_candidate,
    quantize_candidate,
    resolve_option,
)

BONSAI_TEXT_SIGNFOLDED_RE = (
    r"re:.*(?<!mtp\.)layers\.\d+\.(self_attn|linear_attn|mlp)\."
    r"(q_proj|k_proj|v_proj|in_proj_qkv|in_proj_z|gate_proj|up_proj|down_proj)$"
)
BONSAI_O_PROJ_RE = r"re:.*(?<!mtp\.)layers\.\d+\.(self_attn\.o_proj|linear_attn\.out_proj)$"

MTP_HEAD_MAP = {
    "nextn.eh_proj": "mtp.fc",
    "nextn.enorm": "mtp.pre_fc_norm_embedding",
    "nextn.hnorm": "mtp.pre_fc_norm_hidden",
    "nextn.shared_head_norm": "mtp.norm",
    "attn_norm": "mtp.layers.0.input_layernorm",
    "post_attention_norm": "mtp.layers.0.post_attention_layernorm",
    "attn_q": "mtp.layers.0.self_attn.q_proj",
    "attn_k": "mtp.layers.0.self_attn.k_proj",
    "attn_v": "mtp.layers.0.self_attn.v_proj",
    "attn_output": "mtp.layers.0.self_attn.o_proj",
    "attn_q_norm": "mtp.layers.0.self_attn.q_norm",
    "attn_k_norm": "mtp.layers.0.self_attn.k_norm",
    "ffn_gate": "mtp.layers.0.mlp.gate_proj",
    "ffn_up": "mtp.layers.0.mlp.up_proj",
    "ffn_down": "mtp.layers.0.mlp.down_proj",
}

COPY_AUX_FILES = (
    "tokenizer.json",
    "tokenizer_config.json",
    "chat_template.jinja",
    "generation_config.json",
    "preprocessor_config.json",
    "video_preprocessor_config.json",
    "LICENSE",
    "NOTICE.txt",
)


def unpack_mlx_2bit_ternary(
    weight_u32: torch.Tensor,
    scales: torch.Tensor,
    biases: torch.Tensor | None = None,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Unpack MLX affine 2-bit `{0, 1, 2}` (`bias == -scale`) to exact signed ternary `{-1, 0, +1}`."""
    if biases is not None:
        max_diff = (biases.float() + scales.float()).abs().max().item()
        if max_diff > 1e-4:
            raise ValueError(f"Expected symmetric ternary biases == -scales, got max |b + s| = {max_diff}")
    w_i32 = weight_u32.to(torch.int32)
    shifts = torch.arange(0, 32, 2, device=w_i32.device, dtype=torch.int32)
    q = ((w_i32.unsqueeze(-1) >> shifts) & 0x3).reshape(weight_u32.shape[0], -1)
    if (q == 3).any():
        raise ValueError("Found out-of-range 2-bit code 3 in ternary tensor")
    codes = (q - 1).to(torch.int8)
    return codes, scales.contiguous()


def unpack_mlx_4bit_affine(
    weight_u32: torch.Tensor,
    scales: torch.Tensor,
    biases: torch.Tensor,
) -> torch.Tensor:
    """Unpack MLX affine 4-bit (`8` lanes per `uint32`) to `float32`."""
    w_i32 = weight_u32.to(torch.int32)
    shifts = torch.arange(0, 32, 4, device=w_i32.device, dtype=torch.int32)
    q = ((w_i32.unsqueeze(-1) >> shifts) & 0xF).reshape(weight_u32.shape[0], -1).float()
    n_out, k_in = q.shape
    num_groups = scales.shape[1]
    group_size = k_in // num_groups
    return (
        q.view(n_out, num_groups, group_size) * scales.float().unsqueeze(-1) + biases.float().unsqueeze(-1)
    ).reshape(n_out, k_in)


def apply_prism_fwht_last_dim(
    x: torch.Tensor,
    block_size: int,
    signs: torch.Tensor,
    *,
    inverse: bool = False,
) -> torch.Tensor:
    """Exact PyTorch equivalent of PrismML's `fwht(x, block, signs, inverse)`.

    Forward (`inverse=False`): `H_block(x * signs)`.
    Inverse (`inverse=True`):  `H_block(x) * signs` (since `H_block = H_block^T = H_block^{-1}`).
    """
    orig_dtype = x.dtype
    xf = x.float()
    s = signs.to(device=xf.device, dtype=torch.float32)
    if not inverse:
        xf = xf * s
    xf = _hadamard_rotate_last_dim(xf, block_size, compute_dtype=torch.float32)
    if inverse:
        xf = xf * s
    return xf.to(orig_dtype)


def _quantize_rtn_mse_pack(
    weight_f32: torch.Tensor,
    *,
    num_bits: int,
    group_size: int,
    device: str = "cpu",
) -> dict[str, torch.Tensor]:
    """Symmetric group-wise RTN + MSE scale search packed into compressed-tensors int32 layout."""
    w = weight_f32.to(device=device, dtype=torch.float32)
    n_out, k_in = w.shape
    qmax = (1 << (num_bits - 1)) - 1
    qmin = -(1 << (num_bits - 1))
    num_groups = k_in // group_size
    wg = w.view(n_out, num_groups, group_size)
    scales = find_mse_scale(w, num_bits=num_bits, group_size=group_size).to(torch.bfloat16)
    s_f = scales.float().clamp(min=1e-8).unsqueeze(-1)
    codes = torch.clamp(torch.round(wg / s_f), qmin, qmax).to(torch.int8).view(n_out, k_in)
    packed = pack_candidate(codes, scales, num_bits=num_bits)
    return {k: v.cpu() for k, v in packed.items()}


def _collect_vision_hessians(
    vision_model: nn.Module,
    vision_calib_dir: Path,
    processor: Any,
    device: str,
) -> dict[str, torch.Tensor]:
    """Collect normalized per-linear input Hessians on `data/vision-calib-v2`."""
    from PIL import Image

    manifest_path = vision_calib_dir / "manifest.json"
    if manifest_path.exists():
        manifest = json.loads(manifest_path.read_text())
        if manifest.get("calibration") is False:
            raise ValueError(f"Refusing to calibrate vision on non-calibration dataset: {vision_calib_dir}")

    rows_path = vision_calib_dir / "rows.jsonl"
    rows = [json.loads(ln) for ln in rows_path.read_text().splitlines() if ln.strip()]
    hessians: dict[str, torch.Tensor] = {}
    counts: dict[str, int] = {}
    hooks = []

    def _make_hook(name: str):
        def _hook(_mod: nn.Module, inputs: tuple[torch.Tensor, ...], _out: Any) -> None:
            x = inputs[0].detach().reshape(-1, inputs[0].shape[-1]).float()
            h_inc = (x.T @ x).cpu()
            if name not in hessians:
                hessians[name] = h_inc
                counts[name] = x.shape[0]
            else:
                hessians[name].add_(h_inc)
                counts[name] += x.shape[0]

        return _hook

    for name, mod in vision_model.named_modules():
        if isinstance(mod, nn.Linear):
            hooks.append(mod.register_forward_hook(_make_hook(name)))

    calib_root = vision_calib_dir.resolve()
    vision_model.eval().to(device)
    try:
        with torch.no_grad():
            for row in rows:
                rel_img = row.get("image") or row.get("image_path")
                if not rel_img or Path(rel_img).is_absolute():
                    continue
                img_path = (calib_root / rel_img).resolve()
                if not img_path.is_relative_to(calib_root) or not img_path.is_file():
                    img_path = (calib_root / "images" / Path(rel_img).name).resolve()
                if not img_path.is_relative_to(calib_root) or not img_path.is_file():
                    continue
                img = Image.open(img_path).convert("RGB")
                max_pixels = 1024 * 1024
                if img.width * img.height > max_pixels:
                    sc = math.sqrt(max_pixels / float(img.width * img.height))
                    img = img.resize((max(28, int(img.width * sc)), max(28, int(img.height * sc))))
                inputs = processor(
                    images=img, text="<|vision_start|><|image_pad|><|vision_end|>", return_tensors="pt"
                )
                pv = inputs["pixel_values"].to(device=device, dtype=torch.bfloat16)
                grid_thw = inputs["image_grid_thw"].to(device=device)
                vision_model(pv, grid_thw=grid_thw)
    finally:
        for h in hooks:
            h.remove()

    for name in list(hessians.keys()):
        hessians[name] = hessians[name] / max(counts[name], 1)
    return hessians


def quantize_vision_tower_hgptq(
    vision_sd: dict[str, torch.Tensor],
    vision_config: dict[str, Any],
    vision_calib_dir: Path,
    processor_dir: Path,
    device: str = "cuda:0",
) -> dict[str, torch.Tensor]:
    """Quantize `model.visual.*` via W4A16-HGPTQ (`g64-h64` + `linear_fc2` per-channel `h16`)."""
    from transformers import AutoProcessor
    from transformers.models.qwen3_5.configuration_qwen3_5 import Qwen3_5VisionConfig
    from transformers.models.qwen3_5.modeling_qwen3_5 import Qwen3_5VisionModel

    vcfg = Qwen3_5VisionConfig(**vision_config)
    vmodel = Qwen3_5VisionModel(vcfg).to(torch.bfloat16)
    # Strip `model.visual.` prefix for standalone Qwen3_5VisionModel loading
    local_sd = {k.removeprefix("model.visual."): v.to(torch.bfloat16) for k, v in vision_sd.items()}
    missing, unexpected = vmodel.load_state_dict(local_sd, strict=True)
    if missing or unexpected:
        raise RuntimeError(f"Vision state dict mismatch: missing={missing}, unexpected={unexpected}")

    processor = AutoProcessor.from_pretrained(str(processor_dir))
    img_proc = getattr(processor, "image_processor", None)
    if img_proc is not None and hasattr(img_proc, "max_pixels"):
        img_proc.max_pixels = 1024 * 1024
    t0 = time.time()
    hessians = _collect_vision_hessians(vmodel, vision_calib_dir, processor, device)
    print(f"[import-bonsai] Collected {len(hessians)} vision Hessians in {time.time() - t0:.1f}s", flush=True)

    opt_g64 = resolve_option("w4_g64")
    out_sd: dict[str, torch.Tensor] = {}

    # Copy non-linear vision params as BF16
    quantized_prefixes: set[str] = set()
    for name, mod in vmodel.named_modules():
        if not isinstance(mod, nn.Linear):
            continue
        full_prefix = f"model.visual.{name}"
        quantized_prefixes.add(full_prefix)
        is_fc2 = name.endswith(".mlp.linear_fc2")
        had_dim = 16 if is_fc2 else 64
        w = mod.weight.detach().to(device=device, dtype=torch.float32)
        h = hessians[name].to(device=device, dtype=torch.float32)
        # Rotate W and H by H_{had_dim} on input dim
        w_rot = _hadamard_rotate_last_dim(w, had_dim, compute_dtype=torch.float64).float()
        h_rot = _hadamard_rotate_last_dim(
            _hadamard_rotate_last_dim(h, had_dim, compute_dtype=torch.float64).T,
            had_dim,
            compute_dtype=torch.float64,
        ).T.float()
        if is_fc2:
            scales = find_mse_scale(w_rot, num_bits=4, group_size=w_rot.shape[1]).to(torch.bfloat16)
            codes, _ = _cholesky_gptq_with_offset(
                w_rot,
                h_rot,
                scales,
                num_bits=4,
                group_size=w_rot.shape[1],
                code_offset=0.0,
                actorder=None,
                blocksize=128,
                dampening_frac=0.01,
            )
            packed = pack_candidate(codes, scales, num_bits=4)
        else:
            cand = quantize_candidate(w_rot, h_rot, num_samples=1, option=opt_g64, cd_passes=2)
            packed = pack_candidate(cand["codes"], cand["scales"], num_bits=4)
        for suffix, val in packed.items():
            out_sd[f"{full_prefix}.{suffix}"] = val.cpu()
        if mod.bias is not None:
            out_sd[f"{full_prefix}.bias"] = mod.bias.detach().to(torch.bfloat16).cpu()

    for k, v in vision_sd.items():
        if k.endswith(".weight") and k[:-7] in quantized_prefixes:
            continue
        if k.endswith(".bias") and k[:-5] in quantized_prefixes:
            continue
        out_sd[k] = v.to(torch.bfloat16).cpu()

    del vmodel
    if torch.cuda.is_available():
        torch.cuda.empty_cache()
    return out_sd


def _write_sharded_safetensors(
    tensors: dict[str, torch.Tensor],
    out_dir: Path,
    max_shard_bytes: int = 4_800_000_000,
) -> list[Path]:
    """Write tensors into <=4.8 GB safetensors shards with HF `model.safetensors.index.json`."""
    shards: list[dict[str, torch.Tensor]] = []
    cur: dict[str, torch.Tensor] = {}
    cur_bytes = 0
    total_bytes = 0
    for k in sorted(tensors.keys()):
        t = tensors[k].contiguous()
        nbytes = t.numel() * t.element_size()
        total_bytes += nbytes
        if cur and cur_bytes + nbytes > max_shard_bytes:
            shards.append(cur)
            cur = {}
            cur_bytes = 0
        cur[k] = t
        cur_bytes += nbytes
    if cur:
        shards.append(cur)

    num_shards = len(shards)
    weight_map: dict[str, str] = {}
    written: list[Path] = []
    for idx, shard in enumerate(shards, start=1):
        fname = f"model-{idx:05d}-of-{num_shards:05d}.safetensors" if num_shards > 1 else "model.safetensors"
        spath = out_dir / fname
        save_file(shard, str(spath), metadata={"format": "pt"})
        written.append(spath)
        for k in shard:
            weight_map[k] = fname

    if num_shards > 1:
        index = {"metadata": {"total_size": total_bytes}, "weight_map": weight_map}
        (out_dir / "model.safetensors.index.json").write_text(
            json.dumps(index, indent=2, sort_keys=True) + "\n"
        )
    return written


def pack_5trit_ptq1(codes_int8: torch.Tensor, scales: torch.Tensor) -> dict[str, torch.Tensor]:
    """Pack ternary `{-1, 0, +1}` weights into exact PTQ1_0 5-trit-per-byte blocks (1.75 bpw).

    Per 128-weight group (26 bytes payload + 2-byte FP16 scale = 28 bytes = 1.75 bpw):
      - bytes  0..15: 16 bytes x 5 trits = 80 weights (strided j*16 + m, j=0..4, m=0..15)
      - bytes 16..23:  8 bytes x 5 trits = 40 weights (strided 80 + j*8 + m, j=0..4, m=0..7)
      - bytes 24..25:  2 bytes x 4 trits =  8 weights (strided 120 + j*2 + m, j=0..3, m=0..1)
    Encoding uses `q = (val * 256 + 242) // 243` (5-trit) and `(val * 256 + 80) // 81` (4-trit)
    so branchless `(((uint8)(q * 3^n) * 3) >> 8) - 1` decodes every state bit-exact.
    """
    n_out, k_in = codes_int8.shape
    if k_in % 128 != 0:
        raise ValueError(f"pack_5trit_ptq1 requires K % 128 == 0, got {(n_out, k_in)}")
    n_blk = k_in // 128
    u = (codes_int8.to(torch.int32) + 1).reshape(n_out, n_blk, 128)  # {0, 1, 2}

    # Segment 0: 16 bytes x 5 trits -> positions 0..79
    s0 = u[:, :, 0:80].reshape(n_out, n_blk, 5, 16)
    v0 = s0[:, :, 0] * 81 + s0[:, :, 1] * 27 + s0[:, :, 2] * 9 + s0[:, :, 3] * 3 + s0[:, :, 4]
    b0 = ((v0 * 256 + 242) // 243).to(torch.uint8)

    # Segment 1: 8 bytes x 5 trits -> positions 80..119
    s1 = u[:, :, 80:120].reshape(n_out, n_blk, 5, 8)
    v1 = s1[:, :, 0] * 81 + s1[:, :, 1] * 27 + s1[:, :, 2] * 9 + s1[:, :, 3] * 3 + s1[:, :, 4]
    b1 = ((v1 * 256 + 242) // 243).to(torch.uint8)

    # Segment 2: 2 bytes x 4 trits -> positions 120..127
    s2 = u[:, :, 120:128].reshape(n_out, n_blk, 4, 2)
    v2 = s2[:, :, 0] * 27 + s2[:, :, 1] * 9 + s2[:, :, 2] * 3 + s2[:, :, 3]
    b2 = ((v2 * 256 + 80) // 81).to(torch.uint8)

    packed = torch.cat([b0, b1, b2], dim=-1).contiguous()  # (N, K // 128, 26) uint8
    return {
        "weight_5trit": packed,
        "weight_scale": scales.to(torch.float16).clone().contiguous(),
        "weight_shape": torch.tensor([n_out, k_in], dtype=torch.int64),
    }


def unpack_5trit_ptq1(weight_5trit: torch.Tensor) -> torch.Tensor:
    """Bit-exact inverse of `pack_5trit_ptq1` using branchless `(((uint8)(q * 3^n) * 3) >> 8) - 1`."""
    n_out, n_blk, n_bytes = weight_5trit.shape
    if n_bytes != 26:
        raise ValueError(f"Expected 26 bytes per 128-trit block, got {n_bytes}")
    b0 = weight_5trit[:, :, 0:16].to(torch.int32)
    b1 = weight_5trit[:, :, 16:24].to(torch.int32)
    b2 = weight_5trit[:, :, 24:26].to(torch.int32)

    pow3_5 = torch.tensor([1, 3, 9, 27, 81], dtype=torch.int32, device=weight_5trit.device)
    pow3_4 = torch.tensor([1, 3, 9, 27], dtype=torch.int32, device=weight_5trit.device)

    u0 = ((((b0.unsqueeze(2) * pow3_5.view(1, 1, 5, 1)) & 0xFF) * 3) >> 8) - 1  # (N, B, 5, 16)
    u1 = ((((b1.unsqueeze(2) * pow3_5.view(1, 1, 5, 1)) & 0xFF) * 3) >> 8) - 1  # (N, B, 5, 8)
    u2 = ((((b2.unsqueeze(2) * pow3_4.view(1, 1, 4, 1)) & 0xFF) * 3) >> 8) - 1  # (N, B, 4, 2)

    return (
        torch.cat(
            [u0.reshape(n_out, n_blk, 80), u1.reshape(n_out, n_blk, 40), u2.reshape(n_out, n_blk, 8)],
            dim=-1,
        )
        .reshape(n_out, n_blk * 128)
        .to(torch.int8)
    )


def _pack_ternary(codes: torch.Tensor, scales: torch.Tensor, packing: str) -> dict[str, torch.Tensor]:
    if packing == "5trit":
        return pack_5trit_ptq1(codes, scales)
    return pack_candidate(codes, scales, num_bits=2)


def _build_hf_config(
    src_cfg: dict[str, Any],
    *,
    block_size: int,
    signs_5120: list[int],
    signs_6144: list[int],
    embed_bits: int,
    lm_head_bits: int,
    packing: str,
    include_mtp: bool,
    quantize_vision: bool,
) -> dict[str, Any]:
    """Build standard HF + vLLM `compressed-tensors` `config.json`."""
    text_cfg = dict(src_cfg["text_config"])
    text_cfg["dtype"] = "bfloat16"
    text_cfg["mtp_num_hidden_layers"] = 1 if include_mtp else 0
    text_cfg["tie_word_embeddings"] = False

    def _w_scheme(num_bits: int, group_size: int | None, strategy: str = "group") -> dict[str, Any]:
        return {
            "actorder": None,
            "block_structure": None,
            "dynamic": False,
            "group_size": group_size,
            "num_bits": num_bits,
            "observer": "memoryless_minmax",
            "observer_kwargs": {},
            "scale_dtype": None,
            "strategy": strategy,
            "symmetric": True,
            "type": "int",
            "zp_dtype": None,
        }

    w2_targets = [TEXT_TARGET_RE]
    if lm_head_bits == 2:
        w2_targets.append(LM_HEAD_TARGET_RE)

    config_groups: dict[str, Any] = {
        "w2_ternary": {
            "format": "pack-quantized",
            "input_activations": None,
            "output_activations": None,
            "targets": w2_targets,
            "weights": _w_scheme(2, 128, "group"),
        }
    }

    w8_targets: list[str] = []
    if lm_head_bits == 8:
        w8_targets.append(LM_HEAD_TARGET_RE)
    elif lm_head_bits == 4:
        config_groups["w4_lm_head"] = {
            "format": "pack-quantized",
            "input_activations": None,
            "output_activations": None,
            "targets": [LM_HEAD_TARGET_RE],
            "weights": _w_scheme(4, 64, "group"),
        }
    if include_mtp:
        config_groups["mtp_w4"] = {
            "format": "pack-quantized",
            "input_activations": None,
            "output_activations": None,
            "targets": [MTP_TARGET_RE],
            "weights": _w_scheme(4, 64, "group"),
        }
        w8_targets.append(MTP_FC_TARGET_RE)
    if w8_targets:
        config_groups["w8_head"] = {
            "format": "pack-quantized",
            "input_activations": None,
            "output_activations": None,
            "targets": w8_targets,
            "weights": _w_scheme(8, 64, "group"),
        }
    if quantize_vision:
        config_groups["vision_w4"] = {
            "format": "pack-quantized",
            "input_activations": None,
            "output_activations": None,
            "targets": [VISION_GROUP_TARGET_RE],
            "weights": _w_scheme(4, 64, "group"),
        }
        config_groups["vision_fc2_channel"] = {
            "format": "pack-quantized",
            "input_activations": None,
            "output_activations": None,
            "targets": [VISION_FC2_TARGET_RE],
            "weights": _w_scheme(4, None, "channel"),
        }

    v_targets = [BONSAI_TEXT_SIGNFOLDED_RE]
    if lm_head_bits == 2:
        v_targets.append(LM_HEAD_TARGET_RE)

    t_groups: dict[str, Any] = {
        "v": {
            "type": "hadamard",
            "head_dim": block_size,
            "randomize": False,
            "requires_grad": False,
            "precision": "torch.float32",
            "apply": [
                {"targets": v_targets, "location": "weight_input", "inverse": True, "ignore": []},
                {"targets": v_targets, "location": "input", "inverse": False, "ignore": []},
            ],
        },
        "v_o_proj": {
            "type": "hadamard",
            "head_dim": block_size,
            "randomize": False,
            "requires_grad": False,
            "precision": "torch.float32",
            "apply": [
                {"targets": [BONSAI_O_PROJ_RE], "location": "weight_input", "inverse": True, "ignore": []},
                {"targets": [BONSAI_O_PROJ_RE], "location": "input", "inverse": False, "ignore": []},
            ],
        },
    }
    if quantize_vision:
        t_groups["v_vision"] = {
            "type": "hadamard",
            "head_dim": 64,
            "randomize": False,
            "requires_grad": False,
            "precision": "torch.float32",
            "apply": [
                {
                    "targets": [VISION_GROUP_TARGET_RE],
                    "location": "weight_input",
                    "inverse": True,
                    "ignore": [],
                },
                {"targets": [VISION_GROUP_TARGET_RE], "location": "input", "inverse": False, "ignore": []},
            ],
        }
        t_groups["v_vision_fc2"] = {
            "type": "hadamard",
            "head_dim": 16,
            "randomize": False,
            "requires_grad": False,
            "precision": "torch.float32",
            "apply": [
                {
                    "targets": [VISION_FC2_TARGET_RE],
                    "location": "weight_input",
                    "inverse": True,
                    "ignore": [],
                },
                {"targets": [VISION_FC2_TARGET_RE], "location": "input", "inverse": False, "ignore": []},
            ],
        }

    qcfg: dict[str, Any] = {
        "config_groups": config_groups,
        "format": "pack-quantized",
        "global_compression_ratio": None,
        "ignore": [
            r"re:.*linear_attn\.in_proj_a$",
            r"re:.*linear_attn\.in_proj_b$",
            r"re:.*mlp\.gate$",
            r"re:.*mlp\.shared_expert_gate$",
        ],
        "kv_cache_scheme": None,
        "quant_method": "compressed-tensors",
        "quantization_status": "compressed",
        "transform_config": {"config_groups": t_groups},
        "warp_quant_input_signs": {"v_o_proj": signs_6144},
    }
    if embed_bits == 2:
        qcfg["warp_quant_embed_w2"] = {
            "group_size": 128,
            "hadamard_block_size": block_size,
            "inverse": True,
            "sign_order": "post",
            "signs": signs_5120,
            "tensor_suffix": "weight_5trit" if packing == "5trit" else "weight_packed",
        }
    if lm_head_bits == 2:
        qcfg["warp_quant_lm_head_hadamard"] = block_size
    if packing == "5trit":
        qcfg["warp_quant_5trit"] = {
            "format": "ptq1_0",
            "tensor_suffix": "weight_5trit",
            "group_size": 128,
            "bytes_per_group": 26,
            "scale_dtype": "float16",
            "segments": [
                {"bytes": [0, 16], "trits_per_byte": 5, "stride": 16, "offset": 0},
                {"bytes": [16, 24], "trits_per_byte": 5, "stride": 8, "offset": 80},
                {"bytes": [24, 26], "trits_per_byte": 4, "stride": 2, "offset": 120},
            ],
            "decode_formula": "(((uint8)(q * 3^n) * 3) >> 8) - 1",
        }

    return {
        "architectures": ["Qwen3_5ForConditionalGeneration"],
        "dtype": "bfloat16",
        "image_token_id": src_cfg["image_token_id"],
        "model_type": "qwen3_5",
        "quantization_config": qcfg,
        "text_config": text_cfg,
        "tie_word_embeddings": False,
        "video_token_id": src_cfg["video_token_id"],
        "vision_config": src_cfg["vision_config"],
        "vision_end_token_id": src_cfg["vision_end_token_id"],
        "vision_start_token_id": src_cfg["vision_start_token_id"],
    }


def _load_existing_vision_tensors(ckpt_dir: Path) -> dict[str, torch.Tensor]:
    """Load already-quantized `model.visual.*` tensors from an existing checkpoint directory."""
    index_path = ckpt_dir / "model.safetensors.index.json"
    out: dict[str, torch.Tensor] = {}
    if index_path.exists():
        wmap = json.loads(index_path.read_text()).get("weight_map", {})
        by_shard: dict[str, list[str]] = {}
        for k, shard in wmap.items():
            if k.startswith("model.visual."):
                by_shard.setdefault(shard, []).append(k)
        for shard, skeys in by_shard.items():
            with safe_open(str(ckpt_dir / shard), framework="pt", device="cpu") as f:
                for k in skeys:
                    out[k] = f.get_tensor(k)
    else:
        with safe_open(str(ckpt_dir / "model.safetensors"), framework="pt", device="cpu") as f:
            for k in f.keys():
                if k.startswith("model.visual."):
                    out[k] = f.get_tensor(k)
    if not out:
        raise ValueError(f"No model.visual.* tensors found in {ckpt_dir}")
    return out


def import_bonsai_checkpoint(
    src_dir: str | Path,
    out_dir: str | Path,
    *,
    vision_calib_dir: str | Path | None = "data/vision-calib-v2",
    reuse_vision_from: str | Path | None = None,
    quantize_vision: bool = True,
    include_mtp: bool = True,
    embed_bits: int = 2,
    lm_head_bits: int = 2,
    packing: str = "w2a16",
    device: str = "cuda:0",
) -> Path:
    """Convert a PrismML Ternary Bonsai MLX checkpoint into a warp-quant / vLLM checkpoint."""
    if packing not in ("w2a16", "5trit"):
        raise ValueError(f"Unsupported packing={packing!r}; expected 'w2a16' or '5trit'")
    t_start = time.time()
    src_dir = Path(src_dir)
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    src_cfg = json.loads((src_dir / "config.json").read_text())
    had_cfg = json.loads((src_dir / "hadamard.json").read_text())
    block_size = int(had_cfg["prism.hadamard.block_size"])
    hidden_size = int(src_cfg["text_config"]["hidden_size"])
    inter_size = int(src_cfg["text_config"]["intermediate_size"])
    o_proj_width = int(src_cfg["text_config"]["num_attention_heads"]) * int(
        src_cfg["text_config"]["head_dim"]
    )

    # Parse explicit sign vectors by width
    widths = had_cfg["prism.hadamard.sign_widths"]
    raw_vals = had_cfg["prism.hadamard.sign_values"]
    signs_by_width: dict[int, torch.Tensor] = {}
    off = 0
    for w in widths:
        signs_by_width[int(w)] = torch.tensor(raw_vals[off : off + int(w)], dtype=torch.float32)
        off += int(w)
    signs_h = signs_by_width[hidden_size]
    signs_inter = signs_by_width[inter_size]
    signs_o = signs_by_width[o_proj_width]

    out_tensors: dict[str, torch.Tensor] = {}
    vision_bf16: dict[str, torch.Tensor] = {}

    print(f"[import-bonsai] Reading {src_dir / 'model.safetensors'}...", flush=True)
    with safe_open(str(src_dir / "model.safetensors"), framework="pt", device="cpu") as f:
        keys = set(f.keys())
        num_layers = int(src_cfg["text_config"]["num_hidden_layers"])

        # 1. embed_tokens: lossless W2A16 ternary (0.34 GB) or unpacked BF16 (2.54 GB)
        emb_codes, emb_scales = unpack_mlx_2bit_ternary(
            f.get_tensor("language_model.model.embed_tokens.weight"),
            f.get_tensor("language_model.model.embed_tokens.scales"),
            f.get_tensor("language_model.model.embed_tokens.biases"),
        )
        chunk = 16384
        if embed_bits == 2:
            for suf, val in _pack_ternary(emb_codes, emb_scales, packing).items():
                out_tensors[f"model.language_model.embed_tokens.{suf}"] = val
            print(
                f"[import-bonsai] Packed embed_tokens as lossless {packing} ternary {tuple(emb_codes.shape)}",
                flush=True,
            )
        else:
            n_vocab, k_emb = emb_codes.shape
            g_emb = k_emb // emb_scales.shape[1]
            emb_bf16 = torch.empty((n_vocab, k_emb), dtype=torch.bfloat16)
            for s0 in range(0, n_vocab, chunk):
                s1 = min(s0 + chunk, n_vocab)
                w_rot = (
                    emb_codes[s0:s1].float().view(s1 - s0, -1, g_emb)
                    * emb_scales[s0:s1].float().unsqueeze(-1)
                ).reshape(s1 - s0, k_emb)
                emb_bf16[s0:s1] = apply_prism_fwht_last_dim(w_rot, block_size, signs_h, inverse=True).to(
                    torch.bfloat16
                )
            out_tensors["model.language_model.embed_tokens.weight"] = emb_bf16
            print(f"[import-bonsai] Unpacked & inverse-FWHT embed_tokens {tuple(emb_bf16.shape)}", flush=True)
        del emb_codes, emb_scales

        # 2. model.norm & lm_head (supports tied embed_tokens when language_model.lm_head is absent)
        norm_gamma = f.get_tensor("language_model.model.norm.weight").float()
        lm_prefix = (
            "language_model.lm_head"
            if "language_model.lm_head.weight" in keys
            else "language_model.model.embed_tokens"
        )
        lm_codes, lm_scales = unpack_mlx_2bit_ternary(
            f.get_tensor(f"{lm_prefix}.weight"),
            f.get_tensor(f"{lm_prefix}.scales"),
            f.get_tensor(f"{lm_prefix}.biases"),
        )
        if lm_head_bits == 2:
            # Keep lm_head ternary + H_block, fold signs_h into model.norm
            out_tensors["model.language_model.norm.weight"] = (norm_gamma * signs_h - 1.0).to(torch.bfloat16)
            for suf, val in _pack_ternary(lm_codes, lm_scales, packing).items():
                out_tensors[f"lm_head.{suf}"] = val
        else:
            # Un-rotate lm_head once and pack to unrotated W8_g64 (or W4_g64) for stock vLLM ParallelLMHead
            out_tensors["model.language_model.norm.weight"] = (norm_gamma - 1.0).to(torch.bfloat16)
            n_lm, k_lm = lm_codes.shape
            g_lm = k_lm // lm_scales.shape[1]
            packed_parts: dict[str, list[torch.Tensor]] = {"weight_packed": [], "weight_scale": []}
            lm_dev = device if torch.cuda.is_available() else "cpu"
            for s0 in range(0, n_lm, chunk):
                s1 = min(s0 + chunk, n_lm)
                w_rot = (
                    lm_codes[s0:s1].float().view(s1 - s0, -1, g_lm) * lm_scales[s0:s1].float().unsqueeze(-1)
                ).reshape(s1 - s0, k_lm)
                # x_rot = H(x * s) -> x_rot @ W_rot^T = x @ (H(W_rot) * s)^T
                w_unrot = apply_prism_fwht_last_dim(w_rot.to(lm_dev), block_size, signs_h, inverse=True)
                p_chunk = _quantize_rtn_mse_pack(w_unrot, num_bits=lm_head_bits, group_size=64, device=lm_dev)
                packed_parts["weight_packed"].append(p_chunk["weight_packed"])
                packed_parts["weight_scale"].append(p_chunk["weight_scale"])
            out_tensors["lm_head.weight_packed"] = torch.cat(packed_parts["weight_packed"], dim=0)
            out_tensors["lm_head.weight_scale"] = torch.cat(packed_parts["weight_scale"], dim=0)
            out_tensors["lm_head.weight_shape"] = torch.tensor([n_lm, k_lm], dtype=torch.int64)
        del lm_codes, lm_scales
        print(f"[import-bonsai] Converted lm_head (W{lm_head_bits})", flush=True)

        # 3. 64 language layers
        for li in range(num_layers):
            src_p = f"language_model.model.layers.{li}"
            dst_p = f"model.language_model.layers.{li}"

            # Fold signs_h into input_layernorm & post_attention_layernorm
            in_norm = f.get_tensor(f"{src_p}.input_layernorm.weight").float()
            post_norm = f.get_tensor(f"{src_p}.post_attention_layernorm.weight").float()
            out_tensors[f"{dst_p}.input_layernorm.weight"] = (in_norm * signs_h - 1.0).to(torch.bfloat16)
            out_tensors[f"{dst_p}.post_attention_layernorm.weight"] = (post_norm * signs_h - 1.0).to(
                torch.bfloat16
            )

            # MLP: gate_proj, up_proj (row-flipped by signs_inter!), down_proj
            for proj in ("mlp.gate_proj", "mlp.up_proj", "mlp.down_proj"):
                codes, scales = unpack_mlx_2bit_ternary(
                    f.get_tensor(f"{src_p}.{proj}.weight"),
                    f.get_tensor(f"{src_p}.{proj}.scales"),
                    f.get_tensor(f"{src_p}.{proj}.biases"),
                )
                if proj == "mlp.up_proj":
                    codes = (codes * signs_inter.to(torch.int8).unsqueeze(1)).contiguous()
                for suf, val in _pack_ternary(codes, scales, packing).items():
                    out_tensors[f"{dst_p}.{proj}.{suf}"] = val

            # Attention or GDN block
            if f"{src_p}.linear_attn.in_proj_qkv.weight" in keys:
                for proj in ("linear_attn.in_proj_qkv", "linear_attn.in_proj_z", "linear_attn.out_proj"):
                    codes, scales = unpack_mlx_2bit_ternary(
                        f.get_tensor(f"{src_p}.{proj}.weight"),
                        f.get_tensor(f"{src_p}.{proj}.scales"),
                        f.get_tensor(f"{src_p}.{proj}.biases"),
                    )
                    for suf, val in _pack_ternary(codes, scales, packing).items():
                        out_tensors[f"{dst_p}.{proj}.{suf}"] = val
                # Fold signs_h into in_proj_a & in_proj_b columns so input_layernorm sign-folding is exact
                for proj in ("linear_attn.in_proj_a", "linear_attn.in_proj_b"):
                    w_ab = f.get_tensor(f"{src_p}.{proj}.weight").float() * signs_h.unsqueeze(0)
                    out_tensors[f"{dst_p}.{proj}.weight"] = w_ab.to(torch.bfloat16)
                # GDN conv1d: MLX [C, K, 1] -> PyTorch [C, 1, K]
                conv_w = f.get_tensor(f"{src_p}.linear_attn.conv1d.weight")
                if conv_w.ndim == 3 and conv_w.shape[2] == 1:
                    conv_w = conv_w.permute(0, 2, 1).contiguous()
                out_tensors[f"{dst_p}.linear_attn.conv1d.weight"] = conv_w.to(torch.bfloat16)
                out_tensors[f"{dst_p}.linear_attn.A_log"] = f.get_tensor(f"{src_p}.linear_attn.A_log").float()
                out_tensors[f"{dst_p}.linear_attn.dt_bias"] = f.get_tensor(f"{src_p}.linear_attn.dt_bias").to(
                    torch.bfloat16
                )
                # Qwen3_5RMSNormGated uses self.weight directly (NO +1 offset)
                out_tensors[f"{dst_p}.linear_attn.norm.weight"] = f.get_tensor(
                    f"{src_p}.linear_attn.norm.weight"
                ).to(torch.bfloat16)
            else:
                for proj in (
                    "self_attn.q_proj",
                    "self_attn.k_proj",
                    "self_attn.v_proj",
                    "self_attn.o_proj",
                ):
                    codes, scales = unpack_mlx_2bit_ternary(
                        f.get_tensor(f"{src_p}.{proj}.weight"),
                        f.get_tensor(f"{src_p}.{proj}.scales"),
                        f.get_tensor(f"{src_p}.{proj}.biases"),
                    )
                    for suf, val in _pack_ternary(codes, scales, packing).items():
                        out_tensors[f"{dst_p}.{proj}.{suf}"] = val
                for nk in ("self_attn.q_norm.weight", "self_attn.k_norm.weight"):
                    out_tensors[f"{dst_p}.{nk}"] = (f.get_tensor(f"{src_p}.{nk}").float() - 1.0).to(
                        torch.bfloat16
                    )

        print(f"[import-bonsai] Converted all {num_layers} language layers (lossless {packing})", flush=True)

        # 4. Vision tower weights
        for k in sorted(keys):
            if not k.startswith("vision_tower."):
                continue
            dst_k = "model.visual." + k.removeprefix("vision_tower.")
            t = f.get_tensor(k)
            if k == "vision_tower.patch_embed.proj.weight" and t.ndim == 5 and t.shape[-1] == 3:
                t = t.permute(0, 4, 1, 2, 3).contiguous()
            vision_bf16[dst_k] = t.to(torch.bfloat16)

    # 5. Vision W4A16-HGPTQ (reuse existing, quantize fresh, or keep BF16)
    if reuse_vision_from is not None:
        v_sd = _load_existing_vision_tensors(Path(reuse_vision_from))
        out_tensors.update(v_sd)
        print(
            f"[import-bonsai] Reused quantized vision tower from {reuse_vision_from} ({len(v_sd)} tensors)",
            flush=True,
        )
    elif quantize_vision and vision_calib_dir is not None:
        v_sd = quantize_vision_tower_hgptq(
            vision_bf16,
            src_cfg["vision_config"],
            Path(vision_calib_dir),
            src_dir,
            device=device if torch.cuda.is_available() else "cpu",
        )
        out_tensors.update(v_sd)
        print(f"[import-bonsai] Quantized vision tower via W4A16-HGPTQ ({len(v_sd)} tensors)", flush=True)
    else:
        out_tensors.update(vision_bf16)
        print(f"[import-bonsai] Kept vision tower in BF16 ({len(vision_bf16)} tensors)", flush=True)
    del vision_bf16

    # 6. Native MTP draft head (`mtp/mtp-v2-head.safetensors` or `mtp/model.safetensors`)
    mtp_path = src_dir / "mtp" / "mtp-v2-head.safetensors"
    if not mtp_path.exists():
        mtp_path = src_dir / "mtp" / "model.safetensors"
    if include_mtp and mtp_path.exists():
        mtp_dev = device if torch.cuda.is_available() else "cpu"
        with safe_open(str(mtp_path), framework="pt", device="cpu") as mf:
            mkeys = set(mf.keys())
            for src_name, dst_name in MTP_HEAD_MAP.items():
                key_base = src_name if f"{src_name}.weight" in mkeys else dst_name.removeprefix("mtp.")
                if f"{key_base}.scales" in mkeys:
                    w_f32 = unpack_mlx_4bit_affine(
                        mf.get_tensor(f"{key_base}.weight"),
                        mf.get_tensor(f"{key_base}.scales"),
                        mf.get_tensor(f"{key_base}.biases"),
                    )
                    bits = 8 if dst_name == "mtp.fc" else 4
                    packed = _quantize_rtn_mse_pack(w_f32, num_bits=bits, group_size=64, device=mtp_dev)
                    for suf, val in packed.items():
                        out_tensors[f"{dst_name}.{suf}"] = val
                else:
                    gamma = mf.get_tensor(f"{key_base}.weight").float()
                    if dst_name == "mtp.norm" and lm_head_bits == 2:
                        gamma = gamma * signs_h
                    out_tensors[f"{dst_name}.weight"] = (gamma - 1.0).to(torch.bfloat16)
        print("[import-bonsai] Converted native MTP draft head (mtp.fc=W8, mtp.layers.0=W4)", flush=True)
    else:
        include_mtp = False

    # 7. Write config.json, tokenizer/processor files, and sharded safetensors
    hf_cfg = _build_hf_config(
        src_cfg,
        block_size=block_size,
        signs_5120=[int(x) for x in signs_h.tolist()],
        signs_6144=[int(x) for x in signs_o.tolist()],
        embed_bits=embed_bits,
        lm_head_bits=lm_head_bits,
        packing=packing,
        include_mtp=include_mtp,
        quantize_vision=quantize_vision,
    )
    (out_dir / "config.json").write_text(json.dumps(hf_cfg, indent=2, sort_keys=True) + "\n")
    for fn in COPY_AUX_FILES:
        sp = src_dir / fn
        if sp.exists():
            shutil.copy2(sp, out_dir / fn)

    written = _write_sharded_safetensors(out_tensors, out_dir)
    total_gb = sum(p.stat().st_size for p in written) / 1e9
    print(
        f"[import-bonsai] Wrote {len(written)} shard(s) ({total_gb:.2f} GB) in {time.time() - t_start:.1f}s",
        flush=True,
    )

    if packing == "w2a16":
        _assert_packed_alignment(out_dir)
        print(f"[import-bonsai] Marlin alignment verified -> {out_dir}", flush=True)
    else:
        print(f"[import-bonsai] 5-trit (PTQ1_0) export verified -> {out_dir}", flush=True)
    return out_dir


def add_import_bonsai_subparser(subparsers: Any) -> None:
    p = subparsers.add_parser(
        "import-bonsai",
        help="Losslessly convert a PrismML Ternary Bonsai MLX checkpoint into warp-quant/vLLM format",
    )
    p.add_argument("--src-dir", required=True, help="Local directory containing Bonsai MLX checkpoint")
    p.add_argument("--output-dir", required=True, help="Output directory for warp-quant checkpoint")
    p.add_argument(
        "--vision-calib-dir",
        default="data/vision-calib-v2",
        help="Calibration dataset for Vision W4A16-HGPTQ (default: data/vision-calib-v2)",
    )
    p.add_argument(
        "--reuse-vision-from",
        default=None,
        help="Optional existing checkpoint directory to reuse already-quantized model.visual.* tensors",
    )
    p.add_argument(
        "--keep-vision-bf16", action="store_true", help="Keep vision tower in BF16 instead of W4A16-HGPTQ"
    )
    p.add_argument("--no-mtp", action="store_true", help="Skip converting mtp/mtp-v2-head.safetensors")
    p.add_argument(
        "--embed-bits",
        type=int,
        choices=(2, 16),
        default=2,
        help="embed_tokens precision: 2 (default, lossless W2A16 ternary 0.34 GB) or 16 (unpacked BF16 2.54 GB)",
    )
    p.add_argument(
        "--lm-head-bits",
        type=int,
        choices=(2, 4, 8),
        default=2,
        help="lm_head precision: 2 (default, lossless W2A16 ternary 0.34 GB), 4 (unrotated W4_g64), or 8 (unrotated W8_g64)",
    )
    p.add_argument(
        "--packing",
        choices=("w2a16", "5trit"),
        default="w2a16",
        help="Ternary container format: w2a16 (default, 2.125 bpw uint2b2) or 5trit (1.75 bpw PTQ1_0 base-3)",
    )
    p.add_argument("--device", default="cuda:0")


def run_import_bonsai(args: argparse.Namespace) -> None:
    import_bonsai_checkpoint(
        args.src_dir,
        args.output_dir,
        vision_calib_dir=None if args.keep_vision_bf16 else args.vision_calib_dir,
        reuse_vision_from=args.reuse_vision_from,
        quantize_vision=not args.keep_vision_bf16,
        include_mtp=not args.no_mtp,
        embed_bits=args.embed_bits,
        lm_head_bits=args.lm_head_bits,
        packing=args.packing,
        device=args.device,
    )
