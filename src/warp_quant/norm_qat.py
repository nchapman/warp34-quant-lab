"""Standalone FP32-master Norm + GDN + mHC KL-QAT polish for W4A16-HGPTQ checkpoints."""

from __future__ import annotations

import json
import math
import time
from pathlib import Path
from typing import Any

import torch
import torch.nn as nn
from safetensors.torch import load_file, save_file
from transformers import AutoProcessor

from warp_quant.data import get_calibration_dataset
from warp_quant.hadamard_gptq import (
    _assert_packed_alignment,
    _from_pretrained_kwargs,
    load_quant_model_with_transforms,
)
from warp_quant.lablog import log_event
from warp_quant.models import model_class
from warp_quant.rco.hidden_teacher import hidden_kl


def _bf16_ste(w_fp32: torch.Tensor) -> torch.Tensor:
    return (w_fp32.to(torch.bfloat16) - w_fp32).detach() + w_fp32


class _FP32MasterBF16Param(nn.Module):
    """Stores an FP32 master copy of a BF16 parameter and projects via BF16 STE."""

    def __init__(self, orig: torch.Tensor) -> None:
        super().__init__()
        self.master = nn.Parameter(orig.detach().float().clone())
        self.register_buffer("init_master", orig.detach().float().clone(), persistent=False)

    def forward(self, _unused: torch.Tensor) -> torch.Tensor:
        return _bf16_ste(self.master).to(torch.bfloat16)


def polish_checkpoint_norm_gdn_mhc_qat(
    *,
    base_dir: Path,
    quant_dir: Path,
    calib_path: Path,
    train_samples: int = 480,
    val_samples: int = 32,
    max_seq_length: int = 2048,
    lr: float = 1.5e-4,
    mhc_lr: float = 5e-5,
    anchor_wd: float = 1e-3,
    grad_accum: int = 4,
    kl_chunk_size: int = 512,
    device: str = "cuda:0",
) -> dict[str, Any]:
    """Tune Norms, GDN gates, and FP32 mHC routers via KL distillation against the BF16 teacher."""
    import torch.nn.utils.parametrize as parametrize

    fp_kw = _from_pretrained_kwargs(base_dir)
    processor = AutoProcessor.from_pretrained(str(base_dir), **fp_kw)
    total_samples = train_samples + val_samples
    ds = get_calibration_dataset(
        processor, str(calib_path), num_samples=total_samples, max_seq_length=max_seq_length
    )
    seqs = [torch.tensor(row["input_ids"], dtype=torch.long) for row in ds]
    val_seqs = seqs[-val_samples:]
    train_seqs = seqs[:-val_samples]

    # 1. Cache BF16 teacher final post-norm hidden states on CPU
    log_event(
        "NORM_QAT_TEACHER_START",
        train_samples=len(train_seqs),
        val_samples=len(val_seqs),
        max_seq_length=max_seq_length,
    )
    t0 = time.time()
    teacher = model_class(str(base_dir)).from_pretrained(
        str(base_dir), dtype=torch.bfloat16, device_map={"": device}, **fp_kw
    )
    teacher.eval()
    t_text = teacher.model.language_model
    t_lm_head_w = teacher.lm_head.weight.detach().to("cpu")

    @torch.no_grad()
    def _cache_hidden(text_mod: nn.Module, rows: list[torch.Tensor]) -> list[torch.Tensor]:
        out_list: list[torch.Tensor] = []
        for ids in rows:
            inp = ids.to(device=device, dtype=torch.long).unsqueeze(0)
            h = text_mod(input_ids=inp, use_cache=False, return_dict=True).last_hidden_state
            out_list.append(h.squeeze(0).to("cpu", dtype=torch.bfloat16))
        return out_list

    val_teacher_h = _cache_hidden(t_text, val_seqs)
    train_teacher_h = _cache_hidden(t_text, train_seqs)
    del teacher, t_text
    torch.cuda.empty_cache()
    log_event("NORM_QAT_TEACHER_DONE", elapsed_s=round(time.time() - t0, 1))

    # 2. Load quantized student and attach FP32-master STE parametrizations
    student = load_quant_model_with_transforms(quant_dir, device=device)
    student.eval()
    student.requires_grad_(False)
    s_text = student.model.language_model

    # Use teacher's BF16 lm_head for KL scoring to avoid extra drift from W8 lm_head
    kl_head = nn.Linear(
        t_lm_head_w.shape[1], t_lm_head_w.shape[0], bias=False, device=device, dtype=torch.bfloat16
    )
    kl_head.weight.data.copy_(t_lm_head_w.to(device=device, dtype=torch.bfloat16))
    kl_head.requires_grad_(False)
    del t_lm_head_w

    bf16_wraps: dict[str, tuple[nn.Module, str, _FP32MasterBF16Param]] = {}
    fp32_params: dict[str, tuple[nn.Parameter, torch.Tensor]] = {}

    for mod_name, mod in student.named_modules():
        if not mod_name.startswith("model.language_model."):
            continue
        is_norm = (
            ("norm" in mod_name.lower())
            and hasattr(mod, "weight")
            and isinstance(mod.weight, torch.Tensor)
            and mod.weight.ndim == 1
        )
        is_gdn_gate = mod_name.endswith(".linear_attn.in_proj_a") or mod_name.endswith(
            ".linear_attn.in_proj_b"
        )
        if (is_norm or is_gdn_gate) and mod.weight.dtype == torch.bfloat16:
            wrap = _FP32MasterBF16Param(mod.weight)
            parametrize.register_parametrization(mod, "weight", wrap)
            bf16_wraps[f"{mod_name}.weight"] = (mod, "weight", wrap)
        # GDN A_log / dt_bias (typically FP32 or BF16 1D parameters on linear_attn)
        if mod_name.endswith(".linear_attn"):
            for pname in ("A_log", "dt_bias"):
                p = getattr(mod, pname, None)
                if isinstance(p, nn.Parameter):
                    if p.dtype == torch.float32:
                        p.requires_grad_(True)
                        fp32_params[f"{mod_name}.{pname}"] = (p, p.detach().clone())
                    elif p.dtype == torch.bfloat16:
                        wrap = _FP32MasterBF16Param(p)
                        parametrize.register_parametrization(mod, pname, wrap)
                        bf16_wraps[f"{mod_name}.{pname}"] = (mod, pname, wrap)
        # Native FP32 mHC routers
        if mod_name.endswith(".mhc_attn") or mod_name.endswith(".mhc_ffn"):
            for pname in ("weight", "bias"):
                p = getattr(mod, pname, None)
                if isinstance(p, nn.Parameter) and p.dtype == torch.float32:
                    p.requires_grad_(True)
                    fp32_params[f"{mod_name}.{pname}"] = (p, p.detach().clone())

    norm_gdn_params = [w.master for _, _, w in bf16_wraps.values()]
    gdn_fp32_params = [p for k, (p, _) in fp32_params.items() if ".mhc_" not in k]
    mhc_fp32_params = [p for k, (p, _) in fp32_params.items() if ".mhc_" in k]

    param_groups: list[dict[str, Any]] = []
    if norm_gdn_params + gdn_fp32_params:
        param_groups.append({"params": norm_gdn_params + gdn_fp32_params, "lr": lr, "base_lr": lr})
    if mhc_fp32_params:
        param_groups.append({"params": mhc_fp32_params, "lr": mhc_lr, "base_lr": mhc_lr})

    opt = torch.optim.AdamW(param_groups, weight_decay=0.0)
    all_trainable = norm_gdn_params + gdn_fp32_params + mhc_fp32_params

    @torch.no_grad()
    def _eval_val(text_mod: nn.Module, head_mod: nn.Module) -> float:
        kls: list[float] = []
        for ids, th in zip(val_seqs, val_teacher_h, strict=True):
            inp = ids.to(device=device, dtype=torch.long).unsqueeze(0)
            h_s = text_mod(input_ids=inp, use_cache=False, return_dict=True).last_hidden_state
            kl = hidden_kl(
                h_s,
                th.unsqueeze(0).to(device=device),
                head_mod,
                token_chunk_size=kl_chunk_size,
                checkpointed=False,
            )
            kls.append(float(kl.item()))
        return sum(kls) / max(len(kls), 1)

    def _snapshot_trainable() -> dict[str, torch.Tensor]:
        snap: dict[str, torch.Tensor] = {}
        for k, (_m, _pn, w) in bf16_wraps.items():
            snap[k] = w.master.detach().to(torch.bfloat16).cpu().clone()
        for k, (p, _p0) in fp32_params.items():
            snap[k] = p.detach().cpu().clone()
        return snap

    init_val_kl = _eval_val(s_text, kl_head)
    best_val_kl = init_val_kl
    best_snap = _snapshot_trainable()
    total_steps = math.ceil(len(train_seqs) / grad_accum)
    log_event(
        "NORM_QAT_START",
        init_val_kl=round(init_val_kl, 6),
        bf16_tensors=len(bf16_wraps),
        fp32_tensors=len(fp32_params),
        mhc_tensors=len(mhc_fp32_params),
        steps=total_steps,
    )

    t_train = time.time()
    opt.zero_grad(set_to_none=True)
    step = 0
    for idx, (ids, th) in enumerate(zip(train_seqs, train_teacher_h, strict=True)):
        inp = ids.to(device=device, dtype=torch.long).unsqueeze(0)
        h_s = s_text(input_ids=inp, use_cache=False, return_dict=True).last_hidden_state
        loss = hidden_kl(
            h_s,
            th.unsqueeze(0).to(device=device),
            kl_head,
            token_chunk_size=kl_chunk_size,
            checkpointed=True,
        )
        (loss / grad_accum).backward()

        is_step = ((idx + 1) % grad_accum == 0) or (idx + 1 == len(train_seqs))
        if is_step:
            step += 1
            progress = step / max(total_steps, 1)
            lr_mult = 0.1 + 0.9 * 0.5 * (1.0 + math.cos(math.pi * progress))
            for pg in opt.param_groups:
                pg["lr"] = pg["base_lr"] * lr_mult
            torch.nn.utils.clip_grad_norm_(all_trainable, 1.0)
            opt.step()
            # Anchor weight decay toward pre-QAT weights
            with torch.no_grad():
                for _k, (_m, _pn, w) in bf16_wraps.items():
                    w.master.sub_(w.master - w.init_master, alpha=(lr * lr_mult) * anchor_wd)
                for k, (p, p0) in fp32_params.items():
                    eff_lr = (mhc_lr if ".mhc_" in k else lr) * lr_mult
                    p.sub_(p - p0, alpha=eff_lr * anchor_wd)
            opt.zero_grad(set_to_none=True)

            if step % 30 == 0 or step == total_steps:
                vkl = _eval_val(s_text, kl_head)
                improved = vkl < best_val_kl
                if improved:
                    best_val_kl = vkl
                    best_snap = _snapshot_trainable()
                log_event(
                    "NORM_QAT_STEP",
                    step=step,
                    total_steps=total_steps,
                    val_kl=round(vkl, 6),
                    best_val_kl=round(best_val_kl, 6),
                    improved=improved,
                )

    del student, s_text, kl_head, opt
    torch.cuda.empty_cache()

    applied = best_val_kl < init_val_kl
    updated_count = 0
    if applied:
        # Patch ONLY the tuned BF16/FP32 tensors in the checkpoint shard(s)
        idx_path = quant_dir / "model.safetensors.index.json"
        if idx_path.is_file():
            wm = json.loads(idx_path.read_text())["weight_map"]
            by_shard: dict[str, list[str]] = {}
            for k in best_snap:
                if k in wm:
                    by_shard.setdefault(wm[k], []).append(k)
            for sname, keys in by_shard.items():
                sp = quant_dir / sname
                tensors = load_file(str(sp))
                for k in keys:
                    tensors[k] = best_snap[k].to(dtype=tensors[k].dtype)
                    updated_count += 1
                save_file(tensors, str(sp))
        else:
            sp = quant_dir / "model.safetensors"
            tensors = load_file(str(sp))
            for k, v in best_snap.items():
                if k in tensors:
                    tensors[k] = v.to(dtype=tensors[k].dtype)
                    updated_count += 1
            save_file(tensors, str(sp))
        _assert_packed_alignment(quant_dir)

    receipt = {
        "init_val_kl": round(init_val_kl, 6),
        "best_val_kl": round(best_val_kl, 6),
        "delta_pct": round((best_val_kl - init_val_kl) / max(init_val_kl, 1e-9) * 100.0, 2),
        "applied": applied,
        "updated_tensors": updated_count,
        "train_samples": len(train_seqs),
        "val_samples": len(val_seqs),
        "elapsed_s": round(time.time() - t_train, 1),
    }
    (quant_dir / "norm_qat_receipt.json").write_text(json.dumps(receipt, indent=2) + "\n")
    log_event("NORM_QAT_DONE", **receipt)
    return receipt
