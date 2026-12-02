"""Unified end-to-end ternary quantization runner (`hgptq` & `catq` + `scale_qat` + `RCO` + CT assembly)."""

from __future__ import annotations

import argparse
import json
import shutil
from pathlib import Path

import torch
import torch.nn as nn
from transformers import AutoProcessor

from warp_quant.cachepath import resolve_snapshot
from warp_quant.data import get_calibration_dataset
from warp_quant.hadamard_gptq import _gptq_calibrate_mtp, _gptq_calibrate_vision
from warp_quant.lablog import log_event, run_done
from warp_quant.models import model_class, quant_recipe, resolve
from warp_quant.rco.assemble import assemble_rco_checkpoint, calibrate_lm_head_w8
from warp_quant.rco.bank import build_rco_bank, get_text_model, load_rco_bank
from warp_quant.rco.hidden_teacher import capture_teacher_hidden_states
from warp_quant.rco.runner import run_rco_search_on_bank
from warp_quant.rco.scale_qat import run_e2e_scale_qat
from warp_quant.ternary.catq import build_catq_bank
from warp_quant.ternary.packing import summarize_ternary_allocation
from warp_quant.ternary.qat import build_packed_qat_corpus, run_e2e_ternary_qat


def _prepare_rows_from_calib(
    processor,
    calib_path: str | Path,
    *,
    calib_samples: int,
    search_samples: int,
    qat_samples: int,
    calib_seq_len: int,
    search_seq_len: int,
    window: str = "head",
    seed: int = 0,
) -> tuple[list[torch.Tensor], list[torch.Tensor], list[torch.Tensor], object]:
    total_needed = max(calib_samples + search_samples, qat_samples + search_samples)
    ds = get_calibration_dataset(
        processor,
        calib_path,
        num_samples=total_needed,
        max_seq_length=max(calib_seq_len, search_seq_len),
        window=window,
        seed=seed,
    )
    n_ds = len(ds)
    if n_ds < 4:
        raise ValueError(f"Calibration dataset {calib_path} yielded only {n_ds} valid sequences")

    eff_search = min(search_samples, max(1, n_ds // 5))
    train_cap = max(n_ds - eff_search, 1)

    calib_rows: list[torch.Tensor] = []
    for i in range(min(calib_samples, train_cap)):
        ids = torch.tensor(ds[i]["input_ids"][:calib_seq_len], dtype=torch.long)
        if ids.numel() >= 4:
            calib_rows.append(ids)

    qat_rows: list[torch.Tensor] = []
    for i in range(min(qat_samples, train_cap)):
        ids = torch.tensor(ds[i]["input_ids"][:search_seq_len], dtype=torch.long)
        if ids.numel() >= 4:
            qat_rows.append(ids)

    search_rows: list[torch.Tensor] = []
    for i in range(train_cap, min(train_cap + eff_search, n_ds)):
        ids = torch.tensor(ds[i]["input_ids"][:search_seq_len], dtype=torch.long)
        if ids.numel() >= 4:
            search_rows.append(ids)
    if not search_rows:
        search_rows = [r[:search_seq_len] for r in calib_rows[: min(8, len(calib_rows))]]

    return calib_rows, search_rows, qat_rows, ds


def add_ternary_subparser(subparsers: argparse._SubParsersAction) -> None:
    p = subparsers.add_parser(
        "ternary",
        help="Quantize a model to W1.58 ternary (or mixed W1.58/W4 RCO) via H-GPTQ+H-CD or CAT-Q + E2E KL QAT",
    )
    p.add_argument("--model", default="2b", help="Model key from `warp-quant list-models` or HF repo/path")
    p.add_argument(
        "--work-dir", required=True, help="Output working directory for bank, QAT states, and checkpoints"
    )
    p.add_argument("--algo", choices=["hgptq", "catq"], default="catq", help="Ternary quantization algorithm")
    p.add_argument(
        "--ternary-option",
        default="w158_g128",
        help="Primary ternary QuantOption (e.g. w158_g128, w158_g64, w158_g32)",
    )
    p.add_argument(
        "--extra-options",
        nargs="*",
        default=[],
        help="Optional higher-bit options (e.g. w4_g64) for mixed W1.58/W4 RCO Pareto search",
    )
    p.add_argument("--budgets", type=float, nargs="*", default=[], help="RCO upgrade budgets in (0, 1)")
    p.add_argument("--calib", default=None, help="Calibration JSONL path (defaults to model recipe calib)")
    p.add_argument(
        "--eval-calib",
        default=None,
        help="Optional fixed JSONL for QAT/RCO teacher loss (keeps QAT/search data identical across --calib ablations)",
    )
    p.add_argument("--calib-samples", type=int, default=256)
    p.add_argument("--calib-seq-len", type=int, default=2048)
    p.add_argument("--search-samples", type=int, default=64)
    p.add_argument("--search-seq-len", type=int, default=1024)
    p.add_argument(
        "--hadamard-block-size", type=int, default=64, help="0 for unrotated; 64 for H_64 rotation"
    )
    p.add_argument("--dampening-frac", type=float, default=0.01)

    # CAT-Q specific hyperparameters (defaults match official IntelChina-AI/BitTern + SliderQuant)
    p.add_argument("--window-size", type=int, default=4, help="CAT-Q sliding window size (layers)")
    p.add_argument("--stride", type=int, default=2, help="CAT-Q sliding window stride (layers)")
    p.add_argument(
        "--fill-window-size",
        type=int,
        default=4,
        help="SliderQuant progressive shallow/deep fill window size (0 to disable)",
    )
    p.add_argument("--catq-epochs", type=int, default=60, help="CAT-Q optimization epochs per window")
    p.add_argument("--catq-batch-size", type=int, default=8, help="CAT-Q calibration microbatch size")
    p.add_argument(
        "--catq-grad-accum",
        type=int,
        default=8,
        help="Gradient accumulation microbatches per optimizer step (8 * bs=8 -> global_bs=64)",
    )
    p.add_argument(
        "--lora-rank", type=int, default=64, help="Pre-quantization merged LoRA rank (0 to disable)"
    )
    p.add_argument("--lm-lr", type=float, default=0.0135, help="CAT-Q Learnable Modulation learning rate")
    p.add_argument("--lora-lr", type=float, default=0.0027, help="CAT-Q pre-quant LoRA learning rate")
    p.add_argument("--overlap-lr-mult", type=float, default=1.0, help="LR multiplier on overlapped layers")
    p.add_argument("--init-scale-mode", choices=["absmean", "absmean_raw", "mse"], default="absmean")
    p.add_argument(
        "--init-round-thd",
        type=float,
        default=0.5,
        help="Initial CAT-Q rounding deadzone threshold (0.5 default; ~0.38 targets ~33% zero density)",
    )
    p.add_argument("--s0", type=float, default=30.0, help="Softened Ternarization terminal sharpness s0")
    p.add_argument(
        "--ste-sharpness",
        type=float,
        default=0.0,
        help="Stage-2 hard-ternary backward STE surrogate sharpness (0 uses s0; ~6.0 prevents Stage-2 gradient starvation)",
    )
    p.add_argument("--gamma", type=float, default=0.8, help="Fraction of steps in differentiable ST stage")
    p.add_argument(
        "--phi-x-n", type=float, default=3.0, help="Exponent n in ST sharpness schedule (t/gamma)^n"
    )
    p.add_argument("--catq-loss", choices=["huber", "mse"], default="huber", help="CAT-Q window loss")
    p.add_argument(
        "--catq-commit-loss-weight",
        type=float,
        default=0.0,
        help="Blend weight in [0, 1) for direct teacher supervision at commit_end boundary inside each window",
    )
    p.add_argument(
        "--catq-sens-lr-mult",
        type=float,
        default=1.0,
        help="LR multiplier for high-sensitivity projections (in_proj_z, out_proj, v_proj, k_proj, Layer 0)",
    )
    p.add_argument(
        "--catq-sens-rank-mult",
        type=int,
        default=1,
        help="LoRA rank multiplier for high-sensitivity projections (in_proj_z, out_proj, v_proj, k_proj, Layer 0)",
    )
    p.add_argument(
        "--catq-coopt-bf16",
        action=argparse.BooleanOptionalAction,
        default=False,
        help="Co-optimize existing BF16 RMSNorm & GDN scalars/conv1d during CAT-Q windows",
    )
    p.add_argument(
        "--catq-coopt-lr", type=float, default=1e-3, help="Learning rate for CAT-Q BF16 co-optimization"
    )
    p.add_argument(
        "--catq-cos-weight", type=float, default=0.0, help="Cosine similarity loss weight in CAT-Q"
    )

    # E2E Scale/Norm/GDN-Gate KL QAT & RCO search
    p.add_argument(
        "--scale-qat",
        action=argparse.BooleanOptionalAction,
        default=True,
        help="Run E2E BF16 group-scale + FP32-master RMSNorm/GDN-gate teacher-forced KL QAT (default: enabled)",
    )
    p.add_argument("--scale-qat-epochs", type=int, default=2)
    p.add_argument("--scale-qat-samples", type=int, default=512)
    p.add_argument("--scale-qat-batch-size", type=int, default=4)
    p.add_argument("--scale-qat-lr", type=float, default=1.5e-4)
    p.add_argument("--norm-lr", type=float, default=2.0e-4)

    # Full-corpus E2E Discrete-Trit / Frozen-Trit LSQ QAT (Stages B & C)
    p.add_argument(
        "--lsq-qat",
        action=argparse.BooleanOptionalAction,
        default=False,
        help="Run packed-corpus E2E LSQ/STE QAT against live BF16 teacher KL (supersedes --scale-qat)",
    )
    p.add_argument(
        "--lsq-qat-trits",
        action=argparse.BooleanOptionalAction,
        default=True,
        help="Update discrete ternary trits via latent STE+LSQ (disable for Stage B frozen-trit ceiling)",
    )
    p.add_argument(
        "--lsq-qat-corpora",
        nargs="+",
        default=["data/calib-cascade-v1.jsonl", "data/traj-v1.jsonl"],
        help="JSONL conversation corpora for packed QAT training/validation",
    )
    p.add_argument("--lsq-qat-seq-len", type=int, default=2048)
    p.add_argument("--lsq-qat-val-docs", type=int, default=48)
    p.add_argument("--lsq-qat-epochs", type=int, default=1)
    p.add_argument("--lsq-qat-max-steps", type=int, default=None)
    p.add_argument("--lsq-qat-batch-size", type=int, default=8)
    p.add_argument("--lsq-qat-micro-batch-size", type=int, default=4)
    p.add_argument("--lsq-qat-latent-lr", type=float, default=3.0e-3)
    p.add_argument("--lsq-qat-scale-lr", type=float, default=1.0e-3)
    p.add_argument("--lsq-qat-blend-bank", type=float, default=0.0)
    p.add_argument("--lsq-qat-eval-every", type=int, default=0)

    p.add_argument("--rco-steps", type=int, default=100)
    p.add_argument("--gumbel-samples", type=int, default=2)
    p.add_argument("--rco-lr", type=float, default=0.25)

    # Components & shared caches across ablations
    p.add_argument(
        "--shared-cache-dir", default=None, help="Shared directory for teacher states & W4/W8 components"
    )
    p.add_argument("--quantize-mtp", action=argparse.BooleanOptionalAction, default=False)
    p.add_argument("--quantize-vision", action=argparse.BooleanOptionalAction, default=False)
    p.add_argument("--quantize-lm-head-w8", action=argparse.BooleanOptionalAction, default=True)
    p.add_argument("--vision-calib-dir", default="data/vision-calib-v2")
    p.add_argument(
        "--assemble",
        nargs="*",
        default=["all_low"],
        help="Allocations to assemble into vLLM compressed-tensors checkpoints (e.g. all_low 20pct_rco all)",
    )
    p.add_argument("--seed", type=int, default=42)


def run_ternary_cli(args: argparse.Namespace) -> dict:
    hub_id, info = resolve(args.model)
    base_dir = (
        Path(hub_id)
        if Path(hub_id).exists()
        else Path(resolve_snapshot(hub_id, revision=info.get("hub_revision")))
    )
    rec = quant_recipe(info)
    calib_path = Path(args.calib) if args.calib else Path(rec["calib"])
    eval_calib_path = Path(args.eval_calib) if args.eval_calib else calib_path

    work_dir = Path(args.work_dir)
    work_dir.mkdir(parents=True, exist_ok=True)
    shared_dir = Path(args.shared_cache_dir) if args.shared_cache_dir else work_dir
    shared_dir.mkdir(parents=True, exist_ok=True)

    processor = AutoProcessor.from_pretrained(str(base_dir))
    calib_rows, search_rows, qat_train_rows, ds = _prepare_rows_from_calib(
        processor,
        calib_path,
        calib_samples=args.calib_samples,
        search_samples=args.search_samples,
        qat_samples=args.scale_qat_samples if args.scale_qat else 0,
        calib_seq_len=args.calib_seq_len,
        search_seq_len=args.search_seq_len,
        window=rec["window"],
        seed=args.seed,
    )
    if eval_calib_path.resolve() != calib_path.resolve():
        _, search_rows, qat_train_rows, ds = _prepare_rows_from_calib(
            processor,
            eval_calib_path,
            calib_samples=args.calib_samples,
            search_samples=args.search_samples,
            qat_samples=args.scale_qat_samples if args.scale_qat else 0,
            calib_seq_len=args.calib_seq_len,
            search_seq_len=args.search_seq_len,
            window=rec["window"],
            seed=args.seed,
        )

    device = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")
    cls = model_class(str(base_dir))
    model = cls.from_pretrained(str(base_dir), dtype=torch.bfloat16, device_map={"": device})
    model.eval()

    # 1. Teacher states for validation/RCO search
    teacher_dir = shared_dir / f"teacher_search_{len(search_rows)}x{args.search_seq_len}"
    done_file = teacher_dir / "_done.json"
    expected_meta = {
        "hub_id": hub_id,
        "calib": str(eval_calib_path.resolve()),
        "rows": len(search_rows),
        "lens": [int(r.numel()) for r in search_rows],
    }
    cache_ok = done_file.is_file()
    if cache_ok:
        try:
            cache_ok = json.loads(done_file.read_text()) == expected_meta
        except Exception:
            cache_ok = False
    if not cache_ok:
        if teacher_dir.exists():
            shutil.rmtree(teacher_dir)
        log_event("TERNARY_TEACHER_SEARCH_CAPTURE", rows=len(search_rows))
        capture_teacher_hidden_states(model, search_rows, cache_dir=teacher_dir)
        done_file.write_text(json.dumps(expected_meta, indent=2) + "\n")
    teacher_states = [
        torch.load(teacher_dir / f"row_{i:04d}.pt", map_location="cpu", weights_only=True)
        for i in range(len(search_rows))
    ]

    # 2. QAT teacher states
    qat_teacher_states: list[torch.Tensor] | None = None
    if args.scale_qat and qat_train_rows:
        qat_cache_file = shared_dir / f"qat_teacher_{len(qat_train_rows)}x{args.search_seq_len}.pt"
        qat_meta_file = qat_cache_file.with_suffix(".json")
        qat_meta = {
            "hub_id": hub_id,
            "calib": str(eval_calib_path.resolve()),
            "rows": len(qat_train_rows),
            "lens": [int(r.numel()) for r in qat_train_rows],
        }
        qat_ok = qat_cache_file.is_file() and qat_meta_file.is_file()
        if qat_ok:
            try:
                qat_ok = json.loads(qat_meta_file.read_text()) == qat_meta
            except Exception:
                qat_ok = False
        if qat_ok:
            qat_teacher_states = torch.load(qat_cache_file, map_location="cpu", weights_only=True)
        else:
            log_event("TERNARY_QAT_TEACHER_CAPTURE", rows=len(qat_train_rows))
            qat_teacher_states = [
                t for t in capture_teacher_hidden_states(model, qat_train_rows) if isinstance(t, torch.Tensor)
            ]
            torch.save(qat_teacher_states, qat_cache_file)
            qat_meta_file.write_text(json.dumps(qat_meta, indent=2) + "\n")

    # 3. Calibrate untied W8 lm_head, W4 MTP, and W4 Vision if requested
    comp_dir = shared_dir / f"components_h{args.hadamard_block_size}"
    comp_dir.mkdir(parents=True, exist_ok=True)
    text_cfg = model.config.get_text_config() if hasattr(model.config, "get_text_config") else model.config
    is_tied = bool(
        getattr(model.config, "tie_word_embeddings", False) or getattr(text_cfg, "tie_word_embeddings", False)
    )
    lm_head_packed = None
    mtp_packed = None
    vision_packed = None

    if args.quantize_lm_head_w8 and not is_tied:
        lm_file = comp_dir / "lm_head_w8.pt"
        if lm_file.is_file():
            lm_head_packed = torch.load(lm_file, map_location="cpu", weights_only=True)
        else:
            lm_src = qat_teacher_states[:128] if qat_teacher_states else teacher_states
            lm_head_packed = calibrate_lm_head_w8(
                model.lm_head.weight.detach(),
                lm_src,
                group_size=64,
                dampening_frac=args.dampening_frac,
                device=device,
            )
            torch.save(lm_head_packed, lm_file)

    if args.quantize_mtp:
        mtp_tag = "mtp_w4.pt" if args.hadamard_block_size == 64 else f"mtp_w4_h{args.hadamard_block_size}.pt"
        mtp_file = comp_dir / mtp_tag
        if mtp_file.is_file():
            mtp_packed = torch.load(mtp_file, map_location="cpu", weights_only=True)
        else:
            mtp_packed = _gptq_calibrate_mtp(
                model,
                base_dir,
                ds,
                group_size=64,
                hadamard_block_size=args.hadamard_block_size,
                actorder="static",
                dampening_frac=args.dampening_frac,
                max_calib_samples=64,
                quantize_fc_w8=args.quantize_lm_head_w8,
            )
            torch.save(mtp_packed, mtp_file)

    if args.quantize_vision:
        vis_tag = (
            "vision_w4.pt" if args.hadamard_block_size == 64 else f"vision_w4_h{args.hadamard_block_size}.pt"
        )
        vis_file = comp_dir / vis_tag
        if vis_file.is_file():
            vision_packed = torch.load(vis_file, map_location="cpu", weights_only=True)
        else:
            vision_packed = _gptq_calibrate_vision(
                model,
                processor,
                Path(args.vision_calib_dir),
                group_size=64,
                hadamard_block_size=args.hadamard_block_size,
                actorder="static",
                dampening_frac=args.dampening_frac,
            )
            torch.save(vision_packed, vis_file)

    # 4. Build Ternary Candidate Bank (`hgptq` or `catq`)
    bank_dir = work_dir / "bank"
    all_opt_specs = [args.ternary_option, *list(args.extra_options)]
    if not (bank_dir / "manifest.json").is_file():
        if args.algo == "hgptq":
            log_event(
                "TERNARY_HGPTQ_BANK_START",
                model=args.model,
                options=all_opt_specs,
                hadamard=args.hadamard_block_size,
            )
            build_rco_bank(
                model,
                calib_rows,
                all_opt_specs,
                bank_dir,
                hadamard_block_size=args.hadamard_block_size,
                dampening_frac=args.dampening_frac,
                propagate_option_idx=0,
                rotate_weights_in_place=True,
            )
        else:
            log_event(
                "TERNARY_CATQ_BANK_START",
                model=args.model,
                option=args.ternary_option,
                extra_options=args.extra_options,
                hadamard=args.hadamard_block_size,
                window_size=args.window_size,
                stride=args.stride,
                epochs=args.catq_epochs,
                lora_rank=args.lora_rank,
            )
            build_catq_bank(
                model,
                calib_rows,
                args.ternary_option,
                bank_dir,
                extra_option_specs=args.extra_options,
                hadamard_block_size=args.hadamard_block_size,
                window_size=args.window_size,
                stride=args.stride,
                fill_window_size=args.fill_window_size,
                epochs=args.catq_epochs,
                batch_size=args.catq_batch_size,
                grad_accum_steps=args.catq_grad_accum,
                lora_rank=args.lora_rank,
                lm_lr=args.lm_lr,
                lora_lr=args.lora_lr,
                overlap_lr_mult=args.overlap_lr_mult,
                init_scale_mode=args.init_scale_mode,
                init_round_thd=args.init_round_thd,
                s0=args.s0,
                ste_sharpness=args.ste_sharpness,
                gamma=args.gamma,
                phi_x_n=args.phi_x_n,
                loss_function=args.catq_loss,
                dampening_frac=args.dampening_frac,
                seed=args.seed,
                sens_lr_mult=args.catq_sens_lr_mult,
                sens_rank_mult=args.catq_sens_rank_mult,
                coopt_bf16=args.catq_coopt_bf16,
                coopt_lr=args.catq_coopt_lr,
                cos_loss_weight=args.catq_cos_weight,
                commit_loss_weight=args.catq_commit_loss_weight,
            )
        del model
        if torch.cuda.is_available():
            torch.cuda.empty_cache()
        model = cls.from_pretrained(str(base_dir), dtype=torch.bfloat16, device_map={"": device})
        model.eval()

    clean_bf16_backup: dict[str, torch.Tensor] = {}
    text_m_ref, text_pref = get_text_model(model)
    for sub_name, sub_mod in text_m_ref.named_modules():
        w = getattr(sub_mod, "weight", None)
        if not isinstance(w, nn.Parameter):
            continue
        leaf = sub_name.rsplit(".", 1)[-1]
        if "norm" in leaf.lower() or leaf in ("in_proj_a", "in_proj_b"):
            clean_bf16_backup[f"{text_pref}.{sub_name}.weight"] = w.detach().to(torch.bfloat16).cpu().clone()

    # 5. Run E2E QAT on pure ternary (`all_low`)
    active_bank_dir = bank_dir
    low_qat_summary: dict | None = None
    if args.lsq_qat:
        import hashlib

        manifest_raw, candidates_raw = load_rco_bank(bank_dir)
        lsq_mode = "trits" if args.lsq_qat_trits else "frozen"
        low_state_file = work_dir / (
            f"all_low_lsq_{lsq_mode}_b{int(args.lsq_qat_blend_bank)}"
            f"_lr{args.lsq_qat_latent_lr:g}_e{args.lsq_qat_epochs}_m{args.lsq_qat_max_steps}_state.pt"
        )
        if low_state_file.is_file():
            low_qat = torch.load(low_state_file, map_location="cpu", weights_only=True)
        else:
            corpus_sig = hashlib.sha256()
            for cp in args.lsq_qat_corpora:
                p_obj = Path(cp).resolve()
                st_info = p_obj.stat() if p_obj.is_file() else None
                corpus_sig.update(
                    f"{p_obj}|{st_info.st_size if st_info else -1}|{st_info.st_mtime_ns if st_info else -1}\n".encode()
                )
            corpus_hash = corpus_sig.hexdigest()[:12]
            corpus_cache = shared_dir / (
                f"packed_qat_{corpus_hash}_s{args.lsq_qat_seq_len}_v{args.lsq_qat_val_docs}_seed{args.seed}.pt"
            )
            if corpus_cache.is_file():
                c_bundle = torch.load(corpus_cache, map_location="cpu", weights_only=True)
                train_chunks, val_chunks = c_bundle["train_chunks"], c_bundle["val_chunks"]
            else:
                train_chunks, val_chunks, c_meta = build_packed_qat_corpus(
                    processor.tokenizer,
                    args.lsq_qat_corpora,
                    seq_len=args.lsq_qat_seq_len,
                    val_docs=args.lsq_qat_val_docs,
                    seed=args.seed,
                )
                torch.save(
                    {"train_chunks": train_chunks, "val_chunks": val_chunks, "meta": c_meta},
                    corpus_cache,
                )
            teacher_model = cls.from_pretrained(str(base_dir), dtype=torch.bfloat16, device_map={"": device})
            teacher_model.eval()
            opt0 = manifest_raw["options"][0]
            try:
                low_qat = run_e2e_ternary_qat(
                    model,
                    teacher_model,
                    train_chunks,
                    val_chunks,
                    group_size=int(opt0["group_size"]),
                    hadamard_block_size=int(
                        manifest_raw.get("hadamard_block_size", args.hadamard_block_size)
                    ),
                    bank_candidates=candidates_raw,
                    candidate_choice_idx=0,
                    blend_bank_codes=args.lsq_qat_blend_bank,
                    train_trits=args.lsq_qat_trits,
                    train_scales=True,
                    train_norms=True,
                    train_gdn_gates=True,
                    train_gdn_state=True,
                    num_epochs=args.lsq_qat_epochs,
                    max_steps=args.lsq_qat_max_steps,
                    batch_size=args.lsq_qat_batch_size,
                    micro_batch_size=args.lsq_qat_micro_batch_size,
                    latent_lr=args.lsq_qat_latent_lr,
                    scale_lr=args.lsq_qat_scale_lr,
                    norm_lr=args.norm_lr,
                    eval_every_steps=args.lsq_qat_eval_every,
                    seed=args.seed,
                )
            finally:
                del teacher_model
                if torch.cuda.is_available():
                    torch.cuda.empty_cache()
            torch.save(low_qat, low_state_file)
        low_qat_summary = {
            "mode": "lsq_discrete" if args.lsq_qat_trits else "lsq_frozen_trits",
            "init_val_kl": low_qat["init_val_kl"],
            "best_val_kl": low_qat["best_val_kl"],
            "best_step": low_qat.get("best_step", 0),
            "init_ternary_stats": low_qat.get("init_ternary_stats"),
            "final_ternary_stats": low_qat.get("final_ternary_stats"),
            "history": low_qat.get("history", []),
        }
    elif args.scale_qat and qat_train_rows:
        manifest_raw, candidates_raw = load_rco_bank(bank_dir)
        low_state_file = work_dir / "all_low_scale_qat_state.pt"
        if low_state_file.is_file():
            low_qat = torch.load(low_state_file, map_location="cpu", weights_only=True)
        else:
            low_qat = run_e2e_scale_qat(
                model,
                None,
                manifest_raw,
                candidates_raw,
                [0] * len(manifest_raw["groups"]),
                train_rows=qat_train_rows,
                val_rows=search_rows[: min(32, len(search_rows))],
                val_teacher_states=teacher_states[: min(32, len(teacher_states))],
                train_teacher_states=qat_teacher_states,
                num_epochs=args.scale_qat_epochs,
                batch_size=args.scale_qat_batch_size,
                lr=args.scale_qat_lr,
                norm_lr=args.norm_lr,
                anchor_wd=0.02,
                train_scales_max_bits=2,
                train_norms=True,
                train_gdn_gates=True,
                seed=args.seed,
            )
            torch.save(low_qat, low_state_file)
        low_qat_summary = {
            "init_val_kl": low_qat["init_val_kl"],
            "best_val_kl": low_qat["best_val_kl"],
            "history": low_qat.get("history", []),
        }

        if args.extra_options and args.budgets:
            active_bank_dir = work_dir / "bank_opt"
            if not (active_bank_dir / "manifest.json").is_file():
                if active_bank_dir.exists():
                    shutil.rmtree(active_bank_dir)
                shutil.copytree(bank_dir, active_bank_dir)
                for layer_pt in sorted((active_bank_dir / "layers").glob("layer_*.pt")):
                    l_data = torch.load(layer_pt, map_location="cpu", weights_only=True)
                    for m_name, cand_list in l_data.items():
                        if m_name in low_qat["scale_overrides"]:
                            cand_list[0]["scales"] = (
                                low_qat["scale_overrides"][m_name].to(torch.bfloat16).cpu()
                            )
                    torch.save(l_data, layer_pt)
            with torch.no_grad():
                for full_k, new_w in low_qat["bf16_overrides"].items():
                    if full_k.endswith(".weight"):
                        mod = model.get_submodule(full_k[:-7])
                        mod.weight.copy_(new_w.to(device=mod.weight.device, dtype=mod.weight.dtype))

    # 6. Optional Mixed-Precision W1.58/W4 RCO Search
    manifest_act, candidates_act = load_rco_bank(active_bank_dir)
    n_groups = len(manifest_act["groups"])
    n_opts = len(manifest_act["options"])
    if args.extra_options and args.budgets:
        if (active_bank_dir / "allocations.json").is_file():
            allocations = json.loads((active_bank_dir / "allocations.json").read_text())
        else:
            high_kl_chunk = (
                1024
                if (torch.cuda.is_available() and torch.cuda.mem_get_info(device)[0] > 40 * (1024**3))
                else 128
            )
            allocations = run_rco_search_on_bank(
                model,
                active_bank_dir,
                search_rows,
                args.budgets,
                steps=args.rco_steps,
                gumbel_samples=args.gumbel_samples,
                lr=args.rco_lr,
                seed=args.seed,
                teacher_states=teacher_states,
                kl_chunk_size=high_kl_chunk,
            )
    else:
        allocations = {
            "all_low": {
                "fraction": 0.0,
                "choices": [0] * n_groups,
                "total_bytes": int(manifest_act["all_low_bytes"]),
                "search_kl": low_qat_summary["best_val_kl"] if low_qat_summary else 0.0,
            }
        }
        if n_opts > 1:
            allocations["all_high"] = {
                "fraction": 1.0,
                "choices": [n_opts - 1] * n_groups,
                "total_bytes": int(manifest_act["all_high_bytes"]),
                "search_kl": 0.0,
            }
        (active_bank_dir / "allocations.json").write_text(json.dumps(allocations, indent=2) + "\n")

    # 7. Assemble vLLM-compatible compressed-tensors checkpoints (no GGUF)
    assembled_receipts: dict[str, dict] = {}
    if args.assemble:
        to_assemble = list(allocations.keys()) if "all" in args.assemble else list(args.assemble)
        low_st_cached = (
            torch.load(work_dir / "all_low_scale_qat_state.pt", map_location="cpu", weights_only=True)
            if (work_dir / "all_low_scale_qat_state.pt").is_file()
            else None
        )
        for name in to_assemble:
            is_pre_qat = name == "all_low_pre_qat"
            alloc_key = "all_low" if is_pre_qat else name
            if alloc_key not in allocations:
                raise ValueError(f"Unknown allocation {name!r}; available: {sorted(allocations)}")
            choices = allocations[alloc_key]["choices"]
            src_bank_for_ckpt = bank_dir if is_pre_qat else active_bank_dir
            out_ckpt = work_dir / "checkpoints" / name
            if out_ckpt.exists():
                rcp_file = out_ckpt / "rco_manifest.json"
                if rcp_file.is_file():
                    assembled_receipts[name] = json.loads(rcp_file.read_text())
                continue

            code_overrides = None
            scale_overrides = None
            bf16_overrides = (
                torch.load(bank_dir / "catq_bf16_overrides.pt", map_location="cpu", weights_only=True)
                if (bank_dir / "catq_bf16_overrides.pt").is_file()
                else None
            )
            if args.lsq_qat and name == "all_low" and not is_pre_qat and low_st_cached is not None:
                code_overrides = low_st_cached.get("code_overrides") or None
                scale_overrides = low_st_cached.get("scale_overrides")
                bf16_overrides = low_st_cached.get("bf16_overrides")
                if scale_overrides is None or bf16_overrides is None:
                    raise ValueError(
                        f"Cached LSQ-QAT state is missing required keys ('scale_overrides'/'bf16_overrides'): "
                        f"found {sorted(low_st_cached.keys())}"
                    )
            elif args.scale_qat and qat_train_rows and not is_pre_qat and not name.endswith("_sensitivity"):
                state_file = work_dir / f"{name}_scale_qat_state.pt"
                if name == "all_low" and low_st_cached is not None:
                    st = low_st_cached
                elif state_file.is_file():
                    st = torch.load(state_file, map_location="cpu", weights_only=True)
                else:
                    is_all_high = name == "all_high"
                    with torch.no_grad():
                        for full_k, orig_w in clean_bf16_backup.items():
                            mod = model.get_submodule(full_k[:-7])
                            mod.weight.copy_(orig_w.to(device=mod.weight.device, dtype=mod.weight.dtype))
                    st = run_e2e_scale_qat(
                        model,
                        None,
                        manifest_act,
                        candidates_act,
                        choices,
                        train_rows=qat_train_rows,
                        val_rows=search_rows[: min(32, len(search_rows))],
                        val_teacher_states=teacher_states[: min(32, len(teacher_states))],
                        train_teacher_states=qat_teacher_states,
                        num_epochs=1,
                        batch_size=args.scale_qat_batch_size,
                        lr=0.0 if is_all_high else args.scale_qat_lr * 0.5,
                        norm_lr=args.norm_lr,
                        anchor_wd=0.02,
                        train_scales_max_bits=0 if is_all_high else 2,
                        train_norms=True,
                        train_gdn_gates=True,
                        seed=args.seed,
                    )
                    torch.save(st, state_file)
                scale_overrides = st["scale_overrides"]
                bf16_overrides = st["bf16_overrides"]

            receipt = assemble_rco_checkpoint(
                base_dir,
                src_bank_for_ckpt,
                choices,
                out_ckpt,
                model_key=args.model if args.model in ("0.8b", "2b", "4b", "9b", "27b") else None,
                allocation_name=name,
                mtp_packed=mtp_packed,
                vision_packed=vision_packed,
                lm_head_packed=lm_head_packed,
                code_overrides=code_overrides,
                scale_overrides=scale_overrides,
                bf16_overrides=bf16_overrides,
                quantize_lm_head_w8=args.quantize_lm_head_w8,
                component_group_size=64,
            )
            assembled_receipts[name] = receipt

    if args.lsq_qat and (work_dir / "all_low_scale_qat_state.pt").is_file():
        st_post = torch.load(work_dir / "all_low_scale_qat_state.pt", map_location="cpu", weights_only=True)
        for m_name, new_c in (st_post.get("code_overrides") or {}).items():
            if m_name in candidates_act:
                candidates_act[m_name][0]["codes"] = new_c
                candidates_act[m_name][0]["zero_density"] = float((new_c == 0).float().mean().item())
        for m_name, new_s in (st_post.get("scale_overrides") or {}).items():
            if m_name in candidates_act:
                candidates_act[m_name][0]["scales"] = new_s

    bitcos_all_low = summarize_ternary_allocation(manifest_act, candidates_act, [0] * n_groups)
    summary = {
        "schema_version": 1,
        "model": args.model,
        "hub_id": hub_id,
        "algo": args.algo,
        "ternary_option": args.ternary_option,
        "extra_options": list(args.extra_options),
        "hadamard_block_size": args.hadamard_block_size,
        "calib": str(calib_path),
        "scale_qat": low_qat_summary,
        "bitcos_all_low": {k: v for k, v in bitcos_all_low.items() if k != "matrices"}
        if bitcos_all_low
        else None,
        "assembled": assembled_receipts,
    }
    (work_dir / "ternary_summary.json").write_text(json.dumps(summary, indent=2) + "\n")
    run_done(work_dir=str(work_dir), algo=args.algo, model=args.model)
    return summary
