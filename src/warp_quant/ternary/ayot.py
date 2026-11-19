"""AYOT ('Attend to Your Own Thoughts', `arXiv:2608.01078`) self-generated CoT calibration builder."""

from __future__ import annotations

import argparse
import concurrent.futures
import json
import time
import urllib.request
from pathlib import Path
from typing import Any

import torch
from transformers import AutoProcessor

from warp_quant.cachepath import resolve_snapshot
from warp_quant.data import normalize_messages, sha256
from warp_quant.lablog import log_event, run_done
from warp_quant.models import model_class, resolve


def extract_prompt_prefix(conversation: list[dict[str, Any]] | None) -> list[dict[str, Any]] | None:
    """Strip the trailing assistant message(s) so the target model generates its own CoT + answer."""
    if not conversation or not isinstance(conversation, list):
        return None
    if not all(isinstance(m, dict) and ("role" in m or "from" in m) for m in conversation):
        return None
    try:
        msgs = normalize_messages(conversation)
    except (KeyError, TypeError, ValueError):
        return None
    while msgs and msgs[-1]["role"] == "assistant":
        msgs.pop()
    if not msgs or msgs[-1]["role"] not in ("user", "tool"):
        return None
    return msgs


def format_completion_into_assistant_content(raw_text: str) -> str:
    """Normalize a raw completion following `<|im_start|>assistant\\n` into message `content`."""
    txt = raw_text
    for eos in ("<|im_end|>", "<|endoftext|>"):
        if eos in txt:
            txt = txt.split(eos, 1)[0]
    stripped = txt.lstrip()
    # Qwen3.5 / 3.6 / 3.8 generation prompts often open `<think>\n` inside the prompt itself:
    # if `</think>` appears without an opening `<think>`, prepend `<think>\n` so chat template preserves it.
    if "</think>" in stripped and not stripped.startswith("<think>"):
        txt = "<think>\n" + stripped
    return txt.strip()


def _complete_via_vllm_api(
    api_url: str,
    model_name: str,
    prompt_str: str,
    *,
    max_tokens: int,
    temperature: float,
    top_p: float,
    top_k: int,
    seed: int,
    timeout: int = 600,
) -> str:
    url = api_url.rstrip("/") + "/completions"
    payload = {
        "model": model_name,
        "prompt": prompt_str,
        "max_tokens": max_tokens,
        "temperature": temperature,
        "top_p": top_p,
        "top_k": top_k,
        "seed": seed,
        "stop": ["<|im_end|>", "<|endoftext|>"],
    }
    req = urllib.request.Request(
        url,
        data=json.dumps(payload).encode("utf-8"),
        headers={"Content-Type": "application/json", "Authorization": "Bearer EMPTY"},
        method="POST",
    )
    with urllib.request.urlopen(req, timeout=timeout) as resp:
        body = json.loads(resp.read().decode("utf-8"))
    return str(body["choices"][0]["text"])


@torch.no_grad()
def generate_ayot_calibration(
    *,
    model_key_or_path: str,
    source_calib: Path | str,
    output_jsonl: Path | str,
    num_samples: int = 512,
    max_prompt_tokens: int = 1536,
    max_new_tokens: int = 2560,
    temperature: float = 0.7,
    top_p: float = 0.95,
    top_k: int = 20,
    batch_size: int = 16,
    concurrency: int = 64,
    api_url: str | None = None,
    api_model: str | None = None,
    seed: int = 42,
) -> dict[str, Any]:
    """Generate self-CoT calibration traces from the target model without touching frozen `data/` files."""
    src_path = Path(source_calib).resolve()
    out_path = Path(output_jsonl).resolve()
    data_root = (Path(__file__).resolve().parents[3] / "data").resolve()
    if out_path.is_relative_to(data_root):
        raise ValueError(f"Refusing to write AYOT calibration inside frozen data/ directory: {out_path}")

    hub_id, info = resolve(model_key_or_path)
    base_dir = (
        Path(hub_id)
        if Path(hub_id).exists()
        else Path(resolve_snapshot(hub_id, revision=info.get("hub_revision")))
    )
    processor = AutoProcessor.from_pretrained(str(base_dir))
    tokenizer = processor.tokenizer

    raw_rows: list[dict[str, Any]] = []
    with src_path.open(encoding="utf-8") as f:
        for line in f:
            if len(raw_rows) >= num_samples:
                break
            rec = json.loads(line)
            msgs = rec.get("messages") or rec.get("conversations")
            prefix = extract_prompt_prefix(msgs)
            if prefix is None:
                continue
            raw_rows.append(
                {
                    "prefix": prefix,
                    "domain": rec.get("domain", "chat"),
                    "source": rec.get("source", "calib-cascade-v1"),
                }
            )

    if not raw_rows:
        raise ValueError(f"No valid prompt prefixes extracted from {src_path}")

    prompts: list[str] = []
    valid_rows: list[dict[str, Any]] = []
    for rec in raw_rows:
        p_txt = processor.apply_chat_template(rec["prefix"], tokenize=False, add_generation_prompt=True)
        enc_ids = tokenizer(p_txt, add_special_tokens=False)["input_ids"]
        if len(enc_ids) > max_prompt_tokens:
            # Keep tail of prompt if overly long, or skip if single huge turn breaks template
            continue
        prompts.append(p_txt)
        valid_rows.append(rec)

    if not prompts:
        raise ValueError("All prompt prefixes exceeded max_prompt_tokens")

    t0 = time.time()
    log_event(
        "AYOT_GENERATE_START",
        model=hub_id,
        prompts=len(prompts),
        max_new_tokens=max_new_tokens,
        mode="vllm_api" if api_url else "hf_generate",
    )

    completions: list[str] = [""] * len(prompts)
    if api_url:
        eff_model = api_model or hub_id

        def _worker(idx_p: tuple[int, str]) -> tuple[int, str]:
            idx, prm = idx_p
            text = _complete_via_vllm_api(
                api_url,
                eff_model,
                prm,
                max_tokens=max_new_tokens,
                temperature=temperature,
                top_p=top_p,
                top_k=top_k,
                seed=seed + idx,
            )
            return idx, text

        with concurrent.futures.ThreadPoolExecutor(max_workers=max(concurrency, 1)) as pool:
            for idx, txt in pool.map(_worker, enumerate(prompts)):
                completions[idx] = txt
    else:
        device = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")
        cls = model_class(str(base_dir))
        model = cls.from_pretrained(str(base_dir), dtype=torch.bfloat16, device_map={"": device})
        model.eval()
        tokenizer.padding_side = "left"
        if tokenizer.pad_token_id is None:
            tokenizer.pad_token_id = tokenizer.eos_token_id

        order = sorted(range(len(prompts)), key=lambda i: len(prompts[i]))
        for b0 in range(0, len(order), batch_size):
            b_idxs = order[b0 : b0 + batch_size]
            b_prompts = [prompts[i] for i in b_idxs]
            enc = tokenizer(b_prompts, return_tensors="pt", padding=True, add_special_tokens=False).to(device)
            in_len = enc["input_ids"].shape[1]
            out_ids = model.generate(
                **enc,
                max_new_tokens=max_new_tokens,
                do_sample=temperature > 0.0,
                temperature=max(temperature, 1e-5),
                top_p=top_p,
                top_k=top_k,
                pad_token_id=tokenizer.pad_token_id,
                eos_token_id=tokenizer.eos_token_id,
            )
            for loc_i, orig_i in enumerate(b_idxs):
                gen_slice = out_ids[loc_i, in_len:]
                completions[orig_i] = tokenizer.decode(gen_slice, skip_special_tokens=False)
        del model
        if torch.cuda.is_available():
            torch.cuda.empty_cache()

    out_path.parent.mkdir(parents=True, exist_ok=True)
    written = 0
    total_chars = 0
    with out_path.open("w", encoding="utf-8") as f:
        for rec, raw_comp in zip(valid_rows, completions, strict=True):
            content = format_completion_into_assistant_content(raw_comp)
            if not content:
                continue
            conv = [*rec["prefix"], {"role": "assistant", "content": content}]
            row_out = {
                "conversations": conv,
                "domain": rec["domain"],
                "source": rec["source"],
                "generator": f"ayot:{hub_id}",
            }
            f.write(json.dumps(row_out, ensure_ascii=False) + "\n")
            written += 1
            total_chars += len(content)

    prov = {
        "schema_version": 1,
        "generator": hub_id,
        "source_calib": str(src_path),
        "source_sha256": sha256(src_path),
        "output_jsonl": str(out_path),
        "output_sha256": sha256(out_path),
        "rows_written": written,
        "total_assistant_chars": total_chars,
        "sampling": {
            "temperature": temperature,
            "top_p": top_p,
            "top_k": top_k,
            "max_new_tokens": max_new_tokens,
            "seed": seed,
        },
        "elapsed_s": round(time.time() - t0, 2),
    }
    out_path.with_suffix(".provenance.json").write_text(json.dumps(prov, indent=2) + "\n")
    log_event("AYOT_GENERATE_DONE", **prov)
    return prov


def add_ayot_subparser(subparsers: argparse._SubParsersAction) -> None:
    p = subparsers.add_parser(
        "ayot",
        help="Generate target-model self-CoT calibration traces ('Attend to Your Own Thoughts', ScaleQ-1.58)",
    )
    p.add_argument("--model", default="2b", help="Model key or HF repo/path")
    p.add_argument(
        "--source-calib", default="data/calib-cascade-v1.jsonl", help="Read-only prompt source JSONL"
    )
    p.add_argument("--output-jsonl", required=True, help="Output JSONL path (must be outside data/)")
    p.add_argument("--num-samples", type=int, default=512)
    p.add_argument("--max-prompt-tokens", type=int, default=1536)
    p.add_argument("--max-new-tokens", type=int, default=2560)
    p.add_argument("--temperature", type=float, default=0.7)
    p.add_argument("--top-p", type=float, default=0.95)
    p.add_argument("--top-k", type=int, default=20)
    p.add_argument("--batch-size", type=int, default=16)
    p.add_argument("--concurrency", type=int, default=64)
    p.add_argument(
        "--api-url", default=None, help="Optional running vLLM /v1 base URL (e.g. http://127.0.0.1:8000/v1)"
    )
    p.add_argument("--api-model", default=None, help="Served model name for --api-url")
    p.add_argument("--seed", type=int, default=42)


def run_ayot_cli(args: argparse.Namespace) -> None:
    prov = generate_ayot_calibration(
        model_key_or_path=args.model,
        source_calib=args.source_calib,
        output_jsonl=args.output_jsonl,
        num_samples=args.num_samples,
        max_prompt_tokens=args.max_prompt_tokens,
        max_new_tokens=args.max_new_tokens,
        temperature=args.temperature,
        top_p=args.top_p,
        top_k=args.top_k,
        batch_size=args.batch_size,
        concurrency=args.concurrency,
        api_url=args.api_url,
        api_model=args.api_model,
        seed=args.seed,
    )
    run_done(output_jsonl=prov["output_jsonl"], rows=prov["rows_written"])
