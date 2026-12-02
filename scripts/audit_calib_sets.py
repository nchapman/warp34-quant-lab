"""Audit calibration sets under the exact runner rendering + head-window tokenization.

Compares what the quantizer actually sees (first N rows, head window at L tokens) across
calibration JSONLs: mid-`<think>` truncation, final-answer coverage, empty-think
(thinking=False) share, token budget split, and domain/mode mix. Also emits kept-Hessian-
token totals for exact arm budgets (`--budget PATH:N:L`) so token-matched controls are
re-derivable from the receipt.

Row states at window L (head truncation):
  complete       whole stored row fits, and its last think span (if any) is closed
  partial_final  window cuts inside the final answer (after the last close tag)
  mid_think      window cuts inside the last think span: zero final-answer tokens
  unclosed_think row fits the window but the source itself ends inside an unclosed think
  pre_think      window cuts before the last think span opens
  no_think_cut   row has no think span and the window cuts it

Usage:
  HF_HUB_OFFLINE=1 uv run --no-sync python scripts/audit_calib_sets.py \
    --files data/calib-cascade-v1.jsonl out/calib/calib-qwen-strata-v1.jsonl \
            data/calib-cascade-qwenfinals.jsonl \
    --rows 769 --calib-rows 512 --lengths 2048 4096 \
    --budget data/calib-cascade-v1.jsonl:999:4096 \
             out/calib/calib-qwen-strata-v1.jsonl:999:4096 \
             data/calib-cascade-v1.jsonl:622:4096 \
    --out out/calib/calib_set_audit.json
"""

from __future__ import annotations

import argparse
import collections
import json
import os
from pathlib import Path
from typing import Any

os.environ.setdefault("HF_HUB_OFFLINE", "1")

from transformers import AutoProcessor  # noqa: E402

from warp_quant.data import normalize_messages, render_conversation  # noqa: E402
from warp_quant.models import needs_trust_remote_code  # noqa: E402

THINK_OPEN = "<" + "think>"  # assembled: the literal open tag gets stripped in transit
THINK_CLOSE = "</" + "think>"


def load_paired_records(path: str, rows: int) -> list[tuple[dict, dict]]:
    """Load (raw, normalized-record) pairs with the runner's exact skip rules.

    Mirrors warp_quant.data.load_jsonl_calib_records (skip malformed JSON, non-dict
    lines, and rows without messages/conversations) while keeping the raw row aligned
    with its record, so domain/thinking_mode labels can never desync.
    """
    pairs: list[tuple[dict, dict]] = []
    with Path(path).open(encoding="utf-8") as f:
        for line_no, line in enumerate(f, start=1):
            if not line.strip():
                continue
            try:
                r = json.loads(line)
            except json.JSONDecodeError:
                print(f"[audit] WARNING: skipping malformed JSONL line {line_no} in {path}", flush=True)
                continue
            if not isinstance(r, dict):
                continue
            msgs = r.get("messages") or r.get("conversations")
            if not msgs:
                continue
            rec: dict[str, Any] = {"messages": normalize_messages(msgs)}
            if r.get("tools"):
                rec["tools"] = r["tools"]
            if r.get("thinking_mode"):
                rec["thinking_mode"] = str(r["thinking_mode"])
            if r.get("reasoning_effort"):
                rec["reasoning_effort"] = str(r["reasoning_effort"])
            pairs.append((r, rec))
            if len(pairs) >= rows:
                break
    if not pairs:
        raise ValueError(f"{path}: no usable calibration records in the first {rows} accepted rows")
    return pairs


def render_row(processor, rec: dict) -> str:
    return render_conversation(
        processor,
        rec["messages"],
        tools=rec.get("tools"),
        thinking_mode=rec.get("thinking_mode"),
        reasoning_effort=rec.get("reasoning_effort"),
    )


def char_to_token_offset(tokenizer, text: str, pos: int) -> int:
    if pos <= 0:
        return 0
    return len(tokenizer(text[:pos], add_special_tokens=False)["input_ids"])


def window_state(total: int, kept: int, open_tok: int | None, close_tok: int | None, unclosed: bool) -> str:
    if unclosed:
        if total <= kept:
            return "unclosed_think"
        return "mid_think" if kept > (open_tok or 0) else "pre_think"
    if total <= kept:
        return "complete"
    if open_tok is not None and close_tok is not None and open_tok < kept < close_tok:
        return "mid_think"
    if close_tok is not None and kept >= close_tok:
        return "partial_final"
    return "pre_think" if open_tok is not None else "no_think_cut"


def audit_file(processor, path: str, rows: int, calib_rows: int, lengths: list[int]) -> dict:
    tokenizer = processor.tokenizer
    pairs = load_paired_records(path, rows)

    per_row = []
    for i, (raw, rec) in enumerate(pairs):
        text = render_row(processor, rec)
        total = len(tokenizer(text, add_special_tokens=False)["input_ids"])

        open_pos = text.rfind(THINK_OPEN)
        close_pos = text.rfind(THINK_CLOSE)
        unclosed = open_pos > close_pos  # last think opened but never closed in the source
        empty_think = (
            close_pos > open_pos >= 0 and text[open_pos + len(THINK_OPEN) : close_pos].strip() == ""
        )
        open_tok = char_to_token_offset(tokenizer, text, open_pos) if open_pos >= 0 else None
        close_tok = (
            char_to_token_offset(tokenizer, text, close_pos + len(THINK_CLOSE)) if close_pos >= 0 else None
        )

        row = {
            "idx": i,
            "domain": raw.get("domain", "?"),
            "thinking_mode": raw.get("thinking_mode") or ("inline" if open_pos >= 0 else "none"),
            "total_tokens": total,
            "empty_think": bool(empty_think),
            "has_think": open_pos >= 0,
            "unclosed_think": unclosed,
            "windows": {},
        }
        for L in lengths:
            kept = min(total, L)
            row["windows"][str(L)] = {
                "state": window_state(total, kept, open_tok, close_tok, unclosed),
                "kept_tokens": kept,
            }
        per_row.append(row)

    out = {"path": path, "rows_audited": len(per_row), "calib_rows": calib_rows, "lengths": {}}
    for L in lengths:
        for scope, subset in (("all_rows", per_row), ("calib_rows", per_row[:calib_rows])):
            states = collections.Counter(r["windows"][str(L)]["state"] for r in subset)
            n = len(subset)
            kept_total = sum(r["windows"][str(L)]["kept_tokens"] for r in subset)
            by_domain = collections.defaultdict(collections.Counter)
            for r in subset:
                by_domain[r["domain"]][r["windows"][str(L)]["state"]] += 1
            out["lengths"].setdefault(str(L), {})[scope] = {
                "n": n,
                "states": dict(states),
                "mid_think_pct": round(100 * states["mid_think"] / n, 2),
                "unclosed_think_pct": round(100 * states["unclosed_think"] / n, 2),
                "complete_pct": round(100 * states["complete"] / n, 2),
                "reaches_final_pct": round(100 * (states["complete"] + states["partial_final"]) / n, 2),
                "empty_think_pct": round(100 * sum(r["empty_think"] for r in subset) / n, 2),
                "kept_tokens": kept_total,
                "padding_waste_pct": round(100 * (1 - kept_total / (n * L)), 2),
                "mid_think_by_domain": {
                    d: {
                        "n": sum(c.values()),
                        "mid_think": c["mid_think"],
                        "pct": round(100 * c["mid_think"] / sum(c.values()), 1),
                    }
                    for d, c in sorted(by_domain.items())
                },
            }
    out["domain_counts_calib_rows"] = dict(collections.Counter(r["domain"] for r in per_row[:calib_rows]))
    out["mode_counts_calib_rows"] = dict(collections.Counter(r["thinking_mode"] for r in per_row[:calib_rows]))

    # Token budget split on the calib_rows head window at the smallest length.
    L = min(lengths)
    prompt_tok = think_tok = final_tok = 0
    for r, (_raw, rec) in zip(per_row[:calib_rows], pairs[:calib_rows]):
        text = render_row(processor, rec)
        open_pos = text.rfind(THINK_OPEN)
        close_pos = text.rfind(THINK_CLOSE)
        kept = min(r["total_tokens"], L)
        if open_pos >= 0 and close_pos > open_pos:
            o = char_to_token_offset(tokenizer, text, open_pos)
            c = char_to_token_offset(tokenizer, text, close_pos + len(THINK_CLOSE))
            prompt_tok += min(o, kept)
            think_tok += max(0, min(c, kept) - min(o, kept))
            final_tok += max(0, kept - min(c, kept))
        elif open_pos >= 0:  # unclosed think: CoT runs to the end of the stored row
            o = char_to_token_offset(tokenizer, text, open_pos)
            prompt_tok += min(o, kept)
            think_tok += max(0, kept - min(o, kept))
        else:
            prompt_tok += kept
    tot = prompt_tok + think_tok + final_tok
    out["budget_split_at_min_len"] = {
        "length": L,
        "prompt_tokens": prompt_tok,
        "think_tokens": think_tok,
        "final_tokens": final_tok,
        "prompt_pct": round(100 * prompt_tok / tot, 1) if tot else None,
        "think_pct": round(100 * think_tok / tot, 1) if tot else None,
        "final_pct": round(100 * final_tok / tot, 1) if tot else None,
    }
    return out


def token_budget(processor, spec: str) -> dict:
    """Kept-Hessian-token total for an exact arm budget `PATH:N:L` (head window)."""
    path, n_s, l_s = spec.rsplit(":", 2)
    n, L = int(n_s), int(l_s)
    if n < 1 or L < 1:
        raise ValueError(f"--budget {spec}: N and L must be >= 1")
    tokenizer = processor.tokenizer
    kept = 0
    for _raw, rec in load_paired_records(path, n):
        text = render_row(processor, rec)
        kept += min(len(tokenizer(text, add_special_tokens=False)["input_ids"]), L)
    return {
        "path": path,
        "num_samples": n,
        "max_seq_length": L,
        "kept_tokens": kept,
        "fill_pct": round(100 * kept / (n * L), 2),
    }


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--files", nargs="+", required=True)
    ap.add_argument("--model", default="Qwen/Qwen3.5-2B")
    ap.add_argument("--rows", type=int, default=769)
    ap.add_argument("--calib-rows", type=int, default=512)
    ap.add_argument("--lengths", type=int, nargs="+", default=[2048, 4096])
    ap.add_argument("--budget", nargs="*", default=[], metavar="PATH:N:L", help="Kept-token totals for exact arm budgets")
    ap.add_argument("--out", default="out/calib/calib_set_audit.json")
    args = ap.parse_args()
    if args.rows < 1 or args.calib_rows < 1:
        raise ValueError("--rows and --calib-rows must be >= 1")

    processor = AutoProcessor.from_pretrained(args.model, trust_remote_code=needs_trust_remote_code(args.model))
    result: dict[str, Any] = {}
    for f in args.files:
        print(f"[audit] {f}", flush=True)
        result[f] = audit_file(processor, f, args.rows, args.calib_rows, args.lengths)
        s = result[f]["lengths"][str(min(args.lengths))]["calib_rows"]
        print(
            f"  @ {min(args.lengths)}: mid_think={s['mid_think_pct']}% unclosed={s['unclosed_think_pct']}% "
            f"complete={s['complete_pct']}% empty_think={s['empty_think_pct']}% waste={s['padding_waste_pct']}%",
            flush=True,
        )
    if args.budget:
        result["token_budgets"] = [token_budget(processor, spec) for spec in args.budget]
        for b in result["token_budgets"]:
            print(f"[budget] {b['path']} {b['num_samples']}x{b['max_seq_length']}: {b['kept_tokens']:,} kept ({b['fill_pct']}%)")
    Path(args.out).parent.mkdir(parents=True, exist_ok=True)
    Path(args.out).write_text(json.dumps(result, indent=2) + "\n")
    print(f"[audit] wrote {args.out}")


if __name__ == "__main__":
    main()