"""Unit tests for scripts/audit_calib_sets.py (loader alignment + window states)."""

from __future__ import annotations

import importlib.util
import json
from pathlib import Path

import pytest

_SCRIPT = Path(__file__).resolve().parents[1] / "scripts" / "audit_calib_sets.py"
_spec = importlib.util.spec_from_file_location("audit_calib_sets", _SCRIPT)
audit = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(audit)


def _write_jsonl(tmp_path: Path, lines: list[str]) -> str:
    p = tmp_path / "calib.jsonl"
    p.write_text("\n".join(lines) + "\n", encoding="utf-8")
    return str(p)


def test_loader_keeps_raw_labels_aligned_when_runner_skips_lines(tmp_path):
    # Arrange: valid rows interleaved with lines the runner skips (malformed JSON,
    # non-dict, no messages). Raw domain labels must stay attached to their own row.
    good_a = json.dumps({"domain": "math", "conversations": [{"role": "user", "content": "hi"}]})
    good_b = json.dumps({"domain": "swe", "conversations": [{"role": "user", "content": "yo"}]})
    path = _write_jsonl(tmp_path, [good_a, "{bad json", "[1, 2]", json.dumps({"domain": "x"}), good_b])

    # Act
    pairs = audit.load_paired_records(path, rows=10)

    # Assert
    assert [raw["domain"] for raw, _rec in pairs] == ["math", "swe"]
    assert [rec["messages"][0]["content"] for _raw, rec in pairs] == ["hi", "yo"]


def test_loader_stops_at_requested_row_count(tmp_path):
    lines = [
        json.dumps({"domain": f"d{i}", "conversations": [{"role": "user", "content": "x"}]}) for i in range(5)
    ]
    path = _write_jsonl(tmp_path, lines)
    pairs = audit.load_paired_records(path, rows=2)
    assert [raw["domain"] for raw, _ in pairs] == ["d0", "d1"]


def test_loader_raises_clear_error_when_no_usable_records(tmp_path):
    path = _write_jsonl(tmp_path, ["{bad json", json.dumps({"domain": "x"})])
    with pytest.raises(ValueError, match="no usable calibration records"):
        audit.load_paired_records(path, rows=10)


def test_window_state_classification():
    # total=100, think span tokens 20..60, window L varies
    assert audit.window_state(100, 100, 20, 60, unclosed=False) == "complete"
    assert audit.window_state(100, 80, 20, 60, unclosed=False) == "partial_final"
    assert audit.window_state(100, 40, 20, 60, unclosed=False) == "mid_think"
    assert audit.window_state(100, 10, 20, 60, unclosed=False) == "pre_think"
    # Source itself ends inside an unclosed think: never counts as reaching a final.
    assert audit.window_state(100, 100, 20, None, unclosed=True) == "unclosed_think"
    assert audit.window_state(100, 40, 20, None, unclosed=True) == "mid_think"
    # No think span at all.
    assert audit.window_state(100, 100, None, None, unclosed=False) == "complete"
    assert audit.window_state(100, 40, None, None, unclosed=False) == "no_think_cut"
