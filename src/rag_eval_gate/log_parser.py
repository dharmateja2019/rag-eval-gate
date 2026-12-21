"""Parse JSONL logs of model runs (Day 2 module, started early on Day 1).

Each line is a JSON object like:
    {"run_id": "r1", "prompt_version": "v1", "status": "ok", "latency_ms": 412,
     "tool_calls": [{"name": "lookup_order"}]}
"""

from __future__ import annotations

import json
import math
from collections import defaultdict
from collections.abc import Iterator
from pathlib import Path
from typing import Any


def read_jsonl(path: str | Path, *, skip_bad_lines: bool = True) -> Iterator[dict[str, Any]]:
    """Yield one dict per line. Malformed lines are skipped (or raise if skip_bad_lines=False)."""
    with Path(path).open(encoding="utf-8") as f:
        for lineno, line in enumerate(f, start=1):
            line = line.strip()
            if not line:
                continue
            try:
                record = json.loads(line)
            except json.JSONDecodeError:
                if skip_bad_lines:
                    continue
                raise ValueError(f"{path}:{lineno}: invalid JSON") from None
            if isinstance(record, dict):
                yield record


def filter_failed(records: list[dict[str, Any]]) -> list[dict[str, Any]]:
    """Return only runs whose status is not 'ok'."""
    return [r for r in records if r.get("status") != "ok"]


def percentile(values: list[float], pct: float) -> float:
    """Nearest-rank percentile. Raises ValueError on empty input."""
    if not values:
        raise ValueError("percentile() of empty list")
    if not 0 <= pct <= 100:
        raise ValueError("pct must be between 0 and 100")
    ordered = sorted(values)
    rank = max(1, math.ceil(pct / 100 * len(ordered)))
    return ordered[rank - 1]


def latency_by_prompt_version(records: list[dict[str, Any]]) -> dict[str, dict[str, float]]:
    """Group successful runs by prompt_version and return p50/p95 latency (ms)."""
    groups: dict[str, list[float]] = defaultdict(list)
    for r in records:
        if r.get("status") == "ok" and isinstance(r.get("latency_ms"), int | float):
            groups[str(r.get("prompt_version", "unknown"))].append(float(r["latency_ms"]))
    return {
        version: {
            "count": len(vals),
            "p50": percentile(vals, 50),
            "p95": percentile(vals, 95),
        }
        for version, vals in sorted(groups.items())
    }


def tool_names_by_run(records: list[dict[str, Any]]) -> dict[str, list[str]]:
    """Flatten tool-call logs into {run_id: [tool_names]} (Day 2 timed drill)."""
    return {
        str(r["run_id"]): [c["name"] for c in r.get("tool_calls", []) if "name" in c]
        for r in records
        if "run_id" in r
    }
