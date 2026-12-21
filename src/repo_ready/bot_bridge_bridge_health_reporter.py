"""Compact bridge health report: connectivity, latency percentiles, job statuses.

``build_health_report`` folds bridge connectivity samples, latency samples
(milliseconds) and job records into one small JSON-serialisable dict.
``render_json`` emits it compactly with sorted keys, so identical inputs
always give identical output.  Only the Python standard library is used.
"""

from __future__ import annotations

import json
import math
from collections.abc import Iterable, Mapping
from typing import Any

__all__ = [
    "PERCENTILES",
    "TERMINAL_STATUSES",
    "build_health_report",
    "percentile",
    "render_json",
]

PERCENTILES: tuple[int, ...] = (50, 90, 99)
TERMINAL_STATUSES: tuple[str, ...] = ("Graded", "failed", "cancelled", "rejected")
_TERMINAL_LOWER = {s.lower(): s for s in TERMINAL_STATUSES}


def percentile(values: Iterable[float], pct: float) -> float | None:
    """Nearest-rank percentile; ``None`` for empty input."""
    if isinstance(pct, bool) or not isinstance(pct, (int, float)) or not 0 <= pct <= 100:
        raise ValueError("pct must be between 0 and 100")
    data = sorted(values)
    if not data:
        return None
    rank = max(1, math.ceil(pct / 100 * len(data)))
    return data[rank - 1]


def _latency(value: object) -> float:
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise TypeError("latency must be a number")
    if not math.isfinite(value) or value < 0:
        raise ValueError("latency must be a finite non-negative number")
    return float(value)


def _connectivity(samples: Iterable[Mapping[str, Any]]) -> dict[str, Any]:
    state: dict[str, bool] = {}
    for sample in samples:
        name = sample.get("name")
        if not isinstance(name, str) or not name:
            raise ValueError("connectivity sample needs a non-empty name")
        state[name] = bool(sample.get("connected"))  # last sample wins
    down = sorted(n for n, ok in state.items() if not ok)
    return {
        "total": len(state),
        "connected": len(state) - len(down),
        "disconnected": down,
        "ok": bool(state) and not down,
    }


def _jobs(jobs: Iterable[Mapping[str, Any]], limit: int) -> dict[str, Any]:
    terminal: list[tuple[float, str, str]] = []
    for job in jobs:
        job_id = job.get("id")
        if not isinstance(job_id, str) or not job_id:
            raise ValueError("job needs a non-empty id")
        status = _TERMINAL_LOWER.get(str(job.get("status", "")).strip().lower())
        if status is None:
            continue  # still in flight
        finished = job.get("finished_at", 0)
        if isinstance(finished, bool) or not isinstance(finished, (int, float)):
            raise TypeError("finished_at must be a number")
        terminal.append((float(finished), job_id, status))
    # Newest first; ties broken by id for determinism.
    terminal.sort(key=lambda t: (-t[0], t[1]))
    recent = terminal[:limit]
    counts: dict[str, int] = {}
    for _, _, status in recent:
        counts[status] = counts.get(status, 0) + 1
    return {
        "counts": dict(sorted(counts.items())),
        "recent": [{"id": i, "status": s} for _, i, s in recent],
    }


def build_health_report(
    connectivity: Iterable[Mapping[str, Any]] = (),
    latencies_ms: Iterable[float] = (),
    jobs: Iterable[Mapping[str, Any]] = (),
    recent_limit: int = 10,
) -> dict[str, Any]:
    """Return the compact report dict.

    Status is ``healthy`` when all bridges are connected and no recent
    terminal job failed, ``unknown`` with no connectivity data, else
    ``degraded``.
    """
    if isinstance(recent_limit, bool) or not isinstance(recent_limit, int) or recent_limit < 0:
        raise ValueError("recent_limit must be a non-negative integer")
    conn = _connectivity(connectivity)
    samples = [_latency(v) for v in latencies_ms]
    latency: dict[str, Any] = {"count": len(samples)}
    for pct in PERCENTILES:
        latency[f"p{pct}"] = percentile(samples, pct)
    job_summary = _jobs(jobs, recent_limit)
    bad = sum(n for s, n in job_summary["counts"].items() if s != "Graded")
    if conn["total"] == 0:
        status = "unknown"
    elif conn["ok"] and bad == 0:
        status = "healthy"
    else:
        status = "degraded"
    return {
        "status": status,
        "connectivity": conn,
        "latency_ms": latency,
        "jobs": job_summary,
    }


def render_json(report: Mapping[str, Any]) -> str:
    """Compact, deterministic JSON text."""
    return json.dumps(report, sort_keys=True, separators=(",", ":"))
