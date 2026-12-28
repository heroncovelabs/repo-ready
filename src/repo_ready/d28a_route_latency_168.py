"""Route latency percentiles, timeout rates and sliding-window breaches (d28a-168).

Stdlib-only and side-effect free. Percentiles use the exact nearest-rank method.
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Any, Iterable, Mapping

VARIANT = "d28a-168"
_ALLOWED_KEYS = frozenset({"route", "timestamp", "latency_ms", "timed_out"})


class RouteLatencyError(ValueError):
    """Raised for any invalid input."""


@dataclass(frozen=True)
class Sample:
    route: str
    timestamp: float
    latency_ms: float
    timed_out: bool = False


@dataclass(frozen=True)
class RouteSummary:
    route: str
    count: int
    timeouts: int
    timeout_rate: float
    p50: float | None
    p95: float | None
    p99: float | None


@dataclass(frozen=True)
class WindowBreach:
    route: str
    start: float
    end: float
    count: int
    p95: float | None
    timeout_rate: float
    breached: bool


def _number(value: Any, name: str, where: str) -> float:
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise RouteLatencyError(f"{where}: {name} must be a number")
    if not math.isfinite(value) or value < 0:
        raise RouteLatencyError(f"{where}: {name} must be finite and >= 0")
    return float(value)


def parse_samples(records: Iterable[Mapping[str, Any]]) -> list[Sample]:
    """Validate raw records and return samples in input order."""
    if isinstance(records, (str, bytes, Mapping)):
        raise RouteLatencyError("records must be an iterable of mappings")
    out: list[Sample] = []
    for i, rec in enumerate(records):
        where = f"record {i}"
        if not isinstance(rec, Mapping):
            raise RouteLatencyError(f"{where}: must be a mapping")
        unknown = sorted(str(k) for k in rec if k not in _ALLOWED_KEYS)
        if unknown:
            raise RouteLatencyError(f"{where}: unknown keys {unknown}")
        for key in ("route", "timestamp", "latency_ms"):
            if key not in rec:
                raise RouteLatencyError(f"{where}: missing {key}")
        route = rec["route"]
        if not isinstance(route, str) or not route.strip():
            raise RouteLatencyError(f"{where}: route must be a non-empty string")
        timed_out = rec.get("timed_out", False)
        if not isinstance(timed_out, bool):
            raise RouteLatencyError(f"{where}: timed_out must be a bool")
        out.append(
            Sample(
                route,
                _number(rec["timestamp"], "timestamp", where),
                _number(rec["latency_ms"], "latency_ms", where),
                timed_out,
            )
        )
    return out


def _check_samples(samples: Iterable[Sample]) -> list[Sample]:
    if isinstance(samples, (str, bytes)):
        raise RouteLatencyError("samples must be an iterable of Sample")
    items = list(samples)
    for s in items:
        if not isinstance(s, Sample):
            raise RouteLatencyError("samples must contain only Sample instances")
    return items


def percentile(values: Iterable[float], pct: float) -> float:
    """Exact nearest-rank percentile; pct in (0, 100]."""
    if isinstance(pct, bool) or not isinstance(pct, (int, float)) or not 0 < pct <= 100:
        raise RouteLatencyError("pct must be in (0, 100]")
    data = sorted(values)
    if not data:
        raise RouteLatencyError("cannot compute a percentile of no values")
    rank = math.ceil(pct * len(data) / 100)
    return data[max(rank, 1) - 1]


def _stats(group: list[Sample]) -> tuple[int, float, float | None, float | None, float | None]:
    timeouts = sum(1 for s in group if s.timed_out)
    rate = timeouts / len(group)
    lat = [s.latency_ms for s in group if not s.timed_out]
    if not lat:
        return timeouts, rate, None, None, None
    return timeouts, rate, percentile(lat, 50), percentile(lat, 95), percentile(lat, 99)


def _by_route(items: list[Sample]) -> dict[str, list[Sample]]:
    groups: dict[str, list[Sample]] = {}
    for s in items:
        groups.setdefault(s.route, []).append(s)
    return groups


def summarize(samples: Iterable[Sample]) -> list[RouteSummary]:
    """Per-route summary sorted by route. Percentiles exclude timed-out samples."""
    groups = _by_route(_check_samples(samples))
    result = []
    for route in sorted(groups):
        group = groups[route]
        timeouts, rate, p50, p95, p99 = _stats(group)
        result.append(RouteSummary(route, len(group), timeouts, rate, p50, p95, p99))
    return result


def sliding_window_breaches(
    samples: Iterable[Sample],
    window_s: float,
    p95_threshold_ms: float,
    timeout_rate_threshold: float,
) -> list[WindowBreach]:
    """Evaluate the window [t, t + window_s) starting at each distinct sample time per route.

    A window is breached when its p95 exceeds ``p95_threshold_ms`` or its timeout
    rate exceeds ``timeout_rate_threshold``. Output is sorted by (route, start).
    """
    if isinstance(window_s, bool) or not isinstance(window_s, (int, float)) or not math.isfinite(window_s) or window_s <= 0:
        raise RouteLatencyError("window_s must be a finite number > 0")
    _number(p95_threshold_ms, "p95_threshold_ms", "argument")
    rate_t = _number(timeout_rate_threshold, "timeout_rate_threshold", "argument")
    if rate_t > 1:
        raise RouteLatencyError("timeout_rate_threshold must be <= 1")
    groups = _by_route(_check_samples(samples))
    result = []
    for route in sorted(groups):
        group = sorted(groups[route], key=lambda s: s.timestamp)
        for start in sorted({s.timestamp for s in group}):
            end = start + window_s
            win = [s for s in group if start <= s.timestamp < end]
            _, rate, _, p95, _ = _stats(win)
            breached = rate > rate_t or (p95 is not None and p95 > p95_threshold_ms)
            result.append(WindowBreach(route, start, end, len(win), p95, rate, breached))
    return result
