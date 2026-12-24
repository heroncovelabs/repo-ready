"""Stream JSONL service logs into per-route SLO windows and alert digests.

Pure standard library.  Each line of a JSONL log is one JSON object with:

- ``ts``: finite number, epoch seconds;
- ``service`` and ``route``: non-empty strings;
- ``latency_ms``: finite number ``>= 0``;
- ``status``: integer HTTP status in ``100..599``; ``>= 500`` is an error.

Lines that are blank are skipped.  Any other line that is not valid JSON or
fails these rules is counted as malformed and described in the result; it
never stops the stream.  Samples go into a
:class:`repo_ready.slo_windows_l23_b03.SlidingWindowStore`, so out-of-order
samples within ``lateness_seconds`` are kept and older ones are counted as late.

Alert rules use the multi-window burn-rate pattern:

- ``page`` when the 5m and 1h burn rates are both ``>= PAGE_BURN_RATE``;
- ``ticket`` when the 1h and 6h burn rates are both ``>= TICKET_BURN_RATE``;
- ``ok`` otherwise.

:func:`render_markdown` and :func:`render_json` are deterministic for equal
input: rows are sorted and JSON keys are sorted.
"""

from __future__ import annotations

import json
import math
from collections.abc import Iterable
from dataclasses import asdict, dataclass, field
from typing import Any

from repo_ready.slo_windows_l23_b03 import (
    DEFAULT_SLO_TARGET,
    Sample,
    SlidingWindowStore,
)

__all__ = [
    "PAGE_BURN_RATE",
    "TICKET_BURN_RATE",
    "Alert",
    "AnalysisResult",
    "MalformedLine",
    "analyze_lines",
    "evaluate_alerts",
    "parse_record",
    "render_json",
    "render_markdown",
]

PAGE_BURN_RATE = 14.4
TICKET_BURN_RATE = 6.0
_MAX_REPORTED_MALFORMED = 50


@dataclass(frozen=True)
class MalformedLine:
    """A rejected input line: 1-based ``line_number`` and the ``reason``."""

    line_number: int
    reason: str

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


@dataclass(frozen=True)
class Alert:
    """Burn-rate alert for one service route; ``severity`` is page, ticket or ok."""

    service: str
    route: str
    severity: str
    burn_5m: float
    burn_1h: float
    burn_6h: float

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


@dataclass
class AnalysisResult:
    """Outcome of one ingestion run."""

    store: SlidingWindowStore
    lines_read: int = 0
    accepted: int = 0
    late: int = 0
    malformed_count: int = 0
    malformed: list[MalformedLine] = field(default_factory=list)


def _number(value: object, name: str) -> float:
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise ValueError(f"{name} must be a number")
    if not math.isfinite(value):
        raise ValueError(f"{name} must be finite")
    return float(value)


def _text(value: object, name: str) -> str:
    if not isinstance(value, str) or not value.strip():
        raise ValueError(f"{name} must be a non-empty string")
    return value


def parse_record(record: object) -> Sample:
    """Convert one decoded JSON object into a :class:`Sample`.

    Raises:
        ValueError: When the record is not an object or any field is missing
            or invalid.
    """
    if not isinstance(record, dict):
        raise ValueError("record must be a JSON object")
    for key in ("ts", "service", "route", "latency_ms", "status"):
        if key not in record:
            raise ValueError(f"missing field {key!r}")
    timestamp = _number(record["ts"], "ts")
    service = _text(record["service"], "service")
    route = _text(record["route"], "route")
    latency = _number(record["latency_ms"], "latency_ms")
    if latency < 0:
        raise ValueError("latency_ms must be >= 0")
    status = record["status"]
    if isinstance(status, bool) or not isinstance(status, int) or not 100 <= status <= 599:
        raise ValueError("status must be an integer in 100-599")
    return Sample(
        timestamp=timestamp,
        service=service.strip(),
        route=route.strip(),
        latency_ms=latency,
        is_error=status >= 500,
    )


def analyze_lines(
    lines: Iterable[str],
    slo_target: float = DEFAULT_SLO_TARGET,
    lateness_seconds: float = 0.0,
) -> AnalysisResult:
    """Stream JSONL ``lines`` into a fresh store, counting malformed lines.

    Only the first 50 malformed lines are described in ``malformed``; the
    ``malformed_count`` is always exact.
    """
    result = AnalysisResult(store=SlidingWindowStore(slo_target, lateness_seconds))
    for line_number, raw in enumerate(lines, start=1):
        result.lines_read += 1
        text = raw.strip()
        if not text:
            continue
        try:
            sample = parse_record(json.loads(text))
        except (json.JSONDecodeError, ValueError) as exc:
            result.malformed_count += 1
            if len(result.malformed) < _MAX_REPORTED_MALFORMED:
                result.malformed.append(MalformedLine(line_number, str(exc)))
            continue
        if result.store.add(sample):
            result.accepted += 1
        else:
            result.late += 1
    return result


def evaluate_alerts(store: SlidingWindowStore, now: float | None = None) -> list[Alert]:
    """Return one :class:`Alert` per stored ``(service, route)``, sorted by key."""
    alerts: list[Alert] = []
    for service, route in store.keys():
        windows = store.window_stats(service, route, now)
        burn_5m = windows["5m"].burn_rate
        burn_1h = windows["1h"].burn_rate
        burn_6h = windows["6h"].burn_rate
        if burn_5m >= PAGE_BURN_RATE and burn_1h >= PAGE_BURN_RATE:
            severity = "page"
        elif burn_1h >= TICKET_BURN_RATE and burn_6h >= TICKET_BURN_RATE:
            severity = "ticket"
        else:
            severity = "ok"
        alerts.append(Alert(service, route, severity, burn_5m, burn_1h, burn_6h))
    return alerts


def _digest(result: AnalysisResult, now: float | None) -> dict[str, Any]:
    store = result.store
    alerts = evaluate_alerts(store, now)
    routes = []
    for service, route in store.keys():
        windows = store.window_stats(service, route, now)
        routes.append(
            {
                "service": service,
                "route": route,
                "windows": {name: stats.to_dict() for name, stats in windows.items()},
            }
        )
    counts = {severity: 0 for severity in ("page", "ticket", "ok")}
    for alert in alerts:
        counts[alert.severity] += 1
    return {
        "slo_target": store.slo_target,
        "lines_read": result.lines_read,
        "accepted": result.accepted,
        "late": result.late,
        "malformed_count": result.malformed_count,
        "malformed": [item.to_dict() for item in result.malformed],
        "alert_counts": counts,
        "alerts": [alert.to_dict() for alert in alerts],
        "routes": routes,
    }


def render_json(result: AnalysisResult, now: float | None = None) -> str:
    """Return a deterministic JSON incident digest."""
    return json.dumps(_digest(result, now), sort_keys=True, indent=2) + "\n"


def _fmt_ms(value: float | None) -> str:
    return "-" if value is None else f"{value:.3f}"


def render_markdown(result: AnalysisResult, now: float | None = None) -> str:
    """Return a deterministic Markdown incident digest."""
    digest = _digest(result, now)
    lines = [
        "# SLO incident digest",
        "",
        f"- SLO target: {digest['slo_target']}",
        f"- Lines read: {digest['lines_read']}",
        f"- Accepted: {digest['accepted']}",
        f"- Late (dropped): {digest['late']}",
        f"- Malformed: {digest['malformed_count']}",
        "",
        "## Alerts",
        "",
        f"- page: {digest['alert_counts']['page']}",
        f"- ticket: {digest['alert_counts']['ticket']}",
        f"- ok: {digest['alert_counts']['ok']}",
        "",
        "| service | route | severity | burn 5m | burn 1h | burn 6h |",
        "| --- | --- | --- | --- | --- | --- |",
    ]
    for alert in digest["alerts"]:
        lines.append(
            f"| {alert['service']} | {alert['route']} | {alert['severity']} "
            f"| {alert['burn_5m']:.3f} | {alert['burn_1h']:.3f} | {alert['burn_6h']:.3f} |"
        )
    lines += ["", "## Latency (ms)", "", "| service | route | window | total | errors | p50 | p95 | p99 |",
              "| --- | --- | --- | --- | --- | --- | --- | --- |"]
    for route in digest["routes"]:
        for name, stats in route["windows"].items():
            lines.append(
                f"| {route['service']} | {route['route']} | {name} | {stats['total']} "
                f"| {stats['errors']} | {_fmt_ms(stats['p50_ms'])} | {_fmt_ms(stats['p95_ms'])} "
                f"| {_fmt_ms(stats['p99_ms'])} |"
            )
    if digest["malformed"]:
        lines += ["", "## Malformed lines", ""]
        for item in digest["malformed"]:
            lines.append(f"- line {item['line_number']}: {item['reason']}")
    return "\n".join(lines) + "\n"
