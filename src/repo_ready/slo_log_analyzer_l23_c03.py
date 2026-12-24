"""Streaming JSONL service-log analyzer with multi-window burn-rate SLO alerts.

Pure standard library.  :class:`SloLogAnalyzer` consumes JSON Lines one line at
a time and groups events per ``(service, route)`` pair into a
:class:`~repo_ready.slo_windows_l23_c03.SlidingWindowAggregator`.

Each well-formed record is a JSON object with:

- ``ts``: finite number, epoch seconds;
- ``service``: non-empty string;
- ``route``: non-empty string;
- ``latency_ms``: finite number >= 0;
- ``status``: integer HTTP status code; ``status >= 500`` counts as an error.

Anything else (bad JSON, non-object, missing or mistyped field) is counted as
malformed and skipped; blank lines are ignored.  Events older than the
watermark minus the lateness horizon are counted as late and dropped.

Alerting uses two multi-window burn-rate rules on each group's 5m, 1h and 6h
windows:

- ``page``: burn rate of 5m and 1h both ``>= PAGE_BURN_RATE``;
- ``ticket``: burn rate of 1h and 6h both ``>= TICKET_BURN_RATE`` (and not paging);
- otherwise ``ok``.

:func:`render_json_digest` and :func:`render_markdown_digest` produce
deterministic output (sorted keys and groups, fixed float precision).
"""

from __future__ import annotations

import json
import math
from dataclasses import dataclass
from typing import Any, Iterable

from .slo_windows_l23_c03 import SlidingWindowAggregator, WindowStats

__all__ = [
    "PAGE_BURN_RATE",
    "TICKET_BURN_RATE",
    "GroupReport",
    "IngestResult",
    "SloLogAnalyzer",
    "evaluate_alert",
    "render_json_digest",
    "render_markdown_digest",
]

#: Burn-rate thresholds (multiples of the allowed error budget).
PAGE_BURN_RATE = 14.4
TICKET_BURN_RATE = 6.0


@dataclass(frozen=True)
class IngestResult:
    """Counters describing one ingestion run."""

    accepted: int
    malformed: int
    late: int
    blank: int


@dataclass(frozen=True)
class GroupReport:
    """Per ``(service, route)`` report: window stats and alert severity."""

    service: str
    route: str
    windows: dict[str, WindowStats]
    severity: str


def evaluate_alert(windows: dict[str, WindowStats]) -> str:
    """Return ``"page"``, ``"ticket"`` or ``"ok"`` from 5m/1h/6h burn rates."""
    b5 = windows["5m"].burn_rate
    b1 = windows["1h"].burn_rate
    b6 = windows["6h"].burn_rate
    if b5 >= PAGE_BURN_RATE and b1 >= PAGE_BURN_RATE:
        return "page"
    if b1 >= TICKET_BURN_RATE and b6 >= TICKET_BURN_RATE:
        return "ticket"
    return "ok"


def _parse_record(line: str) -> tuple[float, str, str, float, bool]:
    """Parse one JSON line; raise ``ValueError`` when the record is malformed."""
    record = json.loads(line)
    if not isinstance(record, dict):
        raise ValueError("record is not a JSON object")

    def number(key: str) -> float:
        value = record.get(key)
        if isinstance(value, bool) or not isinstance(value, (int, float)):
            raise ValueError(f"{key} must be a number")
        if not math.isfinite(value):
            raise ValueError(f"{key} must be finite")
        return float(value)

    def text(key: str) -> str:
        value = record.get(key)
        if not isinstance(value, str) or not value.strip():
            raise ValueError(f"{key} must be a non-empty string")
        return value

    ts = number("ts")
    service = text("service")
    route = text("route")
    latency = number("latency_ms")
    if latency < 0:
        raise ValueError("latency_ms must be >= 0")
    status = record.get("status")
    if isinstance(status, bool) or not isinstance(status, int):
        raise ValueError("status must be an integer")
    return ts, service, route, latency, status >= 500


class SloLogAnalyzer:
    """Ingest JSONL lines and report per-group SLO windows and alerts."""

    def __init__(self, slo_target: float = 0.999, max_lateness_seconds: float = 0.0) -> None:
        self.slo_target = slo_target
        self.max_lateness_seconds = max_lateness_seconds
        # Validate eagerly through the aggregator constructor.
        SlidingWindowAggregator(slo_target, max_lateness_seconds)
        self._groups: dict[tuple[str, str], SlidingWindowAggregator] = {}
        self.accepted = 0
        self.malformed = 0
        self.late = 0
        self.blank = 0

    def ingest_lines(self, lines: Iterable[str]) -> IngestResult:
        """Consume an iterable of JSONL lines (streaming; one pass)."""
        for raw in lines:
            line = raw.strip()
            if not line:
                self.blank += 1
                continue
            try:
                ts, service, route, latency, error = _parse_record(line)
            except (ValueError, TypeError):
                self.malformed += 1
                continue
            key = (service, route)
            agg = self._groups.get(key)
            if agg is None:
                agg = SlidingWindowAggregator(self.slo_target, self.max_lateness_seconds)
                self._groups[key] = agg
            if agg.add(ts, latency, error):
                self.accepted += 1
            else:
                self.late += 1
        return IngestResult(self.accepted, self.malformed, self.late, self.blank)

    def reports(self, now: float | None = None) -> list[GroupReport]:
        """Return one report per group, sorted by service then route."""
        out: list[GroupReport] = []
        for service, route in sorted(self._groups):
            windows = self._groups[(service, route)].all_stats(now)
            out.append(GroupReport(service, route, windows, evaluate_alert(windows)))
        return out

    def summary(self, now: float | None = None) -> dict[str, Any]:
        """Return counters plus the group reports as plain data."""
        return {
            "counters": {
                "accepted": self.accepted,
                "malformed": self.malformed,
                "late": self.late,
                "blank": self.blank,
            },
            "slo_target": self.slo_target,
            "groups": [_group_to_dict(g) for g in self.reports(now)],
        }


def _round(value: float | None) -> float | None:
    return None if value is None else round(value, 6)


def _group_to_dict(group: GroupReport) -> dict[str, Any]:
    return {
        "service": group.service,
        "route": group.route,
        "severity": group.severity,
        "windows": {
            name: {
                "count": st.count,
                "errors": st.errors,
                "error_rate": _round(st.error_rate),
                "p50_ms": _round(st.p50_ms),
                "p95_ms": _round(st.p95_ms),
                "p99_ms": _round(st.p99_ms),
                "burn_rate": _round(st.burn_rate),
            }
            for name, st in group.windows.items()
        },
    }


def render_json_digest(analyzer: SloLogAnalyzer, now: float | None = None) -> str:
    """Return the incident digest as deterministic, indented JSON."""
    return json.dumps(analyzer.summary(now), sort_keys=True, indent=2) + "\n"


def render_markdown_digest(analyzer: SloLogAnalyzer, now: float | None = None) -> str:
    """Return the incident digest as a Markdown document."""
    data = analyzer.summary(now)
    counters = data["counters"]
    lines = [
        "# SLO incident digest",
        "",
        f"SLO target: {data['slo_target']}",
        "",
        "## Counters",
        "",
        f"- accepted: {counters['accepted']}",
        f"- malformed: {counters['malformed']}",
        f"- late: {counters['late']}",
        f"- blank: {counters['blank']}",
        "",
        "## Groups",
        "",
        "| service | route | severity | window | count | errors | p50_ms | p95_ms | p99_ms | burn_rate |",
        "| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |",
    ]
    for group in data["groups"]:
        for name, st in group["windows"].items():
            lines.append(
                "| {service} | {route} | {severity} | {name} | {count} | {errors} | "
                "{p50} | {p95} | {p99} | {burn} |".format(
                    service=group["service"],
                    route=group["route"],
                    severity=group["severity"],
                    name=name,
                    count=st["count"],
                    errors=st["errors"],
                    p50=_fmt(st["p50_ms"]),
                    p95=_fmt(st["p95_ms"]),
                    p99=_fmt(st["p99_ms"]),
                    burn=_fmt(st["burn_rate"]),
                )
            )
    return "\n".join(lines) + "\n"


def _fmt(value: float | None) -> str:
    return "-" if value is None else f"{value:g}"
