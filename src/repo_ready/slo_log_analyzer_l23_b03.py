"""Streaming JSONL service-log analyzer with multi-window burn-rate SLO alerts.

Each input line is a JSON object such as::

    {"ts": 1700000000.5, "service": "api", "route": "/users",
     "status": 200, "latency_ms": 12.5}

``ts`` is epoch seconds or an ISO-8601 string (naive values are UTC). A
request is an error when ``status`` is 500 or above. Lines that are not valid
JSON objects with these fields are counted as malformed and skipped; blank
lines are ignored. Metrics are grouped per ``(service, route)``, each group
backed by a ``SlidingWindowAggregator``.

``evaluate_alerts`` applies multi-window burn-rate rules: a rule fires only
when both its long and short window burn at or above the threshold, so alerts
need sustained errors yet reset quickly. The defaults follow the SRE workbook:
page when 1h and 5m burn at 14.4x, ticket when 6h and 1h burn at 6x.

``build_digest`` produces an incident digest that ``render_json`` and
``render_markdown`` turn into byte-for-byte reproducible output.
"""

from __future__ import annotations

import json
import math
from collections.abc import Iterable
from dataclasses import dataclass
from datetime import datetime, timezone
from typing import Any

from repo_ready.slo_windows_l23_b03 import (
    DEFAULT_LATENESS_S,
    Event,
    SlidingWindowAggregator,
    WindowStats,
)

PAGE = "page"
TICKET = "ticket"
SEVERITY_ORDER = {PAGE: 0, TICKET: 1}
DEFAULT_SLO_TARGET = 0.999
DIGEST_PRECISION = 4


@dataclass(frozen=True)
class AlertRule:
    severity: str
    long_window: str
    short_window: str
    threshold: float


DEFAULT_RULES: tuple[AlertRule, ...] = (
    AlertRule(PAGE, "1h", "5m", 14.4),
    AlertRule(TICKET, "6h", "1h", 6.0),
)


@dataclass(frozen=True)
class Alert:
    service: str
    route: str
    severity: str
    long_window: str
    short_window: str
    long_burn_rate: float
    short_burn_rate: float
    threshold: float


class MalformedRecord(ValueError):
    """Raised by ``parse_record`` when a line is not a valid log record."""


def _parse_timestamp(value: Any) -> float:
    if isinstance(value, (int, float)) and not isinstance(value, bool):
        if not math.isfinite(value):
            raise MalformedRecord("ts must be finite")
        return float(value)
    if isinstance(value, str):
        try:
            parsed = datetime.fromisoformat(value)
        except ValueError as exc:
            raise MalformedRecord(f"invalid ts: {value!r}") from exc
        if parsed.tzinfo is None:
            parsed = parsed.replace(tzinfo=timezone.utc)
        return parsed.timestamp()
    raise MalformedRecord("ts must be a number or ISO-8601 string")


def _require_text(record: dict[str, Any], key: str) -> str:
    value = record.get(key)
    if not isinstance(value, str) or not value:
        raise MalformedRecord(f"{key} must be a non-empty string")
    return value


def parse_record(line: str) -> tuple[str, str, Event]:
    """Parse one JSONL line into ``(service, route, event)``."""
    try:
        record = json.loads(line)
    except json.JSONDecodeError as exc:
        raise MalformedRecord("invalid JSON") from exc
    if not isinstance(record, dict):
        raise MalformedRecord("record must be a JSON object")
    service = _require_text(record, "service")
    route = _require_text(record, "route")
    timestamp = _parse_timestamp(record.get("ts"))
    status = record.get("status")
    if not isinstance(status, int) or isinstance(status, bool) or not 100 <= status <= 599:
        raise MalformedRecord("status must be an HTTP status code")
    latency = record.get("latency_ms")
    if (
        not isinstance(latency, (int, float))
        or isinstance(latency, bool)
        or not math.isfinite(latency)
        or latency < 0
    ):
        raise MalformedRecord("latency_ms must be a non-negative number")
    return service, route, Event(timestamp, float(latency), status >= 500)


class LogAnalyzer:
    """Consumes JSONL lines one at a time and tracks per-route window metrics."""

    def __init__(
        self,
        slo_target: float = DEFAULT_SLO_TARGET,
        lateness_s: float = DEFAULT_LATENESS_S,
        rules: tuple[AlertRule, ...] = DEFAULT_RULES,
    ) -> None:
        self.slo_target = slo_target
        self.lateness_s = lateness_s
        self.rules = rules
        self.groups: dict[tuple[str, str], SlidingWindowAggregator] = {}
        self.lines = 0
        self.malformed = 0

    def ingest_line(self, line: str) -> bool:
        """Ingest one line; return ``True`` if it was recorded in a window."""
        if not line.strip():
            return False
        self.lines += 1
        try:
            service, route, event = parse_record(line)
        except MalformedRecord:
            self.malformed += 1
            return False
        key = (service, route)
        if key not in self.groups:
            self.groups[key] = SlidingWindowAggregator(self.slo_target, self.lateness_s)
        return self.groups[key].add(event)

    def ingest(self, lines: Iterable[str]) -> None:
        for line in lines:
            self.ingest_line(line)

    @property
    def accepted(self) -> int:
        return sum(group.accepted for group in self.groups.values())

    @property
    def late(self) -> int:
        return sum(group.late for group in self.groups.values())

    @property
    def watermark(self) -> float | None:
        marks = [g.watermark for g in self.groups.values() if g.watermark is not None]
        return max(marks) if marks else None

    def snapshots(self, as_of: float | None = None) -> dict[tuple[str, str], dict[str, WindowStats]]:
        """Window stats per group, all evaluated at the same instant."""
        now = as_of if as_of is not None else self.watermark
        return {key: self.groups[key].snapshot(now) for key in sorted(self.groups)}


def evaluate_alerts(
    snapshots: dict[tuple[str, str], dict[str, WindowStats]],
    rules: tuple[AlertRule, ...] = DEFAULT_RULES,
) -> list[Alert]:
    """Return firing alerts ordered by severity, service, route and window."""
    alerts = []
    for (service, route), windows in snapshots.items():
        for rule in rules:
            long_burn = windows[rule.long_window].burn_rate
            short_burn = windows[rule.short_window].burn_rate
            if long_burn >= rule.threshold and short_burn >= rule.threshold:
                alerts.append(
                    Alert(
                        service=service,
                        route=route,
                        severity=rule.severity,
                        long_window=rule.long_window,
                        short_window=rule.short_window,
                        long_burn_rate=long_burn,
                        short_burn_rate=short_burn,
                        threshold=rule.threshold,
                    )
                )
    alerts.sort(
        key=lambda a: (SEVERITY_ORDER.get(a.severity, len(SEVERITY_ORDER)), a.service, a.route, a.long_window)
    )
    return alerts


def _round(value: float | None) -> float | None:
    return None if value is None else round(value, DIGEST_PRECISION)


def build_digest(analyzer: LogAnalyzer, as_of: float | None = None) -> dict[str, Any]:
    """Collect counters, per-route window stats and alerts into a plain dict."""
    snapshots = analyzer.snapshots(as_of)
    alerts = evaluate_alerts(snapshots, analyzer.rules)
    routes = []
    for (service, route), windows in snapshots.items():
        routes.append(
            {
                "service": service,
                "route": route,
                "windows": {
                    name: {
                        "requests": stats.requests,
                        "errors": stats.errors,
                        "error_rate": _round(stats.error_rate),
                        "p50_ms": _round(stats.p50_ms),
                        "p95_ms": _round(stats.p95_ms),
                        "p99_ms": _round(stats.p99_ms),
                        "burn_rate": _round(stats.burn_rate),
                    }
                    for name, stats in windows.items()
                },
            }
        )
    now = as_of if as_of is not None else analyzer.watermark
    return {
        "as_of": _round(now),
        "slo_target": analyzer.slo_target,
        "counters": {
            "lines": analyzer.lines,
            "accepted": analyzer.accepted,
            "malformed": analyzer.malformed,
            "late": analyzer.late,
        },
        "alerts": [
            {
                "service": alert.service,
                "route": alert.route,
                "severity": alert.severity,
                "long_window": alert.long_window,
                "short_window": alert.short_window,
                "long_burn_rate": _round(alert.long_burn_rate),
                "short_burn_rate": _round(alert.short_burn_rate),
                "threshold": alert.threshold,
            }
            for alert in alerts
        ],
        "routes": routes,
    }


def render_json(digest: dict[str, Any]) -> str:
    return json.dumps(digest, indent=2, sort_keys=True) + "\n"


def _cell(value: float | None) -> str:
    return "-" if value is None else f"{value:g}"


def _iso(timestamp: float | None) -> str:
    if timestamp is None:
        return "-"
    return datetime.fromtimestamp(timestamp, tz=timezone.utc).isoformat()


def render_markdown(digest: dict[str, Any]) -> str:
    counters = digest["counters"]
    lines = [
        "# SLO incident digest",
        "",
        f"- As of: {_iso(digest['as_of'])}",
        f"- SLO target: {digest['slo_target']:g}",
        f"- Lines: {counters['lines']} (accepted {counters['accepted']}, "
        f"malformed {counters['malformed']}, late {counters['late']})",
        "",
        "## Alerts",
        "",
    ]
    if digest["alerts"]:
        lines += [
            "| Severity | Service | Route | Windows | Burn rates | Threshold |",
            "| --- | --- | --- | --- | --- | --- |",
        ]
        for alert in digest["alerts"]:
            lines.append(
                f"| {alert['severity'].upper()} | {alert['service']} | {alert['route']} "
                f"| {alert['long_window']}/{alert['short_window']} "
                f"| {_cell(alert['long_burn_rate'])}/{_cell(alert['short_burn_rate'])} "
                f"| {_cell(alert['threshold'])} |"
            )
    else:
        lines.append("No alerts firing.")
    lines += [
        "",
        "## Routes",
        "",
        "| Service | Route | Window | Requests | Errors | Error rate | p50 ms | p95 ms | p99 ms | Burn rate |",
        "| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |",
    ]
    for entry in digest["routes"]:
        for name, stats in entry["windows"].items():
            lines.append(
                f"| {entry['service']} | {entry['route']} | {name} | {stats['requests']} "
                f"| {stats['errors']} | {_cell(stats['error_rate'])} | {_cell(stats['p50_ms'])} "
                f"| {_cell(stats['p95_ms'])} | {_cell(stats['p99_ms'])} | {_cell(stats['burn_rate'])} |"
            )
    return "\n".join(lines) + "\n"
