"""Streaming JSONL service log analyzer with multi-window burn-rate alerts.

Each input line is a JSON object such as::

    {"ts": 1700000000.5, "service": "api", "route": "/users",
     "latency_ms": 12.5, "status": 200}

``ts`` is a Unix timestamp in seconds and a ``status`` of 500 or above counts
as an error.  Lines are consumed one at a time and grouped per
``(service, route)`` into a :class:`SlidingWindowAggregator`.  Blank lines are
skipped; lines that are not valid JSON objects with well-typed fields are
counted as malformed and never raise.

Alerts follow the multi-window, multi-burn-rate pattern: a rule fires only
when both its long and short window burn the error budget at or above the
threshold.  The default page rule uses the 1h/5m windows at 14.4x and the
ticket rule the 6h/1h windows at 6x.  Digests are rendered deterministically
as JSON or Markdown, sorted by service and route.
"""

from __future__ import annotations

import json
import math
from collections.abc import Iterable, Sequence
from dataclasses import dataclass
from typing import Any

from repo_ready.slo_windows_l23_c03 import Event, SlidingWindowAggregator, WindowStats

PAGE = "page"
TICKET = "ticket"


@dataclass(frozen=True)
class AlertRule:
    """Fire ``severity`` when both windows burn at or above ``threshold``."""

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
    """A fired alert for one service route."""

    service: str
    route: str
    severity: str
    long_window: str
    short_window: str
    long_burn_rate: float
    short_burn_rate: float
    threshold: float


class MalformedRecord(ValueError):
    """Raised by :func:`parse_record` for lines that cannot be used."""


def _is_number(value: Any) -> bool:
    return (
        isinstance(value, (int, float))
        and not isinstance(value, bool)
        and math.isfinite(value)
    )


def parse_record(line: str) -> tuple[str, str, Event]:
    """Parse one JSONL line into ``(service, route, event)``."""
    try:
        record = json.loads(line)
    except json.JSONDecodeError as exc:
        raise MalformedRecord("invalid JSON") from exc
    if not isinstance(record, dict):
        raise MalformedRecord("record is not an object")
    service = record.get("service")
    route = record.get("route")
    ts = record.get("ts")
    latency = record.get("latency_ms")
    status = record.get("status")
    if not isinstance(service, str) or not service:
        raise MalformedRecord("missing service")
    if not isinstance(route, str) or not route:
        raise MalformedRecord("missing route")
    if not _is_number(ts):
        raise MalformedRecord("invalid ts")
    if not _is_number(latency) or latency < 0:
        raise MalformedRecord("invalid latency_ms")
    if not isinstance(status, int) or isinstance(status, bool):
        raise MalformedRecord("invalid status")
    return service, route, Event(float(ts), float(latency), status >= 500)


def evaluate_alerts(
    service: str,
    route: str,
    stats: Sequence[WindowStats],
    rules: Sequence[AlertRule] = DEFAULT_RULES,
) -> Alert | None:
    """Return the first rule (in priority order) that fires, if any."""
    burn = {window.window: window.burn_rate for window in stats}
    for rule in rules:
        long_burn = burn[rule.long_window]
        short_burn = burn[rule.short_window]
        if long_burn >= rule.threshold and short_burn >= rule.threshold:
            return Alert(
                service=service,
                route=route,
                severity=rule.severity,
                long_window=rule.long_window,
                short_window=rule.short_window,
                long_burn_rate=long_burn,
                short_burn_rate=short_burn,
                threshold=rule.threshold,
            )
    return None


class LogAnalyzer:
    """Consume JSONL lines and track SLO windows per service and route."""

    def __init__(
        self,
        slo_target: float = 0.999,
        lateness_s: float = 60.0,
        rules: Sequence[AlertRule] = DEFAULT_RULES,
    ) -> None:
        self.slo_target = slo_target
        self.lateness_s = lateness_s
        self.rules = tuple(rules)
        self.groups: dict[tuple[str, str], SlidingWindowAggregator] = {}
        self.lines_read = 0
        self.records_accepted = 0
        self.malformed = 0
        self.late_dropped = 0

    def ingest_line(self, line: str) -> None:
        """Ingest a single line; blank lines are ignored."""
        if not line.strip():
            return
        self.lines_read += 1
        try:
            service, route, event = parse_record(line)
        except MalformedRecord:
            self.malformed += 1
            return
        group = self.groups.get((service, route))
        if group is None:
            group = SlidingWindowAggregator(self.slo_target, self.lateness_s)
            self.groups[(service, route)] = group
        if group.add(event):
            self.records_accepted += 1
        else:
            self.late_dropped += 1

    def ingest(self, lines: Iterable[str]) -> LogAnalyzer:
        """Ingest every line from an iterable such as an open file."""
        for line in lines:
            self.ingest_line(line)
        return self

    def alerts(self) -> list[Alert]:
        """Return fired alerts sorted by service and route."""
        fired = (
            evaluate_alerts(service, route, self.groups[(service, route)].stats(), self.rules)
            for service, route in sorted(self.groups)
        )
        return [alert for alert in fired if alert is not None]

    def digest(self) -> dict[str, Any]:
        """Build a deterministic, JSON-serialisable incident digest."""
        routes = []
        for service, route in sorted(self.groups):
            aggregator = self.groups[(service, route)]
            routes.append(
                {
                    "service": service,
                    "route": route,
                    "as_of": aggregator.newest,
                    "windows": [_window_dict(stats) for stats in aggregator.stats()],
                }
            )
        return {
            "slo_target": self.slo_target,
            "lateness_s": self.lateness_s,
            "summary": {
                "lines_read": self.lines_read,
                "records_accepted": self.records_accepted,
                "malformed": self.malformed,
                "late_dropped": self.late_dropped,
            },
            "alerts": [_alert_dict(alert) for alert in self.alerts()],
            "routes": routes,
        }


def _round(value: float | None) -> float | None:
    return None if value is None else round(value, 4)


def _window_dict(stats: WindowStats) -> dict[str, Any]:
    return {
        "window": stats.window,
        "requests": stats.requests,
        "errors": stats.errors,
        "error_rate": _round(stats.error_rate),
        "p50_ms": stats.p50_ms,
        "p95_ms": stats.p95_ms,
        "p99_ms": stats.p99_ms,
        "burn_rate": _round(stats.burn_rate),
    }


def _alert_dict(alert: Alert) -> dict[str, Any]:
    return {
        "service": alert.service,
        "route": alert.route,
        "severity": alert.severity,
        "long_window": alert.long_window,
        "short_window": alert.short_window,
        "long_burn_rate": _round(alert.long_burn_rate),
        "short_burn_rate": _round(alert.short_burn_rate),
        "threshold": alert.threshold,
    }


def render_json(digest: dict[str, Any]) -> str:
    """Render a digest as stable, key-sorted JSON."""
    return json.dumps(digest, indent=2, sort_keys=True) + "\n"


def _cell(value: Any) -> str:
    return "-" if value is None else str(value)


def render_markdown(digest: dict[str, Any]) -> str:
    """Render a digest as a Markdown incident report."""
    summary = digest["summary"]
    lines = [
        "# SLO Incident Digest",
        "",
        f"- SLO target: {digest['slo_target']}",
        f"- Lateness horizon: {digest['lateness_s']}s",
        f"- Lines read: {summary['lines_read']}",
        f"- Records accepted: {summary['records_accepted']}",
        f"- Malformed records: {summary['malformed']}",
        f"- Late events dropped: {summary['late_dropped']}",
        "",
        "## Alerts",
        "",
    ]
    if digest["alerts"]:
        lines.append("| Severity | Service | Route | Windows | Burn rates | Threshold |")
        lines.append("| --- | --- | --- | --- | --- | --- |")
        for alert in digest["alerts"]:
            lines.append(
                f"| {alert['severity'].upper()} | {alert['service']} | {alert['route']} "
                f"| {alert['long_window']}/{alert['short_window']} "
                f"| {alert['long_burn_rate']}/{alert['short_burn_rate']} "
                f"| {alert['threshold']} |"
            )
    else:
        lines.append("No alerts firing.")
    lines.extend(["", "## Routes"])
    for entry in digest["routes"]:
        lines.extend(
            [
                "",
                f"### {entry['service']} {entry['route']}",
                "",
                "| Window | Requests | Errors | Error rate | p50 ms | p95 ms | p99 ms | Burn rate |",
                "| --- | --- | --- | --- | --- | --- | --- | --- |",
            ]
        )
        for window in entry["windows"]:
            cells = (
                window["window"],
                window["requests"],
                window["errors"],
                window["error_rate"],
                window["p50_ms"],
                window["p95_ms"],
                window["p99_ms"],
                window["burn_rate"],
            )
            lines.append("| " + " | ".join(_cell(cell) for cell in cells) + " |")
    return "\n".join(lines) + "\n"
