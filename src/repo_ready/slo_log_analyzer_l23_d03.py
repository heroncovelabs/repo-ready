"""Streaming JSONL service log analyzer with multi-window burn-rate alerts.

Each input line is one JSON object describing a request::

    {"ts": "2024-05-01T12:00:00Z", "service": "api", "route": "/users",
     "latency_ms": 42.5, "status": 200}

``ts`` is an ISO-8601 string (naive values are read as UTC) or epoch seconds.
A request counts as an error when ``status`` is 500 or above. Lines are
consumed one at a time, so arbitrarily large logs never have to fit in
memory beyond the 6-hour window. Blank lines are skipped; lines that are not
valid records are counted as malformed and otherwise ignored.

Events may arrive out of order. The analyzer tracks a watermark (the newest
timestamp seen so far) and accepts events up to ``lateness_s`` seconds older
than it; anything older is counted as late and dropped, because the windows
it belonged to may already have been reported.

Alerts follow the multi-window, multi-burn-rate approach: a rule fires only
when both its long and short window burn faster than its threshold, so a
brief spike that has already stopped does not page anyone. Only the most
severe firing rule is reported per service and route.

The digest is evaluated at the watermark rather than the wall clock, so the
same input always produces byte-identical Markdown and JSON output.
"""

from __future__ import annotations

import json
import math
from collections.abc import Iterable
from dataclasses import dataclass, field
from datetime import datetime, timezone

from repo_ready.slo_windows_l23_d03 import (
    WINDOWS,
    SlidingWindowAggregator,
    WindowStats,
    validate_slo_target,
)

PAGE = "page"
TICKET = "ticket"


@dataclass(frozen=True)
class AlertRule:
    severity: str
    long_window: str
    short_window: str
    threshold: float


# Ordered by severity: the first firing rule wins for a service and route.
DEFAULT_ALERT_RULES: tuple[AlertRule, ...] = (
    AlertRule(PAGE, "1h", "5m", 14.4),
    AlertRule(TICKET, "6h", "1h", 6.0),
)


@dataclass(frozen=True)
class LogRecord:
    timestamp: float
    service: str
    route: str
    latency_ms: float
    is_error: bool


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

    def to_dict(self) -> dict[str, object]:
        return {
            "service": self.service,
            "route": self.route,
            "severity": self.severity,
            "long_window": self.long_window,
            "short_window": self.short_window,
            "long_burn_rate": round(self.long_burn_rate, 4),
            "short_burn_rate": round(self.short_burn_rate, 4),
            "threshold": self.threshold,
        }


def parse_timestamp(value: object) -> float:
    if isinstance(value, bool):
        raise ValueError("timestamp must not be a boolean")
    if isinstance(value, (int, float)):
        if not math.isfinite(value):
            raise ValueError("timestamp must be finite")
        return float(value)
    if isinstance(value, str):
        parsed = datetime.fromisoformat(value)
        if parsed.tzinfo is None:
            parsed = parsed.replace(tzinfo=timezone.utc)
        return parsed.timestamp()
    raise ValueError("timestamp must be an ISO-8601 string or epoch seconds")


def parse_record(line: str) -> LogRecord:
    """Parse one JSONL line, raising ValueError when it is not a valid record."""
    data = json.loads(line)
    if not isinstance(data, dict):
        raise ValueError("record must be a JSON object")
    service = data.get("service")
    route = data.get("route")
    latency = data.get("latency_ms")
    status = data.get("status")
    if not isinstance(service, str) or not service:
        raise ValueError("service must be a non-empty string")
    if not isinstance(route, str) or not route:
        raise ValueError("route must be a non-empty string")
    if isinstance(latency, bool) or not isinstance(latency, (int, float)):
        raise ValueError("latency_ms must be a number")
    if not math.isfinite(latency) or latency < 0:
        raise ValueError("latency_ms must be a finite non-negative number")
    if isinstance(status, bool) or not isinstance(status, int):
        raise ValueError("status must be an integer")
    return LogRecord(
        timestamp=parse_timestamp(data.get("ts")),
        service=service,
        route=route,
        latency_ms=float(latency),
        is_error=status >= 500,
    )


@dataclass
class LogAnalyzer:
    slo_target: float = 0.999
    lateness_s: float = 60.0
    rules: tuple[AlertRule, ...] = DEFAULT_ALERT_RULES
    lines_read: int = 0
    accepted: int = 0
    malformed: int = 0
    late_dropped: int = 0
    watermark: float | None = None
    groups: dict[tuple[str, str], SlidingWindowAggregator] = field(default_factory=dict)

    def __post_init__(self) -> None:
        validate_slo_target(self.slo_target)
        if self.lateness_s < 0:
            raise ValueError("lateness_s must be non-negative")
        for rule in self.rules:
            if rule.long_window not in WINDOWS or rule.short_window not in WINDOWS:
                raise ValueError(f"unknown window in alert rule {rule}")

    def ingest(self, lines: Iterable[str]) -> None:
        for line in lines:
            self.ingest_line(line)

    def ingest_line(self, line: str) -> None:
        if not line.strip():
            return
        self.lines_read += 1
        try:
            record = parse_record(line)
        except ValueError:  # json.JSONDecodeError is a ValueError subclass
            self.malformed += 1
            return
        if self.watermark is not None and record.timestamp < self.watermark - self.lateness_s:
            self.late_dropped += 1
            return
        if self.watermark is None or record.timestamp > self.watermark:
            self.watermark = record.timestamp
        key = (record.service, record.route)
        aggregator = self.groups.get(key)
        if aggregator is None:
            aggregator = self.groups[key] = SlidingWindowAggregator(self.slo_target)
        aggregator.add(record.timestamp, record.latency_ms, record.is_error)
        aggregator.evict(self.watermark)
        self.accepted += 1

    def window_stats(self) -> dict[tuple[str, str], dict[str, WindowStats]]:
        if self.watermark is None:
            return {}
        return {key: self.groups[key].snapshot(self.watermark) for key in sorted(self.groups)}

    def evaluate_alerts(self) -> list[Alert]:
        alerts = []
        for (service, route), stats in self.window_stats().items():
            for rule in self.rules:
                long_burn = stats[rule.long_window].burn_rate
                short_burn = stats[rule.short_window].burn_rate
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
                    break
        return alerts


def build_digest(analyzer: LogAnalyzer) -> dict[str, object]:
    evaluated_at = None
    if analyzer.watermark is not None:
        evaluated_at = (
            datetime.fromtimestamp(analyzer.watermark, tz=timezone.utc)
            .isoformat()
            .replace("+00:00", "Z")
        )
    return {
        "evaluated_at": evaluated_at,
        "slo_target": analyzer.slo_target,
        "lateness_s": analyzer.lateness_s,
        "ingest": {
            "lines_read": analyzer.lines_read,
            "accepted": analyzer.accepted,
            "malformed": analyzer.malformed,
            "late_dropped": analyzer.late_dropped,
        },
        "alerts": [alert.to_dict() for alert in analyzer.evaluate_alerts()],
        "groups": [
            {
                "service": service,
                "route": route,
                "windows": {name: window.to_dict() for name, window in stats.items()},
            }
            for (service, route), stats in analyzer.window_stats().items()
        ],
    }


def render_json(digest: dict[str, object]) -> str:
    return json.dumps(digest, indent=2, sort_keys=True) + "\n"


def _format_ms(value: object) -> str:
    return "-" if value is None else f"{value:g}"


def render_markdown(digest: dict[str, object]) -> str:
    ingest = digest["ingest"]
    lines = [
        "# SLO incident digest",
        "",
        f"- Evaluated at: {digest['evaluated_at'] or 'n/a (no events)'}",
        f"- SLO target: {digest['slo_target']}",
        f"- Lines read: {ingest['lines_read']}, accepted: {ingest['accepted']}, "
        f"malformed: {ingest['malformed']}, late dropped: {ingest['late_dropped']}",
        "",
        "## Alerts",
        "",
    ]
    alerts = digest["alerts"]
    if not alerts:
        lines.append("No alerts firing.")
    else:
        lines.append("| Severity | Service | Route | Windows | Burn rates | Threshold |")
        lines.append("| --- | --- | --- | --- | --- | --- |")
        for alert in alerts:
            lines.append(
                f"| {alert['severity'].upper()} | {alert['service']} | {alert['route']} "
                f"| {alert['long_window']}/{alert['short_window']} "
                f"| {alert['long_burn_rate']:.2f}/{alert['short_burn_rate']:.2f} "
                f"| {alert['threshold']:g} |"
            )
    lines += ["", "## Windows", ""]
    groups = digest["groups"]
    if not groups:
        lines.append("No traffic recorded.")
    else:
        lines.append(
            "| Service | Route | Window | Requests | Errors | Burn rate | p50 ms | p95 ms | p99 ms |"
        )
        lines.append("| --- | --- | --- | --- | --- | --- | --- | --- | --- |")
        for group in groups:
            for window in group["windows"].values():
                lines.append(
                    f"| {group['service']} | {group['route']} | {window['window']} "
                    f"| {window['requests']} | {window['errors']} "
                    f"| {window['burn_rate']:.2f} | {_format_ms(window['p50_ms'])} "
                    f"| {_format_ms(window['p95_ms'])} | {_format_ms(window['p99_ms'])} |"
                )
    return "\n".join(lines) + "\n"
