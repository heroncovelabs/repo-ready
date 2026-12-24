"""Streaming JSONL service-log analyzer with multi-window burn-rate SLO alerts.

Each input line is one JSON object describing a request::

    {"ts": 1700000000.5, "service": "api", "route": "/users",
     "latency_ms": 42.0, "status": 200}

``ts`` is epoch seconds or an ISO-8601 string (naive values are UTC). A status
of 500 or above counts against the error budget. Lines that are not valid
JSON objects or lack valid fields are counted as malformed, by reason, and
never stop ingestion. Blank lines are ignored.

Events may arrive out of order by up to ``lateness_s`` seconds behind the
newest timestamp seen; older events are dropped and counted as late. All
windows are evaluated at the newest timestamp seen, so a route that went
quiet reports zero-traffic windows.

Alerts follow the multi-window burn-rate approach: a rule fires only when
both its long and short window burn faster than its threshold, so alerts
need sustained burn to fire yet reset quickly once the burn stops. By default
a 1h/5m burn of 14.4x pages and a 6h/1h burn of 6x opens a ticket.

``build_digest`` returns a JSON-ready summary; ``render_json`` and
``render_markdown`` turn it into byte-for-byte deterministic reports.
"""

from __future__ import annotations

import json
import math
from collections import Counter
from collections.abc import Iterable
from dataclasses import dataclass, field
from datetime import datetime, timezone

from repo_ready.slo_windows_l23_b03 import (
    MAX_WINDOW_S,
    WINDOWS,
    SlidingWindowAggregator,
    WindowStats,
)

PAGE = "page"
TICKET = "ticket"
SEVERITY_ORDER = {PAGE: 0, TICKET: 1}

ERROR_STATUS_MIN = 500


@dataclass(frozen=True)
class AlertRule:
    severity: str
    long_window: str
    short_window: str
    threshold: float


DEFAULT_RULES: tuple[AlertRule, ...] = (
    AlertRule(PAGE, long_window="1h", short_window="5m", threshold=14.4),
    AlertRule(TICKET, long_window="6h", short_window="1h", threshold=6.0),
)


@dataclass(frozen=True)
class AnalyzerConfig:
    slo_target: float = 0.999
    lateness_s: float = 60.0
    rules: tuple[AlertRule, ...] = DEFAULT_RULES


@dataclass(frozen=True)
class Alert:
    service: str
    route: str
    severity: str
    long_window: str
    short_window: str
    threshold: float
    long_burn_rate: float
    short_burn_rate: float

    def to_dict(self) -> dict[str, object]:
        return {
            "service": self.service,
            "route": self.route,
            "severity": self.severity,
            "long_window": self.long_window,
            "short_window": self.short_window,
            "threshold": self.threshold,
            "long_burn_rate": round(self.long_burn_rate, 4),
            "short_burn_rate": round(self.short_burn_rate, 4),
        }


@dataclass(frozen=True)
class LogRecord:
    timestamp: float
    service: str
    route: str
    latency_ms: float
    is_error: bool


class MalformedRecord(ValueError):
    """Raised by ``parse_record`` with a short, countable reason."""


def _parse_timestamp(value: object) -> float:
    if isinstance(value, bool):
        raise MalformedRecord("invalid_ts")
    if isinstance(value, (int, float)):
        if not math.isfinite(value):
            raise MalformedRecord("invalid_ts")
        return float(value)
    if isinstance(value, str):
        try:
            parsed = datetime.fromisoformat(value)
        except ValueError:
            raise MalformedRecord("invalid_ts") from None
        if parsed.tzinfo is None:
            parsed = parsed.replace(tzinfo=timezone.utc)
        return parsed.timestamp()
    raise MalformedRecord("invalid_ts")


def parse_record(line: str) -> LogRecord:
    """Parse one JSONL line, raising ``MalformedRecord`` when it is unusable."""
    try:
        payload = json.loads(line)
    except json.JSONDecodeError:
        raise MalformedRecord("invalid_json") from None
    if not isinstance(payload, dict):
        raise MalformedRecord("not_an_object")
    for key in ("ts", "service", "route", "latency_ms", "status"):
        if key not in payload:
            raise MalformedRecord(f"missing_{key}")

    timestamp = _parse_timestamp(payload["ts"])
    service, route = payload["service"], payload["route"]
    if not isinstance(service, str) or not service:
        raise MalformedRecord("invalid_service")
    if not isinstance(route, str) or not route:
        raise MalformedRecord("invalid_route")
    latency = payload["latency_ms"]
    if (
        isinstance(latency, bool)
        or not isinstance(latency, (int, float))
        or not math.isfinite(latency)
        or latency < 0
    ):
        raise MalformedRecord("invalid_latency_ms")
    status = payload["status"]
    if isinstance(status, bool) or not isinstance(status, int):
        raise MalformedRecord("invalid_status")
    return LogRecord(timestamp, service, route, latency, status >= ERROR_STATUS_MIN)


@dataclass
class IngestCounters:
    lines: int = 0
    accepted: int = 0
    malformed: int = 0
    late_dropped: int = 0
    out_of_order: int = 0
    malformed_reasons: Counter[str] = field(default_factory=Counter)


class LogAnalyzer:
    """Consume JSONL lines incrementally and track SLO windows per service route."""

    def __init__(self, config: AnalyzerConfig | None = None) -> None:
        self.config = config or AnalyzerConfig()
        if self.config.lateness_s < 0:
            raise ValueError("lateness_s must be non-negative")
        self.counters = IngestCounters()
        self.now: float | None = None
        self._streams: dict[tuple[str, str], SlidingWindowAggregator] = {}

    def ingest(self, lines: Iterable[str]) -> None:
        for line in lines:
            self.ingest_line(line)

    def ingest_line(self, line: str) -> None:
        if not line.strip():
            return
        self.counters.lines += 1
        try:
            record = parse_record(line)
        except MalformedRecord as exc:
            self.counters.malformed += 1
            self.counters.malformed_reasons[str(exc)] += 1
            return
        self.add_record(record)

    def add_record(self, record: LogRecord) -> None:
        if self.now is not None and record.timestamp < self.now:
            if record.timestamp < self.now - self.config.lateness_s:
                self.counters.late_dropped += 1
                return
            self.counters.out_of_order += 1
        else:
            self.now = record.timestamp
        self.counters.accepted += 1
        stream = self._streams.setdefault(
            (record.service, record.route), SlidingWindowAggregator()
        )
        stream.add(record.timestamp, record.latency_ms, record.is_error)
        stream.evict_through(self.now - MAX_WINDOW_S)

    def window_stats(self) -> dict[tuple[str, str], dict[str, WindowStats]]:
        """Return per-route statistics for every window, evaluated at ``now``."""
        if self.now is None:
            return {}
        return {
            key: self._streams[key].all_stats(self.now, self.config.slo_target)
            for key in sorted(self._streams)
        }

    def evaluate_alerts(self) -> list[Alert]:
        return evaluate_alerts(self.window_stats(), self.config.rules)


def evaluate_alerts(
    stats: dict[tuple[str, str], dict[str, WindowStats]],
    rules: Iterable[AlertRule] = DEFAULT_RULES,
) -> list[Alert]:
    """Fire each rule whose long and short window burn rates both reach its threshold."""
    alerts = []
    for (service, route), windows in stats.items():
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
                        threshold=rule.threshold,
                        long_burn_rate=long_burn,
                        short_burn_rate=short_burn,
                    )
                )
    alerts.sort(key=lambda a: (SEVERITY_ORDER.get(a.severity, 99), a.service, a.route))
    return alerts


def build_digest(analyzer: LogAnalyzer) -> dict[str, object]:
    stats = analyzer.window_stats()
    counters = analyzer.counters
    return {
        "evaluated_at": analyzer.now,
        "slo_target": analyzer.config.slo_target,
        "lateness_s": analyzer.config.lateness_s,
        "counters": {
            "lines": counters.lines,
            "accepted": counters.accepted,
            "malformed": counters.malformed,
            "late_dropped": counters.late_dropped,
            "out_of_order": counters.out_of_order,
        },
        "malformed_reasons": dict(sorted(counters.malformed_reasons.items())),
        "alerts": [alert.to_dict() for alert in evaluate_alerts(stats, analyzer.config.rules)],
        "routes": [
            {
                "service": service,
                "route": route,
                "windows": {name: windows[name].to_dict() for name in WINDOWS},
            }
            for (service, route), windows in stats.items()
        ],
    }


def render_json(digest: dict[str, object]) -> str:
    return json.dumps(digest, indent=2, sort_keys=True) + "\n"


def _cell(value: object) -> str:
    if value is None:
        return "-"
    if isinstance(value, float):
        return f"{value:g}"
    return str(value)


def _evaluated_at(timestamp: float | None) -> str:
    if timestamp is None:
        return "n/a (no events)"
    moment = datetime.fromtimestamp(timestamp, tz=timezone.utc)
    return moment.isoformat().replace("+00:00", "Z")


def render_markdown(digest: dict[str, object]) -> str:
    counters = digest["counters"]
    lines = [
        "# SLO incident digest",
        "",
        f"- Evaluated at: {_evaluated_at(digest['evaluated_at'])}",
        f"- SLO target: {digest['slo_target']:.4%}",
        f"- Lateness horizon: {_cell(digest['lateness_s'])}s",
        (
            f"- Lines: {counters['lines']} (accepted {counters['accepted']}, "
            f"malformed {counters['malformed']}, late dropped {counters['late_dropped']}, "
            f"out of order {counters['out_of_order']})"
        ),
    ]
    for reason, count in digest["malformed_reasons"].items():
        lines.append(f"  - {reason}: {count}")

    lines += ["", "## Alerts", ""]
    if digest["alerts"]:
        lines += [
            "| Severity | Service | Route | Windows | Long burn | Short burn | Threshold |",
            "| --- | --- | --- | --- | --- | --- | --- |",
        ]
        for alert in digest["alerts"]:
            lines.append(
                f"| {alert['severity'].upper()} | {alert['service']} | {alert['route']} "
                f"| {alert['long_window']}/{alert['short_window']} "
                f"| {_cell(alert['long_burn_rate'])} | {_cell(alert['short_burn_rate'])} "
                f"| {_cell(alert['threshold'])} |"
            )
    else:
        lines.append("No alerts firing.")

    lines += ["", "## Routes", ""]
    if digest["routes"]:
        lines += [
            "| Service | Route | Window | Requests | Errors | Burn rate | p50 ms | p95 ms | p99 ms |",
            "| --- | --- | --- | --- | --- | --- | --- | --- | --- |",
        ]
        for entry in digest["routes"]:
            for window in entry["windows"].values():
                lines.append(
                    f"| {entry['service']} | {entry['route']} | {window['window']} "
                    f"| {window['total']} | {window['errors']} | {_cell(window['burn_rate'])} "
                    f"| {_cell(window['p50'])} | {_cell(window['p95'])} | {_cell(window['p99'])} |"
                )
    else:
        lines.append("No traffic recorded.")
    return "\n".join(lines) + "\n"
