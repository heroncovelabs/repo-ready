"""Streaming JSONL service log analyzer with multi-window burn-rate SLO alerts.

Each input line is a JSON object such as::

    {"ts": "2026-01-01T00:00:00Z", "service": "api", "route": "/users",
     "latency_ms": 42.5, "status": 200}

``ts`` is either epoch seconds or an ISO-8601 string (naive values are read
as UTC). A record counts as an error when ``status`` is 500 or above.

``LogAnalyzer.ingest`` consumes lines one at a time, so a file object can be
streamed without loading it into memory. Lines that are not valid records are
counted per reason instead of raising. The analyzer keeps a watermark (the
newest timestamp seen); records older than ``watermark - lateness_s`` are
counted as late and dropped, while anything within the horizon is merged in
timestamp order.

Alerts follow the multi-window burn-rate scheme: a rule fires for a
service/route only when both its long and short windows burn the error budget
at or above the rule's threshold. Rules are checked in order and the first
firing rule wins, so a page suppresses the ticket for the same route.
``build_digest`` returns a JSON-ready summary and ``render_markdown`` /
``render_json`` turn it into byte-for-byte reproducible reports.
"""

from __future__ import annotations

import json
import math
from collections import Counter
from collections.abc import Iterable
from dataclasses import dataclass
from datetime import datetime, timezone

from repo_ready.slo_windows_l23_c03 import WINDOWS, SlidingWindowAggregator, WindowStats

MALFORMED_INVALID_JSON = "invalid_json"
MALFORMED_NOT_OBJECT = "not_object"
MALFORMED_MISSING_FIELD = "missing_field"
MALFORMED_INVALID_FIELD = "invalid_field"

REQUIRED_FIELDS: tuple[str, ...] = ("ts", "service", "route", "latency_ms", "status")


@dataclass(frozen=True)
class AlertRule:
    severity: str
    long_window: str
    short_window: str
    threshold: float


# Burn-rate thresholds from the Google SRE workbook, mapped onto the 5m/1h/6h
# windows: 14.4x spends 2% of a 30-day budget in an hour, 6x spends 5% in 6h.
DEFAULT_RULES: tuple[AlertRule, ...] = (
    AlertRule(severity="page", long_window="1h", short_window="5m", threshold=14.4),
    AlertRule(severity="ticket", long_window="6h", short_window="1h", threshold=6.0),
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
    rule: AlertRule
    long_burn_rate: float
    short_burn_rate: float

    def to_dict(self) -> dict[str, object]:
        return {
            "service": self.service,
            "route": self.route,
            "severity": self.rule.severity,
            "long_window": self.rule.long_window,
            "short_window": self.rule.short_window,
            "threshold": self.rule.threshold,
            "long_burn_rate": round(self.long_burn_rate, 4),
            "short_burn_rate": round(self.short_burn_rate, 4),
        }


class MalformedRecord(ValueError):
    def __init__(self, reason: str) -> None:
        super().__init__(reason)
        self.reason = reason


def parse_record(line: str) -> LogRecord:
    """Parse one JSONL line, raising ``MalformedRecord`` with a reason code."""
    try:
        data = json.loads(line)
    except json.JSONDecodeError as exc:
        raise MalformedRecord(MALFORMED_INVALID_JSON) from exc
    if not isinstance(data, dict):
        raise MalformedRecord(MALFORMED_NOT_OBJECT)
    if any(field not in data for field in REQUIRED_FIELDS):
        raise MalformedRecord(MALFORMED_MISSING_FIELD)

    service, route = data["service"], data["route"]
    latency, status = data["latency_ms"], data["status"]
    if not (isinstance(service, str) and service and isinstance(route, str) and route):
        raise MalformedRecord(MALFORMED_INVALID_FIELD)
    if not _is_number(latency) or latency < 0:
        raise MalformedRecord(MALFORMED_INVALID_FIELD)
    if isinstance(status, bool) or not isinstance(status, int) or not 100 <= status <= 599:
        raise MalformedRecord(MALFORMED_INVALID_FIELD)
    return LogRecord(
        timestamp=_parse_timestamp(data["ts"]),
        service=service,
        route=route,
        latency_ms=float(latency),
        is_error=status >= 500,
    )


def _is_number(value: object) -> bool:
    return (
        isinstance(value, (int, float))
        and not isinstance(value, bool)
        and math.isfinite(value)
    )


def _parse_timestamp(value: object) -> float:
    if _is_number(value):
        return float(value)
    if isinstance(value, str):
        try:
            parsed = datetime.fromisoformat(value)
        except ValueError as exc:
            raise MalformedRecord(MALFORMED_INVALID_FIELD) from exc
        if parsed.tzinfo is None:
            parsed = parsed.replace(tzinfo=timezone.utc)
        return parsed.timestamp()
    raise MalformedRecord(MALFORMED_INVALID_FIELD)


class LogAnalyzer:
    """Incrementally aggregates JSONL records per (service, route)."""

    def __init__(
        self,
        slo_target: float = 0.999,
        lateness_s: float = 60.0,
        rules: tuple[AlertRule, ...] = DEFAULT_RULES,
    ) -> None:
        if not 0 < slo_target < 1:
            raise ValueError(f"slo_target must be in (0, 1), got {slo_target}")
        if lateness_s < 0:
            raise ValueError(f"lateness_s must be non-negative, got {lateness_s}")
        for rule in rules:
            if rule.long_window not in WINDOWS or rule.short_window not in WINDOWS:
                raise ValueError(f"rule {rule.severity!r} uses an unknown window")
        self.slo_target = slo_target
        self.lateness_s = lateness_s
        self.rules = rules
        self.watermark: float | None = None
        self.accepted = 0
        self.late = 0
        self.malformed: Counter[str] = Counter()
        self._groups: dict[tuple[str, str], SlidingWindowAggregator] = {}

    @property
    def malformed_total(self) -> int:
        return sum(self.malformed.values())

    def ingest(self, lines: Iterable[str]) -> None:
        for line in lines:
            self.ingest_line(line)

    def ingest_line(self, line: str) -> None:
        if not line.strip():
            return
        try:
            record = parse_record(line)
        except MalformedRecord as exc:
            self.malformed[exc.reason] += 1
            return
        self.add_record(record)

    def add_record(self, record: LogRecord) -> bool:
        """Aggregate ``record``; return ``False`` if it falls outside the lateness horizon."""
        if self.watermark is not None and record.timestamp < self.watermark - self.lateness_s:
            self.late += 1
            return False
        if self.watermark is None or record.timestamp > self.watermark:
            self.watermark = record.timestamp
        key = (record.service, record.route)
        if key not in self._groups:
            self._groups[key] = SlidingWindowAggregator(self.slo_target)
        self._groups[key].add(record.timestamp, record.latency_ms, record.is_error)
        self.accepted += 1
        return True

    def window_stats(self) -> dict[tuple[str, str], dict[str, WindowStats]]:
        """Per-group statistics for every window, evaluated at the watermark."""
        if self.watermark is None:
            return {}
        return {
            key: {name: aggregator.stats(name, self.watermark) for name in WINDOWS}
            for key, aggregator in sorted(self._groups.items())
        }

    def evaluate_alerts(self) -> list[Alert]:
        alerts = []
        for (service, route), windows in self.window_stats().items():
            for rule in self.rules:
                long_burn = windows[rule.long_window].burn_rate
                short_burn = windows[rule.short_window].burn_rate
                if long_burn >= rule.threshold and short_burn >= rule.threshold:
                    alerts.append(Alert(service, route, rule, long_burn, short_burn))
                    break
        return alerts

    def build_digest(self) -> dict[str, object]:
        groups = [
            {
                "service": service,
                "route": route,
                "windows": {name: stats.to_dict() for name, stats in windows.items()},
            }
            for (service, route), windows in self.window_stats().items()
        ]
        return {
            "slo_target": self.slo_target,
            "lateness_s": self.lateness_s,
            "watermark": self.watermark,
            "records": {
                "accepted": self.accepted,
                "late": self.late,
                "malformed": self.malformed_total,
                "malformed_reasons": dict(sorted(self.malformed.items())),
            },
            "alerts": [alert.to_dict() for alert in self.evaluate_alerts()],
            "groups": groups,
        }


def render_json(digest: dict[str, object]) -> str:
    return json.dumps(digest, indent=2, sort_keys=True) + "\n"


def render_markdown(digest: dict[str, object]) -> str:
    records = digest["records"]
    watermark = digest["watermark"]
    watermark_text = (
        "n/a"
        if watermark is None
        else datetime.fromtimestamp(watermark, tz=timezone.utc).isoformat()
    )
    lines = [
        "# SLO Incident Digest",
        "",
        f"- SLO target: {digest['slo_target']}",
        f"- Watermark: {watermark_text}",
        f"- Records: {records['accepted']} accepted, {records['late']} late, "
        f"{records['malformed']} malformed",
    ]
    for reason, count in records["malformed_reasons"].items():
        lines.append(f"  - {reason}: {count}")

    lines += ["", "## Alerts", ""]
    if digest["alerts"]:
        lines += [
            "| Severity | Service | Route | Windows | Burn rates | Threshold |",
            "| --- | --- | --- | --- | --- | --- |",
        ]
        for alert in digest["alerts"]:
            lines.append(
                f"| {alert['severity']} | {alert['service']} | {alert['route']} "
                f"| {alert['long_window']}/{alert['short_window']} "
                f"| {alert['long_burn_rate']}/{alert['short_burn_rate']} "
                f"| {alert['threshold']} |"
            )
    else:
        lines.append("No alerts firing.")

    lines += ["", "## Windows", ""]
    if digest["groups"]:
        lines += [
            "| Service | Route | Window | Requests | Errors | Burn rate | p50 | p95 | p99 |",
            "| --- | --- | --- | --- | --- | --- | --- | --- | --- |",
        ]
        for group in digest["groups"]:
            for name, stats in group["windows"].items():
                p50, p95, p99 = (_format_latency(stats[p]) for p in ("p50", "p95", "p99"))
                lines.append(
                    f"| {group['service']} | {group['route']} | {name} "
                    f"| {stats['total']} | {stats['errors']} | {stats['burn_rate']} "
                    f"| {p50} | {p95} | {p99} |"
                )
    else:
        lines.append("No traffic recorded.")
    return "\n".join(lines) + "\n"


def _format_latency(value: float | None) -> str:
    return "-" if value is None else f"{value:g}"
