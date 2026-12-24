"""Streaming JSONL service log analyzer with multi-window burn-rate SLO alerts.

Each input line is one JSON object describing a request::

    {"timestamp": "2026-01-01T00:00:00Z", "service": "api", "route": "/v1/items",
     "latency_ms": 42.5, "status": 200}

``timestamp`` is an ISO 8601 string (naive values are treated as UTC) or epoch
seconds. A request counts as an error when ``status`` is 500 or above.

``SloLogAnalyzer`` consumes lines one at a time, so arbitrarily large logs
can be streamed from an open file. Records are grouped per ``(service,
route)`` and fed into a ``SlidingWindowAggregator``. Lines that are not valid
records are counted by reason instead of raising; blank lines are ignored.

Records may arrive out of order. The watermark is the newest timestamp seen
so far; a record older than ``watermark - lateness_s`` is counted as late and
dropped, while anything within the horizon is inserted at its sorted place.

Alerts follow the multi-window burn-rate approach: a rule fires when the burn
rate over both its long and short windows reaches the threshold. By default a
fast burn (``1h`` and ``5m`` at 14.4x) pages and a slow burn (``6h`` and
``1h`` at 6x) opens a ticket. Rules are checked in order and only the first
firing rule is reported for each group, so the most severe rule goes first.
All windows are evaluated at the watermark, so a group without recent traffic
reports empty windows rather than stale ones.

``IncidentDigest`` renders the result as Markdown or JSON; both are
deterministic for the same input.
"""

from __future__ import annotations

import json
import math
from collections import Counter
from collections.abc import Iterable, Sequence
from dataclasses import dataclass
from datetime import UTC, datetime

from .slo_windows_l23_a03 import (
    WINDOWS,
    Sample,
    SlidingWindowAggregator,
    WindowStats,
    validate_slo_target,
)

PAGE = "page"
TICKET = "ticket"

INVALID_JSON = "invalid_json"
NOT_AN_OBJECT = "not_an_object"
MISSING_FIELD = "missing_field"
INVALID_FIELD = "invalid_field"

REQUIRED_FIELDS: tuple[str, ...] = ("timestamp", "service", "route", "latency_ms", "status")


@dataclass(frozen=True)
class AlertRule:
    severity: str
    long_window: str
    short_window: str
    threshold: float


DEFAULT_ALERT_RULES: tuple[AlertRule, ...] = (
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
            "long_burn_rate": self.long_burn_rate,
            "short_burn_rate": self.short_burn_rate,
        }


@dataclass(frozen=True)
class LogRecord:
    service: str
    route: str
    sample: Sample


class MalformedRecord(ValueError):
    """Raised by ``parse_record`` with one of the malformed-reason constants."""

    def __init__(self, reason: str, detail: str) -> None:
        super().__init__(f"{reason}: {detail}")
        self.reason = reason


def _is_number(value: object) -> bool:
    return isinstance(value, int | float) and not isinstance(value, bool) and math.isfinite(value)


def _parse_timestamp(value: object) -> float:
    if _is_number(value):
        return float(value)
    if isinstance(value, str):
        try:
            parsed = datetime.fromisoformat(value)
        except ValueError:
            raise MalformedRecord(INVALID_FIELD, f"timestamp {value!r}") from None
        if parsed.tzinfo is None:
            parsed = parsed.replace(tzinfo=UTC)
        return parsed.timestamp()
    raise MalformedRecord(INVALID_FIELD, f"timestamp {value!r}")


def parse_record(line: str) -> LogRecord:
    """Parse one JSONL line, raising ``MalformedRecord`` when it is not a valid record."""
    try:
        payload = json.loads(line)
    except ValueError:
        raise MalformedRecord(INVALID_JSON, "line is not valid JSON") from None
    if not isinstance(payload, dict):
        raise MalformedRecord(NOT_AN_OBJECT, type(payload).__name__)
    for field in REQUIRED_FIELDS:
        if field not in payload:
            raise MalformedRecord(MISSING_FIELD, field)

    timestamp = _parse_timestamp(payload["timestamp"])
    service, route = payload["service"], payload["route"]
    for field, value in (("service", service), ("route", route)):
        if not isinstance(value, str) or not value.strip():
            raise MalformedRecord(INVALID_FIELD, field)
    latency = payload["latency_ms"]
    if not _is_number(latency) or latency < 0:
        raise MalformedRecord(INVALID_FIELD, "latency_ms")
    status = payload["status"]
    if isinstance(status, bool) or not isinstance(status, int) or not 100 <= status <= 599:
        raise MalformedRecord(INVALID_FIELD, "status")

    return LogRecord(
        service=service,
        route=route,
        sample=Sample(timestamp=timestamp, latency_ms=float(latency), is_error=status >= 500),
    )


@dataclass(frozen=True)
class GroupSummary:
    service: str
    route: str
    windows: tuple[WindowStats, ...]

    def to_dict(self) -> dict[str, object]:
        return {
            "service": self.service,
            "route": self.route,
            "windows": [stats.to_dict() for stats in self.windows],
        }


def _iso(timestamp: float | None) -> str | None:
    if timestamp is None:
        return None
    return datetime.fromtimestamp(timestamp, UTC).isoformat().replace("+00:00", "Z")


def _fmt(value: float | None) -> str:
    return "-" if value is None else f"{value:.2f}"


@dataclass(frozen=True)
class IncidentDigest:
    evaluated_at: float | None
    slo_target: float
    lateness_s: float
    lines_read: int
    records_accepted: int
    late_dropped: int
    malformed: dict[str, int]
    groups: tuple[GroupSummary, ...]
    alerts: tuple[Alert, ...]

    @property
    def malformed_total(self) -> int:
        return sum(self.malformed.values())

    def to_dict(self) -> dict[str, object]:
        return {
            "evaluated_at": _iso(self.evaluated_at),
            "slo_target": self.slo_target,
            "lateness_s": self.lateness_s,
            "lines_read": self.lines_read,
            "records_accepted": self.records_accepted,
            "late_dropped": self.late_dropped,
            "malformed_total": self.malformed_total,
            "malformed": dict(sorted(self.malformed.items())),
            "groups": [group.to_dict() for group in self.groups],
            "alerts": [alert.to_dict() for alert in self.alerts],
        }

    def to_json(self) -> str:
        return json.dumps(self.to_dict(), indent=2, sort_keys=True) + "\n"

    def to_markdown(self) -> str:
        malformed = ", ".join(f"{reason}: {count}" for reason, count in sorted(self.malformed.items()))
        lines = [
            "# SLO incident digest",
            "",
            f"- Evaluated at: {_iso(self.evaluated_at) or 'no traffic'}",
            f"- SLO target: {self.slo_target:.4%}",
            f"- Lateness horizon: {self.lateness_s:g}s",
            f"- Lines read: {self.lines_read}",
            f"- Records accepted: {self.records_accepted}",
            f"- Late records dropped: {self.late_dropped}",
            f"- Malformed records: {self.malformed_total}" + (f" ({malformed})" if malformed else ""),
            "",
            "## Alerts",
            "",
        ]
        if self.alerts:
            lines.append("| Severity | Service | Route | Windows | Long burn | Short burn | Threshold |")
            lines.append("| --- | --- | --- | --- | --- | --- | --- |")
            for alert in self.alerts:
                lines.append(
                    f"| {alert.severity.upper()} | {alert.service} | {alert.route} "
                    f"| {alert.long_window}/{alert.short_window} | {_fmt(alert.long_burn_rate)} "
                    f"| {_fmt(alert.short_burn_rate)} | {_fmt(alert.threshold)} |"
                )
        else:
            lines.append("No alerts firing.")
        lines += ["", "## Windows", ""]
        if self.groups:
            lines.append(
                "| Service | Route | Window | Requests | Errors | Error rate | Burn rate "
                "| p50 ms | p95 ms | p99 ms |"
            )
            lines.append("| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |")
            for group in self.groups:
                for stats in group.windows:
                    lines.append(
                        f"| {group.service} | {group.route} | {stats.window} | {stats.total} "
                        f"| {stats.errors} | {stats.error_rate:.4%} | {_fmt(stats.burn_rate)} "
                        f"| {_fmt(stats.p50_ms)} | {_fmt(stats.p95_ms)} | {_fmt(stats.p99_ms)} |"
                    )
        else:
            lines.append("No traffic recorded.")
        return "\n".join(lines) + "\n"


class SloLogAnalyzer:
    """Streams JSONL records into per-(service, route) sliding windows."""

    def __init__(
        self,
        slo_target: float = 0.999,
        lateness_s: float = 300.0,
        rules: Sequence[AlertRule] = DEFAULT_ALERT_RULES,
    ) -> None:
        if lateness_s < 0:
            raise ValueError(f"lateness_s must be non-negative, got {lateness_s}")
        for rule in rules:
            for window in (rule.long_window, rule.short_window):
                if window not in WINDOWS:
                    raise ValueError(f"unknown window {window!r} in {rule.severity} rule")
        validate_slo_target(slo_target)
        self.slo_target = slo_target
        self.lateness_s = lateness_s
        self.rules = tuple(rules)
        self.watermark: float | None = None
        self.lines_read = 0
        self.records_accepted = 0
        self.late_dropped = 0
        self.malformed: Counter[str] = Counter()
        self._groups: dict[tuple[str, str], SlidingWindowAggregator] = {}

    def ingest_line(self, line: str) -> bool:
        """Ingest one line; return ``True`` when it was accepted into a window."""
        if not line.strip():
            return False
        self.lines_read += 1
        try:
            record = parse_record(line)
        except MalformedRecord as exc:
            self.malformed[exc.reason] += 1
            return False
        timestamp = record.sample.timestamp
        if self.watermark is not None and timestamp < self.watermark - self.lateness_s:
            self.late_dropped += 1
            return False
        if self.watermark is None or timestamp > self.watermark:
            self.watermark = timestamp
        key = (record.service, record.route)
        if key not in self._groups:
            self._groups[key] = SlidingWindowAggregator(self.slo_target)
        self._groups[key].add(record.sample)
        self.records_accepted += 1
        return True

    def ingest(self, lines: Iterable[str]) -> None:
        for line in lines:
            self.ingest_line(line)

    def _snapshots(self) -> list[tuple[tuple[str, str], dict[str, WindowStats]]]:
        if self.watermark is None:
            return []
        return [(key, self._groups[key].snapshot(self.watermark)) for key in sorted(self._groups)]

    @staticmethod
    def _evaluate(
        key: tuple[str, str], stats: dict[str, WindowStats], rules: Sequence[AlertRule]
    ) -> Alert | None:
        for rule in rules:
            long_burn = stats[rule.long_window].burn_rate
            short_burn = stats[rule.short_window].burn_rate
            if long_burn >= rule.threshold and short_burn >= rule.threshold:
                return Alert(
                    service=key[0],
                    route=key[1],
                    severity=rule.severity,
                    long_window=rule.long_window,
                    short_window=rule.short_window,
                    threshold=rule.threshold,
                    long_burn_rate=long_burn,
                    short_burn_rate=short_burn,
                )
        return None

    def evaluate(self) -> list[Alert]:
        """Return the most severe firing alert per group, ordered by service and route."""
        return list(self.digest().alerts)

    def digest(self) -> IncidentDigest:
        snapshots = self._snapshots()
        alerts = (self._evaluate(key, stats, self.rules) for key, stats in snapshots)
        return IncidentDigest(
            evaluated_at=self.watermark,
            slo_target=self.slo_target,
            lateness_s=self.lateness_s,
            lines_read=self.lines_read,
            records_accepted=self.records_accepted,
            late_dropped=self.late_dropped,
            malformed=dict(self.malformed),
            groups=tuple(
                GroupSummary(service=key[0], route=key[1], windows=tuple(stats.values()))
                for key, stats in snapshots
            ),
            alerts=tuple(alert for alert in alerts if alert is not None),
        )
