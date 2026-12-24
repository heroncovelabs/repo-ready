"""Streaming JSONL service log analyzer with multi-window burn-rate SLO alerts.

Each input line is a JSON object such as::

    {"ts": "2026-01-01T00:00:00Z", "service": "api", "route": "/users",
     "latency_ms": 42.5, "status": 200}

``ts`` is epoch seconds or an ISO-8601 string (naive values are UTC). A request
counts as an error when ``status >= 500``. Lines are processed one at a time,
so arbitrarily large files can be streamed; malformed lines are counted by
reason and skipped, and events older than the lateness horizon are dropped.

Alerts follow the multi-window, multi-burn-rate pattern: a rule fires only
when both its long and short window exceed the threshold, so it triggers on
significant budget consumption yet resets quickly once the problem stops.

- ``page``: 1h and 5m burn rate >= 14.4 (2% of a 30-day budget in an hour);
- ``ticket``: 6h and 1h burn rate >= 6 (5% of a 30-day budget in six hours).

Digests are deterministic: groups are sorted, the evaluation time is the
stream watermark rather than the wall clock, and floats are rounded.
"""

from __future__ import annotations

import json
import math
from collections import Counter
from collections.abc import Iterable
from dataclasses import dataclass, field
from datetime import datetime, timezone

from repo_ready.slo_windows_l23_d03 import (
    LatenessGate,
    SlidingWindowAggregator,
    WindowStats,
)

PAGE = "page"
TICKET = "ticket"
SEVERITY_ORDER = (PAGE, TICKET)
FLOAT_DIGITS = 4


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
class SloPolicy:
    slo_target: float = 0.999
    lateness_s: float = 60.0
    rules: tuple[AlertRule, ...] = DEFAULT_RULES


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


@dataclass(frozen=True)
class GroupReport:
    service: str
    route: str
    windows: dict[str, WindowStats]
    alerts: list[Alert]


@dataclass(frozen=True)
class AnalysisReport:
    evaluated_at: float | None
    slo_target: float
    lines_total: int
    records_accepted: int
    records_late: int
    malformed: dict[str, int]
    groups: list[GroupReport]

    @property
    def alerts(self) -> list[Alert]:
        return [alert for group in self.groups for alert in group.alerts]

    @property
    def status(self) -> str:
        severities = {alert.severity for alert in self.alerts}
        return next((sev for sev in SEVERITY_ORDER if sev in severities), "ok")


class MalformedRecord(ValueError):
    """Raised by ``parse_record`` with a short, stable reason as its message."""


def parse_record(line: str) -> LogRecord:
    try:
        data = json.loads(line)
    except json.JSONDecodeError:
        raise MalformedRecord("invalid_json") from None
    if not isinstance(data, dict):
        raise MalformedRecord("not_an_object")
    service = data.get("service")
    route = data.get("route")
    if not isinstance(service, str) or not service:
        raise MalformedRecord("invalid_service")
    if not isinstance(route, str) or not route:
        raise MalformedRecord("invalid_route")
    latency = data.get("latency_ms")
    if not _is_number(latency) or latency < 0:
        raise MalformedRecord("invalid_latency")
    status = data.get("status")
    if isinstance(status, bool) or not isinstance(status, int):
        raise MalformedRecord("invalid_status")
    return LogRecord(
        timestamp=_parse_timestamp(data.get("ts")),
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
        except ValueError:
            raise MalformedRecord("invalid_timestamp") from None
        if parsed.tzinfo is None:
            parsed = parsed.replace(tzinfo=timezone.utc)
        return parsed.timestamp()
    raise MalformedRecord("invalid_timestamp")


@dataclass
class LogAnalyzer:
    policy: SloPolicy = field(default_factory=SloPolicy)
    lines_total: int = 0
    records_accepted: int = 0
    records_late: int = 0
    malformed: Counter[str] = field(default_factory=Counter)

    def __post_init__(self) -> None:
        self._gate = LatenessGate(self.policy.lateness_s)
        self._groups: dict[tuple[str, str], SlidingWindowAggregator] = {}

    def ingest_line(self, line: str) -> None:
        if not line.strip():
            return
        self.lines_total += 1
        try:
            record = parse_record(line)
        except MalformedRecord as exc:
            self.malformed[str(exc)] += 1
            return
        if not self._gate.admit(record.timestamp):
            self.records_late += 1
            return
        self.records_accepted += 1
        key = (record.service, record.route)
        aggregator = self._groups.setdefault(key, SlidingWindowAggregator())
        aggregator.add(record.timestamp, record.latency_ms, record.is_error)
        aggregator.prune(self._gate.watermark)

    def ingest(self, lines: Iterable[str]) -> None:
        for line in lines:
            self.ingest_line(line)

    def evaluate(self, now: float | None = None) -> AnalysisReport:
        """Evaluate every group at ``now``, defaulting to the stream watermark."""
        if now is None:
            now = self._gate.watermark
        groups = []
        for (service, route), aggregator in sorted(self._groups.items()):
            windows = aggregator.all_stats(now, self.policy.slo_target)
            groups.append(
                GroupReport(
                    service=service,
                    route=route,
                    windows=windows,
                    alerts=evaluate_alerts(service, route, windows, self.policy.rules),
                )
            )
        return AnalysisReport(
            evaluated_at=now,
            slo_target=self.policy.slo_target,
            lines_total=self.lines_total,
            records_accepted=self.records_accepted,
            records_late=self.records_late,
            malformed=dict(sorted(self.malformed.items())),
            groups=groups,
        )


def evaluate_alerts(
    service: str,
    route: str,
    windows: dict[str, WindowStats],
    rules: Iterable[AlertRule],
) -> list[Alert]:
    alerts = []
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
    return alerts


def analyze_lines(lines: Iterable[str], policy: SloPolicy | None = None) -> AnalysisReport:
    analyzer = LogAnalyzer(policy or SloPolicy())
    analyzer.ingest(lines)
    return analyzer.evaluate()


def _round(value: float | None) -> float | None:
    return None if value is None else round(value, FLOAT_DIGITS)


def _window_dict(stats: WindowStats) -> dict[str, object]:
    return {
        "total": stats.total,
        "errors": stats.errors,
        "error_rate": _round(stats.error_rate),
        "burn_rate": _round(stats.burn_rate),
        "p50_ms": _round(stats.p50),
        "p95_ms": _round(stats.p95),
        "p99_ms": _round(stats.p99),
    }


def _alert_dict(alert: Alert) -> dict[str, object]:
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


def report_to_dict(report: AnalysisReport) -> dict[str, object]:
    return {
        "status": report.status,
        "evaluated_at": report.evaluated_at,
        "slo_target": report.slo_target,
        "lines_total": report.lines_total,
        "records_accepted": report.records_accepted,
        "records_late": report.records_late,
        "malformed": report.malformed,
        "alerts": [_alert_dict(alert) for alert in report.alerts],
        "groups": [
            {
                "service": group.service,
                "route": group.route,
                "windows": {name: _window_dict(s) for name, s in group.windows.items()},
            }
            for group in report.groups
        ],
    }


def render_json(report: AnalysisReport) -> str:
    return json.dumps(report_to_dict(report), indent=2, sort_keys=True) + "\n"


def _fmt(value: float | None) -> str:
    return "-" if value is None else f"{round(value, FLOAT_DIGITS):g}"


def render_markdown(report: AnalysisReport) -> str:
    if report.evaluated_at is None:
        evaluated = "n/a"
    else:
        evaluated = datetime.fromtimestamp(report.evaluated_at, timezone.utc).isoformat()
    malformed_total = sum(report.malformed.values())
    lines = [
        "# SLO incident digest",
        "",
        f"- Status: **{report.status.upper()}**",
        f"- Evaluated at: {evaluated}",
        f"- SLO target: {report.slo_target:g}",
        f"- Lines: {report.lines_total} total, {report.records_accepted} accepted, "
        f"{report.records_late} late, {malformed_total} malformed",
    ]
    for reason, count in report.malformed.items():
        lines.append(f"  - {reason}: {count}")
    lines += ["", "## Alerts", ""]
    if report.alerts:
        lines += [
            "| Severity | Service | Route | Windows | Burn rates | Threshold |",
            "| --- | --- | --- | --- | --- | --- |",
        ]
        for alert in report.alerts:
            lines.append(
                f"| {alert.severity} | {alert.service} | {alert.route} "
                f"| {alert.long_window}/{alert.short_window} "
                f"| {_fmt(alert.long_burn_rate)}/{_fmt(alert.short_burn_rate)} "
                f"| {alert.threshold:g} |"
            )
    else:
        lines.append("No alerts firing.")
    lines += [
        "",
        "## Windows",
        "",
        "| Service | Route | Window | Requests | Errors | Burn rate | p50 ms | p95 ms | p99 ms |",
        "| --- | --- | --- | --- | --- | --- | --- | --- | --- |",
    ]
    for group in report.groups:
        for name, stats in group.windows.items():
            lines.append(
                f"| {group.service} | {group.route} | {name} | {stats.total} "
                f"| {stats.errors} | {_fmt(stats.burn_rate)} | {_fmt(stats.p50)} "
                f"| {_fmt(stats.p95)} | {_fmt(stats.p99)} |"
            )
    return "\n".join(lines) + "\n"
