"""Streaming JSONL service log analyzer with multi-window burn-rate alerts.

Pure standard library.  :class:`LogAnalyzer` consumes one JSON object per
line, one line at a time, so arbitrarily long logs can be streamed.  Each
record must provide:

- ``ts``: epoch seconds (number) or an ISO 8601 string; naive strings are
  read as UTC;
- ``service`` and ``route``: non-empty strings;
- ``latency_ms``: a finite, non-negative number;
- ``status``: an integer HTTP status from 100 to 599; 5xx counts as an error.

Metrics are grouped per ``(service, route)`` in a
:class:`~repo_ready.slo_windows_l23_a03.WindowAggregator`.  Lines that are
not valid records are counted per reason in :data:`MALFORMED_REASONS` and
never raise; blank lines are ignored.

The watermark is the newest timestamp accepted so far.  Records older than
``watermark - lateness_s`` are counted as late and dropped; anything newer is
accepted regardless of arrival order.  Reports are evaluated at the
watermark, so a group that went quiet shows zero-traffic windows.

Alerts follow the multi-window, multi-burn-rate pattern: an
:class:`AlertRule` fires when the burn rate of both its long and short window
reaches its threshold.  Rules are checked in priority order and only the
first firing rule (``page`` before ``ticket`` by default) is reported per
group.  :func:`render_json` and :func:`render_markdown` produce byte-stable
digests for identical input.
"""

from __future__ import annotations

import json
import math
from collections.abc import Iterable
from dataclasses import dataclass, field
from datetime import datetime, timezone
from typing import Any

from .slo_windows_l23_a03 import WINDOWS, WindowAggregator, WindowStats

__all__ = [
    "DEFAULT_RULES",
    "MALFORMED_REASONS",
    "Alert",
    "AlertRule",
    "AnalysisReport",
    "AnalyzerConfig",
    "GroupReport",
    "LogAnalyzer",
    "analyze_lines",
    "evaluate_alert",
    "render_json",
    "render_markdown",
]

#: Malformed record reasons, in report order.
MALFORMED_REASONS: tuple[str, ...] = (
    "invalid_json",
    "not_an_object",
    "invalid_timestamp",
    "invalid_service",
    "invalid_route",
    "invalid_latency",
    "invalid_status",
)


@dataclass(frozen=True)
class AlertRule:
    """Fire ``severity`` when both windows burn at least ``threshold``."""

    severity: str
    long_window: str
    short_window: str
    threshold: float


#: Default rules, highest priority first (Google SRE workbook thresholds).
DEFAULT_RULES: tuple[AlertRule, ...] = (
    AlertRule("page", "1h", "5m", 14.4),
    AlertRule("ticket", "6h", "1h", 6.0),
)


@dataclass(frozen=True)
class AnalyzerConfig:
    slo_target: float = 0.999
    lateness_s: float = 300.0
    rules: tuple[AlertRule, ...] = DEFAULT_RULES

    def __post_init__(self) -> None:
        if not 0 < self.slo_target < 1:
            raise ValueError("slo_target must be strictly between 0 and 1")
        if self.lateness_s < 0:
            raise ValueError("lateness_s must not be negative")
        for rule in self.rules:
            if rule.long_window not in WINDOWS or rule.short_window not in WINDOWS:
                raise ValueError(f"unknown window in rule {rule.severity!r}")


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

    def to_dict(self) -> dict[str, Any]:
        return {
            "service": self.service,
            "route": self.route,
            "severity": self.severity,
            "long_window": self.long_window,
            "short_window": self.short_window,
            "threshold": self.threshold,
            "long_burn_rate": round(self.long_burn_rate, 6),
            "short_burn_rate": round(self.short_burn_rate, 6),
        }


@dataclass(frozen=True)
class GroupReport:
    service: str
    route: str
    windows: dict[str, WindowStats]

    def to_dict(self) -> dict[str, Any]:
        return {
            "service": self.service,
            "route": self.route,
            "windows": {name: stats.to_dict() for name, stats in self.windows.items()},
        }


@dataclass(frozen=True)
class AnalysisReport:
    as_of: float | None
    slo_target: float
    lines: int
    accepted: int
    late_dropped: int
    malformed: dict[str, int]
    groups: tuple[GroupReport, ...] = field(default_factory=tuple)
    alerts: tuple[Alert, ...] = field(default_factory=tuple)

    @property
    def malformed_total(self) -> int:
        return sum(self.malformed.values())

    def to_dict(self) -> dict[str, Any]:
        return {
            "as_of": self.as_of,
            "slo_target": self.slo_target,
            "lines": self.lines,
            "accepted": self.accepted,
            "late_dropped": self.late_dropped,
            "malformed_total": self.malformed_total,
            "malformed": dict(self.malformed),
            "groups": [group.to_dict() for group in self.groups],
            "alerts": [alert.to_dict() for alert in self.alerts],
        }


class _MalformedRecord(Exception):
    def __init__(self, reason: str) -> None:
        super().__init__(reason)
        self.reason = reason


def _is_number(value: Any) -> bool:
    return isinstance(value, (int, float)) and not isinstance(value, bool)


def _parse_timestamp(value: Any) -> float:
    if _is_number(value) and math.isfinite(value):
        return float(value)
    if isinstance(value, str):
        try:
            parsed = datetime.fromisoformat(value)
        except ValueError:
            raise _MalformedRecord("invalid_timestamp") from None
        if parsed.tzinfo is None:
            parsed = parsed.replace(tzinfo=timezone.utc)
        return parsed.timestamp()
    raise _MalformedRecord("invalid_timestamp")


def _parse_record(line: str) -> tuple[float, str, str, float, bool]:
    try:
        record = json.loads(line)
    except ValueError:
        raise _MalformedRecord("invalid_json") from None
    if not isinstance(record, dict):
        raise _MalformedRecord("not_an_object")
    timestamp = _parse_timestamp(record.get("ts"))
    service = record.get("service")
    if not isinstance(service, str) or not service:
        raise _MalformedRecord("invalid_service")
    route = record.get("route")
    if not isinstance(route, str) or not route:
        raise _MalformedRecord("invalid_route")
    latency = record.get("latency_ms")
    if not _is_number(latency) or not math.isfinite(latency) or latency < 0:
        raise _MalformedRecord("invalid_latency")
    status = record.get("status")
    if not isinstance(status, int) or isinstance(status, bool) or not 100 <= status <= 599:
        raise _MalformedRecord("invalid_status")
    return timestamp, service, route, latency, status >= 500


def evaluate_alert(
    service: str,
    route: str,
    windows: dict[str, WindowStats],
    rules: Iterable[AlertRule] = DEFAULT_RULES,
) -> Alert | None:
    """Return an alert for the first rule whose long and short windows both fire."""
    for rule in rules:
        long_burn = windows[rule.long_window].burn_rate
        short_burn = windows[rule.short_window].burn_rate
        if long_burn >= rule.threshold and short_burn >= rule.threshold:
            return Alert(
                service=service,
                route=route,
                severity=rule.severity,
                long_window=rule.long_window,
                short_window=rule.short_window,
                threshold=rule.threshold,
                long_burn_rate=long_burn,
                short_burn_rate=short_burn,
            )
    return None


class LogAnalyzer:
    """Incrementally ingest JSONL log lines and report per-route SLO metrics."""

    def __init__(self, config: AnalyzerConfig | None = None) -> None:
        self.config = config or AnalyzerConfig()
        self.watermark: float | None = None
        self.lines = 0
        self.accepted = 0
        self.late_dropped = 0
        self.malformed: dict[str, int] = {}
        self._groups: dict[tuple[str, str], WindowAggregator] = {}

    def ingest_line(self, line: str) -> None:
        if not line.strip():
            return
        self.lines += 1
        try:
            timestamp, service, route, latency, is_error = _parse_record(line)
        except _MalformedRecord as exc:
            self.malformed[exc.reason] = self.malformed.get(exc.reason, 0) + 1
            return
        if self.watermark is not None and timestamp < self.watermark - self.config.lateness_s:
            self.late_dropped += 1
            return
        self.watermark = timestamp if self.watermark is None else max(self.watermark, timestamp)
        group = self._groups.get((service, route))
        if group is None:
            group = self._groups[(service, route)] = WindowAggregator(self.config.slo_target)
        group.add(timestamp, latency, is_error)
        group.evict(self.watermark)
        self.accepted += 1

    def ingest(self, lines: Iterable[str]) -> None:
        for line in lines:
            self.ingest_line(line)

    def report(self) -> AnalysisReport:
        groups: list[GroupReport] = []
        alerts: list[Alert] = []
        if self.watermark is not None:
            for service, route in sorted(self._groups):
                windows = self._groups[(service, route)].snapshot(self.watermark)
                groups.append(GroupReport(service, route, windows))
                alert = evaluate_alert(service, route, windows, self.config.rules)
                if alert is not None:
                    alerts.append(alert)
        priority = {rule.severity: index for index, rule in enumerate(self.config.rules)}
        alerts.sort(key=lambda alert: (priority[alert.severity], alert.service, alert.route))
        return AnalysisReport(
            as_of=self.watermark,
            slo_target=self.config.slo_target,
            lines=self.lines,
            accepted=self.accepted,
            late_dropped=self.late_dropped,
            malformed={r: self.malformed[r] for r in MALFORMED_REASONS if r in self.malformed},
            groups=tuple(groups),
            alerts=tuple(alerts),
        )


def analyze_lines(lines: Iterable[str], config: AnalyzerConfig | None = None) -> AnalysisReport:
    """Stream ``lines`` (e.g. an open file) through a fresh analyzer."""
    analyzer = LogAnalyzer(config)
    analyzer.ingest(lines)
    return analyzer.report()


def render_json(report: AnalysisReport) -> str:
    return json.dumps(report.to_dict(), indent=2, sort_keys=True) + "\n"


def _format_time(timestamp: float | None) -> str:
    if timestamp is None:
        return "n/a"
    moment = datetime.fromtimestamp(timestamp, tz=timezone.utc)
    return moment.isoformat().replace("+00:00", "Z")


def _format_latency(value: float | None) -> str:
    return "-" if value is None else f"{value:g}"


def render_markdown(report: AnalysisReport) -> str:
    lines = [
        "# SLO Incident Digest",
        "",
        f"- As of: {_format_time(report.as_of)}",
        f"- SLO target: {report.slo_target * 100:g}%",
        f"- Lines: {report.lines} (accepted {report.accepted}, "
        f"malformed {report.malformed_total}, late dropped {report.late_dropped})",
    ]
    if report.malformed:
        reasons = ", ".join(f"{reason}={count}" for reason, count in report.malformed.items())
        lines.append(f"- Malformed reasons: {reasons}")
    lines += ["", "## Alerts", ""]
    if report.alerts:
        lines += [
            "| Severity | Service | Route | Windows | Burn rates | Threshold |",
            "| --- | --- | --- | --- | --- | --- |",
        ]
        for alert in report.alerts:
            lines.append(
                f"| {alert.severity.upper()} | {alert.service} | {alert.route} "
                f"| {alert.long_window}/{alert.short_window} "
                f"| {alert.long_burn_rate:.2f}/{alert.short_burn_rate:.2f} "
                f"| {alert.threshold:g} |"
            )
    else:
        lines.append("No alerts firing.")
    lines += ["", "## Service metrics", ""]
    if report.groups:
        lines += [
            "| Service | Route | Window | Requests | Errors | Burn rate | p50 | p95 | p99 |",
            "| --- | --- | --- | --- | --- | --- | --- | --- | --- |",
        ]
        for group in report.groups:
            for stats in group.windows.values():
                lines.append(
                    f"| {group.service} | {group.route} | {stats.window} | {stats.total} "
                    f"| {stats.errors} | {stats.burn_rate:.2f} | {_format_latency(stats.p50)} "
                    f"| {_format_latency(stats.p95)} | {_format_latency(stats.p99)} |"
                )
    else:
        lines.append("No records accepted.")
    return "\n".join(lines) + "\n"
