"""Streaming JSONL service log analyzer with multi-window burn-rate SLO alerts.

Each input line is one JSON object such as::

    {"ts": "2026-01-01T00:00:00Z", "service": "api", "route": "/users",
     "latency_ms": 12.5, "status": 200}

``ts`` is epoch seconds or an ISO 8601 string (naive values are read as UTC);
``status`` codes of 500 and above count as errors. Lines are processed one at
a time and grouped per (service, route) into ``SlidingWindowSet`` series.
Malformed lines are counted by reason and skipped; blank lines are ignored.

The stream watermark is the newest timestamp seen. Events older than the
watermark minus ``lateness_s`` are dropped and counted as late; anything newer
is inserted in timestamp order, so moderate reordering does not change results.
Windows are evaluated at the watermark, so a route that has gone quiet reports
zero-traffic windows rather than stale ones.

Alerts follow the multi-window, multi-burn-rate pattern: a rule fires when the
burn rate of both its long and its short window reaches the threshold. Rules
are ordered by priority and only the first firing rule is reported per route,
so a page suppresses the matching ticket.
"""

from __future__ import annotations

import json
import math
from collections.abc import Iterable, Sequence
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path

from repo_ready.slo_windows_l23_a03 import (
    WINDOWS,
    Event,
    SlidingWindowSet,
    WindowStats,
    validate_slo_target,
)

DEFAULT_SLO_TARGET = 0.999
DEFAULT_LATENESS_S = 60.0
ERROR_STATUS_MIN = 500


@dataclass(frozen=True)
class AlertRule:
    severity: str
    long_window: str
    short_window: str
    burn_threshold: float


# Burn-rate thresholds from the Google SRE workbook: 14.4x spends 2% of a
# 30-day budget in one hour, 6x spends 5% in six hours.
DEFAULT_ALERT_RULES: tuple[AlertRule, ...] = (
    AlertRule("page", long_window="1h", short_window="5m", burn_threshold=14.4),
    AlertRule("ticket", long_window="6h", short_window="1h", burn_threshold=6.0),
)


@dataclass(frozen=True)
class Alert:
    service: str
    route: str
    severity: str
    long_window: str
    short_window: str
    burn_threshold: float
    long_burn_rate: float
    short_burn_rate: float

    def to_dict(self) -> dict[str, object]:
        return {
            "service": self.service,
            "route": self.route,
            "severity": self.severity,
            "long_window": self.long_window,
            "short_window": self.short_window,
            "burn_threshold": self.burn_threshold,
            "long_burn_rate": round(self.long_burn_rate, 6),
            "short_burn_rate": round(self.short_burn_rate, 6),
        }


@dataclass(frozen=True)
class RouteReport:
    service: str
    route: str
    windows: tuple[WindowStats, ...]
    alert: Alert | None

    def to_dict(self) -> dict[str, object]:
        return {
            "service": self.service,
            "route": self.route,
            "windows": [stats.to_dict() for stats in self.windows],
            "alert": self.alert.to_dict() if self.alert else None,
        }


@dataclass(frozen=True)
class AnalysisReport:
    as_of: float | None
    slo_target: float
    lines_read: int
    records_accepted: int
    late_dropped: int
    malformed: dict[str, int]
    routes: tuple[RouteReport, ...]

    @property
    def alerts(self) -> tuple[Alert, ...]:
        return tuple(route.alert for route in self.routes if route.alert)

    @property
    def malformed_total(self) -> int:
        return sum(self.malformed.values())

    def to_dict(self) -> dict[str, object]:
        return {
            "as_of": _format_ts(self.as_of),
            "slo_target": self.slo_target,
            "lines_read": self.lines_read,
            "records_accepted": self.records_accepted,
            "late_dropped": self.late_dropped,
            "malformed_total": self.malformed_total,
            "malformed": dict(sorted(self.malformed.items())),
            "alerts": [alert.to_dict() for alert in self.alerts],
            "routes": [route.to_dict() for route in self.routes],
        }


class MalformedRecord(ValueError):
    def __init__(self, reason: str) -> None:
        super().__init__(reason)
        self.reason = reason


def _is_number(value: object) -> bool:
    return isinstance(value, (int, float)) and not isinstance(value, bool) and math.isfinite(value)


def _parse_ts(value: object) -> float:
    if _is_number(value):
        return float(value)
    if isinstance(value, str):
        text = value.strip()
        if text.endswith(("Z", "z")):
            text = text[:-1] + "+00:00"
        try:
            parsed = datetime.fromisoformat(text)
        except ValueError:
            raise MalformedRecord("invalid_ts") from None
        if parsed.tzinfo is None:
            parsed = parsed.replace(tzinfo=timezone.utc)
        return parsed.timestamp()
    raise MalformedRecord("invalid_ts")


def _require_name(record: dict[str, object], field: str) -> str:
    value = record.get(field)
    if not isinstance(value, str) or not value.strip():
        raise MalformedRecord(f"invalid_{field}")
    return value.strip()


def parse_record(line: str) -> tuple[str, str, Event]:
    """Parse one JSONL line into ``(service, route, event)``.

    Raises ``MalformedRecord`` with a short reason code on any problem.
    """
    try:
        record = json.loads(line)
    except json.JSONDecodeError:
        raise MalformedRecord("invalid_json") from None
    if not isinstance(record, dict):
        raise MalformedRecord("not_an_object")
    if "ts" not in record:
        raise MalformedRecord("missing_ts")
    timestamp = _parse_ts(record["ts"])
    service = _require_name(record, "service")
    route = _require_name(record, "route")
    latency = record.get("latency_ms")
    if not _is_number(latency) or latency < 0:
        raise MalformedRecord("invalid_latency_ms")
    status = record.get("status")
    if not isinstance(status, int) or isinstance(status, bool) or not 100 <= status <= 599:
        raise MalformedRecord("invalid_status")
    event = Event(timestamp=timestamp, latency_ms=float(latency), is_error=status >= ERROR_STATUS_MIN)
    return service, route, event


def evaluate_alert(
    service: str,
    route: str,
    stats: Sequence[WindowStats],
    rules: Sequence[AlertRule] = DEFAULT_ALERT_RULES,
) -> Alert | None:
    """Return the first rule whose long and short burn rates both reach its threshold."""
    burn_by_window = {window.window: window.burn_rate for window in stats}
    for rule in rules:
        long_burn = burn_by_window[rule.long_window]
        short_burn = burn_by_window[rule.short_window]
        if long_burn >= rule.burn_threshold and short_burn >= rule.burn_threshold:
            return Alert(
                service=service,
                route=route,
                severity=rule.severity,
                long_window=rule.long_window,
                short_window=rule.short_window,
                burn_threshold=rule.burn_threshold,
                long_burn_rate=long_burn,
                short_burn_rate=short_burn,
            )
    return None


class LogAnalyzer:
    """Incrementally ingests JSONL lines and produces an ``AnalysisReport``."""

    def __init__(
        self,
        slo_target: float = DEFAULT_SLO_TARGET,
        lateness_s: float = DEFAULT_LATENESS_S,
        rules: Sequence[AlertRule] = DEFAULT_ALERT_RULES,
        windows: Sequence[tuple[str, int]] = WINDOWS,
    ) -> None:
        validate_slo_target(slo_target)
        if lateness_s < 0:
            raise ValueError(f"lateness_s must be non-negative, got {lateness_s}")
        window_names = {name for name, _ in windows}
        for rule in rules:
            if not {rule.long_window, rule.short_window} <= window_names:
                raise ValueError(f"alert rule {rule.severity!r} references an unknown window")
        self.slo_target = slo_target
        self.lateness_s = lateness_s
        self.rules = tuple(rules)
        self.windows = tuple(windows)
        self.watermark: float | None = None
        self.lines_read = 0
        self.records_accepted = 0
        self.late_dropped = 0
        self.malformed: dict[str, int] = {}
        self._series: dict[tuple[str, str], SlidingWindowSet] = {}

    def ingest(self, lines: Iterable[str]) -> None:
        for line in lines:
            self.ingest_line(line)

    def ingest_line(self, line: str) -> None:
        if not line.strip():
            return
        self.lines_read += 1
        try:
            service, route, event = parse_record(line)
        except MalformedRecord as exc:
            self.malformed[exc.reason] = self.malformed.get(exc.reason, 0) + 1
            return
        if self.watermark is not None and event.timestamp < self.watermark - self.lateness_s:
            self.late_dropped += 1
            return
        if self.watermark is None or event.timestamp > self.watermark:
            self.watermark = event.timestamp
        series = self._series.get((service, route))
        if series is None:
            series = SlidingWindowSet(self.slo_target, self.windows)
            self._series[(service, route)] = series
        series.add(event)
        series.evict(self.watermark)
        self.records_accepted += 1

    def report(self) -> AnalysisReport:
        routes = []
        for (service, route), series in sorted(self._series.items()):
            stats = series.stats(self.watermark)
            alert = evaluate_alert(service, route, stats, self.rules)
            routes.append(RouteReport(service, route, stats, alert))
        return AnalysisReport(
            as_of=self.watermark,
            slo_target=self.slo_target,
            lines_read=self.lines_read,
            records_accepted=self.records_accepted,
            late_dropped=self.late_dropped,
            malformed=dict(self.malformed),
            routes=tuple(routes),
        )


def analyze_lines(lines: Iterable[str], **options: object) -> AnalysisReport:
    analyzer = LogAnalyzer(**options)  # type: ignore[arg-type]
    analyzer.ingest(lines)
    return analyzer.report()


def analyze_file(path: Path, **options: object) -> AnalysisReport:
    with Path(path).open(encoding="utf-8", errors="replace") as handle:
        return analyze_lines(handle, **options)


def _format_ts(timestamp: float | None) -> str | None:
    if timestamp is None:
        return None
    return datetime.fromtimestamp(timestamp, tz=timezone.utc).isoformat().replace("+00:00", "Z")


def _format_ms(value: float | None) -> str:
    return "-" if value is None else f"{value:.1f}"


def render_json(report: AnalysisReport) -> str:
    return json.dumps(report.to_dict(), indent=2, sort_keys=True) + "\n"


def render_markdown(report: AnalysisReport) -> str:
    lines = [
        "# SLO Incident Digest",
        "",
        f"- As of: {_format_ts(report.as_of) or 'n/a'}",
        f"- SLO target: {report.slo_target * 100:.3f}%",
        f"- Lines read: {report.lines_read}",
        f"- Records accepted: {report.records_accepted}",
        f"- Late records dropped: {report.late_dropped}",
        f"- Malformed records: {report.malformed_total}",
        "",
        "## Alerts",
        "",
    ]
    alerts = report.alerts
    if alerts:
        lines.append("| Severity | Service | Route | Long burn | Short burn | Threshold |")
        lines.append("| --- | --- | --- | --- | --- | --- |")
        for alert in alerts:
            lines.append(
                f"| {alert.severity.upper()} | {alert.service} | {alert.route} "
                f"| {alert.long_window}: {alert.long_burn_rate:.2f}x "
                f"| {alert.short_window}: {alert.short_burn_rate:.2f}x "
                f"| {alert.burn_threshold:.1f}x |"
            )
    else:
        lines.append("No alerts firing.")
    lines += ["", "## Routes"]
    for route in report.routes:
        lines += [
            "",
            f"### {route.service} {route.route}",
            "",
            "| Window | Requests | Errors | Error rate | Burn rate | p50 ms | p95 ms | p99 ms |",
            "| --- | --- | --- | --- | --- | --- | --- | --- |",
        ]
        for stats in route.windows:
            lines.append(
                f"| {stats.window} | {stats.total} | {stats.errors} "
                f"| {stats.error_rate * 100:.2f}% | {stats.burn_rate:.2f}x "
                f"| {_format_ms(stats.p50_ms)} | {_format_ms(stats.p95_ms)} "
                f"| {_format_ms(stats.p99_ms)} |"
            )
    if report.malformed:
        lines += ["", "## Malformed records", "", "| Reason | Count |", "| --- | --- |"]
        for reason, count in sorted(report.malformed.items()):
            lines.append(f"| {reason} | {count} |")
    return "\n".join(lines) + "\n"
