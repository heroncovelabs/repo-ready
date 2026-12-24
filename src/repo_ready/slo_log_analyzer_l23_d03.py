"""Streaming JSONL service log analyzer with multi-window burn-rate SLO alerts.

Each non-blank input line must be a JSON object such as::

    {"ts": 1700000000.5, "service": "api", "route": "/users",
     "latency_ms": 42.0, "status": 200}

``ts`` is epoch seconds or an ISO 8601 string (naive values are UTC). A request
counts as an error when ``status >= 500``. Lines that cannot be parsed are
counted per reason in ``LogAnalyzer.malformed`` and never stop ingestion.

The watermark is the largest timestamp accepted so far. Events older than
``watermark - lateness_s`` are dropped and counted as late; anything newer is
inserted in timestamp order, so out-of-order arrival within the horizon gives
the same result as sorted input.

``LogAnalyzer.digest`` evaluates the multi-window, multi-burn-rate rules for
every service/route group: an alert fires only when both its long and short
window burn at or above the threshold. ``render_json`` and ``render_markdown``
turn the digest into byte-for-byte reproducible incident reports.
"""

from __future__ import annotations

import json
import math
from collections import Counter
from collections.abc import Iterable
from dataclasses import dataclass
from datetime import datetime, timezone

from repo_ready.slo_windows_l23_d03 import (
    WINDOWS,
    Event,
    SlidingWindowAggregator,
    WindowStats,
)

PAGE = "page"
TICKET = "ticket"
OK = "ok"


@dataclass(frozen=True)
class AlertRule:
    severity: str
    long_window: str
    short_window: str
    burn_threshold: float


# Burn-rate thresholds from the Google SRE workbook for a 30-day budget:
# 14.4x spends 2% of it in one hour, 6x spends 5% of it in six hours.
DEFAULT_RULES: tuple[AlertRule, ...] = (
    AlertRule(PAGE, long_window="1h", short_window="5m", burn_threshold=14.4),
    AlertRule(TICKET, long_window="6h", short_window="1h", burn_threshold=6.0),
)


@dataclass(frozen=True)
class Alert:
    severity: str
    service: str
    route: str
    long_window: str
    short_window: str
    long_burn_rate: float
    short_burn_rate: float
    burn_threshold: float

    def to_dict(self) -> dict[str, object]:
        return {
            "severity": self.severity,
            "service": self.service,
            "route": self.route,
            "long_window": self.long_window,
            "short_window": self.short_window,
            "long_burn_rate": self.long_burn_rate,
            "short_burn_rate": self.short_burn_rate,
            "burn_threshold": self.burn_threshold,
        }


@dataclass(frozen=True)
class GroupReport:
    service: str
    route: str
    windows: tuple[WindowStats, ...]
    alerts: tuple[Alert, ...]

    def to_dict(self) -> dict[str, object]:
        return {
            "service": self.service,
            "route": self.route,
            "windows": [stats.to_dict() for stats in self.windows],
            "alerts": [alert.to_dict() for alert in self.alerts],
        }


@dataclass(frozen=True)
class Digest:
    report_time: float | None
    slo_target: float
    lateness_s: float
    lines: int
    accepted: int
    late_dropped: int
    malformed: tuple[tuple[str, int], ...]
    groups: tuple[GroupReport, ...]

    @property
    def alerts(self) -> tuple[Alert, ...]:
        return tuple(alert for group in self.groups for alert in group.alerts)

    @property
    def status(self) -> str:
        severities = {alert.severity for alert in self.alerts}
        for severity in (PAGE, TICKET):
            if severity in severities:
                return severity
        return OK

    def to_dict(self) -> dict[str, object]:
        return {
            "report_time": _format_time(self.report_time),
            "slo_target": self.slo_target,
            "lateness_s": self.lateness_s,
            "status": self.status,
            "lines": self.lines,
            "accepted": self.accepted,
            "late_dropped": self.late_dropped,
            "malformed": dict(self.malformed),
            "alerts": [alert.to_dict() for alert in self.alerts],
            "groups": [group.to_dict() for group in self.groups],
        }


class MalformedRecord(ValueError):
    def __init__(self, reason: str) -> None:
        super().__init__(reason)
        self.reason = reason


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
            raise MalformedRecord("invalid_field:ts") from None
        if parsed.tzinfo is None:
            parsed = parsed.replace(tzinfo=timezone.utc)
        return parsed.timestamp()
    raise MalformedRecord("invalid_field:ts")


def parse_record(line: str) -> tuple[str, str, Event]:
    """Parse one JSONL line into ``(service, route, event)``.

    Raises ``MalformedRecord`` whose ``reason`` names what was wrong.
    """
    try:
        record = json.loads(line)
    except ValueError:
        raise MalformedRecord("invalid_json") from None
    if not isinstance(record, dict):
        raise MalformedRecord("not_object")
    for name in ("ts", "service", "route", "latency_ms", "status"):
        if name not in record:
            raise MalformedRecord(f"missing_field:{name}")

    timestamp = _parse_timestamp(record["ts"])
    service, route = record["service"], record["route"]
    if not isinstance(service, str) or not service:
        raise MalformedRecord("invalid_field:service")
    if not isinstance(route, str) or not route:
        raise MalformedRecord("invalid_field:route")
    latency = record["latency_ms"]
    if not _is_number(latency) or latency < 0:
        raise MalformedRecord("invalid_field:latency_ms")
    status = record["status"]
    if isinstance(status, bool) or not isinstance(status, int) or not 100 <= status <= 599:
        raise MalformedRecord("invalid_field:status")
    return service, route, Event(timestamp, float(latency), status >= 500)


def evaluate_alerts(
    service: str,
    route: str,
    windows: Iterable[WindowStats],
    rules: Iterable[AlertRule] = DEFAULT_RULES,
) -> tuple[Alert, ...]:
    """Return the alerts whose long and short windows both meet the threshold."""
    burn = {stats.window: stats.burn_rate for stats in windows}
    alerts = []
    for rule in rules:
        long_burn = burn[rule.long_window]
        short_burn = burn[rule.short_window]
        if long_burn >= rule.burn_threshold and short_burn >= rule.burn_threshold:
            alerts.append(
                Alert(
                    severity=rule.severity,
                    service=service,
                    route=route,
                    long_window=rule.long_window,
                    short_window=rule.short_window,
                    long_burn_rate=long_burn,
                    short_burn_rate=short_burn,
                    burn_threshold=rule.burn_threshold,
                )
            )
    return tuple(alerts)


class LogAnalyzer:
    """Incrementally ingests JSONL lines and produces SLO digests."""

    def __init__(
        self,
        slo_target: float = 0.999,
        lateness_s: float = 60.0,
        windows: Iterable[tuple[str, float]] = WINDOWS,
        rules: Iterable[AlertRule] = DEFAULT_RULES,
    ) -> None:
        if lateness_s < 0:
            raise ValueError(f"lateness_s must be non-negative, got {lateness_s}")
        self.slo_target = slo_target
        self.lateness_s = lateness_s
        self.windows = tuple(windows)
        self.rules = tuple(rules)
        names = {name for name, _ in self.windows}
        for rule in self.rules:
            if not {rule.long_window, rule.short_window} <= names:
                raise ValueError(f"alert rule {rule.severity!r} uses an unknown window")
        # Fail fast on an invalid target or window set.
        SlidingWindowAggregator(slo_target, self.windows)
        self.watermark: float | None = None
        self.lines = 0
        self.accepted = 0
        self.late_dropped = 0
        self.malformed: Counter[str] = Counter()
        self._groups: dict[tuple[str, str], SlidingWindowAggregator] = {}

    def ingest(self, lines: Iterable[str]) -> None:
        """Consume lines one at a time, e.g. straight from an open file."""
        for line in lines:
            self.ingest_line(line)

    def ingest_line(self, line: str) -> bool:
        """Ingest one line; return True if it was accepted into the windows."""
        if not line.strip():
            return False
        self.lines += 1
        try:
            service, route, event = parse_record(line)
        except MalformedRecord as error:
            self.malformed[error.reason] += 1
            return False
        if self.watermark is not None and event.timestamp < self.watermark - self.lateness_s:
            self.late_dropped += 1
            return False

        self.watermark = (
            event.timestamp
            if self.watermark is None
            else max(self.watermark, event.timestamp)
        )
        group = self._groups.get((service, route))
        if group is None:
            group = SlidingWindowAggregator(self.slo_target, self.windows)
            self._groups[(service, route)] = group
        group.add(event)
        group.evict_through(self.watermark - group.horizon_s)
        self.accepted += 1
        return True

    def digest(self, now: float | None = None) -> Digest:
        """Summarise every group with windows ending at ``now``.

        ``now`` defaults to the watermark; passing a later time shows windows
        that have since gone quiet.
        """
        if now is None:
            now = self.watermark
        elif self.watermark is not None and now < self.watermark:
            raise ValueError("now must not be earlier than the watermark")

        groups = []
        for (service, route), aggregator in sorted(self._groups.items()):
            aggregator.evict_through(now - aggregator.horizon_s)
            windows = aggregator.stats(now)
            alerts = evaluate_alerts(service, route, windows, self.rules)
            groups.append(GroupReport(service, route, windows, alerts))
        return Digest(
            report_time=now,
            slo_target=self.slo_target,
            lateness_s=self.lateness_s,
            lines=self.lines,
            accepted=self.accepted,
            late_dropped=self.late_dropped,
            malformed=tuple(sorted(self.malformed.items())),
            groups=tuple(groups),
        )


def _format_time(timestamp: float | None) -> str | None:
    if timestamp is None:
        return None
    moment = datetime.fromtimestamp(timestamp, tz=timezone.utc)
    return moment.isoformat().replace("+00:00", "Z")


def _format_number(value: float | None) -> str:
    return "-" if value is None else f"{value:.2f}"


def render_json(digest: Digest) -> str:
    return json.dumps(digest.to_dict(), indent=2, sort_keys=True) + "\n"


def render_markdown(digest: Digest) -> str:
    lines = [
        "# SLO incident digest",
        "",
        f"- Status: **{digest.status.upper()}**",
        f"- Report time: {_format_time(digest.report_time) or 'n/a'}",
        f"- SLO target: {digest.slo_target:.4%}",
        f"- Lateness horizon: {digest.lateness_s:g}s",
        f"- Lines: {digest.lines} (accepted {digest.accepted}, "
        f"late {digest.late_dropped}, malformed {sum(n for _, n in digest.malformed)})",
        "",
        "## Alerts",
        "",
    ]
    if digest.alerts:
        lines += [
            "| Severity | Service | Route | Windows | Long burn | Short burn | Threshold |",
            "| --- | --- | --- | --- | --- | --- | --- |",
        ]
        for alert in digest.alerts:
            lines.append(
                f"| {alert.severity} | {alert.service} | {alert.route} "
                f"| {alert.long_window}/{alert.short_window} "
                f"| {_format_number(alert.long_burn_rate)} "
                f"| {_format_number(alert.short_burn_rate)} "
                f"| {_format_number(alert.burn_threshold)} |"
            )
    else:
        lines.append("No alerts firing.")

    if digest.malformed:
        lines += ["", "## Malformed records", "", "| Reason | Count |", "| --- | --- |"]
        lines += [f"| {reason} | {count} |" for reason, count in digest.malformed]

    lines += ["", "## Windows", ""]
    if digest.groups:
        lines += [
            "| Service | Route | Window | Requests | Errors | p50 ms | p95 ms | p99 ms | Burn rate |",
            "| --- | --- | --- | --- | --- | --- | --- | --- | --- |",
        ]
        for group in digest.groups:
            for stats in group.windows:
                lines.append(
                    f"| {group.service} | {group.route} | {stats.window} "
                    f"| {stats.count} | {stats.errors} "
                    f"| {_format_number(stats.p50_ms)} | {_format_number(stats.p95_ms)} "
                    f"| {_format_number(stats.p99_ms)} | {_format_number(stats.burn_rate)} |"
                )
    else:
        lines.append("No traffic recorded.")
    return "\n".join(lines) + "\n"
