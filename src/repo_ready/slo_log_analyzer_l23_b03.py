"""Streaming JSONL service log analyzer with multi-window burn-rate alerts.

Pure standard library.  :class:`SloLogAnalyzer` consumes JSONL request logs
one line at a time (any iterable of strings, including an open file), so logs
never need to fit in memory.  Each record is a JSON object with:

- ``ts``: epoch seconds (number) or an ISO 8601 string; naive strings are UTC;
- ``service`` and ``route``: non-empty strings that select the metric group;
- ``latency_ms``: a finite, non-negative number;
- ``status``: an integer HTTP status; ``5xx`` counts against the SLO.

Blank lines are skipped.  Lines that are not valid JSON, not objects, or lack
a valid field are counted per reason in :data:`MALFORMED_REASONS` instead of
raising.  Records may arrive out of order: a record is accepted while its
timestamp is no more than ``lateness_s`` behind the newest timestamp seen in
the stream, and counted as late (and dropped) otherwise.

:meth:`SloLogAnalyzer.digest` evaluates every group against the
:class:`AlertRule` list (by default :data:`DEFAULT_RULES`, a multi-window
``page``/``ticket`` policy) and returns an :class:`IncidentDigest` that renders
to byte-identical JSON (:func:`render_json`) and Markdown
(:func:`render_markdown`) for identical input.
"""

from __future__ import annotations

import json
import math
from collections.abc import Iterable, Mapping, Sequence
from dataclasses import dataclass
from datetime import datetime, timezone
from typing import Any

from repo_ready.slo_windows_l23_b03 import DEFAULT_WINDOWS, SlidingWindowAggregator, WindowStats

__all__ = [
    "DEFAULT_RULES",
    "INVALID_FIELD",
    "INVALID_JSON",
    "MALFORMED_REASONS",
    "MISSING_FIELD",
    "NOT_AN_OBJECT",
    "SEVERITIES",
    "Alert",
    "AlertRule",
    "GroupReport",
    "IncidentDigest",
    "SloLogAnalyzer",
    "render_json",
    "render_markdown",
]

#: Malformed-record reasons, in report order.
INVALID_JSON = "invalid_json"
NOT_AN_OBJECT = "not_an_object"
MISSING_FIELD = "missing_field"
INVALID_FIELD = "invalid_field"
MALFORMED_REASONS: tuple[str, ...] = (INVALID_JSON, NOT_AN_OBJECT, MISSING_FIELD, INVALID_FIELD)

#: Alert severities, most urgent first.
SEVERITIES: tuple[str, ...] = ("page", "ticket")

_REQUIRED_FIELDS: tuple[str, ...] = ("ts", "service", "route", "latency_ms", "status")


@dataclass(frozen=True)
class AlertRule:
    """Fire ``severity`` when both windows burn at least ``threshold``.

    The long window proves the burn is significant; the short window proves it
    is still happening, so alerts reset quickly once the problem stops.
    """

    severity: str
    long_window: str
    short_window: str
    threshold: float


#: Multi-window burn-rate policy over the default ``5m``/``1h``/``6h`` windows.
DEFAULT_RULES: tuple[AlertRule, ...] = (
    AlertRule(severity="page", long_window="1h", short_window="5m", threshold=14.4),
    AlertRule(severity="ticket", long_window="6h", short_window="1h", threshold=6.0),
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

    def to_dict(self) -> dict[str, Any]:
        return {
            "service": self.service,
            "route": self.route,
            "severity": self.severity,
            "long_window": self.long_window,
            "short_window": self.short_window,
            "long_burn_rate": self.long_burn_rate,
            "short_burn_rate": self.short_burn_rate,
            "threshold": self.threshold,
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
class IncidentDigest:
    evaluated_at: float
    slo_target: float
    lateness_s: float
    records: int
    accepted: int
    late_dropped: int
    malformed: dict[str, int]
    groups: tuple[GroupReport, ...]
    alerts: tuple[Alert, ...]

    def to_dict(self) -> dict[str, Any]:
        return {
            "evaluated_at": self.evaluated_at,
            "slo_target": self.slo_target,
            "lateness_s": self.lateness_s,
            "ingest": {
                "records": self.records,
                "accepted": self.accepted,
                "late_dropped": self.late_dropped,
                "malformed": dict(self.malformed),
                "malformed_total": sum(self.malformed.values()),
            },
            "alerts": [alert.to_dict() for alert in self.alerts],
            "groups": [group.to_dict() for group in self.groups],
        }


class _MalformedRecord(Exception):
    def __init__(self, reason: str) -> None:
        super().__init__(reason)
        self.reason = reason


def _parse_timestamp(value: Any) -> float:
    if isinstance(value, bool):
        raise _MalformedRecord(INVALID_FIELD)
    if isinstance(value, (int, float)):
        if not math.isfinite(value):
            raise _MalformedRecord(INVALID_FIELD)
        return float(value)
    if isinstance(value, str):
        try:
            parsed = datetime.fromisoformat(value)
        except ValueError:
            raise _MalformedRecord(INVALID_FIELD) from None
        if parsed.tzinfo is None:
            parsed = parsed.replace(tzinfo=timezone.utc)
        return parsed.timestamp()
    raise _MalformedRecord(INVALID_FIELD)


def _parse_record(line: str) -> tuple[float, str, str, float, bool]:
    try:
        record = json.loads(line)
    except ValueError:
        raise _MalformedRecord(INVALID_JSON) from None
    if not isinstance(record, dict):
        raise _MalformedRecord(NOT_AN_OBJECT)
    if any(field not in record for field in _REQUIRED_FIELDS):
        raise _MalformedRecord(MISSING_FIELD)
    timestamp = _parse_timestamp(record["ts"])
    service, route = record["service"], record["route"]
    if not (isinstance(service, str) and service and isinstance(route, str) and route):
        raise _MalformedRecord(INVALID_FIELD)
    latency = record["latency_ms"]
    if (
        isinstance(latency, bool)
        or not isinstance(latency, (int, float))
        or not math.isfinite(latency)
        or latency < 0
    ):
        raise _MalformedRecord(INVALID_FIELD)
    status = record["status"]
    if isinstance(status, bool) or not isinstance(status, int) or not 100 <= status <= 599:
        raise _MalformedRecord(INVALID_FIELD)
    return timestamp, service, route, float(latency), status >= 500


class SloLogAnalyzer:
    """Ingest JSONL request logs and evaluate burn-rate alerts per route."""

    def __init__(
        self,
        slo_target: float = 0.999,
        lateness_s: float = 60.0,
        windows: Mapping[str, int] = DEFAULT_WINDOWS,
        rules: Sequence[AlertRule] = DEFAULT_RULES,
    ) -> None:
        if not 0 < slo_target < 1:
            raise ValueError(f"slo_target must be in (0, 1), got {slo_target!r}")
        if lateness_s < 0:
            raise ValueError(f"lateness_s must be non-negative, got {lateness_s!r}")
        for rule in rules:
            if rule.severity not in SEVERITIES:
                raise ValueError(f"unknown severity {rule.severity!r}")
            for window in (rule.long_window, rule.short_window):
                if window not in windows:
                    raise ValueError(f"rule references unknown window {window!r}")
        self.slo_target = slo_target
        self.lateness_s = lateness_s
        self.windows: dict[str, int] = dict(windows)
        self.rules: tuple[AlertRule, ...] = tuple(rules)
        self._groups: dict[tuple[str, str], SlidingWindowAggregator] = {}
        self._watermark: float | None = None
        self.records = 0
        self.accepted = 0
        self.late_dropped = 0
        self.malformed: dict[str, int] = {reason: 0 for reason in MALFORMED_REASONS}

    def ingest_line(self, line: str) -> None:
        """Ingest one JSONL line; never raises for bad input."""
        if not line.strip():
            return
        self.records += 1
        try:
            timestamp, service, route, latency, is_error = _parse_record(line)
        except _MalformedRecord as exc:
            self.malformed[exc.reason] += 1
            return
        if self._watermark is not None and timestamp < self._watermark - self.lateness_s:
            self.late_dropped += 1
            return
        if self._watermark is None or timestamp > self._watermark:
            self._watermark = timestamp
        group = self._groups.get((service, route))
        if group is None:
            group = self._groups[(service, route)] = SlidingWindowAggregator(self.windows)
        group.add(timestamp, latency, is_error)
        self.accepted += 1

    def ingest(self, lines: Iterable[str]) -> None:
        """Ingest every line of ``lines`` lazily, e.g. an open file."""
        for line in lines:
            self.ingest_line(line)

    def digest(self, now: float | None = None) -> IncidentDigest:
        """Evaluate all groups at ``now`` (default: newest accepted timestamp)."""
        if now is None:
            now = self._watermark if self._watermark is not None else 0.0
        groups: list[GroupReport] = []
        alerts: list[Alert] = []
        for service, route in sorted(self._groups):
            snapshot = self._groups[(service, route)].snapshot(now, self.slo_target)
            groups.append(GroupReport(service=service, route=route, windows=snapshot))
            for rule in self.rules:
                long_burn = snapshot[rule.long_window].burn_rate
                short_burn = snapshot[rule.short_window].burn_rate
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
            key=lambda alert: (SEVERITIES.index(alert.severity), alert.service, alert.route, alert.long_window)
        )
        return IncidentDigest(
            evaluated_at=now,
            slo_target=self.slo_target,
            lateness_s=self.lateness_s,
            records=self.records,
            accepted=self.accepted,
            late_dropped=self.late_dropped,
            malformed=dict(self.malformed),
            groups=tuple(groups),
            alerts=tuple(alerts),
        )


def render_json(digest: IncidentDigest) -> str:
    """Render ``digest`` as stable, sorted-key JSON."""
    return json.dumps(digest.to_dict(), indent=2, sort_keys=True) + "\n"


def _format_latency(value: float | None) -> str:
    return "-" if value is None else f"{value:g}"


def render_markdown(digest: IncidentDigest) -> str:
    """Render ``digest`` as a Markdown incident report."""
    evaluated = datetime.fromtimestamp(digest.evaluated_at, tz=timezone.utc).isoformat()
    lines = [
        "# SLO Incident Digest",
        "",
        f"- Evaluated at: {evaluated}",
        f"- SLO target: {digest.slo_target:g}",
        f"- Lateness horizon: {digest.lateness_s:g}s",
        "",
        "## Ingestion",
        "",
        f"- Records: {digest.records}",
        f"- Accepted: {digest.accepted}",
        f"- Late (dropped): {digest.late_dropped}",
        f"- Malformed: {sum(digest.malformed.values())}",
    ]
    lines.extend(f"  - {reason}: {count}" for reason, count in digest.malformed.items() if count)
    lines += ["", "## Alerts", ""]
    if digest.alerts:
        lines += [
            "| Severity | Service | Route | Windows | Long burn | Short burn | Threshold |",
            "| --- | --- | --- | --- | --- | --- | --- |",
        ]
        lines.extend(
            f"| {alert.severity.upper()} | {alert.service} | {alert.route} "
            f"| {alert.long_window}/{alert.short_window} | {alert.long_burn_rate:.2f} "
            f"| {alert.short_burn_rate:.2f} | {alert.threshold:g} |"
            for alert in digest.alerts
        )
    else:
        lines.append("No alerts firing.")
    lines += ["", "## Routes", ""]
    if digest.groups:
        lines += [
            "| Service | Route | Window | Requests | Errors | Burn rate | p50 ms | p95 ms | p99 ms |",
            "| --- | --- | --- | --- | --- | --- | --- | --- | --- |",
        ]
        for group in digest.groups:
            lines.extend(
                f"| {group.service} | {group.route} | {name} | {stats.total} | {stats.errors} "
                f"| {stats.burn_rate:.2f} | {_format_latency(stats.p50)} "
                f"| {_format_latency(stats.p95)} | {_format_latency(stats.p99)} |"
                for name, stats in group.windows.items()
            )
    else:
        lines.append("No traffic recorded.")
    return "\n".join(lines) + "\n"
