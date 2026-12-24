"""Streaming JSONL service log analyzer with multi-window burn-rate SLO alerts.

Pure standard library.  :class:`LogAnalyzer` consumes JSONL lines one at a
time (:meth:`LogAnalyzer.ingest_line`) or from any iterable such as an open
file (:meth:`LogAnalyzer.ingest`).  Each non-blank line must be a JSON object
with:

- ``ts``: event time as epoch seconds or an ISO 8601 string (naive times are
  UTC);
- ``service`` and ``route``: non-empty strings used to group metrics;
- ``latency_ms``: a finite, non-negative number;
- ``status``: an integer HTTP status; ``>= 500`` counts as an error.

Lines that fail these rules are counted per reason in ``malformed`` and never
raise.  Events may arrive out of order: an event is accepted while its
timestamp is no older than the latest timestamp seen minus ``lateness_s``;
older events are counted as ``late_dropped``.

:meth:`LogAnalyzer.digest` evaluates every (service, route) group at the
latest event time over the 5m, 1h and 6h windows and applies the
:data:`DEFAULT_POLICIES` multi-window burn-rate rules: an alert fires only
when both the long and the short window burn at or above the threshold, and
each group reports its most severe firing policy.  The resulting
:class:`IncidentDigest` renders to JSON and Markdown deterministically.
"""

from __future__ import annotations

import json
import math
from collections import Counter
from collections.abc import Iterable
from dataclasses import asdict, dataclass
from datetime import datetime, timezone
from typing import Any

from repo_ready.slo_windows_l23_d03 import WINDOWS, WindowAggregator, WindowStats

__all__ = [
    "DEFAULT_POLICIES",
    "Alert",
    "AlertPolicy",
    "GroupReport",
    "IncidentDigest",
    "LogAnalyzer",
    "MalformedRecord",
]

_LONGEST_WINDOW = max(WINDOWS.values())


@dataclass(frozen=True)
class AlertPolicy:
    """Fire ``severity`` when both windows burn at or above ``threshold``."""

    severity: str
    long_window: str
    short_window: str
    threshold: float


#: Policies, most severe first.
DEFAULT_POLICIES: tuple[AlertPolicy, ...] = (
    AlertPolicy(severity="page", long_window="1h", short_window="5m", threshold=14.4),
    AlertPolicy(severity="ticket", long_window="6h", short_window="1h", threshold=6.0),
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


@dataclass(frozen=True)
class GroupReport:
    service: str
    route: str
    windows: tuple[WindowStats, ...]


@dataclass(frozen=True)
class IncidentDigest:
    generated_at: float | None
    slo_target: float
    accepted: int
    late_dropped: int
    malformed: dict[str, int]
    groups: tuple[GroupReport, ...]
    alerts: tuple[Alert, ...]

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)

    def to_json(self) -> str:
        return json.dumps(self.to_dict(), indent=2, sort_keys=True)

    def to_markdown(self) -> str:
        lines = [
            "# SLO incident digest",
            "",
            f"- Generated at: {_format_time(self.generated_at)}",
            f"- SLO target: {self.slo_target}",
            f"- Accepted records: {self.accepted}",
            f"- Late records dropped: {self.late_dropped}",
            f"- Malformed records: {sum(self.malformed.values())}",
        ]
        lines.extend(f"  - {reason}: {count}" for reason, count in self.malformed.items())
        lines += ["", "## Alerts", ""]
        if self.alerts:
            lines += [
                "| Severity | Service | Route | Windows | Burn rates | Threshold |",
                "| --- | --- | --- | --- | --- | --- |",
            ]
            lines.extend(
                f"| {alert.severity} | {alert.service} | {alert.route} "
                f"| {alert.long_window}/{alert.short_window} "
                f"| {alert.long_burn_rate:.2f}/{alert.short_burn_rate:.2f} "
                f"| {alert.threshold} |"
                for alert in self.alerts
            )
        else:
            lines.append("No alerts firing.")
        lines += [
            "",
            "## Windows",
            "",
            "| Service | Route | Window | Requests | Errors | Burn rate | p50 | p95 | p99 |",
            "| --- | --- | --- | --- | --- | --- | --- | --- | --- |",
        ]
        lines.extend(
            f"| {group.service} | {group.route} | {stats.window} | {stats.total} "
            f"| {stats.errors} | {stats.burn_rate:.2f} | {_format_value(stats.p50)} "
            f"| {_format_value(stats.p95)} | {_format_value(stats.p99)} |"
            for group in self.groups
            for stats in group.windows
        )
        return "\n".join(lines) + "\n"


class MalformedRecord(ValueError):
    """A log line that cannot be turned into an event; ``reason`` names why."""

    def __init__(self, reason: str) -> None:
        super().__init__(reason)
        self.reason = reason


class LogAnalyzer:
    """Aggregate JSONL request logs per (service, route) and evaluate SLOs."""

    def __init__(
        self,
        slo_target: float = 0.999,
        lateness_s: float = 60.0,
        policies: tuple[AlertPolicy, ...] = DEFAULT_POLICIES,
    ) -> None:
        if not 0 < slo_target < 1:
            raise ValueError(f"slo_target must be within (0, 1), got {slo_target}")
        if lateness_s < 0:
            raise ValueError(f"lateness_s must be non-negative, got {lateness_s}")
        self.slo_target = slo_target
        self.lateness_s = lateness_s
        self.policies = policies
        self.accepted = 0
        self.late_dropped = 0
        self.malformed: Counter[str] = Counter()
        self._latest: float | None = None
        self._groups: dict[tuple[str, str], WindowAggregator] = {}

    def ingest(self, lines: Iterable[str]) -> None:
        for line in lines:
            self.ingest_line(line)

    def ingest_line(self, line: str) -> None:
        if not line.strip():
            return
        try:
            timestamp, service, route, latency_ms, is_error = _parse_record(line)
        except MalformedRecord as error:
            self.malformed[error.reason] += 1
            return
        if self._latest is not None and timestamp < self._latest - self.lateness_s:
            self.late_dropped += 1
            return
        if self._latest is None or timestamp > self._latest:
            self._latest = timestamp
        group = self._groups.setdefault((service, route), WindowAggregator())
        group.add(timestamp, latency_ms, is_error)
        # Windows are evaluated at the latest time, which never moves back, so
        # events a full longest window older can no longer be selected.
        group.evict(self._latest - _LONGEST_WINDOW)
        self.accepted += 1

    def digest(self) -> IncidentDigest:
        now = self._latest
        groups: list[GroupReport] = []
        alerts: list[Alert] = []
        for (service, route), aggregator in sorted(self._groups.items()):
            stats = {name: aggregator.stats(name, now, self.slo_target) for name in WINDOWS}
            groups.append(GroupReport(service, route, tuple(stats.values())))
            alert = self._evaluate(service, route, stats)
            if alert is not None:
                alerts.append(alert)
        severity_rank = {policy.severity: rank for rank, policy in enumerate(self.policies)}
        alerts.sort(key=lambda alert: (severity_rank[alert.severity], alert.service, alert.route))
        return IncidentDigest(
            generated_at=now,
            slo_target=self.slo_target,
            accepted=self.accepted,
            late_dropped=self.late_dropped,
            malformed=dict(sorted(self.malformed.items())),
            groups=tuple(groups),
            alerts=tuple(alerts),
        )

    def _evaluate(self, service: str, route: str, stats: dict[str, WindowStats]) -> Alert | None:
        for policy in self.policies:
            long_burn = stats[policy.long_window].burn_rate
            short_burn = stats[policy.short_window].burn_rate
            if long_burn >= policy.threshold and short_burn >= policy.threshold:
                return Alert(
                    service=service,
                    route=route,
                    severity=policy.severity,
                    long_window=policy.long_window,
                    short_window=policy.short_window,
                    threshold=policy.threshold,
                    long_burn_rate=long_burn,
                    short_burn_rate=short_burn,
                )
        return None


def _parse_record(line: str) -> tuple[float, str, str, float, bool]:
    try:
        record = json.loads(line)
    except json.JSONDecodeError:
        raise MalformedRecord("invalid_json") from None
    if not isinstance(record, dict):
        raise MalformedRecord("not_an_object")
    missing = {"ts", "service", "route", "latency_ms", "status"} - record.keys()
    if missing:
        raise MalformedRecord("missing_field")
    service, route = record["service"], record["route"]
    if not isinstance(service, str) or not service or not isinstance(route, str) or not route:
        raise MalformedRecord("invalid_group")
    latency_ms = record["latency_ms"]
    if not _is_number(latency_ms) or not math.isfinite(latency_ms) or latency_ms < 0:
        raise MalformedRecord("invalid_latency")
    status = record["status"]
    if not isinstance(status, int) or isinstance(status, bool):
        raise MalformedRecord("invalid_status")
    return _parse_timestamp(record["ts"]), service, route, latency_ms, status >= 500


def _parse_timestamp(value: Any) -> float:
    if _is_number(value) and math.isfinite(value):
        return float(value)
    if isinstance(value, str):
        try:
            moment = datetime.fromisoformat(value)
        except ValueError:
            raise MalformedRecord("invalid_timestamp") from None
        if moment.tzinfo is None:
            moment = moment.replace(tzinfo=timezone.utc)
        return moment.timestamp()
    raise MalformedRecord("invalid_timestamp")


def _is_number(value: Any) -> bool:
    return isinstance(value, (int, float)) and not isinstance(value, bool)


def _format_time(timestamp: float | None) -> str:
    if timestamp is None:
        return "n/a"
    return datetime.fromtimestamp(timestamp, tz=timezone.utc).isoformat()


def _format_value(value: float | None) -> str:
    return "n/a" if value is None else f"{value:g}"
