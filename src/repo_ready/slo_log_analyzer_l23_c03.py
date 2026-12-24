"""Streaming JSONL service log analyzer with multi-window burn-rate SLO alerts.

Pure standard library.  :class:`LogAnalyzer` consumes JSON Lines one at a
time (any iterable of strings, such as an open file) and groups request
metrics per ``(service, route)`` in a
:class:`~repo_ready.slo_windows_l23_c03.SlidingWindowAggregator`.  Each record
is a JSON object with:

- ``ts``: epoch seconds (number) or an ISO 8601 string (naive means UTC);
- ``service`` and ``route``: non-empty strings;
- ``latency_ms``: a finite, non-negative number;
- ``status`` (HTTP status integer, ``>= 500`` is an error) and/or ``error``
  (boolean, takes precedence); at least one is required.

Blank lines are skipped.  Every other line that cannot be parsed or validated
is counted under a reason in :data:`MALFORMED_REASONS` and never raises.
Records older than the global watermark minus ``lateness_s`` are counted as
late and dropped.

:meth:`LogAnalyzer.evaluate` applies the multi-window, multi-burn-rate rules in
:data:`DEFAULT_POLICIES`: an alert fires only when *both* the long and the
short window burn at or above the threshold.  ``page`` outranks ``ticket``;
each group reports its highest firing severity.  :func:`render_json` and
:func:`render_markdown` produce byte-identical digests for identical input.
"""

from __future__ import annotations

import json
import math
from collections.abc import Iterable, Mapping, Sequence
from dataclasses import dataclass, field
from datetime import datetime, timezone
from typing import Any

from repo_ready.slo_windows_l23_c03 import (
    WINDOWS,
    Event,
    SlidingWindowAggregator,
    WindowStats,
)

__all__ = [
    "DEFAULT_POLICIES",
    "INVALID_FIELD",
    "INVALID_JSON",
    "MALFORMED_REASONS",
    "MISSING_FIELD",
    "NOT_OBJECT",
    "SEVERITIES",
    "AlertPolicy",
    "Digest",
    "GroupReport",
    "LogAnalyzer",
    "MalformedRecord",
    "Record",
    "parse_record",
    "parse_timestamp",
    "render_json",
    "render_markdown",
]

INVALID_JSON = "invalid_json"
NOT_OBJECT = "not_object"
MISSING_FIELD = "missing_field"
INVALID_FIELD = "invalid_field"
MALFORMED_REASONS: tuple[str, ...] = (INVALID_JSON, NOT_OBJECT, MISSING_FIELD, INVALID_FIELD)

#: Severities, most urgent first.
SEVERITIES: tuple[str, ...] = ("page", "ticket")


class MalformedRecord(ValueError):
    """Raised by :func:`parse_record` for a line that is not a valid record."""

    def __init__(self, reason: str, message: str) -> None:
        super().__init__(message)
        self.reason = reason


@dataclass(frozen=True)
class Record:
    timestamp: float
    service: str
    route: str
    latency_ms: float
    is_error: bool


@dataclass(frozen=True)
class AlertPolicy:
    """Fire ``severity`` when both windows burn at or above ``burn_rate``."""

    severity: str
    long_window: str
    short_window: str
    burn_rate: float


DEFAULT_POLICIES: tuple[AlertPolicy, ...] = (
    AlertPolicy("page", "1h", "5m", 14.4),
    AlertPolicy("ticket", "6h", "1h", 6.0),
)


def _is_number(value: Any) -> bool:
    return isinstance(value, (int, float)) and not isinstance(value, bool)


def parse_timestamp(value: Any) -> float:
    """Return ``value`` (epoch seconds or ISO 8601 string) as epoch seconds."""

    if _is_number(value):
        ts = float(value)
    elif isinstance(value, str) and value.strip():
        text = value.strip()
        if text.endswith(("Z", "z")):
            text = text[:-1] + "+00:00"
        try:
            parsed = datetime.fromisoformat(text)
        except ValueError:
            raise MalformedRecord(INVALID_FIELD, f"invalid timestamp {value!r}") from None
        if parsed.tzinfo is None:
            parsed = parsed.replace(tzinfo=timezone.utc)
        ts = parsed.timestamp()
    else:
        raise MalformedRecord(INVALID_FIELD, "ts must be a number or ISO 8601 string")
    if not math.isfinite(ts):
        raise MalformedRecord(INVALID_FIELD, "ts must be finite")
    return ts


def parse_record(line: str) -> Record:
    """Parse one JSONL line; raise :class:`MalformedRecord` if invalid."""

    try:
        data = json.loads(line)
    except (ValueError, RecursionError):
        raise MalformedRecord(INVALID_JSON, "line is not valid JSON") from None
    if not isinstance(data, dict):
        raise MalformedRecord(NOT_OBJECT, "record is not a JSON object")
    for name in ("ts", "service", "route", "latency_ms"):
        if name not in data:
            raise MalformedRecord(MISSING_FIELD, f"missing field {name!r}")
    if "status" not in data and "error" not in data:
        raise MalformedRecord(MISSING_FIELD, "missing field 'status' or 'error'")
    ts = parse_timestamp(data["ts"])
    service, route = data["service"], data["route"]
    if not isinstance(service, str) or not service.strip():
        raise MalformedRecord(INVALID_FIELD, "service must be a non-empty string")
    if not isinstance(route, str) or not route.strip():
        raise MalformedRecord(INVALID_FIELD, "route must be a non-empty string")
    latency = data["latency_ms"]
    if not _is_number(latency) or not math.isfinite(latency) or latency < 0:
        raise MalformedRecord(INVALID_FIELD, "latency_ms must be a finite, non-negative number")
    is_error: bool | None = None
    if "status" in data:
        status = data["status"]
        if isinstance(status, bool) or not isinstance(status, int) or not (100 <= status <= 599):
            raise MalformedRecord(INVALID_FIELD, "status must be an HTTP status integer")
        is_error = status >= 500
    if "error" in data:
        if not isinstance(data["error"], bool):
            raise MalformedRecord(INVALID_FIELD, "error must be a boolean")
        is_error = data["error"]
    assert is_error is not None
    return Record(ts, service.strip(), route.strip(), float(latency), is_error)


@dataclass(frozen=True)
class GroupReport:
    service: str
    route: str
    severity: str | None
    alerts: tuple[str, ...]
    windows: tuple[WindowStats, ...]

    def to_dict(self) -> dict[str, Any]:
        return {
            "service": self.service,
            "route": self.route,
            "severity": self.severity,
            "alerts": list(self.alerts),
            "windows": [stats.to_dict() for stats in self.windows],
        }


@dataclass(frozen=True)
class Digest:
    evaluated_at: float | None
    slo_target: float
    lateness_s: float
    lines_total: int
    blank_lines: int
    accepted: int
    late_dropped: int
    malformed: dict[str, int]
    groups: tuple[GroupReport, ...] = field(default_factory=tuple)

    @property
    def malformed_total(self) -> int:
        return sum(self.malformed.values())

    def to_dict(self) -> dict[str, Any]:
        return {
            "evaluated_at": self.evaluated_at,
            "slo_target": self.slo_target,
            "lateness_s": self.lateness_s,
            "lines_total": self.lines_total,
            "blank_lines": self.blank_lines,
            "accepted": self.accepted,
            "late_dropped": self.late_dropped,
            "malformed_total": self.malformed_total,
            "malformed": dict(self.malformed),
            "incidents": [g.to_dict() for g in self.groups if g.severity is not None],
            "groups": [g.to_dict() for g in self.groups],
        }


class LogAnalyzer:
    """Ingest JSONL lines and evaluate SLO alerts per service and route."""

    def __init__(
        self,
        *,
        slo_target: float = 0.999,
        lateness_s: float = 60.0,
        windows: Mapping[str, int] | None = None,
        policies: Sequence[AlertPolicy] = DEFAULT_POLICIES,
    ) -> None:
        self.windows = dict(WINDOWS if windows is None else windows)
        for policy in policies:
            if policy.severity not in SEVERITIES:
                raise ValueError(f"unknown severity {policy.severity!r}")
            for name in (policy.long_window, policy.short_window):
                if name not in self.windows:
                    raise ValueError(f"policy references unknown window {name!r}")
            if not _is_number(policy.burn_rate) or policy.burn_rate <= 0:
                raise ValueError("policy burn_rate must be a positive number")
        # Validate shared parameters once through the aggregator.
        SlidingWindowAggregator(self.windows, slo_target=slo_target, lateness_s=lateness_s)
        self.slo_target = float(slo_target)
        self.lateness_s = float(lateness_s)
        self.policies = tuple(policies)
        self.watermark: float | None = None
        self.lines_total = 0
        self.blank_lines = 0
        self.accepted = 0
        self.late_dropped = 0
        self.malformed: dict[str, int] = {reason: 0 for reason in MALFORMED_REASONS}
        self._groups: dict[tuple[str, str], SlidingWindowAggregator] = {}

    def ingest_line(self, line: str) -> bool:
        """Ingest one line; return whether it became an accepted event."""

        self.lines_total += 1
        if not isinstance(line, str):
            if isinstance(line, (bytes, bytearray)):
                try:
                    line = line.decode("utf-8")
                except UnicodeDecodeError:
                    self.malformed[INVALID_JSON] += 1
                    return False
            else:
                self.malformed[INVALID_JSON] += 1
                return False
        if not line.strip():
            self.blank_lines += 1
            return False
        try:
            record = parse_record(line)
        except MalformedRecord as exc:
            self.malformed[exc.reason] += 1
            return False
        if self.watermark is not None and record.timestamp < self.watermark - self.lateness_s:
            self.late_dropped += 1
            return False
        key = (record.service, record.route)
        group = self._groups.get(key)
        if group is None:
            group = SlidingWindowAggregator(
                self.windows, slo_target=self.slo_target, lateness_s=self.lateness_s
            )
            self._groups[key] = group
        group.add(Event(record.timestamp, record.latency_ms, record.is_error))
        if self.watermark is None or record.timestamp > self.watermark:
            self.watermark = record.timestamp
        self.accepted += 1
        return True

    def ingest(self, lines: Iterable[str]) -> int:
        """Ingest every line from ``lines``; return how many were accepted."""

        return sum(1 for line in lines if self.ingest_line(line))

    def groups(self) -> list[tuple[str, str]]:
        return sorted(self._groups)

    def evaluate(self, now: float | None = None) -> Digest:
        """Evaluate every group at ``now`` (default: global watermark)."""

        at = self.watermark if now is None else float(now)
        reports = []
        for key in sorted(self._groups):
            stats = self._groups[key].stats_by_window(at if at is not None else 0.0)
            alerts = []
            for policy in self.policies:
                long_stats = stats[policy.long_window]
                short_stats = stats[policy.short_window]
                if (
                    long_stats.total > 0
                    and short_stats.total > 0
                    and long_stats.burn_rate >= policy.burn_rate
                    and short_stats.burn_rate >= policy.burn_rate
                ):
                    alerts.append(policy.severity)
            severity = next((s for s in SEVERITIES if s in alerts), None)
            ordered_alerts = tuple(s for s in SEVERITIES if s in alerts)
            reports.append(
                GroupReport(key[0], key[1], severity, ordered_alerts, tuple(stats.values()))
            )
        return Digest(
            evaluated_at=at,
            slo_target=self.slo_target,
            lateness_s=self.lateness_s,
            lines_total=self.lines_total,
            blank_lines=self.blank_lines,
            accepted=self.accepted,
            late_dropped=self.late_dropped,
            malformed=dict(self.malformed),
            groups=tuple(reports),
        )


def render_json(digest: Digest) -> str:
    """Render ``digest`` as deterministic, indented JSON with a trailing newline."""

    return json.dumps(digest.to_dict(), indent=2, sort_keys=True) + "\n"


def _fmt(value: float | None, digits: int = 2) -> str:
    if value is None:
        return "-"
    return f"{value:.{digits}f}"


def _cell(text: str) -> str:
    return text.replace("|", "\\|").replace("\n", " ")


def _fmt_time(ts: float | None) -> str:
    if ts is None:
        return "n/a"
    return datetime.fromtimestamp(ts, tz=timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")


def render_markdown(digest: Digest) -> str:
    """Render ``digest`` as a deterministic Markdown incident digest."""

    incidents = [g for g in digest.groups if g.severity is not None]
    lines = [
        "# SLO Incident Digest",
        "",
        f"- Evaluated at: {_fmt_time(digest.evaluated_at)}",
        f"- SLO target: {digest.slo_target:.4%}",
        f"- Lateness horizon: {digest.lateness_s:g}s",
        f"- Lines: {digest.lines_total} total, {digest.accepted} accepted, "
        f"{digest.blank_lines} blank, {digest.late_dropped} late, "
        f"{digest.malformed_total} malformed",
    ]
    if digest.malformed_total:
        detail = ", ".join(f"{k}={v}" for k, v in digest.malformed.items() if v)
        lines.append(f"- Malformed by reason: {detail}")
    lines += ["", "## Incidents", ""]
    if incidents:
        lines += ["| Severity | Service | Route | Alerts |", "| --- | --- | --- | --- |"]
        for rank in SEVERITIES:
            for g in incidents:
                if g.severity == rank:
                    lines.append(f"| {g.severity} | {_cell(g.service)} | {_cell(g.route)} | {', '.join(g.alerts)} |")
    else:
        lines.append("No active incidents.")
    lines += ["", "## Windows", ""]
    if digest.groups:
        lines += [
            "| Service | Route | Window | Requests | Errors | Error rate | Burn rate | p50 ms | p95 ms | p99 ms |",
            "| --- | --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |",
        ]
        for g in digest.groups:
            for s in g.windows:
                lines.append(
                    f"| {_cell(g.service)} | {_cell(g.route)} | {s.window} | {s.total} | {s.errors} | "
                    f"{s.error_rate:.4%} | {s.burn_rate:.2f} | {_fmt(s.p50)} | {_fmt(s.p95)} | {_fmt(s.p99)} |"
                )
    else:
        lines.append("No traffic.")
    return "\n".join(lines) + "\n"
