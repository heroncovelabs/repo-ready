"""Streaming JSONL service-log analyzer with multi-window burn-rate SLO alerts.

Pure standard library.  :class:`LogAnalyzer` consumes JSON Lines one record at a
time and groups the metrics per ``(service, route)``.  Each record is an object
with:

- ``timestamp``: finite number of epoch seconds, or an ISO 8601 string (a
  string without an offset is taken as UTC);
- ``service`` and ``route``: non-empty strings;
- ``latency_ms``: finite number >= 0;
- ``status``: integer HTTP status in ``100..599``.  Status ``>= 500`` counts as
  an error against the SLO.

Blank lines are skipped silently.  Any other line that is not valid JSON or not
a valid record is counted as malformed (with its line number kept for the first
few) and never raises.  Events older than the lateness horizon are counted as
late by the per-group series.

Alerts use multi-window burn-rate rules (see :data:`ALERT_RULES`).  A rule fires
when both its long and short windows reach the threshold.  A rule of severity
``page`` takes precedence over ``ticket``.

:func:`build_digest` returns a plain dict and :func:`render_markdown` /
:func:`render_json` format it; output depends only on the ingested data, so
identical input always produces identical text.
"""

from __future__ import annotations

import json
import math
from dataclasses import dataclass
from datetime import datetime, timezone
from typing import Any, Iterable

from repo_ready.slo_windows_l23_d03 import (
    WINDOW_NAMES,
    SlidingWindowSeries,
    WindowSummary,
)

__all__ = [
    "ALERT_RULES",
    "AlertRule",
    "GroupReport",
    "LogAnalyzer",
    "MAX_MALFORMED_SAMPLES",
    "build_digest",
    "evaluate_alerts",
    "parse_record",
    "render_json",
    "render_markdown",
]

#: How many malformed line numbers are kept as samples.
MAX_MALFORMED_SAMPLES = 10


@dataclass(frozen=True)
class AlertRule:
    """Fires when burn rate in ``long_window`` and ``short_window`` both reach ``threshold``."""

    severity: str
    long_window: str
    short_window: str
    threshold: float


#: Ordered rules; the first page rule and first ticket rule that fire are reported.
ALERT_RULES: tuple[AlertRule, ...] = (
    AlertRule("page", "1h", "5m", 14.4),
    AlertRule("page", "6h", "1h", 6.0),
    AlertRule("ticket", "6h", "1h", 1.0),
)


class _MalformedRecord(ValueError):
    """Internal: the line is not a valid record."""


def _parse_timestamp(value: object) -> float:
    if isinstance(value, bool):
        raise _MalformedRecord("timestamp must be a number or ISO 8601 string")
    if isinstance(value, (int, float)):
        number = float(value)
        if not math.isfinite(number):
            raise _MalformedRecord("timestamp must be finite")
        return number
    if isinstance(value, str):
        text = value.strip()
        if text.endswith(("Z", "z")):
            text = text[:-1] + "+00:00"
        try:
            parsed = datetime.fromisoformat(text)
        except ValueError as exc:
            raise _MalformedRecord(f"invalid ISO 8601 timestamp {value!r}") from exc
        if parsed.tzinfo is None:
            parsed = parsed.replace(tzinfo=timezone.utc)
        return parsed.timestamp()
    raise _MalformedRecord("timestamp must be a number or ISO 8601 string")


def _non_empty_string(record: dict[str, Any], key: str) -> str:
    value = record.get(key)
    if not isinstance(value, str) or not value.strip():
        raise _MalformedRecord(f"{key} must be a non-empty string")
    return value


def parse_record(record: object) -> tuple[str, str, float, float, bool]:
    """Validate one decoded record and return ``(service, route, timestamp, latency_ms, is_error)``.

    Raises :class:`ValueError` on any invalid field.
    """
    if not isinstance(record, dict):
        raise _MalformedRecord("record must be a JSON object")
    for key in ("timestamp", "service", "route", "latency_ms", "status"):
        if key not in record:
            raise _MalformedRecord(f"missing field {key!r}")
    service = _non_empty_string(record, "service")
    route = _non_empty_string(record, "route")
    timestamp = _parse_timestamp(record["timestamp"])
    latency = record["latency_ms"]
    if isinstance(latency, bool) or not isinstance(latency, (int, float)):
        raise _MalformedRecord("latency_ms must be a number")
    if not math.isfinite(float(latency)) or latency < 0:
        raise _MalformedRecord("latency_ms must be a finite number >= 0")
    status = record["status"]
    if isinstance(status, bool) or not isinstance(status, int) or not 100 <= status <= 599:
        raise _MalformedRecord("status must be an integer in 100..599")
    return service, route, timestamp, float(latency), status >= 500


def evaluate_alerts(
    summaries: dict[str, WindowSummary],
    rules: Iterable[AlertRule] = ALERT_RULES,
) -> dict[str, Any]:
    """Return ``{"severity": "page"|"ticket"|"none", "fired": [...]}`` for one group.

    ``summaries`` maps window name to :class:`WindowSummary`; it must contain
    every window that a rule references.
    """
    fired: list[dict[str, Any]] = []
    for rule in rules:
        long_burn = summaries[rule.long_window].burn_rate
        short_burn = summaries[rule.short_window].burn_rate
        if long_burn >= rule.threshold and short_burn >= rule.threshold:
            fired.append(
                {
                    "severity": rule.severity,
                    "long_window": rule.long_window,
                    "short_window": rule.short_window,
                    "threshold": rule.threshold,
                    "long_burn_rate": long_burn,
                    "short_burn_rate": short_burn,
                }
            )
    if any(item["severity"] == "page" for item in fired):
        severity = "page"
    elif fired:
        severity = "ticket"
    else:
        severity = "none"
    return {"severity": severity, "fired": fired}


class LogAnalyzer:
    """Group JSONL records by ``(service, route)`` into sliding-window series."""

    def __init__(self, slo_target: float = 0.999, lateness_seconds: float = 0.0) -> None:
        # Validate once up front; SlidingWindowSeries re-checks the same values.
        SlidingWindowSeries(slo_target, lateness_seconds)
        self.slo_target = slo_target
        self.lateness_seconds = lateness_seconds
        self.groups: dict[tuple[str, str], SlidingWindowSeries] = {}
        self.total_lines = 0
        self.accepted_count = 0
        self.malformed_count = 0
        self.malformed_lines: list[int] = []

    def ingest_line(self, line: str) -> bool:
        """Ingest one raw line.  Returns ``True`` if it was accepted as an event."""
        self.total_lines += 1
        if not line.strip():
            return False
        try:
            record = json.loads(line)
            service, route, timestamp, latency, is_error = parse_record(record)
        except (json.JSONDecodeError, _MalformedRecord, RecursionError):
            self._mark_malformed()
            return False
        key = (service, route)
        series = self.groups.get(key)
        if series is None:
            series = SlidingWindowSeries(self.slo_target, self.lateness_seconds)
            self.groups[key] = series
        if series.add(timestamp, latency, is_error):
            self.accepted_count += 1
            return True
        return False

    def _mark_malformed(self) -> None:
        self.malformed_count += 1
        if len(self.malformed_lines) < MAX_MALFORMED_SAMPLES:
            self.malformed_lines.append(self.total_lines)

    def ingest_lines(self, lines: Iterable[str]) -> int:
        """Ingest many lines (streaming).  Returns the number accepted."""
        return sum(1 for line in lines if self.ingest_line(line))

    @property
    def late_count(self) -> int:
        return sum(series.late_count for series in self.groups.values())

    def reference_time(self) -> float | None:
        """Newest watermark across all groups, or ``None`` when empty."""
        marks = [s.watermark for s in self.groups.values() if s.watermark is not None]
        return max(marks) if marks else None


@dataclass(frozen=True)
class GroupReport:
    """Summaries and alert decision for one ``(service, route)`` group."""

    service: str
    route: str
    windows: dict[str, WindowSummary]
    alert: dict[str, Any]


def build_digest(analyzer: LogAnalyzer, now: float | None = None) -> dict[str, Any]:
    """Build a deterministic incident digest.

    Every group is summarised at ``now`` (default: the newest timestamp seen).
    Groups are sorted by service then route.  With no data, ``now`` is ``None``
    and the group list is empty.
    """
    reference = analyzer.reference_time() if now is None else float(now)
    groups: list[dict[str, Any]] = []
    for service, route in sorted(analyzer.groups):
        series = analyzer.groups[(service, route)]
        windows = series.summaries(reference)
        alert = evaluate_alerts(windows)
        groups.append(
            {
                "service": service,
                "route": route,
                "windows": {name: windows[name].to_dict() for name in WINDOW_NAMES},
                "alert": alert,
            }
        )
    worst = "none"
    for group in groups:
        sev = group["alert"]["severity"]
        if sev == "page" or (sev == "ticket" and worst == "none"):
            worst = sev
    return {
        "slo_target": analyzer.slo_target,
        "lateness_seconds": analyzer.lateness_seconds,
        "reference_time": reference,
        "lines": analyzer.total_lines,
        "accepted": analyzer.accepted_count,
        "malformed": analyzer.malformed_count,
        "malformed_lines": list(analyzer.malformed_lines),
        "late": analyzer.late_count,
        "overall_severity": worst,
        "groups": groups,
    }


def render_json(digest: dict[str, Any]) -> str:
    """Serialise a digest as stable, sorted-key JSON."""
    return json.dumps(digest, sort_keys=True, indent=2) + "\n"


def _fmt_ms(value: float | None) -> str:
    return "-" if value is None else f"{value:.3f}"


def render_markdown(digest: dict[str, Any]) -> str:
    """Render a digest as Markdown."""
    lines = [
        "# SLO incident digest",
        "",
        f"- Overall severity: **{digest['overall_severity']}**",
        f"- SLO target: {digest['slo_target']}",
        f"- Lines: {digest['lines']} (accepted {digest['accepted']}, "
        f"malformed {digest['malformed']}, late {digest['late']})",
        f"- Malformed line numbers: "
        f"{', '.join(str(n) for n in digest['malformed_lines']) or 'none'}",
        "",
    ]
    if not digest["groups"]:
        lines.append("No traffic recorded.")
        lines.append("")
        return "\n".join(lines)
    lines += [
        "| Service | Route | Severity | Window | Count | Errors | Error rate | p50 ms | p95 ms | p99 ms | Burn rate |",
        "|---|---|---|---|---|---|---|---|---|---|---|",
    ]
    for group in digest["groups"]:
        for name in WINDOW_NAMES:
            w = group["windows"][name]
            lines.append(
                f"| {group['service']} | {group['route']} | {group['alert']['severity']} "
                f"| {name} | {w['count']} | {w['error_count']} | {w['error_rate']:.6f} "
                f"| {_fmt_ms(w['p50_ms'])} | {_fmt_ms(w['p95_ms'])} | {_fmt_ms(w['p99_ms'])} "
                f"| {w['burn_rate']:.4f} |"
            )
    lines.append("")
    return "\n".join(lines)
