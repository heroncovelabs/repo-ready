"""Streaming JSONL service-log analyzer with multi-window burn-rate SLO alerts.

Each input line is a JSON object with:

- ``service`` and ``route``: non-empty strings;
- ``timestamp``: finite epoch seconds (number);
- ``latency_ms``: finite non-negative number;
- ``status``: integer HTTP status; ``>= 500`` counts as an error.

Lines that are blank are skipped.  Lines that are not valid JSON, are not
objects, or miss or mistype a field are counted in ``malformed`` (with the line
number and reason recorded) and never raise.  Events older than the lateness
horizon of their group are counted in ``late_dropped``.

Alerts use the classic multi-window burn-rate pattern: a severity fires when the
burn rate in *both* of its windows meets the threshold.  ``page`` uses the
``5m`` and ``1h`` windows with threshold 14.4; ``ticket`` uses the ``1h`` and
``6h`` windows with threshold 6.0.  Digests are deterministic: groups are sorted
by service then route and JSON keys are sorted.
"""

from __future__ import annotations

import json
import math
from collections.abc import Iterable, Mapping
from dataclasses import dataclass
from typing import Any

from repo_ready.slo_windows_l23_b03 import (
    WINDOW_NAMES,
    LatencyWindowTracker,
    WindowSummary,
)

__all__ = [
    "ALERT_RULES",
    "AlertRule",
    "AnalyzerReport",
    "GroupReport",
    "LogAnalyzer",
    "MalformedLine",
    "SloAlert",
    "digest_json",
    "digest_markdown",
    "evaluate_alerts",
]


@dataclass(frozen=True)
class AlertRule:
    """Fire ``severity`` when burn rate >= ``threshold`` in both ``windows``."""

    severity: str
    windows: tuple[str, str]
    threshold: float


#: Ordered from most to least severe.
ALERT_RULES: tuple[AlertRule, ...] = (
    AlertRule("page", ("5m", "1h"), 14.4),
    AlertRule("ticket", ("1h", "6h"), 6.0),
)


@dataclass(frozen=True)
class SloAlert:
    """A fired alert for one group."""

    service: str
    route: str
    severity: str
    windows: tuple[str, str]
    threshold: float
    burn_rates: tuple[float, float]


@dataclass(frozen=True)
class MalformedLine:
    """A rejected input line."""

    line_number: int
    reason: str


@dataclass
class GroupReport:
    """Window summaries and alerts for one ``(service, route)`` pair."""

    service: str
    route: str
    windows: dict[str, WindowSummary]
    alerts: list[SloAlert]


@dataclass
class AnalyzerReport:
    """Full analysis result, ready to be rendered as a digest."""

    slo_target: float
    lines_read: int
    accepted: int
    malformed: list[MalformedLine]
    late_dropped: int
    groups: list[GroupReport]

    @property
    def malformed_count(self) -> int:
        return len(self.malformed)


def _require_str(record: Mapping[str, Any], key: str) -> str:
    value = record.get(key)
    if not isinstance(value, str) or not value.strip():
        raise ValueError(f"{key} must be a non-empty string")
    return value


def _require_number(record: Mapping[str, Any], key: str) -> float:
    value = record.get(key)
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise ValueError(f"{key} must be a number")
    number = float(value)
    if not math.isfinite(number):
        raise ValueError(f"{key} must be finite")
    return number


def _parse_event(line: str) -> tuple[str, str, float, float, bool]:
    try:
        record = json.loads(line)
    except json.JSONDecodeError as exc:
        raise ValueError(f"invalid JSON: {exc.msg}") from None
    if not isinstance(record, dict):
        raise ValueError("record must be a JSON object")
    service = _require_str(record, "service")
    route = _require_str(record, "route")
    timestamp = _require_number(record, "timestamp")
    latency = _require_number(record, "latency_ms")
    if latency < 0:
        raise ValueError("latency_ms must be >= 0")
    status = record.get("status")
    if isinstance(status, bool) or not isinstance(status, int):
        raise ValueError("status must be an integer")
    return service, route, timestamp, latency, status >= 500


def evaluate_alerts(
    summaries: Mapping[str, WindowSummary],
    service: str,
    route: str,
) -> list[SloAlert]:
    """Return fired alerts for one group, most severe first."""
    alerts: list[SloAlert] = []
    for rule in ALERT_RULES:
        first, second = (summaries[name].burn_rate for name in rule.windows)
        if first >= rule.threshold and second >= rule.threshold:
            alerts.append(
                SloAlert(
                    service=service,
                    route=route,
                    severity=rule.severity,
                    windows=rule.windows,
                    threshold=rule.threshold,
                    burn_rates=(first, second),
                )
            )
    return alerts


class LogAnalyzer:
    """Consume JSONL lines and group windowed metrics per service and route."""

    def __init__(self, slo_target: float = 0.999, lateness_seconds: float = 0.0) -> None:
        if isinstance(slo_target, bool) or not isinstance(slo_target, (int, float)):
            raise TypeError("slo_target must be a number")
        if not 0 < float(slo_target) < 1:
            raise ValueError("slo_target must be strictly between 0 and 1")
        self.slo_target = float(slo_target)
        self.lateness_seconds = lateness_seconds
        self._groups: dict[tuple[str, str], LatencyWindowTracker] = {}
        self._lines_read = 0
        self._accepted = 0
        self._malformed: list[MalformedLine] = []

    def ingest_lines(self, lines: Iterable[str]) -> None:
        """Consume an iterable of JSONL lines (e.g. an open file)."""
        for raw in lines:
            self._lines_read += 1
            line = raw.strip()
            if not line:
                continue
            try:
                service, route, ts, latency, is_error = _parse_event(line)
            except ValueError as exc:
                self._malformed.append(MalformedLine(self._lines_read, str(exc)))
                continue
            key = (service, route)
            tracker = self._groups.get(key)
            if tracker is None:
                tracker = LatencyWindowTracker(self.lateness_seconds)
                self._groups[key] = tracker
            if tracker.add(ts, latency, is_error):
                self._accepted += 1

    def report(self, now: float | None = None) -> AnalyzerReport:
        """Build the report; ``now`` defaults to each group's watermark."""
        groups: list[GroupReport] = []
        for service, route in sorted(self._groups):
            tracker = self._groups[(service, route)]
            summaries = {
                name: tracker.summarize(name, self.slo_target, now)
                for name in WINDOW_NAMES
            }
            groups.append(
                GroupReport(
                    service=service,
                    route=route,
                    windows=summaries,
                    alerts=evaluate_alerts(summaries, service, route),
                )
            )
        return AnalyzerReport(
            slo_target=self.slo_target,
            lines_read=self._lines_read,
            accepted=self._accepted,
            malformed=list(self._malformed),
            late_dropped=sum(t.late_dropped for t in self._groups.values()),
            groups=groups,
        )


def _fmt(value: float | None) -> str:
    return "n/a" if value is None else f"{value:.3f}"


def digest_markdown(report: AnalyzerReport) -> str:
    """Render a deterministic Markdown incident digest."""
    lines = [
        "# SLO Incident Digest",
        "",
        f"- SLO target: {report.slo_target}",
        f"- Lines read: {report.lines_read}",
        f"- Events accepted: {report.accepted}",
        f"- Malformed lines: {report.malformed_count}",
        f"- Late events dropped: {report.late_dropped}",
        "",
        "## Alerts",
        "",
    ]
    alerts = [a for g in report.groups for a in g.alerts]
    if not alerts:
        lines.append("No alerts firing.")
    else:
        lines.append("| Severity | Service | Route | Burn rates | Windows |")
        lines.append("| --- | --- | --- | --- | --- |")
        for alert in sorted(alerts, key=lambda a: (a.severity != "page", a.service, a.route)):
            rates = ", ".join(_fmt(r) for r in alert.burn_rates)
            lines.append(
                f"| {alert.severity} | {alert.service} | {alert.route} | "
                f"{rates} | {alert.windows[0]}+{alert.windows[1]} |"
            )
    lines.extend(["", "## Groups", ""])
    if not report.groups:
        lines.append("No traffic recorded.")
    for group in report.groups:
        lines.append(f"### {group.service} {group.route}")
        lines.append("")
        lines.append("| Window | Count | Errors | p50 ms | p95 ms | p99 ms | Burn rate |")
        lines.append("| --- | --- | --- | --- | --- | --- | --- |")
        for name in WINDOW_NAMES:
            w = group.windows[name]
            lines.append(
                f"| {name} | {w.count} | {w.errors} | {_fmt(w.p50_ms)} | "
                f"{_fmt(w.p95_ms)} | {_fmt(w.p99_ms)} | {_fmt(w.burn_rate)} |"
            )
        lines.append("")
    if report.malformed:
        lines.extend(["## Malformed lines", ""])
        for item in report.malformed:
            lines.append(f"- line {item.line_number}: {item.reason}")
        lines.append("")
    return "\n".join(lines)


def digest_json(report: AnalyzerReport) -> str:
    """Render the report as deterministic JSON (sorted keys)."""
    payload: dict[str, Any] = {
        "slo_target": report.slo_target,
        "lines_read": report.lines_read,
        "accepted": report.accepted,
        "malformed": [
            {"line_number": m.line_number, "reason": m.reason} for m in report.malformed
        ],
        "late_dropped": report.late_dropped,
        "groups": [
            {
                "service": g.service,
                "route": g.route,
                "windows": {
                    name: {
                        "count": w.count,
                        "errors": w.errors,
                        "p50_ms": w.p50_ms,
                        "p95_ms": w.p95_ms,
                        "p99_ms": w.p99_ms,
                        "error_rate": w.error_rate,
                        "burn_rate": w.burn_rate,
                    }
                    for name, w in g.windows.items()
                },
                "alerts": [
                    {
                        "severity": a.severity,
                        "windows": list(a.windows),
                        "threshold": a.threshold,
                        "burn_rates": list(a.burn_rates),
                    }
                    for a in g.alerts
                ],
            }
            for g in report.groups
        ],
    }
    return json.dumps(payload, sort_keys=True, indent=2)
