"""Streaming JSONL service log analyzer with multi-window burn-rate SLO alerts.

Each line is one JSON object describing a request::

    {"ts": "2026-01-01T00:00:00Z", "service": "api", "route": "/users",
     "latency_ms": 12.5, "status": 200}

``ts`` is either epoch seconds or a timezone-aware ISO-8601 string.  Requests
with a 5xx ``status`` count as errors.  Lines are consumed one at a time and
grouped per ``(service, route)``.  Malformed lines are counted and skipped,
never raised.  Events older than the watermark (the newest timestamp seen)
minus ``max_lateness_s`` are counted as late and dropped; anything newer is
accepted even when out of order.

``SloLogAnalyzer.report`` evaluates every group over the 5m/1h/6h windows and
applies multi-window burn-rate policies: a policy fires only when both its
long and short window burn at or above its threshold.  ``render_markdown``
and ``render_json`` turn the report into a deterministic incident digest.
"""

from __future__ import annotations

import dataclasses
import json
import math
from collections.abc import Iterable, Sequence
from dataclasses import dataclass
from datetime import UTC, datetime
from typing import Any

from repo_ready.slo_windows_l23_a03 import WINDOWS, SlidingWindowAggregator, WindowStats

DEFAULT_SLO_TARGET = 0.999
DEFAULT_MAX_LATENESS_S = 60.0


@dataclass(frozen=True)
class AlertPolicy:
    """Fire ``severity`` when both windows burn at or above ``burn_threshold``."""

    severity: str
    long_window: str
    short_window: str
    burn_threshold: float


# Ordered from most to least severe; a group reports only the first match.
DEFAULT_POLICIES: tuple[AlertPolicy, ...] = (
    AlertPolicy("page", "1h", "5m", 14.4),
    AlertPolicy("ticket", "6h", "1h", 6.0),
)


@dataclass(frozen=True)
class Alert:
    """A firing SLO alert for one service route."""

    severity: str
    service: str
    route: str
    long_window: str
    short_window: str
    long_burn_rate: float
    short_burn_rate: float
    burn_threshold: float


@dataclass(frozen=True)
class RouteReport:
    """Window statistics for one ``(service, route)`` group."""

    service: str
    route: str
    windows: tuple[WindowStats, ...]


@dataclass(frozen=True)
class AnalysisReport:
    """Result of :meth:`SloLogAnalyzer.report`.

    ``routes`` is sorted by service then route; ``alerts`` by policy order,
    then service and route.  ``evaluated_at`` is ``None`` when no event was
    accepted.
    """

    evaluated_at: float | None
    slo_target: float
    max_lateness_s: float
    accepted: int
    malformed: int
    late: int
    routes: tuple[RouteReport, ...]
    alerts: tuple[Alert, ...]


@dataclass(frozen=True)
class _Record:
    timestamp: float
    service: str
    route: str
    latency_ms: float
    is_error: bool


def _is_number(value: Any) -> bool:
    return isinstance(value, (int, float)) and not isinstance(value, bool) and math.isfinite(value)


def _parse_timestamp(value: Any) -> float | None:
    if _is_number(value):
        return float(value)
    if not isinstance(value, str):
        return None
    try:
        parsed = datetime.fromisoformat(value)
    except ValueError:
        return None
    if parsed.tzinfo is None:
        return None
    return parsed.timestamp()


def _non_empty_str(value: Any) -> str | None:
    if isinstance(value, str) and value.strip():
        return value
    return None


def _parse_record(line: str) -> _Record | None:
    try:
        data = json.loads(line)
    except (ValueError, RecursionError):
        return None
    if not isinstance(data, dict):
        return None
    timestamp = _parse_timestamp(data.get("ts"))
    service = _non_empty_str(data.get("service"))
    route = _non_empty_str(data.get("route"))
    latency = data.get("latency_ms")
    status = data.get("status")
    if timestamp is None or service is None or route is None:
        return None
    if not _is_number(latency) or latency < 0:
        return None
    if isinstance(status, bool) or not isinstance(status, int) or not 100 <= status <= 599:
        return None
    return _Record(timestamp, service, route, float(latency), status >= 500)


def evaluate_alert(
    service: str,
    route: str,
    windows: Sequence[WindowStats],
    policies: Sequence[AlertPolicy] = DEFAULT_POLICIES,
) -> Alert | None:
    """Return the most severe policy firing for one route, if any."""
    by_name = {stats.window: stats for stats in windows}
    for policy in policies:
        long_burn = by_name[policy.long_window].burn_rate
        short_burn = by_name[policy.short_window].burn_rate
        if long_burn >= policy.burn_threshold and short_burn >= policy.burn_threshold:
            return Alert(
                severity=policy.severity,
                service=service,
                route=route,
                long_window=policy.long_window,
                short_window=policy.short_window,
                long_burn_rate=long_burn,
                short_burn_rate=short_burn,
                burn_threshold=policy.burn_threshold,
            )
    return None


class SloLogAnalyzer:
    """Incrementally ingest JSONL log lines and evaluate SLO burn rates."""

    def __init__(
        self,
        *,
        slo_target: float = DEFAULT_SLO_TARGET,
        max_lateness_s: float = DEFAULT_MAX_LATENESS_S,
        policies: Sequence[AlertPolicy] = DEFAULT_POLICIES,
        windows: Sequence[tuple[str, float]] = WINDOWS,
    ) -> None:
        if not 0 < slo_target < 1:
            raise ValueError("slo_target must be strictly between 0 and 1")
        if not _is_number(max_lateness_s) or max_lateness_s < 0:
            raise ValueError("max_lateness_s must be a finite non-negative number")
        window_names = {name for name, _ in windows}
        for policy in policies:
            if {policy.long_window, policy.short_window} - window_names:
                raise ValueError("alert policy references an unknown window")
        self.slo_target = slo_target
        self.max_lateness_s = float(max_lateness_s)
        self.policies = tuple(policies)
        self.windows = tuple(windows)
        self.accepted = 0
        self.malformed = 0
        self.late = 0
        self.watermark: float | None = None
        self._groups: dict[tuple[str, str], SlidingWindowAggregator] = {}

    def ingest_line(self, line: str) -> None:
        """Consume one JSONL line; blank lines are ignored."""
        if not line.strip():
            return
        record = _parse_record(line)
        if record is None:
            self.malformed += 1
            return
        if self.watermark is not None and record.timestamp < self.watermark - self.max_lateness_s:
            self.late += 1
            return
        if self.watermark is None or record.timestamp > self.watermark:
            self.watermark = record.timestamp
        key = (record.service, record.route)
        group = self._groups.get(key)
        if group is None:
            group = self._groups[key] = SlidingWindowAggregator(self.windows)
        group.add(record.timestamp, record.latency_ms, record.is_error)
        group.prune(self.watermark - group.horizon_s - self.max_lateness_s)
        self.accepted += 1

    def ingest(self, lines: Iterable[str]) -> None:
        """Consume lines lazily, e.g. straight from an open file."""
        for line in lines:
            self.ingest_line(line)

    def report(self, now: float | None = None) -> AnalysisReport:
        """Evaluate every group at ``now`` (defaults to the watermark)."""
        evaluated_at = self.watermark if now is None else float(now)
        routes: list[RouteReport] = []
        alerts: list[Alert] = []
        if evaluated_at is not None:
            for service, route in sorted(self._groups):
                windows = self._groups[(service, route)].window_stats(evaluated_at, self.slo_target)
                routes.append(RouteReport(service, route, windows))
                alert = evaluate_alert(service, route, windows, self.policies)
                if alert is not None:
                    alerts.append(alert)
        rank = {policy.severity: index for index, policy in enumerate(self.policies)}
        alerts.sort(key=lambda a: (rank[a.severity], a.service, a.route))
        return AnalysisReport(
            evaluated_at=evaluated_at,
            slo_target=self.slo_target,
            max_lateness_s=self.max_lateness_s,
            accepted=self.accepted,
            malformed=self.malformed,
            late=self.late,
            routes=tuple(routes),
            alerts=tuple(alerts),
        )


def analyze_jsonl(lines: Iterable[str], *, now: float | None = None, **options: Any) -> AnalysisReport:
    """Ingest ``lines`` with a fresh :class:`SloLogAnalyzer` and return its report."""
    analyzer = SloLogAnalyzer(**options)
    analyzer.ingest(lines)
    return analyzer.report(now)


def render_json(report: AnalysisReport) -> str:
    """Serialize ``report`` as stable, key-sorted JSON."""
    return json.dumps(dataclasses.asdict(report), sort_keys=True, indent=2) + "\n"


def _format_time(timestamp: float | None) -> str:
    if timestamp is None:
        return "n/a"
    return datetime.fromtimestamp(timestamp, tz=UTC).isoformat().replace("+00:00", "Z")


def _format_ms(value: float | None) -> str:
    return "-" if value is None else f"{value:.1f}"


def _cell(text: str) -> str:
    return text.replace("|", "\\|")


def render_markdown(report: AnalysisReport) -> str:
    """Render ``report`` as a deterministic Markdown incident digest."""
    lines = [
        "# SLO Incident Digest",
        "",
        f"- Evaluated at: {_format_time(report.evaluated_at)}",
        f"- SLO target: {report.slo_target:.3%}",
        f"- Records: {report.accepted} accepted, {report.malformed} malformed, "
        f"{report.late} late (lateness horizon {report.max_lateness_s:g}s)",
        "",
        "## Alerts",
        "",
    ]
    if report.alerts:
        lines.append("| Severity | Service | Route | Windows | Long burn | Short burn | Threshold |")
        lines.append("| --- | --- | --- | --- | --- | --- | --- |")
        for alert in report.alerts:
            lines.append(
                f"| {alert.severity.upper()} | {_cell(alert.service)} | {_cell(alert.route)} "
                f"| {alert.long_window}/{alert.short_window} | {alert.long_burn_rate:.2f} "
                f"| {alert.short_burn_rate:.2f} | {alert.burn_threshold:g} |"
            )
    else:
        lines.append("No alerts firing.")
    lines += ["", "## Route metrics", ""]
    if report.routes:
        lines.append(
            "| Service | Route | Window | Requests | Errors | Error rate "
            "| p50 ms | p95 ms | p99 ms | Burn rate |"
        )
        lines.append("| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |")
        for route in report.routes:
            for stats in route.windows:
                lines.append(
                    f"| {_cell(route.service)} | {_cell(route.route)} | {stats.window} "
                    f"| {stats.requests} | {stats.errors} | {stats.error_rate:.2%} "
                    f"| {_format_ms(stats.p50_ms)} | {_format_ms(stats.p95_ms)} "
                    f"| {_format_ms(stats.p99_ms)} | {stats.burn_rate:.2f} |"
                )
    else:
        lines.append("No traffic recorded.")
    return "\n".join(lines) + "\n"
