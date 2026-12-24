"""Stream JSONL service logs into per-route SLO windows, alerts and digests.

Pure standard library.  Each non-blank line of the input is a JSON object
with:

- ``ts``: epoch seconds (a finite number) or an ISO 8601 string; naive ISO
  timestamps are read as UTC;
- ``service`` and ``route``: non-empty strings;
- ``latency_ms``: a finite, non-negative number;
- ``status``: an integer HTTP status; ``500`` and above count as errors.

A line that is not valid JSON, not an object or fails any field rule is
counted as malformed (by reason) and skipped; ingestion never raises for bad
input.  The watermark is the largest timestamp seen so far.  A record older
than ``watermark - lateness_s`` is counted as late and dropped; anything newer
is merged in timestamp order, so moderately out-of-order logs give the same
result as sorted ones.

:meth:`LogAnalyzer.report` evaluates every ``(service, route)`` group over the
5m, 1h and 6h windows ending at the watermark and applies the multi-window
burn-rate :data:`DEFAULT_POLICIES`: a policy fires when the burn rate of both
its long and short window reaches the threshold.  Groups, windows and alerts
are sorted, so :func:`render_markdown` and :func:`render_json` are
byte-for-byte reproducible for the same input.
"""

from __future__ import annotations

import json
import math
from collections import Counter
from collections.abc import Iterable, Mapping, Sequence
from dataclasses import asdict, dataclass, field
from datetime import datetime, timezone
from typing import Any

from repo_ready.slo_windows_l23_b03 import (
    DEFAULT_WINDOWS,
    Sample,
    WindowAggregator,
    WindowStats,
)

__all__ = [
    "DEFAULT_POLICIES",
    "SEVERITIES",
    "Alert",
    "AlertPolicy",
    "AnalysisReport",
    "GroupReport",
    "LogAnalyzer",
    "LogRecord",
    "MalformedRecord",
    "analyze_jsonl",
    "evaluate_alerts",
    "parse_record",
    "render_json",
    "render_markdown",
]

#: Alert severities, most urgent first.
SEVERITIES: tuple[str, ...] = ("page", "ticket")


@dataclass(frozen=True)
class AlertPolicy:
    """Fire ``severity`` when both windows burn at ``threshold`` or faster."""

    severity: str
    long_window: str
    short_window: str
    threshold: float


#: Multi-window burn-rate policies in the style of the Google SRE workbook.
DEFAULT_POLICIES: tuple[AlertPolicy, ...] = (
    AlertPolicy("page", long_window="1h", short_window="5m", threshold=14.4),
    AlertPolicy("ticket", long_window="6h", short_window="1h", threshold=6.0),
)


class MalformedRecord(ValueError):
    """A log line that cannot be turned into a :class:`LogRecord`."""

    def __init__(self, reason: str) -> None:
        super().__init__(reason)
        self.reason = reason


@dataclass(frozen=True)
class LogRecord:
    """One validated request log entry."""

    ts: float
    service: str
    route: str
    latency_ms: float
    status: int

    @property
    def is_error(self) -> bool:
        return self.status >= 500


@dataclass(frozen=True)
class GroupReport:
    """Window statistics of one ``(service, route)`` group."""

    service: str
    route: str
    windows: tuple[WindowStats, ...]


@dataclass(frozen=True)
class Alert:
    """A firing burn-rate policy for one group."""

    severity: str
    service: str
    route: str
    long_window: str
    short_window: str
    threshold: float
    long_burn_rate: float
    short_burn_rate: float


@dataclass(frozen=True)
class AnalysisReport:
    """Everything a digest needs, in deterministic order."""

    slo_target: float
    watermark: float | None
    accepted: int
    malformed: int
    late: int
    malformed_reasons: dict[str, int] = field(default_factory=dict)
    groups: tuple[GroupReport, ...] = ()
    alerts: tuple[Alert, ...] = ()


def _finite(value: object) -> float | None:
    """Return ``value`` as a finite float, or ``None`` if it is not one."""
    if not isinstance(value, (int, float)) or isinstance(value, bool):
        return None
    try:
        number = float(value)
    except OverflowError:
        return None
    return number if math.isfinite(number) else None


def _parse_ts(value: object) -> float:
    if isinstance(value, (int, float)) and not isinstance(value, bool):
        ts = _finite(value)
        if ts is None:
            raise MalformedRecord("invalid_ts")
        return ts
    if isinstance(value, str):
        try:
            parsed = datetime.fromisoformat(value)
        except ValueError:
            raise MalformedRecord("invalid_ts") from None
        if parsed.tzinfo is None:
            parsed = parsed.replace(tzinfo=timezone.utc)
        return parsed.timestamp()
    raise MalformedRecord("missing_ts" if value is None else "invalid_ts")


def parse_record(line: str) -> LogRecord:
    """Parse one JSONL line, raising :class:`MalformedRecord` on bad input."""
    try:
        data = json.loads(line)
    except ValueError:
        raise MalformedRecord("invalid_json") from None
    if not isinstance(data, dict):
        raise MalformedRecord("not_an_object")
    ts = _parse_ts(data.get("ts"))
    for key in ("service", "route"):
        if not isinstance(data.get(key), str) or not data[key]:
            raise MalformedRecord(f"invalid_{key}")
    latency = _finite(data.get("latency_ms"))
    if latency is None or latency < 0:
        raise MalformedRecord("invalid_latency_ms")
    status = data.get("status")
    if not isinstance(status, int) or isinstance(status, bool):
        raise MalformedRecord("invalid_status")
    return LogRecord(ts, data["service"], data["route"], latency, status)


def evaluate_alerts(
    service: str,
    route: str,
    windows: Sequence[WindowStats],
    policies: Sequence[AlertPolicy] = DEFAULT_POLICIES,
) -> list[Alert]:
    """Return the policies whose long and short windows both burn too fast."""
    by_name = {stats.window: stats for stats in windows}
    alerts = []
    for policy in policies:
        long_rate = by_name[policy.long_window].burn_rate
        short_rate = by_name[policy.short_window].burn_rate
        if long_rate >= policy.threshold and short_rate >= policy.threshold:
            alerts.append(
                Alert(
                    severity=policy.severity,
                    service=service,
                    route=route,
                    long_window=policy.long_window,
                    short_window=policy.short_window,
                    threshold=policy.threshold,
                    long_burn_rate=long_rate,
                    short_burn_rate=short_rate,
                )
            )
    return alerts


class LogAnalyzer:
    """Incrementally ingest JSONL lines and report SLO state at the watermark."""

    def __init__(
        self,
        slo_target: float = 0.999,
        lateness_s: float = 60.0,
        windows: Mapping[str, float] = DEFAULT_WINDOWS,
        policies: Sequence[AlertPolicy] = DEFAULT_POLICIES,
    ) -> None:
        if not 0 < slo_target < 1:
            raise ValueError(f"slo_target must be in (0, 1), got {slo_target!r}")
        if not lateness_s >= 0:
            raise ValueError(f"lateness_s must be non-negative, got {lateness_s!r}")
        for policy in policies:
            if policy.severity not in SEVERITIES:
                raise ValueError(f"unknown severity {policy.severity!r}")
            for name in (policy.long_window, policy.short_window):
                if name not in windows:
                    raise ValueError(f"policy refers to unknown window {name!r}")
        self.slo_target = slo_target
        self.lateness_s = lateness_s
        self.windows = dict(windows)
        self.policies = tuple(policies)
        self.watermark: float | None = None
        self.accepted = 0
        self.late = 0
        self.malformed_reasons: Counter[str] = Counter()
        self._groups: dict[tuple[str, str], WindowAggregator] = {}

    @property
    def malformed(self) -> int:
        return sum(self.malformed_reasons.values())

    def ingest_line(self, line: str) -> None:
        """Ingest one line; blank lines are ignored, bad ones counted."""
        if not line.strip():
            return
        try:
            record = parse_record(line)
        except MalformedRecord as exc:
            self.malformed_reasons[exc.reason] += 1
            return
        self.ingest_record(record)

    def ingest_record(self, record: LogRecord) -> None:
        """Merge a validated record unless it is beyond the lateness horizon."""
        if self.watermark is not None and record.ts < self.watermark - self.lateness_s:
            self.late += 1
            return
        if self.watermark is None or record.ts > self.watermark:
            self.watermark = record.ts
        key = (record.service, record.route)
        aggregator = self._groups.get(key)
        if aggregator is None:
            aggregator = self._groups[key] = WindowAggregator(self.slo_target, self.windows)
        aggregator.add(Sample(record.ts, record.latency_ms, record.is_error))
        aggregator.evict(self.watermark)
        self.accepted += 1

    def ingest(self, lines: Iterable[str]) -> None:
        """Ingest lines one at a time, e.g. straight from an open file."""
        for line in lines:
            self.ingest_line(line)

    def report(self) -> AnalysisReport:
        """Summarize all groups over the windows ending at the watermark."""
        groups = []
        alerts = []
        if self.watermark is not None:
            for service, route in sorted(self._groups):
                stats = tuple(self._groups[service, route].stats(self.watermark))
                groups.append(GroupReport(service, route, stats))
                alerts.extend(evaluate_alerts(service, route, stats, self.policies))
        alerts.sort(
            key=lambda alert: (SEVERITIES.index(alert.severity), alert.service, alert.route)
        )
        return AnalysisReport(
            slo_target=self.slo_target,
            watermark=self.watermark,
            accepted=self.accepted,
            malformed=self.malformed,
            late=self.late,
            malformed_reasons=dict(sorted(self.malformed_reasons.items())),
            groups=tuple(groups),
            alerts=tuple(alerts),
        )


def analyze_jsonl(lines: Iterable[str], **options: Any) -> AnalysisReport:
    """Ingest ``lines`` with a fresh :class:`LogAnalyzer` and return its report."""
    analyzer = LogAnalyzer(**options)
    analyzer.ingest(lines)
    return analyzer.report()


def render_json(report: AnalysisReport) -> str:
    """Render ``report`` as stable, sorted JSON."""
    return json.dumps(asdict(report), indent=2, sort_keys=True) + "\n"


def _fmt_ms(value: float | None) -> str:
    return "-" if value is None else f"{value:g}"


def render_markdown(report: AnalysisReport) -> str:
    """Render ``report`` as a Markdown incident digest."""
    watermark = "-" if report.watermark is None else f"{report.watermark:g}"
    lines = [
        "# SLO incident digest",
        "",
        f"- SLO target: {report.slo_target:.4%}",
        f"- Watermark: {watermark}",
        f"- Records: {report.accepted} accepted, {report.malformed} malformed, "
        f"{report.late} late",
    ]
    for reason, count in report.malformed_reasons.items():
        lines.append(f"  - {reason}: {count}")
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
    lines += ["", "## Services"]
    for group in report.groups:
        lines += [
            "",
            f"### {group.service} {group.route}",
            "",
            "| Window | Requests | Errors | Error rate | Burn rate | p50 ms | p95 ms | p99 ms |",
            "| --- | --- | --- | --- | --- | --- | --- | --- |",
        ]
        for stats in group.windows:
            lines.append(
                f"| {stats.window} | {stats.requests} | {stats.errors} "
                f"| {stats.error_rate:.2%} | {stats.burn_rate:.2f} "
                f"| {_fmt_ms(stats.p50_ms)} | {_fmt_ms(stats.p95_ms)} "
                f"| {_fmt_ms(stats.p99_ms)} |"
            )
    return "\n".join(lines) + "\n"
