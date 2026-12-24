"""Streaming JSONL service log analyzer with multi-window burn-rate SLO alerts.

Each log line is a JSON object describing one request::

    {"ts": 1700000000.5, "service": "api", "route": "/users",
     "latency_ms": 12.5, "status": 200}

``ts`` is either epoch seconds or an ISO-8601 string (naive values are read as
UTC); a ``status`` of 500 or above counts as an error.  Lines are consumed one
at a time and grouped per ``(service, route)``.  Malformed lines are counted
by reason instead of raised.  Events older than the global watermark (the
latest timestamp seen) minus ``lateness_s`` are dropped and counted; later
out-of-order events are placed at their true timestamp.

:meth:`SloLogAnalyzer.digest` evaluates every group over the 5m/1h/6h windows
and fires the most severe :class:`AlertRule` whose long *and* short windows
both burn at or above its threshold.  :func:`render_json` and
:func:`render_markdown` produce byte-stable incident digests.
"""

from __future__ import annotations

import json
import math
from collections import Counter
from collections.abc import Iterable, Mapping
from dataclasses import asdict, dataclass
from datetime import datetime, timezone
from typing import Any

from repo_ready.slo_windows_l23_b03 import WINDOWS, SlidingWindowAggregator, WindowStats

DEFAULT_SLO_TARGET = 0.999
DEFAULT_LATENESS_S = 60.0


@dataclass(frozen=True)
class AlertRule:
    """Fire ``severity`` when both windows burn at least ``threshold``."""

    severity: str
    long_window: str
    short_window: str
    threshold: float


# Ordered from most to least severe; the first matching rule wins per group.
DEFAULT_RULES: tuple[AlertRule, ...] = (
    AlertRule("page", "1h", "5m", 14.4),
    AlertRule("ticket", "6h", "1h", 6.0),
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
    threshold: float


@dataclass(frozen=True)
class GroupSummary:
    service: str
    route: str
    windows: tuple[WindowStats, ...]


@dataclass(frozen=True)
class Digest:
    """Incident digest; ``groups`` and ``alerts`` are sorted deterministically."""

    evaluated_at: float | None
    slo_target: float
    lines: int
    accepted: int
    late_dropped: int
    malformed: dict[str, int]
    groups: tuple[GroupSummary, ...]
    alerts: tuple[Alert, ...]


class SloLogAnalyzer:
    """Consume JSONL request logs and evaluate SLO burn-rate alerts."""

    def __init__(
        self,
        *,
        slo_target: float = DEFAULT_SLO_TARGET,
        lateness_s: float = DEFAULT_LATENESS_S,
        rules: Iterable[AlertRule] = DEFAULT_RULES,
    ) -> None:
        if not 0 < slo_target < 1:
            raise ValueError("slo_target must be in (0, 1)")
        if not lateness_s >= 0:
            raise ValueError("lateness_s must be non-negative")
        self.slo_target = slo_target
        self.lateness_s = lateness_s
        self.rules = tuple(rules)
        for rule in self.rules:
            if rule.long_window not in WINDOWS or rule.short_window not in WINDOWS:
                raise ValueError("alert rule references an unknown window")
        self.watermark: float | None = None
        self.lines = 0
        self.accepted = 0
        self.late_dropped = 0
        self.malformed: Counter[str] = Counter()
        self._groups: dict[tuple[str, str], SlidingWindowAggregator] = {}
        self._max_window_s = max(WINDOWS.values())

    def ingest(self, lines: Iterable[str]) -> None:
        """Consume ``lines`` lazily, e.g. an open file object."""
        for line in lines:
            self.ingest_line(line)

    def ingest_line(self, line: str) -> None:
        """Consume one JSONL line; blank lines are ignored."""
        if not line.strip():
            return
        self.lines += 1
        try:
            record = json.loads(line)
        except ValueError:
            self.malformed["invalid_json"] += 1
            return
        if not isinstance(record, dict):
            self.malformed["not_object"] += 1
            return
        parsed = _parse_record(record)
        if parsed is None:
            self.malformed["invalid_fields"] += 1
            return
        timestamp, service, route, latency_ms, is_error = parsed
        if self.watermark is not None and timestamp < self.watermark - self.lateness_s:
            self.late_dropped += 1
            return
        if self.watermark is None or timestamp > self.watermark:
            self.watermark = timestamp
        aggregator = self._groups.setdefault((service, route), SlidingWindowAggregator())
        aggregator.add(timestamp, latency_ms, is_error)
        aggregator.evict_before(self.watermark - self._max_window_s)
        self.accepted += 1

    def digest(self, now: float | None = None) -> Digest:
        """Evaluate all groups at ``now`` (defaults to the watermark)."""
        evaluated_at = self.watermark if now is None else now
        groups: list[GroupSummary] = []
        alerts: list[Alert] = []
        # Groups only exist once an event set the watermark, so evaluated_at is
        # never None inside this loop.
        for service, route in sorted(self._groups):
            aggregator = self._groups[(service, route)]
            stats = {
                name: aggregator.stats(name, seconds, evaluated_at, self.slo_target)
                for name, seconds in WINDOWS.items()
            }
            groups.append(GroupSummary(service, route, tuple(stats.values())))
            alert = self._evaluate_rules(service, route, stats)
            if alert is not None:
                alerts.append(alert)
        severity_rank = {rule.severity: index for index, rule in enumerate(self.rules)}
        alerts.sort(key=lambda a: (severity_rank[a.severity], a.service, a.route))
        return Digest(
            evaluated_at=evaluated_at,
            slo_target=self.slo_target,
            lines=self.lines,
            accepted=self.accepted,
            late_dropped=self.late_dropped,
            malformed=dict(sorted(self.malformed.items())),
            groups=tuple(groups),
            alerts=tuple(alerts),
        )

    def _evaluate_rules(
        self, service: str, route: str, stats: Mapping[str, WindowStats]
    ) -> Alert | None:
        for rule in self.rules:
            long_burn = stats[rule.long_window].burn_rate
            short_burn = stats[rule.short_window].burn_rate
            if long_burn >= rule.threshold and short_burn >= rule.threshold:
                return Alert(
                    severity=rule.severity,
                    service=service,
                    route=route,
                    long_window=rule.long_window,
                    short_window=rule.short_window,
                    long_burn_rate=long_burn,
                    short_burn_rate=short_burn,
                    threshold=rule.threshold,
                )
        return None


def _parse_record(
    record: Mapping[str, Any],
) -> tuple[float, str, str, float, bool] | None:
    timestamp = _parse_timestamp(record.get("ts"))
    service = record.get("service")
    route = record.get("route")
    latency_ms = record.get("latency_ms")
    status = record.get("status")
    if timestamp is None:
        return None
    if not (isinstance(service, str) and service and isinstance(route, str) and route):
        return None
    if not _is_number(latency_ms) or not math.isfinite(latency_ms) or latency_ms < 0:
        return None
    if not isinstance(status, int) or isinstance(status, bool) or not 100 <= status <= 599:
        return None
    return timestamp, service, route, float(latency_ms), status >= 500


def _parse_timestamp(value: Any) -> float | None:
    if _is_number(value):
        return float(value) if math.isfinite(value) else None
    if isinstance(value, str):
        try:
            parsed = datetime.fromisoformat(value)
        except ValueError:
            return None
        if parsed.tzinfo is None:
            parsed = parsed.replace(tzinfo=timezone.utc)
        return parsed.timestamp()
    return None


def _is_number(value: Any) -> bool:
    return isinstance(value, (int, float)) and not isinstance(value, bool)


def render_json(digest: Digest) -> str:
    """Serialise ``digest`` as stable, sorted-key JSON."""
    return json.dumps(asdict(digest), indent=2, sort_keys=True) + "\n"


def _fmt(value: float | None) -> str:
    return "-" if value is None else f"{value:.2f}"


def render_markdown(digest: Digest) -> str:
    """Render ``digest`` as a deterministic Markdown incident report."""
    lines = [
        "# SLO Incident Digest",
        "",
        f"- Evaluated at: {_fmt(digest.evaluated_at)}",
        f"- SLO target: {digest.slo_target}",
        f"- Lines: {digest.lines} (accepted {digest.accepted}, "
        f"late dropped {digest.late_dropped}, malformed {sum(digest.malformed.values())})",
    ]
    for reason, count in digest.malformed.items():
        lines.append(f"  - {reason}: {count}")
    lines += ["", "## Alerts", ""]
    if digest.alerts:
        lines += [
            "| Severity | Service | Route | Windows | Burn rates | Threshold |",
            "| --- | --- | --- | --- | --- | --- |",
        ]
        for alert in digest.alerts:
            lines.append(
                f"| {alert.severity.upper()} | {alert.service} | {alert.route} "
                f"| {alert.long_window}/{alert.short_window} "
                f"| {_fmt(alert.long_burn_rate)}/{_fmt(alert.short_burn_rate)} "
                f"| {_fmt(alert.threshold)} |"
            )
    else:
        lines.append("No alerts firing.")
    lines += ["", "## Services", ""]
    if digest.groups:
        lines += [
            "| Service | Route | Window | Requests | Errors | Burn rate "
            "| p50 ms | p95 ms | p99 ms |",
            "| --- | --- | --- | --- | --- | --- | --- | --- | --- |",
        ]
        for group in digest.groups:
            for stats in group.windows:
                lines.append(
                    f"| {group.service} | {group.route} | {stats.window} "
                    f"| {stats.requests} | {stats.errors} | {_fmt(stats.burn_rate)} "
                    f"| {_fmt(stats.p50_ms)} | {_fmt(stats.p95_ms)} | {_fmt(stats.p99_ms)} |"
                )
    else:
        lines.append("No traffic recorded.")
    return "\n".join(lines) + "\n"
