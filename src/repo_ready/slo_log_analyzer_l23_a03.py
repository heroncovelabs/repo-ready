"""Streaming JSONL service log analyzer with multi-window burn-rate SLO alerts.

Pure standard library.  :class:`SloLogAnalyzer` consumes JSONL lines one at a
time, so arbitrarily large logs are processed without loading them whole.
Each line must be a JSON object with:

- ``timestamp``: epoch seconds (number) or an ISO 8601 string (naive values
  are treated as UTC);
- ``service`` and ``route``: non-empty strings used to group metrics;
- ``latency_ms``: a finite, non-negative number;
- ``status``: an integer HTTP status in 100-599; 5xx counts as an error.

Lines that are not valid JSON, not objects, or miss or carry invalid fields
are counted per reason in :data:`MALFORMED_REASONS` and otherwise ignored;
blank lines are skipped.  Events may arrive out of order: an event is
accepted while its timestamp is no more than ``lateness_s`` behind the
newest timestamp seen so far (the watermark) and counted as late otherwise.

:meth:`SloLogAnalyzer.evaluate_alerts` applies the multi-window burn-rate
rules in :data:`DEFAULT_ALERT_RULES` at the watermark: a rule fires when the
burn rate over both its long and short window reaches its threshold, and each
service route reports only its most severe firing rule.
:func:`render_json` and :func:`render_markdown` turn :meth:`SloLogAnalyzer.digest`
into deterministic incident digests.
"""

from __future__ import annotations

import json
import math
from collections.abc import Iterable, Mapping
from dataclasses import asdict, dataclass
from datetime import datetime, timezone
from typing import Any

from repo_ready.slo_windows_l23_a03 import (
    DEFAULT_WINDOWS,
    Event,
    SlidingWindowAggregator,
    WindowStats,
)

__all__ = [
    "DEFAULT_ALERT_RULES",
    "INVALID_FIELD",
    "INVALID_JSON",
    "MALFORMED_REASONS",
    "MISSING_FIELD",
    "NOT_OBJECT",
    "PAGE",
    "TICKET",
    "Alert",
    "AlertRule",
    "SloLogAnalyzer",
    "render_json",
    "render_markdown",
]

#: Malformed-record reasons, in report order.
INVALID_JSON = "invalid_json"
NOT_OBJECT = "not_object"
MISSING_FIELD = "missing_field"
INVALID_FIELD = "invalid_field"
MALFORMED_REASONS: tuple[str, ...] = (INVALID_JSON, NOT_OBJECT, MISSING_FIELD, INVALID_FIELD)

#: Alert severities, most severe first.
PAGE = "page"
TICKET = "ticket"

_REQUIRED_FIELDS: tuple[str, ...] = ("timestamp", "service", "route", "latency_ms", "status")
_DIGITS = 6


class _MalformedRecord(Exception):
    def __init__(self, reason: str) -> None:
        super().__init__(reason)
        self.reason = reason


@dataclass(frozen=True)
class AlertRule:
    """Fire ``severity`` when both windows burn at least ``threshold`` times budget."""

    severity: str
    long_window: str
    short_window: str
    threshold: float


#: Multi-window burn-rate rules, most severe first.
DEFAULT_ALERT_RULES: tuple[AlertRule, ...] = (
    AlertRule(PAGE, long_window="1h", short_window="5m", threshold=14.4),
    AlertRule(TICKET, long_window="6h", short_window="1h", threshold=6.0),
)


@dataclass(frozen=True)
class Alert:
    """A firing alert for one service route."""

    service: str
    route: str
    severity: str
    long_window: str
    short_window: str
    long_burn_rate: float
    short_burn_rate: float
    threshold: float


def _parse_timestamp(value: Any) -> float:
    if isinstance(value, bool):
        raise _MalformedRecord(INVALID_FIELD)
    if isinstance(value, (int, float)):
        try:
            # Rejects NaN, infinities and epochs datetime cannot represent.
            datetime.fromtimestamp(value, tz=timezone.utc)
        except (OverflowError, OSError, ValueError):
            raise _MalformedRecord(INVALID_FIELD) from None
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


def _parse_record(line: str) -> tuple[str, str, Event]:
    try:
        record = json.loads(line)
    except ValueError:
        raise _MalformedRecord(INVALID_JSON) from None
    if not isinstance(record, dict):
        raise _MalformedRecord(NOT_OBJECT)
    if any(field not in record for field in _REQUIRED_FIELDS):
        raise _MalformedRecord(MISSING_FIELD)
    service, route = record["service"], record["route"]
    latency, status = record["latency_ms"], record["status"]
    if not (isinstance(service, str) and service and isinstance(route, str) and route):
        raise _MalformedRecord(INVALID_FIELD)
    if isinstance(latency, bool) or not isinstance(latency, (int, float)):
        raise _MalformedRecord(INVALID_FIELD)
    if not math.isfinite(latency) or latency < 0:
        raise _MalformedRecord(INVALID_FIELD)
    if isinstance(status, bool) or not isinstance(status, int) or not 100 <= status <= 599:
        raise _MalformedRecord(INVALID_FIELD)
    timestamp = _parse_timestamp(record["timestamp"])
    return service, route, Event(timestamp, float(latency), status >= 500)


class SloLogAnalyzer:
    """Incrementally ingest JSONL log lines and evaluate SLO burn-rate alerts."""

    def __init__(
        self,
        slo_target: float = 0.999,
        lateness_s: float = 60.0,
        windows: Mapping[str, int] = DEFAULT_WINDOWS,
        alert_rules: Iterable[AlertRule] = DEFAULT_ALERT_RULES,
    ) -> None:
        if lateness_s < 0:
            raise ValueError(f"lateness_s must be non-negative, got {lateness_s!r}")
        self.slo_target = slo_target
        self.lateness_s = lateness_s
        self.windows = dict(windows)
        self.alert_rules = tuple(alert_rules)
        for rule in self.alert_rules:
            missing = {rule.long_window, rule.short_window} - self.windows.keys()
            if missing:
                raise ValueError(f"alert rule {rule.severity!r} uses unknown windows {sorted(missing)}")
        # Validates slo_target and windows up front rather than on first event.
        SlidingWindowAggregator(slo_target, self.windows)
        self.watermark: float | None = None
        self.lines = 0
        self.accepted = 0
        self.late = 0
        self.malformed: dict[str, int] = dict.fromkeys(MALFORMED_REASONS, 0)
        self._groups: dict[tuple[str, str], SlidingWindowAggregator] = {}

    def ingest_line(self, line: str) -> None:
        """Process one JSONL line; never raises for bad input."""
        if not line.strip():
            return
        self.lines += 1
        try:
            service, route, event = _parse_record(line)
        except _MalformedRecord as exc:
            self.malformed[exc.reason] += 1
            return
        if self.watermark is not None and event.timestamp < self.watermark - self.lateness_s:
            self.late += 1
            return
        if self.watermark is None or event.timestamp > self.watermark:
            self.watermark = event.timestamp
        group = self._groups.get((service, route))
        if group is None:
            group = self._groups[(service, route)] = SlidingWindowAggregator(self.slo_target, self.windows)
        group.add(event)
        group.prune(self.watermark)
        self.accepted += 1

    def ingest(self, lines: Iterable[str]) -> None:
        """Process every line of ``lines``, e.g. an open file object."""
        for line in lines:
            self.ingest_line(line)

    def window_stats(self) -> dict[tuple[str, str], dict[str, WindowStats]]:
        """Return per-window stats at the watermark for each service route, sorted."""
        if self.watermark is None:
            return {}
        return {key: self._groups[key].all_stats(self.watermark) for key in sorted(self._groups)}

    def evaluate_alerts(self) -> list[Alert]:
        """Return the most severe firing alert per service route, sorted by route."""
        alerts = []
        for (service, route), stats in self.window_stats().items():
            for rule in self.alert_rules:
                long_burn = stats[rule.long_window].burn_rate
                short_burn = stats[rule.short_window].burn_rate
                if long_burn >= rule.threshold and short_burn >= rule.threshold:
                    alerts.append(
                        Alert(
                            service=service,
                            route=route,
                            severity=rule.severity,
                            long_window=rule.long_window,
                            short_window=rule.short_window,
                            long_burn_rate=round(long_burn, _DIGITS),
                            short_burn_rate=round(short_burn, _DIGITS),
                            threshold=rule.threshold,
                        )
                    )
                    break
        return alerts

    def digest(self) -> dict[str, Any]:
        """Return a JSON-ready incident digest of counters, window stats and alerts."""
        generated_at = None
        if self.watermark is not None:
            generated_at = datetime.fromtimestamp(self.watermark, tz=timezone.utc).isoformat()
        groups = []
        for (service, route), stats in self.window_stats().items():
            windows = {}
            for label, window in stats.items():
                windows[label] = {
                    "requests": window.requests,
                    "errors": window.errors,
                    "error_rate": round(window.error_rate, _DIGITS),
                    "burn_rate": round(window.burn_rate, _DIGITS),
                    "p50_ms": window.p50_ms,
                    "p95_ms": window.p95_ms,
                    "p99_ms": window.p99_ms,
                }
            groups.append({"service": service, "route": route, "windows": windows})
        return {
            "generated_at": generated_at,
            "slo_target": self.slo_target,
            "lateness_s": self.lateness_s,
            "counts": {
                "lines": self.lines,
                "accepted": self.accepted,
                "late": self.late,
                "malformed": dict(self.malformed),
            },
            "alerts": [asdict(alert) for alert in self.evaluate_alerts()],
            "groups": groups,
        }


def render_json(digest: Mapping[str, Any]) -> str:
    """Render ``digest`` as stable, key-sorted JSON."""
    return json.dumps(digest, indent=2, sort_keys=True) + "\n"


def _fmt(value: float | None) -> str:
    return "-" if value is None else f"{value:g}"


def render_markdown(digest: Mapping[str, Any]) -> str:
    """Render ``digest`` as a Markdown incident report."""
    counts = digest["counts"]
    malformed_total = sum(counts["malformed"].values())
    lines = [
        "# SLO Incident Digest",
        "",
        f"- Generated at: {digest['generated_at'] or 'n/a (no events)'}",
        f"- SLO target: {digest['slo_target']:g}",
        f"- Lines: {counts['lines']} (accepted {counts['accepted']}, "
        f"late {counts['late']}, malformed {malformed_total})",
        "",
        "## Alerts",
        "",
    ]
    if digest["alerts"]:
        lines += [
            "| Severity | Service | Route | Long window | Long burn | Short window | Short burn | Threshold |",
            "| --- | --- | --- | --- | --- | --- | --- | --- |",
        ]
        for alert in digest["alerts"]:
            lines.append(
                f"| {alert['severity'].upper()} | {alert['service']} | {alert['route']} "
                f"| {alert['long_window']} | {_fmt(alert['long_burn_rate'])} "
                f"| {alert['short_window']} | {_fmt(alert['short_burn_rate'])} "
                f"| {_fmt(alert['threshold'])} |"
            )
    else:
        lines.append("No alerts firing.")
    if malformed_total:
        lines += ["", "## Malformed records", "", "| Reason | Count |", "| --- | --- |"]
        for reason, count in counts["malformed"].items():
            if count:
                lines.append(f"| {reason} | {count} |")
    lines += ["", "## Service routes", ""]
    if digest["groups"]:
        lines += [
            "| Service | Route | Window | Requests | Errors | Error rate | Burn rate | p50 ms | p95 ms | p99 ms |",
            "| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |",
        ]
        for group in digest["groups"]:
            for label, window in group["windows"].items():
                lines.append(
                    f"| {group['service']} | {group['route']} | {label} "
                    f"| {window['requests']} | {window['errors']} "
                    f"| {_fmt(window['error_rate'])} | {_fmt(window['burn_rate'])} "
                    f"| {_fmt(window['p50_ms'])} | {_fmt(window['p95_ms'])} | {_fmt(window['p99_ms'])} |"
                )
    else:
        lines.append("No traffic recorded.")
    return "\n".join(lines) + "\n"
