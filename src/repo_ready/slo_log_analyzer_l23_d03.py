"""Streaming JSONL service log analyzer with multi-window burn-rate SLO alerts.

Pure standard library.  :class:`LogAnalyzer` consumes JSONL lines one at a
time (:meth:`LogAnalyzer.ingest_line`, :meth:`LogAnalyzer.ingest_lines` or
:meth:`LogAnalyzer.ingest_file`) and never holds more than the events of the
largest window plus the lateness horizon.  Each record is a JSON object with:

- ``ts``: seconds since the epoch (int or float) or an ISO 8601 string; a
  string without an offset is read as UTC;
- ``service`` and ``route``: non-empty strings that group the metrics;
- ``latency_ms``: a finite, non-negative number;
- ``status``: an HTTP status integer (``>= 500`` is an error), and/or
  ``error``: a boolean that, when present, overrides the status.

Lines that are blank are skipped.  Every other line that is not valid JSON,
not an object or missing a valid field is counted under a reason in
:attr:`LogAnalyzer.malformed` and never raises.

The watermark is the largest timestamp accepted so far.  Events older than
``watermark - lateness_seconds`` are counted as ``late`` and dropped; events
within the horizon are accepted in any order and give the same results as
in-order delivery.

:meth:`LogAnalyzer.evaluate` applies the multi-window burn-rate policy from
:data:`DEFAULT_POLICIES`: a ``page`` fires when both the 1h and 5m burn rates
reach 14.4 (2% of a 30-day budget in one hour), a ``ticket`` when both the 6h
and 1h burn rates reach 6 (5% of the budget in six hours).  A group gets at
most one alert, the most severe.  :meth:`LogAnalyzer.digest` returns a plain
dict, and :func:`render_json` / :func:`render_markdown` serialise it
deterministically: groups and alerts are sorted, and identical input always
yields byte-identical output.
"""

from __future__ import annotations

import json
import math
from collections.abc import Iterable, Mapping
from dataclasses import asdict, dataclass
from datetime import datetime, timezone
from os import PathLike
from typing import Any

from repo_ready.slo_windows_l23_d03 import WINDOWS, SlidingWindow, WindowStats

__all__ = [
    "DEFAULT_POLICIES",
    "MALFORMED_REASONS",
    "SEVERITIES",
    "Alert",
    "AlertPolicy",
    "LogAnalyzer",
    "parse_record",
    "render_json",
    "render_markdown",
]

#: Severities, most severe first.
SEVERITIES: tuple[str, ...] = ("page", "ticket")

#: Reasons a line is counted as malformed, in report order.
MALFORMED_REASONS: tuple[str, ...] = (
    "invalid_json",
    "not_object",
    "invalid_timestamp",
    "invalid_service",
    "invalid_route",
    "invalid_latency",
    "invalid_status",
)


@dataclass(frozen=True)
class AlertPolicy:
    """Fire ``severity`` when both windows burn at or above ``threshold``."""

    severity: str
    long_window: str
    short_window: str
    threshold: float

    def __post_init__(self) -> None:
        if self.severity not in SEVERITIES:
            raise ValueError(f"unknown severity: {self.severity!r}")
        for window in (self.long_window, self.short_window):
            if window not in WINDOWS:
                raise ValueError(f"unknown window: {window!r}")
        if not math.isfinite(self.threshold) or self.threshold <= 0:
            raise ValueError("threshold must be positive")


DEFAULT_POLICIES: tuple[AlertPolicy, ...] = (
    AlertPolicy("page", "1h", "5m", 14.4),
    AlertPolicy("ticket", "6h", "1h", 6.0),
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

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


class MalformedRecord(ValueError):
    def __init__(self, reason: str) -> None:
        super().__init__(reason)
        self.reason = reason


def _parse_timestamp(value: Any) -> float:
    if isinstance(value, bool):
        raise MalformedRecord("invalid_timestamp")
    if isinstance(value, (int, float)):
        ts = float(value)
    elif isinstance(value, str):
        text = value.strip()
        if text.endswith(("Z", "z")):
            text = text[:-1] + "+00:00"
        try:
            parsed = datetime.fromisoformat(text)
        except ValueError:
            raise MalformedRecord("invalid_timestamp") from None
        if parsed.tzinfo is None:
            parsed = parsed.replace(tzinfo=timezone.utc)
        ts = parsed.timestamp()
    else:
        raise MalformedRecord("invalid_timestamp")
    if not math.isfinite(ts):
        raise MalformedRecord("invalid_timestamp")
    return ts


def parse_record(line: str) -> tuple[float, str, str, float, bool]:
    """Parse one JSONL line into ``(ts, service, route, latency_ms, is_error)``.

    Raises :class:`MalformedRecord` (a :class:`ValueError`) with a ``reason``
    from :data:`MALFORMED_REASONS`.
    """
    try:
        record = json.loads(line)
    except (ValueError, RecursionError):
        raise MalformedRecord("invalid_json") from None
    if not isinstance(record, dict):
        raise MalformedRecord("not_object")
    ts = _parse_timestamp(record.get("ts"))
    service = record.get("service")
    if not isinstance(service, str) or not service.strip():
        raise MalformedRecord("invalid_service")
    route = record.get("route")
    if not isinstance(route, str) or not route.strip():
        raise MalformedRecord("invalid_route")
    latency = record.get("latency_ms")
    if (
        isinstance(latency, bool)
        or not isinstance(latency, (int, float))
        or not math.isfinite(latency)
        or latency < 0
    ):
        raise MalformedRecord("invalid_latency")
    status = record.get("status")
    error = record.get("error")
    if error is not None and not isinstance(error, bool):
        raise MalformedRecord("invalid_status")
    if status is not None and (
        isinstance(status, bool) or not isinstance(status, int) or not 100 <= status <= 599
    ):
        raise MalformedRecord("invalid_status")
    if error is None and status is None:
        raise MalformedRecord("invalid_status")
    is_error = error if error is not None else status >= 500
    return ts, service, route, float(latency), is_error


class LogAnalyzer:
    """Streaming per-(service, route) SLO analyzer."""

    def __init__(
        self,
        slo_target: float = 0.999,
        lateness_seconds: float = 60.0,
        policies: Iterable[AlertPolicy] = DEFAULT_POLICIES,
    ) -> None:
        if isinstance(slo_target, bool) or not isinstance(slo_target, (int, float)):
            raise TypeError("slo_target must be a number")
        if not math.isfinite(slo_target) or not 0.0 < slo_target < 1.0:
            raise ValueError("slo_target must be strictly between 0 and 1")
        if isinstance(lateness_seconds, bool) or not isinstance(lateness_seconds, (int, float)):
            raise TypeError("lateness_seconds must be a number")
        if not math.isfinite(lateness_seconds) or lateness_seconds < 0:
            raise ValueError("lateness_seconds must be non-negative")
        self.slo_target = float(slo_target)
        self.lateness_seconds = float(lateness_seconds)
        self.policies: tuple[AlertPolicy, ...] = tuple(policies)
        self.watermark: float | None = None
        self.accepted = 0
        self.late = 0
        self.lines = 0
        self.malformed: dict[str, int] = {}
        self._groups: dict[tuple[str, str], dict[str, SlidingWindow]] = {}

    @property
    def malformed_total(self) -> int:
        return sum(self.malformed.values())

    def ingest_line(self, line: str | bytes) -> bool:
        """Ingest one line; return ``True`` when it was accepted."""
        if isinstance(line, bytes):
            try:
                line = line.decode("utf-8")
            except UnicodeDecodeError:
                self.lines += 1
                self._count_malformed("invalid_json")
                return False
        if not line.strip():
            return False
        self.lines += 1
        try:
            ts, service, route, latency, is_error = parse_record(line)
        except MalformedRecord as exc:
            self._count_malformed(exc.reason)
            return False
        if self.watermark is not None and ts < self.watermark - self.lateness_seconds:
            self.late += 1
            return False
        windows = self._groups.get((service, route))
        if windows is None:
            windows = {name: SlidingWindow(name, size) for name, size in WINDOWS.items()}
            self._groups[(service, route)] = windows
        for window in windows.values():
            window.add(ts, latency, is_error)
        self.accepted += 1
        if self.watermark is None or ts > self.watermark:
            self.watermark = ts
            self._evict()
        return True

    def ingest_lines(self, lines: Iterable[str | bytes]) -> int:
        """Ingest every line; return how many were accepted."""
        return sum(1 for line in lines if self.ingest_line(line))

    def ingest_file(self, path: str | PathLike[str]) -> int:
        with open(path, "rb") as handle:
            return self.ingest_lines(handle)

    def _count_malformed(self, reason: str) -> None:
        self.malformed[reason] = self.malformed.get(reason, 0) + 1

    def _evict(self) -> None:
        # Keep everything a window ending at the oldest acceptable time can see.
        horizon = self.watermark - self.lateness_seconds
        for windows in self._groups.values():
            for window in windows.values():
                window.evict(horizon)

    def _now(self, now: float | None) -> float:
        if now is not None:
            return float(now)
        return self.watermark if self.watermark is not None else 0.0

    def groups(self) -> list[tuple[str, str]]:
        return sorted(self._groups)

    def window_stats(
        self, service: str, route: str, now: float | None = None
    ) -> dict[str, WindowStats]:
        """Return stats per window for a group; an unknown group has zero traffic."""
        at = self._now(now)
        windows = self._groups.get((service, route))
        if windows is None:
            windows = {name: SlidingWindow(name, size) for name, size in WINDOWS.items()}
        return {name: windows[name].stats(at, self.slo_target) for name in WINDOWS}

    def evaluate(self, now: float | None = None) -> list[Alert]:
        """Return at most one alert per group, most severe first, then by group."""
        alerts: list[Alert] = []
        for service, route in self.groups():
            stats = self.window_stats(service, route, now)
            fired: Alert | None = None
            for policy in sorted(self.policies, key=lambda p: SEVERITIES.index(p.severity)):
                long_rate = stats[policy.long_window].burn_rate
                short_rate = stats[policy.short_window].burn_rate
                if long_rate >= policy.threshold and short_rate >= policy.threshold:
                    fired = Alert(
                        service=service,
                        route=route,
                        severity=policy.severity,
                        long_window=policy.long_window,
                        short_window=policy.short_window,
                        threshold=policy.threshold,
                        long_burn_rate=long_rate,
                        short_burn_rate=short_rate,
                    )
                    break
            if fired is not None:
                alerts.append(fired)
        alerts.sort(key=lambda a: (SEVERITIES.index(a.severity), a.service, a.route))
        return alerts

    def digest(self, now: float | None = None) -> dict[str, Any]:
        """Return the incident digest as a JSON-ready dict."""
        at = self._now(now)
        groups = []
        for service, route in self.groups():
            stats = self.window_stats(service, route, at)
            groups.append(
                {
                    "service": service,
                    "route": route,
                    "windows": {name: stats[name].to_dict() for name in WINDOWS},
                }
            )
        return {
            "evaluated_at": at,
            "slo_target": self.slo_target,
            "lateness_seconds": self.lateness_seconds,
            "ingest": {
                "lines": self.lines,
                "accepted": self.accepted,
                "late": self.late,
                "malformed": self.malformed_total,
                "malformed_by_reason": {
                    reason: self.malformed[reason]
                    for reason in MALFORMED_REASONS
                    if reason in self.malformed
                },
            },
            "alerts": [alert.to_dict() for alert in self.evaluate(at)],
            "groups": groups,
        }


def render_json(digest: Mapping[str, Any]) -> str:
    """Serialise a digest as stable, sorted, indented JSON with a trailing newline."""
    return json.dumps(digest, sort_keys=True, indent=2, allow_nan=False) + "\n"


def _fmt(value: float | None) -> str:
    if value is None:
        return "-"
    return f"{value:.2f}"


def _iso(ts: float) -> str:
    try:
        return datetime.fromtimestamp(ts, tz=timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")
    except (OverflowError, OSError, ValueError):
        return f"{ts:g}"


def render_markdown(digest: Mapping[str, Any]) -> str:
    """Render a digest as a deterministic Markdown incident report."""
    ingest = digest["ingest"]
    lines = [
        "# SLO incident digest",
        "",
        f"- Evaluated at: {_iso(digest['evaluated_at'])}",
        f"- SLO target: {digest['slo_target'] * 100:.3f}%",
        f"- Lines: {ingest['lines']} (accepted {ingest['accepted']}, "
        f"late {ingest['late']}, malformed {ingest['malformed']})",
    ]
    for reason, count in ingest["malformed_by_reason"].items():
        lines.append(f"  - {reason}: {count}")
    lines += ["", "## Alerts", ""]
    if digest["alerts"]:
        lines.append("| Severity | Service | Route | Windows | Burn rates | Threshold |")
        lines.append("| --- | --- | --- | --- | --- | --- |")
        for alert in digest["alerts"]:
            lines.append(
                f"| {alert['severity'].upper()} | {alert['service']} | {alert['route']} "
                f"| {alert['long_window']}/{alert['short_window']} "
                f"| {_fmt(alert['long_burn_rate'])}/{_fmt(alert['short_burn_rate'])} "
                f"| {_fmt(alert['threshold'])} |"
            )
    else:
        lines.append("No alerts.")
    lines += ["", "## Groups", ""]
    if not digest["groups"]:
        lines.append("No traffic.")
    for group in digest["groups"]:
        lines.append(f"### {group['service']} {group['route']}")
        lines.append("")
        lines.append("| Window | Requests | Errors | Error rate | Burn rate | p50 | p95 | p99 |")
        lines.append("| --- | --- | --- | --- | --- | --- | --- | --- |")
        for name, stats in group["windows"].items():
            lines.append(
                f"| {name} | {stats['total']} | {stats['errors']} "
                f"| {stats['error_rate'] * 100:.2f}% | {_fmt(stats['burn_rate'])} "
                f"| {_fmt(stats['p50'])} | {_fmt(stats['p95'])} | {_fmt(stats['p99'])} |"
            )
        lines.append("")
    return "\n".join(lines).rstrip("\n") + "\n"
