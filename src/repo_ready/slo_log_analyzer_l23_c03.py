"""Streaming JSONL service log analyzer with multi-window burn-rate alerts.

Pure standard library.  A :class:`LogAnalyzer` consumes JSONL lines one at a
time (so arbitrarily large logs stream through bounded memory) and keeps one
:class:`~repo_ready.slo_windows_l23_c03.SlidingWindowAggregator` per
``(service, route)`` pair.  Each record is a JSON object with:

- ``ts``: epoch seconds (number) or an ISO-8601 string (naive means UTC);
- ``service`` and ``route``: non-empty strings;
- ``latency_ms``: a finite non-negative number;
- ``status``: an integer HTTP status in ``100..599`` and/or ``error``: a
  boolean.  A record is an error when ``error`` is true, or, without
  ``error``, when ``status >= 500``.

Blank lines are skipped.  Anything else that cannot be parsed into a record
is counted per reason in :attr:`LogAnalyzer.malformed` and never raises.
Records older than the newest timestamp seen minus ``lateness_s`` are counted
in :attr:`LogAnalyzer.late` and dropped.

:meth:`LogAnalyzer.evaluate_alerts` applies the multi-window policies in
:data:`DEFAULT_POLICIES`: an alert fires only when both the long and the short
window burn faster than the policy threshold.  :func:`build_digest` turns the
state into a plain mapping which :func:`render_json` and
:func:`render_markdown` serialise deterministically.
"""

from __future__ import annotations

import json
import math
from collections.abc import Iterable
from dataclasses import dataclass
from datetime import datetime, timezone
from typing import Any

from repo_ready.slo_windows_l23_c03 import (
    DEFAULT_LATENESS_S,
    DEFAULT_SLO_TARGET,
    WINDOWS,
    SlidingWindowAggregator,
    WindowStats,
)

__all__ = [
    "DEFAULT_POLICIES",
    "MALFORMED_REASONS",
    "SEVERITIES",
    "Alert",
    "AlertPolicy",
    "LogAnalyzer",
    "LogRecord",
    "build_digest",
    "parse_record",
    "render_json",
    "render_markdown",
]

#: Severities, most urgent first.
SEVERITIES: tuple[str, ...] = ("page", "ticket")

#: Reasons a line is counted as malformed, in report order.
MALFORMED_REASONS: tuple[str, ...] = (
    "invalid_json",
    "not_object",
    "invalid_ts",
    "invalid_service",
    "invalid_route",
    "invalid_latency",
    "invalid_status",
)


class MalformedRecord(ValueError):
    """Raised by :func:`parse_record`; ``reason`` is one of :data:`MALFORMED_REASONS`."""

    def __init__(self, reason: str) -> None:
        super().__init__(reason)
        self.reason = reason


@dataclass(frozen=True)
class LogRecord:
    ts: float
    service: str
    route: str
    latency_ms: float
    is_error: bool


@dataclass(frozen=True)
class AlertPolicy:
    """Fire ``severity`` when both windows burn faster than ``threshold``."""

    severity: str
    long_window: str
    short_window: str
    threshold: float

    def __post_init__(self) -> None:
        if self.severity not in SEVERITIES:
            raise ValueError(f"unknown severity {self.severity!r}")
        for window in (self.long_window, self.short_window):
            if window not in WINDOWS:
                raise ValueError(f"unknown window {window!r}")
        if not math.isfinite(self.threshold) or self.threshold <= 0:
            raise ValueError("threshold must be a positive finite number")


#: Google SRE style multi-window, multi-burn-rate policies.
DEFAULT_POLICIES: tuple[AlertPolicy, ...] = (
    AlertPolicy("page", "1h", "5m", 14.4),
    AlertPolicy("ticket", "6h", "1h", 6.0),
)


@dataclass(frozen=True)
class Alert:
    severity: str
    service: str
    route: str
    long_window: str
    short_window: str
    threshold: float
    long_burn_rate: float
    short_burn_rate: float

    def to_dict(self) -> dict[str, Any]:
        return {
            "severity": self.severity,
            "service": self.service,
            "route": self.route,
            "long_window": self.long_window,
            "short_window": self.short_window,
            "threshold": self.threshold,
            "long_burn_rate": round(self.long_burn_rate, 6),
            "short_burn_rate": round(self.short_burn_rate, 6),
        }


def _is_number(value: Any) -> bool:
    return isinstance(value, (int, float)) and not isinstance(value, bool)


def _parse_ts(value: Any) -> float:
    if _is_number(value):
        ts = float(value)
    elif isinstance(value, str) and value.strip():
        text = value.strip()
        if text.endswith(("Z", "z")):
            text = text[:-1] + "+00:00"
        try:
            moment = datetime.fromisoformat(text)
        except ValueError:
            raise MalformedRecord("invalid_ts") from None
        if moment.tzinfo is None:
            moment = moment.replace(tzinfo=timezone.utc)
        ts = moment.timestamp()
    else:
        raise MalformedRecord("invalid_ts")
    if not math.isfinite(ts):
        raise MalformedRecord("invalid_ts")
    return ts


def parse_record(line: str) -> LogRecord:
    """Parse one JSONL line, raising :class:`MalformedRecord` on bad input."""
    try:
        data = json.loads(line)
    except (ValueError, RecursionError):
        raise MalformedRecord("invalid_json") from None
    if not isinstance(data, dict):
        raise MalformedRecord("not_object")
    ts = _parse_ts(data.get("ts"))
    service = data.get("service")
    if not isinstance(service, str) or not service.strip():
        raise MalformedRecord("invalid_service")
    route = data.get("route")
    if not isinstance(route, str) or not route.strip():
        raise MalformedRecord("invalid_route")
    latency = data.get("latency_ms")
    if not _is_number(latency) or not math.isfinite(latency) or latency < 0:
        raise MalformedRecord("invalid_latency")
    status = data.get("status")
    error = data.get("error")
    if status is not None and (
        not isinstance(status, int) or isinstance(status, bool) or not 100 <= status <= 599
    ):
        raise MalformedRecord("invalid_status")
    if error is not None and not isinstance(error, bool):
        raise MalformedRecord("invalid_status")
    if status is None and error is None:
        raise MalformedRecord("invalid_status")
    is_error = error if error is not None else status >= 500
    return LogRecord(ts, service.strip(), route.strip(), float(latency), is_error)


class LogAnalyzer:
    """Stream JSONL lines into per-``(service, route)`` sliding windows."""

    def __init__(
        self,
        slo_target: float = DEFAULT_SLO_TARGET,
        lateness_s: float = DEFAULT_LATENESS_S,
        policies: Iterable[AlertPolicy] = DEFAULT_POLICIES,
    ) -> None:
        # Validates the arguments once, up front.
        SlidingWindowAggregator(slo_target, lateness_s)
        self.slo_target = float(slo_target)
        self.lateness_s = float(lateness_s)
        self.policies = tuple(policies)
        self.lines = 0
        self.blank = 0
        self.records = 0
        self.late = 0
        self.malformed: dict[str, int] = {reason: 0 for reason in MALFORMED_REASONS}
        self.max_ts: float | None = None
        self._streams: dict[tuple[str, str], SlidingWindowAggregator] = {}

    @property
    def malformed_total(self) -> int:
        return sum(self.malformed.values())

    def keys(self) -> list[tuple[str, str]]:
        return sorted(self._streams)

    def stream(self, service: str, route: str) -> SlidingWindowAggregator:
        return self._streams[(service, route)]

    def ingest_line(self, line: str | bytes) -> bool:
        """Consume one line; return ``True`` when it became an accepted record."""
        self.lines += 1
        if isinstance(line, bytes):
            try:
                line = line.decode("utf-8")
            except UnicodeDecodeError:
                self.malformed["invalid_json"] += 1
                return False
        if not line.strip():
            self.blank += 1
            return False
        try:
            record = parse_record(line)
        except MalformedRecord as exc:
            self.malformed[exc.reason] += 1
            return False
        return self.add_record(record)

    def add_record(self, record: LogRecord) -> bool:
        if self.max_ts is not None and record.ts < self.max_ts - self.lateness_s:
            self.late += 1
            return False
        key = (record.service, record.route)
        aggregator = self._streams.get(key)
        if aggregator is None:
            aggregator = SlidingWindowAggregator(self.slo_target, self.lateness_s)
            self._streams[key] = aggregator
        aggregator.add(record.ts, record.latency_ms, record.is_error)
        self.records += 1
        if self.max_ts is None or record.ts > self.max_ts:
            self.max_ts = record.ts
        return True

    def ingest(self, lines: Iterable[str | bytes]) -> LogAnalyzer:
        for line in lines:
            self.ingest_line(line)
        return self

    def window_stats(self, now: float | None = None) -> dict[tuple[str, str], dict[str, WindowStats]]:
        end = self.max_ts if now is None else float(now)
        return {key: self._streams[key].all_stats(end) for key in self.keys()}

    def evaluate_alerts(self, now: float | None = None) -> list[Alert]:
        """Return fired alerts, most severe first, then by service and route."""
        alerts: list[Alert] = []
        for (service, route), stats in self.window_stats(now).items():
            for policy in self.policies:
                long_rate = stats[policy.long_window].burn_rate
                short_rate = stats[policy.short_window].burn_rate
                if long_rate > policy.threshold and short_rate > policy.threshold:
                    alerts.append(
                        Alert(
                            policy.severity,
                            service,
                            route,
                            policy.long_window,
                            policy.short_window,
                            policy.threshold,
                            long_rate,
                            short_rate,
                        )
                    )
        alerts.sort(key=lambda a: (SEVERITIES.index(a.severity), a.service, a.route, a.long_window))
        return alerts


def _format_ts(ts: float | None) -> str | None:
    if ts is None:
        return None
    return datetime.fromtimestamp(ts, tz=timezone.utc).isoformat().replace("+00:00", "Z")


def build_digest(analyzer: LogAnalyzer, now: float | None = None) -> dict[str, Any]:
    """Return a deterministic incident digest of ``analyzer``'s state."""
    end = analyzer.max_ts if now is None else float(now)
    alerts = analyzer.evaluate_alerts(end)
    streams = []
    for (service, route), stats in analyzer.window_stats(end).items():
        streams.append(
            {
                "service": service,
                "route": route,
                "windows": {name: stats[name].to_dict() for name in WINDOWS},
            }
        )
    return {
        "generated_at": _format_ts(end),
        "slo_target": analyzer.slo_target,
        "lateness_s": analyzer.lateness_s,
        "ingest": {
            "lines": analyzer.lines,
            "records": analyzer.records,
            "blank": analyzer.blank,
            "late": analyzer.late,
            "malformed": analyzer.malformed_total,
            "malformed_by_reason": dict(analyzer.malformed),
        },
        "status": alerts[0].severity if alerts else "ok",
        "alerts": [alert.to_dict() for alert in alerts],
        "streams": streams,
    }


def render_json(digest: dict[str, Any]) -> str:
    return json.dumps(digest, indent=2, sort_keys=True) + "\n"


def _fmt(value: Any) -> str:
    if value is None:
        return "-"
    if isinstance(value, float):
        return f"{value:.3f}".rstrip("0").rstrip(".") if value != int(value) else str(int(value))
    return str(value)


def render_markdown(digest: dict[str, Any]) -> str:
    ingest = digest["ingest"]
    lines = [
        "# SLO incident digest",
        "",
        f"- Generated at: {digest['generated_at'] or '-'}",
        f"- SLO target: {digest['slo_target']}",
        f"- Status: **{digest['status'].upper()}**",
        f"- Lines: {ingest['lines']} (records {ingest['records']}, blank {ingest['blank']}, "
        f"late {ingest['late']}, malformed {ingest['malformed']})",
        "",
        "## Alerts",
        "",
    ]
    if digest["alerts"]:
        lines.append("| Severity | Service | Route | Windows | Burn rates | Threshold |")
        lines.append("| --- | --- | --- | --- | --- | --- |")
        for alert in digest["alerts"]:
            lines.append(
                f"| {alert['severity']} | {alert['service']} | {alert['route']} | "
                f"{alert['long_window']}/{alert['short_window']} | "
                f"{_fmt(alert['long_burn_rate'])}/{_fmt(alert['short_burn_rate'])} | "
                f"{_fmt(alert['threshold'])} |"
            )
    else:
        lines.append("No alerts.")
    lines += ["", "## Streams", ""]
    if digest["streams"]:
        lines.append("| Service | Route | Window | Requests | Errors | Burn rate | p50 | p95 | p99 |")
        lines.append("| --- | --- | --- | --- | --- | --- | --- | --- | --- |")
        for stream in digest["streams"]:
            for name in WINDOWS:
                w = stream["windows"][name]
                lines.append(
                    f"| {stream['service']} | {stream['route']} | {name} | {w['total']} | "
                    f"{w['errors']} | {_fmt(w['burn_rate'])} | {_fmt(w['p50'])} | "
                    f"{_fmt(w['p95'])} | {_fmt(w['p99'])} |"
                )
    else:
        lines.append("No traffic.")
    malformed = {k: v for k, v in ingest["malformed_by_reason"].items() if v}
    if malformed:
        lines += ["", "## Malformed records", ""]
        for reason in MALFORMED_REASONS:
            if reason in malformed:
                lines.append(f"- {reason}: {malformed[reason]}")
    return "\n".join(lines) + "\n"
