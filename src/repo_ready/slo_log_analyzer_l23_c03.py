"""Streaming JSONL service log analyzer with multi-window burn-rate SLO alerts.

Each log line is a JSON object such as::

    {"ts": "2026-01-01T00:00:00Z", "service": "api", "route": "/users",
     "latency_ms": 12.5, "status": 200}

``ts`` is an ISO-8601 string (naive values are read as UTC) or epoch seconds.
A request counts as an error when ``status >= 500`` or ``"error": true``.

``LogAnalyzer`` consumes lines one at a time and groups samples per
``(service, route)``. Lines that are not valid records are counted by reason
in ``malformed`` and never raise. The stream watermark is the newest
timestamp seen; records older than ``watermark - lateness_s`` are counted as
``late_dropped``, while records within the horizon are merged in timestamp
order so out-of-order arrival does not change the result.

Alerts follow the multi-window burn-rate pattern: a policy fires when the
burn rate over both its long and short window reaches the threshold. Each
group reports only its most severe firing policy (``page`` before ``ticket``).
``build_digest`` produces a deterministic incident digest that
``render_json`` and ``render_markdown`` serialise.
"""

from __future__ import annotations

import json
import math
from collections import Counter
from collections.abc import Iterable
from dataclasses import dataclass
from datetime import datetime, timezone
from typing import Any

from repo_ready.slo_windows_l23_c03 import WINDOWS, Sample, SlidingWindowAggregator, WindowStats

PAGE = "page"
TICKET = "ticket"

INVALID_JSON = "invalid_json"
NOT_AN_OBJECT = "not_an_object"
MISSING_FIELD = "missing_field"
INVALID_TIMESTAMP = "invalid_timestamp"
INVALID_LATENCY = "invalid_latency"
INVALID_STATUS = "invalid_status"
INVALID_LABEL = "invalid_label"

DEFAULT_SLO_TARGET = 0.999
DEFAULT_LATENESS_S = 60.0
REQUIRED_FIELDS: tuple[str, ...] = ("ts", "service", "route", "latency_ms", "status")


@dataclass(frozen=True)
class AlertPolicy:
    severity: str
    long_window: str
    short_window: str
    burn_rate_threshold: float


# Ordered by severity: the first firing policy wins for a group.
DEFAULT_POLICIES: tuple[AlertPolicy, ...] = (
    AlertPolicy(PAGE, "1h", "5m", 14.4),
    AlertPolicy(TICKET, "6h", "1h", 6.0),
)


@dataclass(frozen=True)
class Alert:
    service: str
    route: str
    severity: str
    long_window: str
    short_window: str
    long_burn_rate: float
    short_burn_rate: float
    threshold: float


@dataclass(frozen=True)
class LogRecord:
    service: str
    route: str
    sample: Sample


class MalformedRecord(ValueError):
    def __init__(self, reason: str) -> None:
        super().__init__(reason)
        self.reason = reason


def _finite_float(value: Any) -> float | None:
    """Return ``value`` as a finite float, or ``None`` if it is not one."""
    if not isinstance(value, (int, float)) or isinstance(value, bool):
        return None
    try:
        number = float(value)
    except OverflowError:
        return None
    return number if math.isfinite(number) else None


def _parse_timestamp(value: Any) -> float:
    if isinstance(value, str):
        try:
            parsed = datetime.fromisoformat(value)
        except ValueError:
            raise MalformedRecord(INVALID_TIMESTAMP) from None
        if parsed.tzinfo is None:
            parsed = parsed.replace(tzinfo=timezone.utc)
        return parsed.timestamp()
    timestamp = _finite_float(value)
    if timestamp is None:
        raise MalformedRecord(INVALID_TIMESTAMP)
    try:
        datetime.fromtimestamp(timestamp, tz=timezone.utc)  # must be renderable in the digest
    except (OverflowError, OSError, ValueError):
        raise MalformedRecord(INVALID_TIMESTAMP) from None
    return timestamp


def parse_line(line: str) -> LogRecord:
    """Parse one JSONL line, raising ``MalformedRecord`` with a reason code."""
    try:
        payload = json.loads(line)
    except (ValueError, RecursionError):
        raise MalformedRecord(INVALID_JSON) from None
    if not isinstance(payload, dict):
        raise MalformedRecord(NOT_AN_OBJECT)
    if any(field not in payload for field in REQUIRED_FIELDS):
        raise MalformedRecord(MISSING_FIELD)

    service, route = payload["service"], payload["route"]
    if not (isinstance(service, str) and service and isinstance(route, str) and route):
        raise MalformedRecord(INVALID_LABEL)
    latency = _finite_float(payload["latency_ms"])
    if latency is None or latency < 0:
        raise MalformedRecord(INVALID_LATENCY)
    status = payload["status"]
    if not isinstance(status, int) or isinstance(status, bool) or not 100 <= status <= 599:
        raise MalformedRecord(INVALID_STATUS)

    is_error = status >= 500 or payload.get("error") is True
    sample = Sample(_parse_timestamp(payload["ts"]), latency, is_error)
    return LogRecord(service, route, sample)


class LogAnalyzer:
    """Incrementally ingests JSONL lines and evaluates SLO burn-rate alerts."""

    def __init__(
        self,
        slo_target: float = DEFAULT_SLO_TARGET,
        lateness_s: float = DEFAULT_LATENESS_S,
        policies: tuple[AlertPolicy, ...] = DEFAULT_POLICIES,
    ) -> None:
        if lateness_s < 0:
            raise ValueError(f"lateness_s must be >= 0, got {lateness_s}")
        for policy in policies:
            for window in (policy.long_window, policy.short_window):
                if window not in WINDOWS:
                    raise ValueError(f"unknown window {window!r} in policy {policy.severity!r}")
        SlidingWindowAggregator(slo_target)  # validates the target eagerly
        self.slo_target = slo_target
        self.lateness_s = lateness_s
        self.policies = policies
        self.watermark: float | None = None
        self.total_lines = 0
        self.accepted = 0
        self.late_dropped = 0
        self.malformed: Counter[str] = Counter()
        self._groups: dict[tuple[str, str], SlidingWindowAggregator] = {}

    def ingest_line(self, line: str) -> bool:
        """Ingest one line; return True when it was accepted into a window."""
        if not line.strip():
            return False
        self.total_lines += 1
        try:
            record = parse_line(line)
        except MalformedRecord as exc:
            self.malformed[exc.reason] += 1
            return False

        timestamp = record.sample.timestamp
        if self.watermark is not None and timestamp < self.watermark - self.lateness_s:
            self.late_dropped += 1
            return False
        if self.watermark is None or timestamp > self.watermark:
            self.watermark = timestamp

        key = (record.service, record.route)
        group = self._groups.get(key)
        if group is None:
            group = self._groups[key] = SlidingWindowAggregator(self.slo_target)
        group.add(record.sample)
        group.prune(self.watermark)
        self.accepted += 1
        return True

    def ingest(self, lines: Iterable[str]) -> None:
        for line in lines:
            self.ingest_line(line)

    def _resolve_now(self, now: float | None) -> float:
        if now is not None:
            return now
        return self.watermark if self.watermark is not None else 0.0

    def group_stats(self, now: float | None = None) -> dict[tuple[str, str], dict[str, WindowStats]]:
        current = self._resolve_now(now)
        return {key: self._groups[key].all_stats(current) for key in sorted(self._groups)}

    def evaluate_alerts(self, now: float | None = None) -> list[Alert]:
        alerts = []
        for (service, route), stats in self.group_stats(now).items():
            for policy in self.policies:
                long_rate = stats[policy.long_window].burn_rate
                short_rate = stats[policy.short_window].burn_rate
                threshold = policy.burn_rate_threshold
                if long_rate >= threshold and short_rate >= threshold:
                    alerts.append(
                        Alert(
                            service=service,
                            route=route,
                            severity=policy.severity,
                            long_window=policy.long_window,
                            short_window=policy.short_window,
                            long_burn_rate=long_rate,
                            short_burn_rate=short_rate,
                            threshold=threshold,
                        )
                    )
                    break
        return alerts

    def build_digest(self, now: float | None = None) -> dict[str, Any]:
        current = self._resolve_now(now)
        groups = [
            {
                "service": service,
                "route": route,
                "windows": {window: _window_dict(item) for window, item in stats.items()},
            }
            for (service, route), stats in self.group_stats(current).items()
        ]
        alerts = [
            {
                "service": alert.service,
                "route": alert.route,
                "severity": alert.severity,
                "long_window": alert.long_window,
                "short_window": alert.short_window,
                "long_burn_rate": round(alert.long_burn_rate, 4),
                "short_burn_rate": round(alert.short_burn_rate, 4),
                "threshold": alert.threshold,
            }
            for alert in self.evaluate_alerts(current)
        ]
        return {
            "generated_at": _format_ts(current),
            "slo_target": self.slo_target,
            "lateness_s": self.lateness_s,
            "records": {
                "total_lines": self.total_lines,
                "accepted": self.accepted,
                "late_dropped": self.late_dropped,
                "malformed": dict(sorted(self.malformed.items())),
            },
            "alerts": alerts,
            "groups": groups,
        }


def _format_ts(timestamp: float) -> str:
    return datetime.fromtimestamp(timestamp, tz=timezone.utc).isoformat().replace("+00:00", "Z")


def _window_dict(stats: WindowStats) -> dict[str, Any]:
    return {
        "total": stats.total,
        "errors": stats.errors,
        "error_rate": round(stats.error_rate, 6),
        "burn_rate": round(stats.burn_rate, 4),
        "p50_ms": stats.p50_ms,
        "p95_ms": stats.p95_ms,
        "p99_ms": stats.p99_ms,
    }


def render_json(digest: dict[str, Any]) -> str:
    return json.dumps(digest, indent=2, sort_keys=True) + "\n"


def _cell(value: Any) -> str:
    return "-" if value is None else str(value)


def render_markdown(digest: dict[str, Any]) -> str:
    records = digest["records"]
    malformed = records["malformed"]
    lines = [
        "# SLO Incident Digest",
        "",
        f"- Generated at: {digest['generated_at']}",
        f"- SLO target: {digest['slo_target']}",
        f"- Lateness horizon: {digest['lateness_s']}s",
        f"- Lines: {records['total_lines']} total, {records['accepted']} accepted, "
        f"{sum(malformed.values())} malformed, {records['late_dropped']} late",
    ]
    for reason, count in malformed.items():
        lines.append(f"  - {reason}: {count}")

    lines += ["", "## Alerts", ""]
    if digest["alerts"]:
        lines += [
            "| Severity | Service | Route | Windows | Burn rates | Threshold |",
            "| --- | --- | --- | --- | --- | --- |",
        ]
        for alert in digest["alerts"]:
            lines.append(
                f"| {alert['severity'].upper()} | {alert['service']} | {alert['route']} "
                f"| {alert['long_window']}/{alert['short_window']} "
                f"| {alert['long_burn_rate']}/{alert['short_burn_rate']} | {alert['threshold']} |"
            )
    else:
        lines.append("No SLO alerts firing.")

    lines += [
        "",
        "## Windows",
        "",
        "| Service | Route | Window | Requests | Errors | Burn rate | p50 ms | p95 ms | p99 ms |",
        "| --- | --- | --- | --- | --- | --- | --- | --- | --- |",
    ]
    for group in digest["groups"]:
        for window, stats in group["windows"].items():
            lines.append(
                f"| {group['service']} | {group['route']} | {window} | {stats['total']} "
                f"| {stats['errors']} | {stats['burn_rate']} | {_cell(stats['p50_ms'])} "
                f"| {_cell(stats['p95_ms'])} | {_cell(stats['p99_ms'])} |"
            )
    return "\n".join(lines) + "\n"
