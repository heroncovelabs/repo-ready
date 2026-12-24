"""Streaming JSONL service log analyzer with multi-window burn-rate SLO alerts.

Pure standard library.  :class:`SloLogAnalyzer` consumes JSONL lines one at a
time (so arbitrarily large logs stream in constant memory per window) and
groups request observations per ``(service, route)``.  Each line is a JSON
object with:

- ``ts``: event time, epoch seconds (number) or an ISO-8601 string; a string
  without a timezone is read as UTC;
- ``service`` and ``route``: non-empty strings;
- ``latency_ms``: a finite, non-negative number;
- ``status`` (HTTP status code, ``>= 500`` is an error) and/or ``error``
  (boolean, overrides ``status``); at least one is required.

Blank lines are ignored.  Any other line that cannot be parsed or validated is
counted in :attr:`SloLogAnalyzer.malformed` under a reason from
:data:`MALFORMED_REASONS`; ingestion never raises on bad input.

Out-of-order events are accepted while their timestamp is no older than the
watermark (the newest timestamp seen) minus ``lateness_s``; older events are
counted in :attr:`SloLogAnalyzer.late_dropped`.

:func:`evaluateAlerts` applies the multi-window burn-rate policies in
:data:`DEFAULT_POLICIES`: an alert fires only when *both* the long and the
short window burn faster than the threshold.  ``page`` outranks ``ticket``;
each group reports at most its most severe alert.  :func:`renderMarkdown` and
:func:`renderJson` produce byte-identical digests for identical input.
"""

from __future__ import annotations

import json
import math
from collections.abc import Iterable, Mapping
from dataclasses import asdict, dataclass, field
from datetime import datetime, timezone
from typing import Any

from repo_ready.slo_windows_l23_d03 import WINDOWS, SlidingWindowAggregator, WindowStats

__all__ = [
    "DEFAULT_POLICIES",
    "MALFORMED_REASONS",
    "SEVERITIES",
    "AlertPolicy",
    "LogRecord",
    "MalformedRecord",
    "SloAlert",
    "SloLogAnalyzer",
    "buildDigest",
    "evaluateAlerts",
    "parseRecord",
    "renderJson",
    "renderMarkdown",
]

INVALID_JSON = "invalid_json"
NOT_AN_OBJECT = "not_an_object"
MISSING_FIELD = "missing_field"
INVALID_TIMESTAMP = "invalid_timestamp"
INVALID_FIELD = "invalid_field"
#: Malformed-record reasons, in report order.
MALFORMED_REASONS: tuple[str, ...] = (
    INVALID_JSON,
    NOT_AN_OBJECT,
    MISSING_FIELD,
    INVALID_TIMESTAMP,
    INVALID_FIELD,
)

#: Severities, most severe first.
SEVERITIES: tuple[str, ...] = ("page", "ticket")


@dataclass(frozen=True)
class AlertPolicy:
    """Fire ``severity`` when both windows burn at ``>= threshold``."""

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
        if not (self.threshold > 0 and math.isfinite(self.threshold)):
            raise ValueError("threshold must be a positive finite number")


#: Google SRE-style multi-window, multi-burn-rate policies.
DEFAULT_POLICIES: tuple[AlertPolicy, ...] = (
    AlertPolicy("page", "1h", "5m", 14.4),
    AlertPolicy("ticket", "6h", "1h", 6.0),
)


@dataclass(frozen=True)
class LogRecord:
    timestamp: float
    service: str
    route: str
    latency_ms: float
    is_error: bool


@dataclass(frozen=True)
class MalformedRecord:
    line_number: int
    reason: str
    detail: str


@dataclass(frozen=True)
class SloAlert:
    service: str
    route: str
    severity: str
    long_window: str
    short_window: str
    threshold: float
    long_burn_rate: float
    short_burn_rate: float

    def toDict(self) -> dict[str, Any]:
        return asdict(self)


class _Invalid(Exception):
    def __init__(self, reason: str, detail: str) -> None:
        super().__init__(detail)
        self.reason = reason
        self.detail = detail


def _isNumber(value: Any) -> bool:
    return isinstance(value, (int, float)) and not isinstance(value, bool) and math.isfinite(value)


def _parseTimestamp(value: Any) -> float:
    if _isNumber(value):
        return float(value)
    if isinstance(value, str) and value.strip():
        text = value.strip()
        if text.endswith(("Z", "z")):
            text = text[:-1] + "+00:00"
        try:
            parsed = datetime.fromisoformat(text)
        except ValueError:
            raise _Invalid(INVALID_TIMESTAMP, f"unparseable timestamp {value!r}") from None
        if parsed.tzinfo is None:
            parsed = parsed.replace(tzinfo=timezone.utc)
        return parsed.timestamp()
    raise _Invalid(INVALID_TIMESTAMP, f"unparseable timestamp {value!r}")


def _toRecord(payload: Any) -> LogRecord:
    if not isinstance(payload, Mapping):
        raise _Invalid(NOT_AN_OBJECT, f"expected a JSON object, got {type(payload).__name__}")
    for name in ("ts", "service", "route", "latency_ms"):
        if name not in payload:
            raise _Invalid(MISSING_FIELD, f"missing field {name!r}")
    if "status" not in payload and "error" not in payload:
        raise _Invalid(MISSING_FIELD, "missing field 'status' or 'error'")
    timestamp = _parseTimestamp(payload["ts"])
    for name in ("service", "route"):
        value = payload[name]
        if not isinstance(value, str) or not value.strip():
            raise _Invalid(INVALID_FIELD, f"field {name!r} must be a non-empty string")
    latency = payload["latency_ms"]
    if not _isNumber(latency) or latency < 0:
        raise _Invalid(INVALID_FIELD, "field 'latency_ms' must be a finite non-negative number")
    is_error = False
    if "status" in payload:
        status = payload["status"]
        if isinstance(status, bool) or not isinstance(status, int) or not (100 <= status <= 599):
            raise _Invalid(INVALID_FIELD, "field 'status' must be an HTTP status code")
        is_error = status >= 500
    if "error" in payload:
        if not isinstance(payload["error"], bool):
            raise _Invalid(INVALID_FIELD, "field 'error' must be a boolean")
        is_error = payload["error"]
    return LogRecord(
        timestamp=timestamp,
        service=payload["service"].strip(),
        route=payload["route"].strip(),
        latency_ms=float(latency),
        is_error=is_error,
    )


def parseRecord(line: str, line_number: int = 0) -> LogRecord | MalformedRecord | None:
    """Parse one JSONL line; ``None`` for a blank line."""
    if not line.strip():
        return None
    try:
        payload = json.loads(line)
    except (ValueError, RecursionError) as exc:
        return MalformedRecord(line_number, INVALID_JSON, f"invalid JSON: {exc.__class__.__name__}")
    try:
        return _toRecord(payload)
    except _Invalid as exc:
        return MalformedRecord(line_number, exc.reason, exc.detail)


@dataclass
class SloLogAnalyzer:
    """Stream JSONL logs into per-``(service, route)`` sliding windows."""

    slo_target: float = 0.999
    lateness_s: float = 300.0
    max_malformed_samples: int = 20
    groups: dict[tuple[str, str], SlidingWindowAggregator] = field(default_factory=dict)
    malformed: dict[str, int] = field(default_factory=dict)
    malformed_samples: list[MalformedRecord] = field(default_factory=list)
    late_dropped: int = 0
    out_of_order: int = 0
    accepted: int = 0
    lines_read: int = 0
    watermark: float | None = None

    def __post_init__(self) -> None:
        if not (0 < self.slo_target < 1):
            raise ValueError("slo_target must be strictly between 0 and 1")
        if not (_isNumber(self.lateness_s) and self.lateness_s >= 0):
            raise ValueError("lateness_s must be a finite non-negative number")

    @property
    def malformed_total(self) -> int:
        return sum(self.malformed.values())

    def ingestLine(self, line: str) -> None:
        self.lines_read += 1
        result = parseRecord(line, self.lines_read)
        if result is None:
            return
        if isinstance(result, MalformedRecord):
            self.malformed[result.reason] = self.malformed.get(result.reason, 0) + 1
            if len(self.malformed_samples) < self.max_malformed_samples:
                self.malformed_samples.append(result)
            return
        self.ingestRecord(result)

    def ingest(self, lines: Iterable[str]) -> SloLogAnalyzer:
        for line in lines:
            self.ingestLine(line)
        return self

    def ingestRecord(self, record: LogRecord) -> bool:
        """Add a parsed record; return ``False`` when dropped as too late."""
        if self.watermark is not None and record.timestamp < self.watermark:
            if record.timestamp < self.watermark - self.lateness_s:
                self.late_dropped += 1
                return False
            self.out_of_order += 1
        key = (record.service, record.route)
        aggregator = self.groups.get(key)
        if aggregator is None:
            aggregator = self.groups[key] = SlidingWindowAggregator(self.slo_target)
        aggregator.add(record.timestamp, record.latency_ms, record.is_error)
        self.accepted += 1
        if self.watermark is None or record.timestamp > self.watermark:
            self.watermark = record.timestamp
            self._evict()
        return True

    def _evict(self) -> None:
        assert self.watermark is not None
        cutoff = self.watermark - max(WINDOWS.values()) - self.lateness_s
        for aggregator in self.groups.values():
            aggregator.evictBefore(cutoff)

    def windowStats(self, now: float | None = None) -> dict[tuple[str, str], dict[str, WindowStats]]:
        """Per-group stats for every window, groups in sorted order."""
        at = self._now(now)
        return {key: self.groups[key].allStats(at) for key in sorted(self.groups)}

    def _now(self, now: float | None) -> float:
        if now is not None:
            return float(now)
        return self.watermark if self.watermark is not None else 0.0


def evaluateAlerts(
    analyzer: SloLogAnalyzer,
    now: float | None = None,
    policies: Iterable[AlertPolicy] = DEFAULT_POLICIES,
) -> list[SloAlert]:
    """Return the most severe firing alert per group, sorted deterministically."""
    ordered = sorted(policies, key=lambda p: (SEVERITIES.index(p.severity), -p.threshold))
    alerts: list[SloAlert] = []
    for (service, route), stats in analyzer.windowStats(now).items():
        for policy in ordered:
            long_burn = stats[policy.long_window].burn_rate
            short_burn = stats[policy.short_window].burn_rate
            if long_burn >= policy.threshold and short_burn >= policy.threshold:
                alerts.append(
                    SloAlert(
                        service=service,
                        route=route,
                        severity=policy.severity,
                        long_window=policy.long_window,
                        short_window=policy.short_window,
                        threshold=policy.threshold,
                        long_burn_rate=long_burn,
                        short_burn_rate=short_burn,
                    )
                )
                break
    alerts.sort(key=lambda a: (SEVERITIES.index(a.severity), a.service, a.route))
    return alerts


def _round(value: float | None) -> float | None:
    return None if value is None else round(value, 6)


def buildDigest(
    analyzer: SloLogAnalyzer,
    now: float | None = None,
    policies: Iterable[AlertPolicy] = DEFAULT_POLICIES,
) -> dict[str, Any]:
    """Build the incident digest as a JSON-serialisable mapping."""
    policies = tuple(policies)
    at = analyzer._now(now)
    groups = []
    for (service, route), stats in analyzer.windowStats(at).items():
        windows = {}
        for name, item in stats.items():
            windows[name] = {
                "requests": item.requests,
                "errors": item.errors,
                "error_rate": _round(item.error_rate),
                "burn_rate": _round(item.burn_rate),
                "p50_ms": _round(item.p50_ms),
                "p95_ms": _round(item.p95_ms),
                "p99_ms": _round(item.p99_ms),
            }
        groups.append({"service": service, "route": route, "windows": windows})
    alerts = [
        {
            **alert.toDict(),
            "long_burn_rate": _round(alert.long_burn_rate),
            "short_burn_rate": _round(alert.short_burn_rate),
        }
        for alert in evaluateAlerts(analyzer, at, policies)
    ]
    return {
        "evaluated_at": at,
        "slo_target": analyzer.slo_target,
        "lateness_s": analyzer.lateness_s,
        "ingest": {
            "lines_read": analyzer.lines_read,
            "accepted": analyzer.accepted,
            "out_of_order": analyzer.out_of_order,
            "late_dropped": analyzer.late_dropped,
            "malformed": {reason: analyzer.malformed.get(reason, 0) for reason in MALFORMED_REASONS},
            "malformed_total": analyzer.malformed_total,
        },
        "alerts": alerts,
        "groups": groups,
    }


def renderJson(
    analyzer: SloLogAnalyzer,
    now: float | None = None,
    policies: Iterable[AlertPolicy] = DEFAULT_POLICIES,
) -> str:
    return json.dumps(buildDigest(analyzer, now, policies), indent=2, sort_keys=True) + "\n"


def _fmt(value: float | None) -> str:
    if value is None:
        return "-"
    return f"{value:.2f}"


def renderMarkdown(
    analyzer: SloLogAnalyzer,
    now: float | None = None,
    policies: Iterable[AlertPolicy] = DEFAULT_POLICIES,
) -> str:
    digest = buildDigest(analyzer, now, policies)
    evaluated = datetime.fromtimestamp(digest["evaluated_at"], tz=timezone.utc).isoformat()
    ingest = digest["ingest"]
    lines = [
        "# SLO incident digest",
        "",
        f"- Evaluated at: {evaluated}",
        f"- SLO target: {digest['slo_target']}",
        f"- Lines read: {ingest['lines_read']}; accepted: {ingest['accepted']}; "
        f"out of order: {ingest['out_of_order']}; late dropped: {ingest['late_dropped']}; "
        f"malformed: {ingest['malformed_total']}",
        "",
        "## Alerts",
        "",
    ]
    if digest["alerts"]:
        lines.append("| Severity | Service | Route | Windows | Burn rates | Threshold |")
        lines.append("| --- | --- | --- | --- | --- | --- |")
        for alert in digest["alerts"]:
            lines.append(
                f"| {alert['severity'].upper()} | {alert['service']} | {alert['route']} | "
                f"{alert['long_window']}/{alert['short_window']} | "
                f"{_fmt(alert['long_burn_rate'])}/{_fmt(alert['short_burn_rate'])} | "
                f"{_fmt(alert['threshold'])} |"
            )
    else:
        lines.append("No alerts firing.")
    lines += ["", "## Windows", ""]
    if digest["groups"]:
        lines.append("| Service | Route | Window | Requests | Errors | Burn rate | p50 ms | p95 ms | p99 ms |")
        lines.append("| --- | --- | --- | --- | --- | --- | --- | --- | --- |")
        for group in digest["groups"]:
            for name, item in group["windows"].items():
                lines.append(
                    f"| {group['service']} | {group['route']} | {name} | {item['requests']} | "
                    f"{item['errors']} | {_fmt(item['burn_rate'])} | {_fmt(item['p50_ms'])} | "
                    f"{_fmt(item['p95_ms'])} | {_fmt(item['p99_ms'])} |"
                )
    else:
        lines.append("No traffic.")
    if ingest["malformed_total"]:
        lines += ["", "## Malformed records", ""]
        for reason, count in ingest["malformed"].items():
            if count:
                lines.append(f"- {reason}: {count}")
    return "\n".join(lines) + "\n"
