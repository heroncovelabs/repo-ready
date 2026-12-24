"""Streaming JSONL service log analyzer with multi-window burn-rate alerts.

Pure standard library.  :class:`LogAnalyzer` consumes JSON Lines one record
at a time (:meth:`LogAnalyzer.ingest_line` / :meth:`LogAnalyzer.ingest`),
grouping events per ``(service, route)`` into a
:class:`~repo_ready.slo_windows_l23_a03.SlidingWindowAggregator`.  Each
record is a JSON object with:

- ``ts``: epoch seconds (number) or an ISO-8601 string (naive means UTC);
- ``service`` and ``route``: non-empty strings;
- ``latency_ms``: a finite, non-negative number;
- ``status`` (integer HTTP status, ``>= 500`` is an error) and/or ``error``
  (boolean, overrides ``status``); at least one is required.

Blank lines are skipped.  Lines that are not valid JSON objects or that fail
validation are counted as malformed (per reason) and never raise.  Events
older than the global watermark minus ``lateness_seconds`` are counted as
late and dropped; earlier out-of-order events are accepted.

:meth:`LogAnalyzer.evaluate_alerts` applies :data:`DEFAULT_POLICIES`, the
classic multi-window, multi-burn-rate rules: a policy fires only when both
its long and short window burn rates reach its threshold.  ``page`` uses
1h/5m at 14.4x, ``ticket`` uses 6h/1h at 6x.  :func:`build_digest`,
:func:`render_digest_json` and :func:`render_digest_markdown` produce a
deterministic incident digest: identical input always yields identical
bytes.
"""

from __future__ import annotations

import json
import math
from collections.abc import Iterable, Mapping
from dataclasses import asdict, dataclass
from datetime import datetime, timezone
from typing import Any

from repo_ready.slo_windows_l23_a03 import (
    DEFAULT_SLO_TARGET,
    DEFAULT_WINDOWS,
    SlidingWindowAggregator,
    WindowStats,
)

__all__ = [
    "DEFAULT_POLICIES",
    "MALFORMED_REASONS",
    "SEVERITIES",
    "AlertPolicy",
    "LogAnalyzer",
    "LogRecord",
    "SloAlert",
    "analyze_lines",
    "build_digest",
    "parse_record",
    "render_digest_json",
    "render_digest_markdown",
]

#: Severities, most urgent first.
SEVERITIES: tuple[str, ...] = ("page", "ticket")

INVALID_JSON = "invalid_json"
NOT_AN_OBJECT = "not_an_object"
INVALID_TIMESTAMP = "invalid_timestamp"
INVALID_SERVICE = "invalid_service"
INVALID_ROUTE = "invalid_route"
INVALID_LATENCY = "invalid_latency"
INVALID_STATUS = "invalid_status"
#: Malformed-record reasons, in report order.
MALFORMED_REASONS: tuple[str, ...] = (
    INVALID_JSON,
    NOT_AN_OBJECT,
    INVALID_TIMESTAMP,
    INVALID_SERVICE,
    INVALID_ROUTE,
    INVALID_LATENCY,
    INVALID_STATUS,
)

_ROUND = 6


class MalformedRecord(ValueError):
    """Raised by :func:`parse_record` with a reason from :data:`MALFORMED_REASONS`."""

    def __init__(self, reason: str) -> None:
        super().__init__(reason)
        self.reason = reason


@dataclass(frozen=True)
class LogRecord:
    timestamp: float
    service: str
    route: str
    latency_ms: float
    is_error: bool


@dataclass(frozen=True)
class AlertPolicy:
    severity: str
    long_window: str
    short_window: str
    burn_rate_threshold: float


#: Multi-window burn-rate policies, most urgent first.
DEFAULT_POLICIES: tuple[AlertPolicy, ...] = (
    AlertPolicy("page", "1h", "5m", 14.4),
    AlertPolicy("ticket", "6h", "1h", 6.0),
)


@dataclass(frozen=True)
class SloAlert:
    service: str
    route: str
    severity: str
    long_window: str
    short_window: str
    long_burn_rate: float
    short_burn_rate: float
    threshold: float

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


def _is_number(value: object) -> bool:
    return not isinstance(value, bool) and isinstance(value, (int, float))


def _parse_timestamp(value: object) -> float:
    if _is_number(value):
        ts = float(value)  # type: ignore[arg-type]
    elif isinstance(value, str) and value.strip():
        text = value.strip()
        if text.endswith(("Z", "z")):
            text = text[:-1] + "+00:00"
        try:
            parsed = datetime.fromisoformat(text)
        except ValueError:
            raise MalformedRecord(INVALID_TIMESTAMP) from None
        if parsed.tzinfo is None:
            parsed = parsed.replace(tzinfo=timezone.utc)
        ts = parsed.timestamp()
    else:
        raise MalformedRecord(INVALID_TIMESTAMP)
    if not math.isfinite(ts):
        raise MalformedRecord(INVALID_TIMESTAMP)
    return ts


def parse_record(obj: object) -> LogRecord:
    """Validate one decoded JSON value; raise :class:`MalformedRecord`."""
    if not isinstance(obj, Mapping):
        raise MalformedRecord(NOT_AN_OBJECT)
    ts = _parse_timestamp(obj.get("ts"))
    service = obj.get("service")
    if not isinstance(service, str) or not service.strip():
        raise MalformedRecord(INVALID_SERVICE)
    route = obj.get("route")
    if not isinstance(route, str) or not route.strip():
        raise MalformedRecord(INVALID_ROUTE)
    latency = obj.get("latency_ms")
    if not _is_number(latency) or not math.isfinite(latency) or latency < 0:  # type: ignore[operator, arg-type]
        raise MalformedRecord(INVALID_LATENCY)
    status = obj.get("status")
    error = obj.get("error")
    if error is not None and not isinstance(error, bool):
        raise MalformedRecord(INVALID_STATUS)
    if status is not None and (
        isinstance(status, bool) or not isinstance(status, int) or not 100 <= status <= 599
    ):
        raise MalformedRecord(INVALID_STATUS)
    if error is None and status is None:
        raise MalformedRecord(INVALID_STATUS)
    is_error = error if error is not None else status >= 500  # type: ignore[operator]
    return LogRecord(ts, service.strip(), route.strip(), float(latency), bool(is_error))  # type: ignore[arg-type]


class LogAnalyzer:
    """Streaming per-(service, route) SLO analyzer."""

    def __init__(
        self,
        *,
        slo_target: float = DEFAULT_SLO_TARGET,
        lateness_seconds: float = 60.0,
        windows: Mapping[str, int] | None = None,
        policies: Iterable[AlertPolicy] = DEFAULT_POLICIES,
    ) -> None:
        self.windows = dict(DEFAULT_WINDOWS if windows is None else windows)
        self.policies = tuple(policies)
        for policy in self.policies:
            if policy.severity not in SEVERITIES:
                raise ValueError(f"unknown severity {policy.severity!r}")
            for name in (policy.long_window, policy.short_window):
                if name not in self.windows:
                    raise ValueError(f"policy references unknown window {name!r}")
        # Validate configuration once, eagerly.
        SlidingWindowAggregator(
            windows=self.windows, slo_target=slo_target, lateness_seconds=lateness_seconds
        )
        self.slo_target = float(slo_target)
        self.lateness_seconds = float(lateness_seconds)
        self.watermark: float | None = None
        self.lines_read = 0
        self.blank_lines = 0
        self.accepted = 0
        self.late = 0
        self.malformed: dict[str, int] = {reason: 0 for reason in MALFORMED_REASONS}
        self._groups: dict[tuple[str, str], SlidingWindowAggregator] = {}

    @property
    def malformed_total(self) -> int:
        return sum(self.malformed.values())

    def groups(self) -> list[tuple[str, str]]:
        return sorted(self._groups)

    def ingest_line(self, line: str | bytes) -> bool:
        """Ingest one JSONL line; return whether an event was accepted."""
        self.lines_read += 1
        if isinstance(line, bytes):
            try:
                line = line.decode("utf-8")
            except UnicodeDecodeError:
                self.malformed[INVALID_JSON] += 1
                return False
        if not line.strip():
            self.blank_lines += 1
            return False
        try:
            obj = json.loads(line)
        except (ValueError, RecursionError):
            self.malformed[INVALID_JSON] += 1
            return False
        try:
            record = parse_record(obj)
        except MalformedRecord as exc:
            self.malformed[exc.reason] += 1
            return False
        return self.add_record(record)

    def add_record(self, record: LogRecord) -> bool:
        ts = record.timestamp
        if self.watermark is not None and ts < self.watermark - self.lateness_seconds:
            self.late += 1
            return False
        key = (record.service, record.route)
        aggregator = self._groups.get(key)
        if aggregator is None:
            aggregator = SlidingWindowAggregator(
                windows=self.windows,
                slo_target=self.slo_target,
                lateness_seconds=self.lateness_seconds,
            )
            self._groups[key] = aggregator
        # The group watermark never exceeds the global one, so this succeeds.
        aggregator.add(ts, record.latency_ms, record.is_error)
        if self.watermark is None or ts > self.watermark:
            self.watermark = ts
        self.accepted += 1
        return True

    def ingest(self, lines: Iterable[str | bytes]) -> LogAnalyzer:
        for line in lines:
            self.ingest_line(line)
        return self

    def group_stats(self, now: float | None = None) -> dict[tuple[str, str], dict[str, WindowStats]]:
        """Return window stats per group at ``now`` (default: watermark)."""
        at = self.watermark if now is None else now
        return {key: self._groups[key].all_stats(at) for key in self.groups()}

    def evaluate_alerts(self, now: float | None = None) -> list[SloAlert]:
        """Return firing alerts sorted by severity, service, route, policy."""
        alerts: list[SloAlert] = []
        for (service, route), stats in self.group_stats(now).items():
            for policy in self.policies:
                # Compare the reported (rounded) values so a burn rate that is
                # exactly at the threshold is not lost to float error.
                long_burn = round(stats[policy.long_window].burn_rate, _ROUND)
                short_burn = round(stats[policy.short_window].burn_rate, _ROUND)
                threshold = policy.burn_rate_threshold
                if long_burn >= threshold and short_burn >= threshold:
                    alerts.append(
                        SloAlert(
                            service=service,
                            route=route,
                            severity=policy.severity,
                            long_window=policy.long_window,
                            short_window=policy.short_window,
                            long_burn_rate=long_burn,
                            short_burn_rate=short_burn,
                            threshold=threshold,
                        )
                    )
        alerts.sort(
            key=lambda a: (SEVERITIES.index(a.severity), a.service, a.route, a.long_window, a.short_window)
        )
        return alerts


def analyze_lines(lines: Iterable[str | bytes], **options: Any) -> LogAnalyzer:
    """Build a :class:`LogAnalyzer` with ``options`` and ingest ``lines``."""
    return LogAnalyzer(**options).ingest(lines)


def _round(value: float | None) -> float | None:
    return None if value is None else round(value, _ROUND)


def build_digest(analyzer: LogAnalyzer, now: float | None = None) -> dict[str, Any]:
    """Return a JSON-serializable, deterministic incident digest."""
    at = analyzer.watermark if now is None else now
    alerts = analyzer.evaluate_alerts(at)
    worst: dict[tuple[str, str], str] = {}
    for alert in alerts:
        worst.setdefault((alert.service, alert.route), alert.severity)
    groups = []
    for (service, route), stats in analyzer.group_stats(at).items():
        windows = {}
        for name, item in stats.items():
            windows[name] = {
                "total": item.total,
                "errors": item.errors,
                "error_rate": _round(item.error_rate),
                "p50_ms": _round(item.p50),
                "p95_ms": _round(item.p95),
                "p99_ms": _round(item.p99),
                "burn_rate": _round(item.burn_rate),
            }
        groups.append(
            {
                "service": service,
                "route": route,
                "severity": worst.get((service, route)),
                "windows": windows,
            }
        )
    return {
        "evaluated_at": at,
        "slo_target": analyzer.slo_target,
        "lateness_seconds": analyzer.lateness_seconds,
        "ingestion": {
            "lines_read": analyzer.lines_read,
            "blank_lines": analyzer.blank_lines,
            "accepted": analyzer.accepted,
            "late": analyzer.late,
            "malformed": analyzer.malformed_total,
            "malformed_by_reason": {k: v for k, v in analyzer.malformed.items() if v},
        },
        "alerts": [alert.to_dict() for alert in alerts],
        "groups": groups,
    }


def render_digest_json(digest: Mapping[str, Any]) -> str:
    return json.dumps(digest, indent=2, sort_keys=True) + "\n"


def _fmt(value: object) -> str:
    if value is None:
        return "-"
    if isinstance(value, float):
        return f"{value:.3f}".rstrip("0").rstrip(".") if value != int(value) else f"{int(value)}"
    return str(value)


def _md_cell(text: str) -> str:
    return text.replace("|", "\\|")


def render_digest_markdown(digest: Mapping[str, Any]) -> str:
    """Render a digest from :func:`build_digest` as Markdown."""
    ingestion = digest["ingestion"]
    alerts = digest["alerts"]
    evaluated = digest["evaluated_at"]
    if evaluated is None:
        when = "-"
    else:
        when = datetime.fromtimestamp(evaluated, tz=timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")
    pages = sum(1 for a in alerts if a["severity"] == "page")
    tickets = sum(1 for a in alerts if a["severity"] == "ticket")
    lines = [
        "# SLO incident digest",
        "",
        f"- Evaluated at: {when}",
        f"- SLO target: {_fmt(digest['slo_target'] * 100)}%",
        f"- Lines read: {ingestion['lines_read']} (accepted {ingestion['accepted']}, "
        f"late {ingestion['late']}, malformed {ingestion['malformed']}, blank {ingestion['blank_lines']})",
        f"- Alerts: {pages} page, {tickets} ticket",
    ]
    for reason, count in sorted(ingestion["malformed_by_reason"].items()):
        lines.append(f"  - malformed `{reason}`: {count}")
    lines += ["", "## Alerts", ""]
    if alerts:
        lines.append("| Severity | Service | Route | Windows | Burn (long/short) | Threshold |")
        lines.append("| --- | --- | --- | --- | --- | --- |")
        for a in alerts:
            lines.append(
                f"| {a['severity'].upper()} | {_md_cell(a['service'])} | {_md_cell(a['route'])} "
                f"| {a['long_window']}/{a['short_window']} "
                f"| {_fmt(a['long_burn_rate'])}/{_fmt(a['short_burn_rate'])} | {_fmt(a['threshold'])} |"
            )
    else:
        lines.append("No SLO alerts firing.")
    lines += ["", "## Services", ""]
    if not digest["groups"]:
        lines.append("No traffic recorded.")
    for group in digest["groups"]:
        severity = group["severity"].upper() if group["severity"] else "OK"
        lines.append(f"### {group['service']} {group['route']} [{severity}]")
        lines.append("")
        lines.append("| Window | Requests | Errors | Error rate | p50 ms | p95 ms | p99 ms | Burn rate |")
        lines.append("| --- | --- | --- | --- | --- | --- | --- | --- |")
        for name, w in group["windows"].items():
            lines.append(
                f"| {name} | {w['total']} | {w['errors']} | {_fmt(w['error_rate'])} | {_fmt(w['p50_ms'])} "
                f"| {_fmt(w['p95_ms'])} | {_fmt(w['p99_ms'])} | {_fmt(w['burn_rate'])} |"
            )
        lines.append("")
    return "\n".join(lines).rstrip("\n") + "\n"
