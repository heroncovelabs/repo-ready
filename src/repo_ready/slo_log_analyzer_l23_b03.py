"""Streaming JSONL service log analyzer with multi-window burn-rate alerts.

Pure standard library.  :func:`analyze_lines` consumes an iterable of JSONL
lines one at a time (a file object works) and groups samples per
``(service, route)`` in :class:`~repo_ready.slo_windows_l23_b03.SlidingWindowAggregator`
instances.  Each record must be a JSON object with:

- ``timestamp``: epoch seconds (number) or an ISO-8601 string with timezone;
- ``service`` and ``route``: non-empty strings;
- ``latency_ms``: a finite, non-negative number;
- ``status``: an integer HTTP status; ``>= 500`` counts as an error.

Lines that are not valid JSON or violate the schema are counted per reason in
:attr:`AnalysisResult.malformed` instead of raising; blank lines are skipped.
Samples older than the per-series lateness horizon are counted as late.

:func:`evaluate_alerts` applies the multi-window, multi-burn-rate rules in
:data:`DEFAULT_ALERT_RULES`: a rule fires only when both its long and short
window burn the budget at least ``threshold`` times faster than allowed, and
each series reports its most severe firing rule (``page`` over ``ticket``).
:func:`build_digest`, :func:`render_json` and :func:`render_markdown` produce
incident digests whose output depends only on the input lines and config.
"""

from __future__ import annotations

import json
import math
from collections.abc import Iterable, Mapping
from dataclasses import dataclass, field
from datetime import datetime

from repo_ready.slo_windows_l23_b03 import WINDOWS, SlidingWindowAggregator, WindowStats

__all__ = [
    "DEFAULT_ALERT_RULES",
    "SEVERITIES",
    "Alert",
    "AlertRule",
    "AnalysisResult",
    "AnalyzerConfig",
    "analyze_lines",
    "build_digest",
    "evaluate_alerts",
    "render_json",
    "render_markdown",
]

#: Severities, most severe first.
SEVERITIES: tuple[str, ...] = ("page", "ticket")


@dataclass(frozen=True)
class AlertRule:
    """Fire ``severity`` when both windows burn at least ``threshold``."""

    severity: str
    long_window: str
    short_window: str
    threshold: float


#: Multi-window burn-rate rules after the Google SRE workbook.
DEFAULT_ALERT_RULES: tuple[AlertRule, ...] = (
    AlertRule("page", "1h", "5m", 14.4),
    AlertRule("ticket", "6h", "1h", 6.0),
)


@dataclass(frozen=True)
class AnalyzerConfig:
    slo_target: float = 0.999
    lateness_s: float = 60.0
    rules: tuple[AlertRule, ...] = DEFAULT_ALERT_RULES


Key = tuple[str, str]


@dataclass
class AnalysisResult:
    """Outcome of one :func:`analyze_lines` run."""

    config: AnalyzerConfig
    series: dict[Key, SlidingWindowAggregator] = field(default_factory=dict)
    total_lines: int = 0
    accepted: int = 0
    malformed: dict[str, int] = field(default_factory=dict)
    max_timestamp: float | None = None

    @property
    def malformed_total(self) -> int:
        return sum(self.malformed.values())

    @property
    def late_total(self) -> int:
        return sum(aggregator.late_events for aggregator in self.series.values())

    def window_stats(self, key: Key, now: float) -> dict[str, WindowStats]:
        aggregator = self.series[key]
        return {name: aggregator.stats(name, now, self.config.slo_target) for name in WINDOWS}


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

    def to_dict(self) -> dict[str, object]:
        return {
            "service": self.service,
            "route": self.route,
            "severity": self.severity,
            "long_window": self.long_window,
            "short_window": self.short_window,
            "long_burn_rate": self.long_burn_rate,
            "short_burn_rate": self.short_burn_rate,
            "threshold": self.threshold,
        }


class _MalformedRecord(ValueError):
    """Raised by :func:`_parse_record` with the malformation reason."""


def _parse_timestamp(value: object) -> float:
    if isinstance(value, (int, float)) and not isinstance(value, bool):
        if not math.isfinite(value):
            raise _MalformedRecord("invalid_timestamp")
        return float(value)
    if isinstance(value, str):
        try:
            parsed = datetime.fromisoformat(value)
        except ValueError:
            raise _MalformedRecord("invalid_timestamp") from None
        if parsed.tzinfo is None:
            raise _MalformedRecord("invalid_timestamp")
        return parsed.timestamp()
    raise _MalformedRecord("invalid_timestamp")


def _parse_record(line: str) -> tuple[Key, float, float, bool]:
    try:
        record = json.loads(line)
    except json.JSONDecodeError:
        raise _MalformedRecord("invalid_json") from None
    if not isinstance(record, dict):
        raise _MalformedRecord("not_an_object")
    for name in ("timestamp", "service", "route", "latency_ms", "status"):
        if name not in record:
            raise _MalformedRecord(f"missing_{name}")
    timestamp = _parse_timestamp(record["timestamp"])
    service, route = record["service"], record["route"]
    if not isinstance(service, str) or not service:
        raise _MalformedRecord("invalid_service")
    if not isinstance(route, str) or not route:
        raise _MalformedRecord("invalid_route")
    latency = record["latency_ms"]
    if (
        isinstance(latency, bool)
        or not isinstance(latency, (int, float))
        or not math.isfinite(latency)
        or latency < 0
    ):
        raise _MalformedRecord("invalid_latency_ms")
    status = record["status"]
    if isinstance(status, bool) or not isinstance(status, int):
        raise _MalformedRecord("invalid_status")
    return (service, route), timestamp, float(latency), status >= 500


def analyze_lines(lines: Iterable[str], config: AnalyzerConfig | None = None) -> AnalysisResult:
    """Stream JSONL ``lines`` into per-``(service, route)`` aggregators."""
    result = AnalysisResult(config=config or AnalyzerConfig())
    for line in lines:
        result.total_lines += 1
        if not line.strip():
            continue
        try:
            key, timestamp, latency, is_error = _parse_record(line)
        except _MalformedRecord as exc:
            reason = str(exc)
            result.malformed[reason] = result.malformed.get(reason, 0) + 1
            continue
        aggregator = result.series.get(key)
        if aggregator is None:
            aggregator = result.series[key] = SlidingWindowAggregator(result.config.lateness_s)
        if aggregator.add(timestamp, latency, is_error):
            result.accepted += 1
            if result.max_timestamp is None or timestamp > result.max_timestamp:
                result.max_timestamp = timestamp
    return result


def evaluate_alerts(
    stats: Mapping[Key, Mapping[str, WindowStats]], rules: Iterable[AlertRule]
) -> list[Alert]:
    """Return the most severe firing rule per series, sorted by severity then key."""
    ordered_rules = sorted(rules, key=lambda rule: SEVERITIES.index(rule.severity))
    alerts: list[Alert] = []
    for (service, route), windows in stats.items():
        for rule in ordered_rules:
            long_burn = windows[rule.long_window].burn_rate
            short_burn = windows[rule.short_window].burn_rate
            if long_burn >= rule.threshold and short_burn >= rule.threshold:
                alerts.append(
                    Alert(
                        service=service,
                        route=route,
                        severity=rule.severity,
                        long_window=rule.long_window,
                        short_window=rule.short_window,
                        long_burn_rate=long_burn,
                        short_burn_rate=short_burn,
                        threshold=rule.threshold,
                    )
                )
                break
    alerts.sort(key=lambda alert: (SEVERITIES.index(alert.severity), alert.service, alert.route))
    return alerts


def build_digest(result: AnalysisResult, now: float | None = None) -> dict[str, object]:
    """Summarise ``result`` at ``now`` (default: the newest accepted timestamp)."""
    if now is None:
        now = result.max_timestamp if result.max_timestamp is not None else 0.0
    stats = {key: result.window_stats(key, now) for key in sorted(result.series)}
    alerts = evaluate_alerts(stats, result.config.rules)
    return {
        "evaluated_at": now,
        "slo_target": result.config.slo_target,
        "lateness_s": result.config.lateness_s,
        "lines": {
            "total": result.total_lines,
            "accepted": result.accepted,
            "late": result.late_total,
            "malformed": result.malformed_total,
            "malformed_by_reason": dict(sorted(result.malformed.items())),
        },
        "alerts": [alert.to_dict() for alert in alerts],
        "series": [
            {
                "service": service,
                "route": route,
                "windows": {name: window.to_dict() for name, window in windows.items()},
            }
            for (service, route), windows in stats.items()
        ],
    }


def render_json(digest: Mapping[str, object]) -> str:
    return json.dumps(digest, indent=2, sort_keys=True) + "\n"


def _fmt(value: float | None, digits: int = 2) -> str:
    return "-" if value is None else f"{value:.{digits}f}"


def render_markdown(digest: Mapping[str, object]) -> str:
    lines_info = digest["lines"]
    out = [
        "# SLO incident digest",
        "",
        f"- Evaluated at: {digest['evaluated_at']}",
        f"- SLO target: {digest['slo_target']}",
        f"- Lines: {lines_info['total']} total, {lines_info['accepted']} accepted, "
        f"{lines_info['late']} late, {lines_info['malformed']} malformed",
    ]
    for reason, count in lines_info["malformed_by_reason"].items():
        out.append(f"  - {reason}: {count}")
    out += ["", "## Alerts", ""]
    if digest["alerts"]:
        out += [
            "| Severity | Service | Route | Long burn | Short burn | Threshold |",
            "| --- | --- | --- | --- | --- | --- |",
        ]
        for alert in digest["alerts"]:
            out.append(
                f"| {alert['severity'].upper()} | {alert['service']} | {alert['route']} "
                f"| {alert['long_window']}: {_fmt(alert['long_burn_rate'])} "
                f"| {alert['short_window']}: {_fmt(alert['short_burn_rate'])} "
                f"| {_fmt(alert['threshold'])} |"
            )
    else:
        out.append("No alerts firing.")
    out += [
        "",
        "## Series",
        "",
        "| Service | Route | Window | Requests | Errors | Error rate | Burn rate | p50 ms | p95 ms | p99 ms |",
        "| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |",
    ]
    for series in digest["series"]:
        for name, window in series["windows"].items():
            out.append(
                f"| {series['service']} | {series['route']} | {name} | {window['total']} "
                f"| {window['errors']} | {_fmt(window['error_rate'], 4)} | {_fmt(window['burn_rate'])} "
                f"| {_fmt(window['p50_ms'])} | {_fmt(window['p95_ms'])} | {_fmt(window['p99_ms'])} |"
            )
    return "\n".join(out) + "\n"
