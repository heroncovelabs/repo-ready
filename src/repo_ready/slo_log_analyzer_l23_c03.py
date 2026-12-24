"""Streaming JSONL service-log analyzer with multi-window burn-rate alerts.

Pure standard library.  :func:`analyze_lines` consumes an iterable of JSONL
lines one at a time (it never materialises the whole stream) and groups
request observations per ``(service, route)`` in a
:class:`~repo_ready.slo_windows_l23_c03.MultiWindowAggregator`.

Each record is a JSON object with:

- ``ts``: epoch seconds (number) or an ISO-8601 string (``Z`` or an offset;
  a naive string is taken as UTC);
- ``service`` and ``route``: non-empty strings;
- ``latency_ms``: a finite non-negative number;
- ``status`` (HTTP status integer, ``>= 500`` counts as an error) and/or
  ``error`` (boolean, overrides ``status``).

Blank lines are skipped.  Anything else that cannot be used is counted in
:attr:`AnalysisResult.malformed` by reason and never raises.  Records older
than the lateness horizon are counted in :attr:`AnalysisResult.late_dropped`.

Alerts follow the multi-window, multi-burn-rate pattern: every
:class:`AlertRule` names a long and a short window and fires only when *both*
burn rates reach its threshold.  The default rules page on a fast burn
(``1h`` and ``5m`` at ``14.4``) and open a ticket on a slow burn (``6h`` and
``1h`` at ``6.0``); a group that pages does not also get a ticket.

All windows are evaluated at the global watermark (the newest accepted
timestamp), so a group that went quiet is reported with zero-traffic windows.
:func:`render_markdown` and :func:`render_json` produce byte-identical output
for identical input.
"""

from __future__ import annotations

import json
import math
from collections import Counter
from collections.abc import Iterable, Mapping, Sequence
from dataclasses import dataclass, field
from datetime import datetime, timezone
from pathlib import Path

from repo_ready.slo_windows_l23_c03 import (
    DEFAULT_LATENESS_S,
    DEFAULT_SLO_TARGET,
    WINDOWS,
    MultiWindowAggregator,
    WindowStats,
)

SEVERITIES: tuple[str, ...] = ("page", "ticket")
_BURN_EPSILON = 1e-9
MALFORMED_REASONS: tuple[str, ...] = (
    "invalid_json",
    "not_object",
    "bad_timestamp",
    "bad_service",
    "bad_route",
    "bad_latency",
    "bad_status",
)


@dataclass(frozen=True)
class AlertRule:
    """Fire ``severity`` when both windows burn at ``threshold`` or faster."""

    severity: str
    long_window: str
    short_window: str
    threshold: float

    def __post_init__(self) -> None:
        if self.severity not in SEVERITIES:
            raise ValueError(f"severity must be one of {SEVERITIES}")
        if not self.threshold > 0:
            raise ValueError("threshold must be positive")


DEFAULT_RULES: tuple[AlertRule, ...] = (
    AlertRule("page", "1h", "5m", 14.4),
    AlertRule("ticket", "6h", "1h", 6.0),
)


@dataclass(frozen=True)
class AnalyzerConfig:
    slo_target: float = DEFAULT_SLO_TARGET
    lateness_s: float = DEFAULT_LATENESS_S
    windows: Mapping[str, int] = field(default_factory=lambda: dict(WINDOWS))
    rules: Sequence[AlertRule] = DEFAULT_RULES

    def __post_init__(self) -> None:
        if not 0 < self.slo_target < 1:
            raise ValueError("slo_target must be in (0, 1)")
        if self.lateness_s < 0:
            raise ValueError("lateness_s must be non-negative")
        for rule in self.rules:
            for name in (rule.long_window, rule.short_window):
                if name not in self.windows:
                    raise ValueError(f"rule references unknown window {name!r}")


@dataclass(frozen=True)
class LogRecord:
    timestamp: float
    service: str
    route: str
    latency_ms: float
    is_error: bool


class MalformedRecord(ValueError):
    """Raised by :func:`parse_record`; ``reason`` is in :data:`MALFORMED_REASONS`."""

    def __init__(self, reason: str) -> None:
        super().__init__(reason)
        self.reason = reason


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

    def to_dict(self) -> dict:
        return {
            "severity": self.severity,
            "service": self.service,
            "route": self.route,
            "long_window": self.long_window,
            "short_window": self.short_window,
            "threshold": self.threshold,
            "long_burn_rate": _round(self.long_burn_rate),
            "short_burn_rate": _round(self.short_burn_rate),
        }


@dataclass
class AnalysisResult:
    config: AnalyzerConfig
    groups: dict[tuple[str, str], MultiWindowAggregator]
    lines_read: int = 0
    records: int = 0
    late_dropped: int = 0
    malformed: Counter = field(default_factory=Counter)
    watermark: float | None = None

    @property
    def malformed_total(self) -> int:
        return sum(self.malformed.values())

    def window_stats(self) -> dict[tuple[str, str], dict[str, WindowStats]]:
        now = self.watermark if self.watermark is not None else 0.0
        return {key: self.groups[key].snapshot(now) for key in sorted(self.groups)}

    def alerts(self) -> list[Alert]:
        return evaluate_alerts(self.window_stats(), self.config.rules)


def _parse_timestamp(value: object) -> float:
    if isinstance(value, bool):
        raise MalformedRecord("bad_timestamp")
    if isinstance(value, (int, float)):
        ts = float(value)
    elif isinstance(value, str) and value.strip():
        text = value.strip()
        if text.endswith(("Z", "z")):
            text = text[:-1] + "+00:00"
        try:
            parsed = datetime.fromisoformat(text)
        except ValueError:
            raise MalformedRecord("bad_timestamp") from None
        if parsed.tzinfo is None:
            parsed = parsed.replace(tzinfo=timezone.utc)
        ts = parsed.timestamp()
    else:
        raise MalformedRecord("bad_timestamp")
    if not math.isfinite(ts):
        raise MalformedRecord("bad_timestamp")
    return ts


def parse_record(line: str) -> LogRecord:
    """Parse one JSONL line; raise :class:`MalformedRecord` if unusable."""
    try:
        data = json.loads(line)
    except (ValueError, RecursionError):
        raise MalformedRecord("invalid_json") from None
    if not isinstance(data, dict):
        raise MalformedRecord("not_object")
    timestamp = _parse_timestamp(data.get("ts"))
    service = data.get("service")
    if not isinstance(service, str) or not service.strip():
        raise MalformedRecord("bad_service")
    route = data.get("route")
    if not isinstance(route, str) or not route.strip():
        raise MalformedRecord("bad_route")
    latency = data.get("latency_ms")
    if (
        isinstance(latency, bool)
        or not isinstance(latency, (int, float))
        or not math.isfinite(latency)
        or latency < 0
    ):
        raise MalformedRecord("bad_latency")
    error = data.get("error")
    status = data.get("status")
    if error is not None and not isinstance(error, bool):
        raise MalformedRecord("bad_status")
    if status is not None and (isinstance(status, bool) or not isinstance(status, int) or not 100 <= status <= 599):
        raise MalformedRecord("bad_status")
    if error is None and status is None:
        raise MalformedRecord("bad_status")
    is_error = error if error is not None else status >= 500
    return LogRecord(timestamp, service.strip(), route.strip(), float(latency), is_error)


def analyze_lines(lines: Iterable[str], config: AnalyzerConfig | None = None) -> AnalysisResult:
    """Stream ``lines`` into per-``(service, route)`` aggregators."""
    config = config or AnalyzerConfig()
    result = AnalysisResult(config=config, groups={})
    for line in lines:
        result.lines_read += 1
        if isinstance(line, bytes):
            try:
                line = line.decode("utf-8")
            except UnicodeDecodeError:
                result.malformed["invalid_json"] += 1
                continue
        if not line.strip():
            continue
        try:
            record = parse_record(line)
        except MalformedRecord as exc:
            result.malformed[exc.reason] += 1
            continue
        # Lateness is judged against the global watermark, not only the group's.
        if result.watermark is not None and record.timestamp < result.watermark - config.lateness_s:
            result.late_dropped += 1
            continue
        key = (record.service, record.route)
        aggregator = result.groups.get(key)
        if aggregator is None:
            aggregator = MultiWindowAggregator(
                config.windows, slo_target=config.slo_target, lateness_s=config.lateness_s
            )
            result.groups[key] = aggregator
        if aggregator.add(record.timestamp, record.latency_ms, record.is_error):
            result.records += 1
            if result.watermark is None or record.timestamp > result.watermark:
                result.watermark = record.timestamp
        else:
            result.late_dropped += 1
    return result


def analyze_file(path: str | Path, config: AnalyzerConfig | None = None) -> AnalysisResult:
    """Stream a JSONL file from disk through :func:`analyze_lines`."""
    with open(path, encoding="utf-8", errors="replace") as handle:
        return analyze_lines(handle, config)


def evaluate_alerts(
    stats: Mapping[tuple[str, str], Mapping[str, WindowStats]],
    rules: Sequence[AlertRule] = DEFAULT_RULES,
) -> list[Alert]:
    """Return at most one alert per group, the most severe that fires."""
    alerts: list[Alert] = []
    ordered_rules = sorted(rules, key=lambda rule: (SEVERITIES.index(rule.severity), -rule.threshold))
    for key in sorted(stats):
        windows = stats[key]
        for rule in ordered_rules:
            long_burn = windows[rule.long_window].burn_rate
            short_burn = windows[rule.short_window].burn_rate
            # Tolerate float noise so a burn exactly at the threshold fires.
            floor = rule.threshold - _BURN_EPSILON * rule.threshold
            if long_burn >= floor and short_burn >= floor:
                alerts.append(
                    Alert(rule.severity, key[0], key[1], rule.long_window, rule.short_window,
                          rule.threshold, long_burn, short_burn)
                )
                break
    return alerts


def _round(value: float | None) -> float | None:
    return None if value is None else round(value, 6)


def _format_ts(ts: float | None) -> str | None:
    if ts is None:
        return None
    return datetime.fromtimestamp(ts, tz=timezone.utc).isoformat().replace("+00:00", "Z")


def build_digest(result: AnalysisResult) -> dict:
    """Return the JSON-serialisable incident digest."""
    stats = result.window_stats()
    alerts = evaluate_alerts(stats, result.config.rules)
    groups = []
    for (service, route), windows in stats.items():
        groups.append({
            "service": service,
            "route": route,
            "windows": {
                name: {
                    "requests": s.requests,
                    "errors": s.errors,
                    "error_rate": _round(s.error_rate),
                    "burn_rate": _round(s.burn_rate),
                    "p50": _round(s.p50),
                    "p95": _round(s.p95),
                    "p99": _round(s.p99),
                }
                for name, s in windows.items()
            },
        })
    return {
        "evaluated_at": _format_ts(result.watermark),
        "slo_target": result.config.slo_target,
        "lateness_s": result.config.lateness_s,
        "summary": {
            "lines_read": result.lines_read,
            "records": result.records,
            "late_dropped": result.late_dropped,
            "malformed_total": result.malformed_total,
            "malformed": {reason: result.malformed[reason] for reason in sorted(result.malformed)},
            "pages": sum(1 for a in alerts if a.severity == "page"),
            "tickets": sum(1 for a in alerts if a.severity == "ticket"),
        },
        "alerts": [alert.to_dict() for alert in alerts],
        "groups": groups,
    }


def render_json(result: AnalysisResult) -> str:
    return json.dumps(build_digest(result), indent=2, sort_keys=True) + "\n"


def _cell(value: object) -> str:
    if value is None:
        return "-"
    if isinstance(value, float):
        return f"{value:.2f}"
    return str(value)


def render_markdown(result: AnalysisResult) -> str:
    digest = build_digest(result)
    summary = digest["summary"]
    out = [
        "# SLO Incident Digest",
        "",
        f"- Evaluated at: {digest['evaluated_at'] or 'n/a'}",
        f"- SLO target: {digest['slo_target']}",
        f"- Records: {summary['records']} (lines read: {summary['lines_read']})",
        f"- Late dropped: {summary['late_dropped']}",
        f"- Malformed: {summary['malformed_total']}",
    ]
    for reason, count in summary["malformed"].items():
        out.append(f"  - {reason}: {count}")
    out += ["", "## Alerts", ""]
    if digest["alerts"]:
        out += ["| Severity | Service | Route | Windows | Burn (long/short) | Threshold |",
                "| --- | --- | --- | --- | --- | --- |"]
        for alert in digest["alerts"]:
            out.append(
                f"| {alert['severity'].upper()} | {alert['service']} | {alert['route']} | "
                f"{alert['long_window']}+{alert['short_window']} | "
                f"{_cell(alert['long_burn_rate'])}/{_cell(alert['short_burn_rate'])} | "
                f"{_cell(alert['threshold'])} |"
            )
    else:
        out.append("No alerts firing.")
    out += ["", "## Groups", ""]
    if not digest["groups"]:
        out.append("No traffic.")
    for group in digest["groups"]:
        out += [f"### {group['service']} {group['route']}", "",
                "| Window | Requests | Errors | Burn | p50 | p95 | p99 |",
                "| --- | --- | --- | --- | --- | --- | --- |"]
        for name, w in group["windows"].items():
            out.append(
                f"| {name} | {w['requests']} | {w['errors']} | {_cell(w['burn_rate'])} | "
                f"{_cell(w['p50'])} | {_cell(w['p95'])} | {_cell(w['p99'])} |"
            )
        out.append("")
    return "\n".join(out).rstrip("\n") + "\n"
