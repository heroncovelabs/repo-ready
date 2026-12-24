"""Streaming JSONL service log analyzer with multi-window burn-rate SLO alerts.

Pure standard library.  :class:`SloLogAnalyzer` consumes JSONL lines one at a
time, so arbitrarily large logs stream through in bounded memory.  Each line
is a JSON object with:

- ``ts``: epoch seconds (number) or an ISO 8601 string (``Z`` or an offset;
  naive strings are read as UTC);
- ``service`` and ``route``: non-empty strings used as the grouping key;
- ``latency_ms``: a finite, non-negative number;
- ``status``: an integer HTTP status in ``100..599``; ``5xx`` counts as an
  error against the SLO.

Blank lines are skipped.  Lines that are not valid JSON objects or break any
field rule are counted as malformed (with a per-reason tally) and never raise.
Events older than the group's lateness horizon are counted as late and
dropped; see :class:`~repo_ready.slo_windows_l23_c03.SlidingWindowAggregator`.

:meth:`SloLogAnalyzer.evaluate_alerts` applies :data:`DEFAULT_ALERT_RULES`, the
multi-window burn-rate policy: a rule fires only when both its long and short
window burn at or above the threshold, so alerts start fast and stop soon
after recovery.  Each service/route raises at most one alert, the first rule
that fires in rule order (``page`` before ``ticket``).

:meth:`SloLogAnalyzer.build_digest` returns a plain dict that
:func:`render_json` and :func:`render_markdown` turn into byte-identical
output for identical input.  Groups are sorted by service then route and
alerts by severity, service and route.
"""

from __future__ import annotations

import json
import math
from collections.abc import Iterable
from dataclasses import asdict, dataclass
from datetime import datetime, timezone
from typing import Any

from repo_ready.slo_windows_l23_c03 import WINDOWS, SlidingWindowAggregator, WindowStats

__all__ = [
    "DEFAULT_ALERT_RULES",
    "PAGE",
    "TICKET",
    "Alert",
    "AlertRule",
    "SloLogAnalyzer",
    "render_json",
    "render_markdown",
]

PAGE = "page"
TICKET = "ticket"
_SEVERITY_ORDER = {PAGE: 0, TICKET: 1}


@dataclass(frozen=True)
class AlertRule:
    """Fire ``severity`` when both windows burn at least ``burn_rate_threshold``."""

    severity: str
    long_window: str
    short_window: str
    burn_rate_threshold: float


#: Multi-window burn-rate rules, in evaluation order.  A 14.4x burn spends 2%
#: of a 30-day budget in one hour; a 6x burn spends 5% in six hours.
DEFAULT_ALERT_RULES: tuple[AlertRule, ...] = (
    AlertRule(PAGE, long_window="1h", short_window="5m", burn_rate_threshold=14.4),
    AlertRule(TICKET, long_window="6h", short_window="1h", burn_rate_threshold=6.0),
)


@dataclass(frozen=True)
class Alert:
    """A fired :class:`AlertRule` for one service/route."""

    severity: str
    service: str
    route: str
    long_window: str
    short_window: str
    long_burn_rate: float
    short_burn_rate: float
    burn_rate_threshold: float

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


class _MalformedRecord(ValueError):
    """Raised internally when a log line breaks a field rule."""


def _parse_timestamp(value: Any) -> float:
    if isinstance(value, (int, float)) and not isinstance(value, bool):
        if not math.isfinite(value):
            raise _MalformedRecord("invalid_ts")
        return float(value)
    if isinstance(value, str):
        text = value[:-1] + "+00:00" if value.endswith("Z") else value
        try:
            parsed = datetime.fromisoformat(text)
        except ValueError:
            raise _MalformedRecord("invalid_ts") from None
        if parsed.tzinfo is None:
            parsed = parsed.replace(tzinfo=timezone.utc)
        return parsed.timestamp()
    raise _MalformedRecord("invalid_ts")


def _parse_record(line: str) -> tuple[str, str, float, float, bool]:
    try:
        record = json.loads(line)
    except json.JSONDecodeError:
        raise _MalformedRecord("invalid_json") from None
    if not isinstance(record, dict):
        raise _MalformedRecord("not_an_object")
    timestamp = _parse_timestamp(record.get("ts"))
    service = record.get("service")
    route = record.get("route")
    if not isinstance(service, str) or not service:
        raise _MalformedRecord("invalid_service")
    if not isinstance(route, str) or not route:
        raise _MalformedRecord("invalid_route")
    latency = record.get("latency_ms")
    if (
        not isinstance(latency, (int, float))
        or isinstance(latency, bool)
        or not math.isfinite(latency)
        or latency < 0
    ):
        raise _MalformedRecord("invalid_latency_ms")
    status = record.get("status")
    if not isinstance(status, int) or isinstance(status, bool) or not 100 <= status <= 599:
        raise _MalformedRecord("invalid_status")
    return service, route, timestamp, float(latency), status >= 500


class SloLogAnalyzer:
    """Ingest JSONL log lines and evaluate per service/route SLO burn rates."""

    def __init__(
        self,
        slo_target: float = 0.999,
        lateness_s: float = 300.0,
        rules: tuple[AlertRule, ...] = DEFAULT_ALERT_RULES,
    ) -> None:
        # Validate eagerly so a bad configuration fails before any ingestion.
        SlidingWindowAggregator(slo_target, lateness_s)
        for rule in rules:
            if rule.long_window not in WINDOWS or rule.short_window not in WINDOWS:
                raise ValueError(f"unknown window in alert rule {rule!r}")
        self.slo_target = slo_target
        self.lateness_s = lateness_s
        self.rules = rules
        self.lines = 0
        self.accepted = 0
        self.blank = 0
        self.late = 0
        self.malformed = 0
        self.malformed_reasons: dict[str, int] = {}
        self._groups: dict[tuple[str, str], SlidingWindowAggregator] = {}

    def ingest_line(self, line: str) -> str:
        """Ingest one line; return ``accepted``, ``blank``, ``late`` or ``malformed``."""
        self.lines += 1
        if not line.strip():
            self.blank += 1
            return "blank"
        try:
            service, route, timestamp, latency, is_error = _parse_record(line)
        except _MalformedRecord as exc:
            reason = str(exc)
            self.malformed += 1
            self.malformed_reasons[reason] = self.malformed_reasons.get(reason, 0) + 1
            return "malformed"
        group = self._groups.get((service, route))
        if group is None:
            group = SlidingWindowAggregator(self.slo_target, self.lateness_s)
            self._groups[(service, route)] = group
        if not group.add(timestamp, latency, is_error):
            self.late += 1
            return "late"
        self.accepted += 1
        return "accepted"

    def ingest(self, lines: Iterable[str]) -> None:
        """Ingest every line from an iterable such as an open text file."""
        for line in lines:
            self.ingest_line(line)

    def latest_timestamp(self) -> float | None:
        """Return the newest accepted timestamp across all groups, if any."""
        watermarks = [g.watermark for g in self._groups.values() if g.watermark is not None]
        return max(watermarks) if watermarks else None

    def _resolve_now(self, now: float | None) -> float | None:
        return self.latest_timestamp() if now is None else now

    def _snapshots(self, now: float) -> list[tuple[str, str, dict[str, WindowStats]]]:
        return [
            (service, route, self._groups[(service, route)].snapshot(now))
            for service, route in sorted(self._groups)
        ]

    def evaluate_alerts(self, now: float | None = None) -> list[Alert]:
        """Return fired alerts at ``now`` (default: the newest accepted timestamp)."""
        resolved = self._resolve_now(now)
        if resolved is None:
            return []
        alerts = []
        for service, route, snapshot in self._snapshots(resolved):
            for rule in self.rules:
                long_burn = snapshot[rule.long_window].burn_rate
                short_burn = snapshot[rule.short_window].burn_rate
                if long_burn >= rule.burn_rate_threshold and short_burn >= rule.burn_rate_threshold:
                    alerts.append(
                        Alert(
                            severity=rule.severity,
                            service=service,
                            route=route,
                            long_window=rule.long_window,
                            short_window=rule.short_window,
                            long_burn_rate=long_burn,
                            short_burn_rate=short_burn,
                            burn_rate_threshold=rule.burn_rate_threshold,
                        )
                    )
                    break
        alerts.sort(key=lambda a: (_SEVERITY_ORDER.get(a.severity, len(_SEVERITY_ORDER)), a.service, a.route))
        return alerts

    def build_digest(self, now: float | None = None) -> dict[str, Any]:
        """Return the incident digest as a JSON-serialisable dict."""
        resolved = self._resolve_now(now)
        groups = []
        if resolved is not None:
            for service, route, snapshot in self._snapshots(resolved):
                groups.append(
                    {
                        "service": service,
                        "route": route,
                        "windows": {label: stats.to_dict() for label, stats in snapshot.items()},
                    }
                )
        return {
            "evaluated_at": resolved,
            "slo_target": self.slo_target,
            "lateness_s": self.lateness_s,
            "ingestion": {
                "lines": self.lines,
                "accepted": self.accepted,
                "blank": self.blank,
                "late": self.late,
                "malformed": self.malformed,
                "malformed_reasons": dict(sorted(self.malformed_reasons.items())),
            },
            "alerts": [alert.to_dict() for alert in self.evaluate_alerts(resolved)],
            "groups": groups,
        }


def render_json(digest: dict[str, Any]) -> str:
    """Render a digest as stable, indented JSON with sorted keys."""
    return json.dumps(digest, indent=2, sort_keys=True) + "\n"


def _format_ms(value: float | None) -> str:
    return "-" if value is None else f"{value:.1f}"


def _format_time(timestamp: float | None) -> str:
    if timestamp is None:
        return "n/a (no events)"
    moment = datetime.fromtimestamp(timestamp, tz=timezone.utc)
    return moment.isoformat().replace("+00:00", "Z")


def render_markdown(digest: dict[str, Any]) -> str:
    """Render a digest as a Markdown incident report."""
    ingestion = digest["ingestion"]
    lines = [
        "# SLO incident digest",
        "",
        f"- Evaluated at: {_format_time(digest['evaluated_at'])}",
        f"- SLO target: {digest['slo_target'] * 100:.3f}%",
        f"- Lateness horizon: {digest['lateness_s']:g}s",
        (
            f"- Lines: {ingestion['lines']} (accepted {ingestion['accepted']}, "
            f"malformed {ingestion['malformed']}, late {ingestion['late']}, "
            f"blank {ingestion['blank']})"
        ),
    ]
    for reason, count in ingestion["malformed_reasons"].items():
        lines.append(f"  - {reason}: {count}")
    lines += ["", "## Alerts", ""]
    if digest["alerts"]:
        lines += [
            "| Severity | Service | Route | Windows | Long burn | Short burn | Threshold |",
            "| --- | --- | --- | --- | ---: | ---: | ---: |",
        ]
        for alert in digest["alerts"]:
            lines.append(
                f"| {alert['severity'].upper()} | {alert['service']} | {alert['route']} "
                f"| {alert['long_window']}/{alert['short_window']} "
                f"| {alert['long_burn_rate']:.2f} | {alert['short_burn_rate']:.2f} "
                f"| {alert['burn_rate_threshold']:.2f} |"
            )
    else:
        lines.append("No alerts firing.")
    lines += ["", "## Services"]
    if not digest["groups"]:
        lines += ["", "No traffic recorded."]
    for group in digest["groups"]:
        lines += [
            "",
            f"### {group['service']} {group['route']}",
            "",
            "| Window | Requests | Errors | Error rate | Burn rate | p50 ms | p95 ms | p99 ms |",
            "| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |",
        ]
        for label, stats in group["windows"].items():
            lines.append(
                f"| {label} | {stats['requests']} | {stats['errors']} "
                f"| {stats['error_rate'] * 100:.2f}% | {stats['burn_rate']:.2f} "
                f"| {_format_ms(stats['p50_ms'])} | {_format_ms(stats['p95_ms'])} "
                f"| {_format_ms(stats['p99_ms'])} |"
            )
    return "\n".join(lines) + "\n"
