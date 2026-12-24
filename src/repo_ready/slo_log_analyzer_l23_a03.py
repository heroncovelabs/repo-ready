"""Streaming JSONL service log analyzer with multi-window SLO alerts.

Pure standard library.  :class:`SloLogAnalyzer` consumes JSON Lines records
one at a time (:meth:`SloLogAnalyzer.ingest_lines`), groups them per
``(service, route)`` into :class:`~repo_ready.slo_windows_l23_a03.SlidingWindowAggregator`
instances, and evaluates multi-window burn-rate alerts.

A record is a JSON object with:

- ``timestamp``: POSIX seconds (finite number);
- ``service``: non-empty string;
- ``route``: non-empty string;
- ``latency_ms``: finite number >= 0;
- ``status``: integer HTTP status; ``>= 500`` counts as an error.

Lines that are blank are skipped.  Any other line that is not valid JSON, is
not an object, or misses or mistypes a field is counted in
``malformed`` together with its reason, and never aborts ingestion.

Alert policy (Google SRE multi-window, multi-burn-rate style):

- ``page``: the 5m and 1h burn rates both reach :data:`PAGE_BURN_RATE`
  (14.4) or the 1h and 6h burn rates both reach :data:`PAGE_BURN_RATE_SLOW`
  (6.0); the fast pair is checked first;
- ``ticket``: the 1h and 6h burn rates both reach :data:`TICKET_BURN_RATE`
  (1.0);
- otherwise no alert.

Windows without traffic have a burn rate of ``0.0`` and never alert.
:func:`build_digest` renders the alerts as deterministic Markdown or JSON.
"""

from __future__ import annotations

import json
import math
from dataclasses import dataclass, field
from typing import Any, Optional, Union

from repo_ready.slo_windows_l23_a03 import SlidingWindowAggregator, WindowStats

__all__ = [
    "PAGE",
    "TICKET",
    "PAGE_BURN_RATE",
    "PAGE_BURN_RATE_SLOW",
    "TICKET_BURN_RATE",
    "Alert",
    "MalformedRecord",
    "SloLogAnalyzer",
    "evaluate_alerts",
    "build_digest",
]

PAGE = "page"
TICKET = "ticket"
PAGE_BURN_RATE = 14.4
PAGE_BURN_RATE_SLOW = 6.0
TICKET_BURN_RATE = 1.0


@dataclass(frozen=True)
class Alert:
    """A burn-rate alert for one ``(service, route)`` group."""

    service: str
    route: str
    severity: str
    rule: str
    burn_rates: dict

    def to_dict(self) -> dict[str, Any]:
        return {
            "service": self.service,
            "route": self.route,
            "severity": self.severity,
            "rule": self.rule,
            "burn_rates": dict(self.burn_rates),
        }


@dataclass(frozen=True)
class MalformedRecord:
    """A skipped input line: its 1-based number and the reason."""

    line_number: int
    reason: str

    def to_dict(self) -> dict[str, Any]:
        return {"line_number": self.line_number, "reason": self.reason}


def _require_str(record: dict, key: str) -> str:
    value = record.get(key)
    if not isinstance(value, str) or not value.strip():
        raise ValueError(f"field {key!r} must be a non-empty string")
    return value.strip()


def _require_number(record: dict, key: str) -> float:
    value = record.get(key)
    if isinstance(value, bool) or not isinstance(value, (int, float)) or not math.isfinite(value):
        raise ValueError(f"field {key!r} must be a finite number")
    return float(value)


def parse_record(record: object) -> tuple[str, str, float, float, bool]:
    """Validate one decoded record; return ``(service, route, timestamp, latency_ms, is_error)``.

    Raises:
        ValueError: When the record is not an object or a field is invalid.
    """
    if not isinstance(record, dict):
        raise ValueError("record must be a JSON object")
    service = _require_str(record, "service")
    route = _require_str(record, "route")
    timestamp = _require_number(record, "timestamp")
    latency = _require_number(record, "latency_ms")
    if latency < 0:
        raise ValueError("field 'latency_ms' must be >= 0")
    status = record.get("status")
    if isinstance(status, bool) or not isinstance(status, int):
        raise ValueError("field 'status' must be an integer")
    return service, route, timestamp, latency, status >= 500


def evaluate_alerts(
    stats_by_window: dict[str, WindowStats], service: str = "", route: str = ""
) -> Optional[Alert]:
    """Return the alert implied by one group's window stats, or ``None``.

    ``stats_by_window`` must contain ``5m``, ``1h`` and ``6h`` entries.
    """
    rates = {name: stats.burn_rate for name, stats in stats_by_window.items()}
    short, mid, long_ = rates["5m"], rates["1h"], rates["6h"]
    # Fast-burn pair is checked before the slow pair so a page reports the
    # strongest rule that fired.
    if short >= PAGE_BURN_RATE and mid >= PAGE_BURN_RATE:
        return Alert(service, route, PAGE, "fast_burn", dict(rates))
    if mid >= PAGE_BURN_RATE_SLOW and long_ >= PAGE_BURN_RATE_SLOW:
        return Alert(service, route, PAGE, "slow_burn", dict(rates))
    if mid >= TICKET_BURN_RATE and long_ >= TICKET_BURN_RATE:
        return Alert(service, route, TICKET, "sustained_burn", dict(rates))
    return None


class SloLogAnalyzer:
    """Group JSONL service records per service and route and evaluate SLOs.

    Args:
        slo_target: Availability target in ``(0, 1)``.
        lateness_seconds: Out-of-order horizon passed to each aggregator.
    """

    def __init__(self, slo_target: float = 0.999, lateness_seconds: float = 60.0) -> None:
        # Validate eagerly by building a throwaway aggregator.
        SlidingWindowAggregator(slo_target, lateness_seconds)
        self.slo_target = slo_target
        self.lateness_seconds = lateness_seconds
        self.groups: dict[tuple[str, str], SlidingWindowAggregator] = {}
        self.malformed: list[MalformedRecord] = []
        self.accepted = 0
        self.blank_lines = 0
        self._line_number = 0

    def ingest_line(self, line: str) -> bool:
        """Ingest one JSONL line; return ``True`` when it was accepted."""
        self._line_number += 1
        text = line.strip()
        if not text:
            self.blank_lines += 1
            return False
        try:
            record = json.loads(text)
            service, route, ts, latency, is_error = parse_record(record)
        except (ValueError, TypeError) as exc:
            # json.JSONDecodeError is a ValueError; TypeError covers odd inputs.
            self.malformed.append(MalformedRecord(self._line_number, str(exc)))
            return False
        key = (service, route)
        aggregator = self.groups.get(key)
        if aggregator is None:
            aggregator = SlidingWindowAggregator(self.slo_target, self.lateness_seconds)
            self.groups[key] = aggregator
        aggregator.observe(ts, latency, is_error)
        self.accepted += 1
        return True

    def ingest_lines(self, lines: Any) -> int:
        """Ingest every line of an iterable (file object or list); return accepted count."""
        return sum(1 for line in lines if self.ingest_line(line))

    def late_dropped(self) -> int:
        """Total observations dropped as older than their lateness horizon."""
        return sum(agg.late_dropped for agg in self.groups.values())

    def evaluate(self, now: Optional[float] = None) -> list[Alert]:
        """Return sorted alerts for all groups.

        Pages come before tickets; ties are broken by service then route.
        """
        alerts: list[Alert] = []
        for (service, route) in sorted(self.groups):
            agg = self.groups[(service, route)]
            alert = evaluate_alerts(agg.windows_stats(now), service, route)
            if alert is not None:
                alerts.append(alert)
        order = {PAGE: 0, TICKET: 1}
        return sorted(alerts, key=lambda a: (order[a.severity], a.service, a.route))

    def snapshot(self, now: Optional[float] = None) -> dict[str, dict[str, WindowStats]]:
        """Return window stats per group, keyed by ``"service/route"``."""
        return {
            f"{service}/{route}": self.groups[(service, route)].windows_stats(now)
            for (service, route) in sorted(self.groups)
        }


def _format_rate(value: Optional[float]) -> str:
    return "n/a" if value is None else f"{value:.3f}"


def build_digest(analyzer: SloLogAnalyzer, now: Optional[float] = None, fmt: str = "markdown") -> str:
    """Render the incident digest of ``analyzer`` as ``"markdown"`` or ``"json"``.

    Output is deterministic: groups, alerts and keys are sorted, and no
    wall-clock time is included.  ``now`` defaults to the newest timestamp.

    Raises:
        ValueError: When ``fmt`` is not supported.
    """
    if fmt not in ("markdown", "json"):
        raise ValueError(f"fmt must be 'markdown' or 'json', got {fmt!r}")
    alerts = analyzer.evaluate(now)
    snapshot = analyzer.snapshot(now)
    if fmt == "json":
        payload = {
            "accepted": analyzer.accepted,
            "malformed": len(analyzer.malformed),
            "late_dropped": analyzer.late_dropped(),
            "alerts": [alert.to_dict() for alert in alerts],
            "groups": {
                key: {name: stats.to_dict() for name, stats in windows.items()}
                for key, windows in snapshot.items()
            },
            "malformed_records": [record.to_dict() for record in analyzer.malformed],
        }
        return json.dumps(payload, sort_keys=True, indent=2) + "\n"

    lines = ["# SLO incident digest", ""]
    lines.append(f"- Accepted records: {analyzer.accepted}")
    lines.append(f"- Malformed lines: {len(analyzer.malformed)}")
    lines.append(f"- Late observations dropped: {analyzer.late_dropped()}")
    lines.append("")
    lines.append("## Alerts")
    lines.append("")
    if not alerts:
        lines.append("No alerts.")
    else:
        lines.append("| Severity | Service | Route | Rule |")
        lines.append("| --- | --- | --- | --- |")
        for alert in alerts:
            lines.append(f"| {alert.severity} | {alert.service} | {alert.route} | {alert.rule} |")
    lines.append("")
    lines.append("## Groups")
    lines.append("")
    for key, windows in snapshot.items():
        lines.append(f"### {key}")
        lines.append("")
        lines.append("| Window | Requests | Errors | p50 ms | p95 ms | p99 ms | Burn rate |")
        lines.append("| --- | --- | --- | --- | --- | --- | --- |")
        for name, stats in windows.items():
            lines.append(
                f"| {name} | {stats.requests} | {stats.errors} | {_format_rate(stats.p50_ms)} "
                f"| {_format_rate(stats.p95_ms)} | {_format_rate(stats.p99_ms)} "
                f"| {_format_rate(stats.burn_rate)} |"
            )
        lines.append("")
    if analyzer.malformed:
        lines.append("## Malformed lines")
        lines.append("")
        for record in analyzer.malformed:
            lines.append(f"- line {record.line_number}: {record.reason}")
        lines.append("")
    return "\n".join(lines)
