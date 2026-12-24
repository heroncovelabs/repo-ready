"""Streaming JSONL service-log analyzer with multi-window burn-rate alerts.

Pure standard library.  :func:`analyze_lines` (or :class:`LogAnalyzer` fed
line by line) reads JSON Lines records shaped like::

    {"ts": 1700000000.5, "service": "api", "route": "/orders",
     "latency_ms": 42.0, "status": 200}

- ``ts`` is a finite number of epoch seconds, ``latency_ms`` a finite number
  ``>= 0``, ``status`` an integer HTTP status; a record is an *error* when
  ``status >= 500``.  ``service`` and ``route`` are non-empty strings.
- Blank lines are skipped.  Lines that are not valid JSON objects or whose
  fields are missing or malformed are counted in ``malformed`` and never raise.
- Events are grouped per ``(service, route)`` in a
  :class:`~repo_ready.slo_windows_l23_c03.SlidingWindowAggregator`; events
  later than ``lateness_seconds`` behind the newest timestamp of their group
  are counted as ``late_rejected``.

Alerts follow the multi-window, multi-burn-rate pattern.  A *page* fires when
the 1h and 5m burn rates both exceed :data:`PAGE_BURN_RATE`; a *ticket* fires
when the 6h and 1h burn rates both exceed :data:`TICKET_BURN_RATE`.  Groups
with no traffic never alert.  :func:`render_markdown` and :func:`render_json`
produce a deterministic incident digest (sorted keys and groups).
"""

from __future__ import annotations

import json
import math
from collections.abc import Iterable
from dataclasses import dataclass
from typing import Any

from repo_ready.slo_windows_l23_c03 import WINDOW_NAMES, SlidingWindowAggregator, WindowStats

__all__ = [
    "PAGE",
    "TICKET",
    "PAGE_BURN_RATE",
    "TICKET_BURN_RATE",
    "Alert",
    "LogAnalyzer",
    "analyze_lines",
    "evaluate_alerts",
    "parse_record",
    "render_json",
    "render_markdown",
]

PAGE = "page"
TICKET = "ticket"
#: Burn rate that pages when both the 1h and 5m windows exceed it.
PAGE_BURN_RATE = 14.4
#: Burn rate that opens a ticket when both the 6h and 1h windows exceed it.
TICKET_BURN_RATE = 6.0

_SEVERITY_ORDER = {PAGE: 0, TICKET: 1}


@dataclass(frozen=True)
class Alert:
    """A firing burn-rate alert for one ``(service, route)`` group."""

    service: str
    route: str
    severity: str
    windows: tuple[str, str]
    burn_rates: tuple[float, float]

    def to_dict(self) -> dict[str, Any]:
        return {
            "service": self.service,
            "route": self.route,
            "severity": self.severity,
            "windows": list(self.windows),
            "burn_rates": list(self.burn_rates),
        }


def _number(value: object) -> bool:
    return isinstance(value, (int, float)) and not isinstance(value, bool) and math.isfinite(value)


def parse_record(line: str) -> tuple[str, str, float, float, bool]:
    """Parse one JSONL line into ``(service, route, ts, latency_ms, is_error)``.

    Raises:
        ValueError: When the line is not a JSON object or a field is invalid.
    """
    try:
        record = json.loads(line)
    except (json.JSONDecodeError, RecursionError) as exc:
        raise ValueError(f"invalid JSON: {exc}") from exc
    if not isinstance(record, dict):
        raise ValueError("record must be a JSON object")
    service = record.get("service")
    route = record.get("route")
    if not isinstance(service, str) or not service.strip():
        raise ValueError("service must be a non-empty string")
    if not isinstance(route, str) or not route.strip():
        raise ValueError("route must be a non-empty string")
    ts = record.get("ts")
    if not _number(ts):
        raise ValueError("ts must be a finite number")
    latency = record.get("latency_ms")
    if not _number(latency) or latency < 0:
        raise ValueError("latency_ms must be a finite number >= 0")
    status = record.get("status")
    if isinstance(status, bool) or not isinstance(status, int) or not 100 <= status <= 599:
        raise ValueError("status must be an integer HTTP status in 100-599")
    return service.strip(), route.strip(), float(ts), float(latency), status >= 500


class LogAnalyzer:
    """Ingest JSONL lines and keep one aggregator per ``(service, route)``.

    Args:
        slo_target: Availability objective in ``(0, 1)``.
        lateness_seconds: Out-of-order tolerance passed to each aggregator.
    """

    def __init__(self, slo_target: float = 0.999, lateness_seconds: float = 60.0) -> None:
        # Validate eagerly so a bad configuration fails before any ingestion.
        SlidingWindowAggregator(slo_target, lateness_seconds)
        self.slo_target = slo_target
        self.lateness_seconds = lateness_seconds
        self._groups: dict[tuple[str, str], SlidingWindowAggregator] = {}
        self.lines = 0
        self.blank = 0
        self.malformed = 0
        self.accepted = 0
        self.late_rejected = 0

    def ingest_line(self, line: str) -> bool:
        """Ingest one line.  Return ``True`` when it became an accepted event."""
        self.lines += 1
        if not line.strip():
            self.blank += 1
            return False
        try:
            service, route, ts, latency, is_error = parse_record(line)
        except ValueError:
            self.malformed += 1
            return False
        key = (service, route)
        group = self._groups.get(key)
        if group is None:
            group = SlidingWindowAggregator(self.slo_target, self.lateness_seconds)
            self._groups[key] = group
        if group.add(ts, latency, is_error):
            self.accepted += 1
            return True
        self.late_rejected += 1
        return False

    def ingest(self, lines: Iterable[str]) -> None:
        """Ingest every line of an iterable (a file object works too)."""
        for line in lines:
            self.ingest_line(line)

    def groups(self) -> list[tuple[str, str]]:
        """Return the sorted ``(service, route)`` keys seen so far."""
        return sorted(self._groups)

    def report(self) -> dict[str, Any]:
        """Return per-group window statistics and counters as plain data."""
        groups = []
        for service, route in self.groups():
            agg = self._groups[(service, route)]
            windows = agg.windows()
            groups.append(
                {
                    "service": service,
                    "route": route,
                    "windows": {name: windows[name].to_dict() for name in WINDOW_NAMES},
                }
            )
        return {
            "counters": {
                "lines": self.lines,
                "blank": self.blank,
                "malformed": self.malformed,
                "accepted": self.accepted,
                "late_rejected": self.late_rejected,
            },
            "groups": groups,
        }


def evaluate_alerts(analyzer: LogAnalyzer) -> list[Alert]:
    """Return page and ticket alerts for every group, sorted deterministically.

    Alerts are ordered by service, route, then severity (page first).
    """
    alerts: list[Alert] = []
    for service, route in analyzer.groups():
        windows = analyzer._groups[(service, route)].windows()
        pairs = (
            (PAGE, ("1h", "5m"), PAGE_BURN_RATE),
            (TICKET, ("6h", "1h"), TICKET_BURN_RATE),
        )
        for severity, names, threshold in pairs:
            long_w, short_w = (windows[names[0]], windows[names[1]])
            if long_w.count and short_w.count and long_w.burn_rate > threshold and short_w.burn_rate > threshold:
                alerts.append(
                    Alert(
                        service=service,
                        route=route,
                        severity=severity,
                        windows=names,
                        burn_rates=(long_w.burn_rate, short_w.burn_rate),
                    )
                )
    return sorted(alerts, key=lambda a: (a.service, a.route, _SEVERITY_ORDER[a.severity]))


def analyze_lines(lines: Iterable[str], slo_target: float = 0.999, lateness_seconds: float = 60.0) -> LogAnalyzer:
    """Build a :class:`LogAnalyzer` from ``lines`` and return it."""
    analyzer = LogAnalyzer(slo_target, lateness_seconds)
    analyzer.ingest(lines)
    return analyzer


def render_json(analyzer: LogAnalyzer) -> str:
    """Return a deterministic JSON incident digest (sorted keys)."""
    digest = analyzer.report()
    digest["alerts"] = [alert.to_dict() for alert in evaluate_alerts(analyzer)]
    return json.dumps(digest, sort_keys=True, indent=2) + "\n"


def _fmt(value: float | None) -> str:
    return "-" if value is None else f"{value:.2f}"


def render_markdown(analyzer: LogAnalyzer) -> str:
    """Return a deterministic Markdown incident digest."""
    report = analyzer.report()
    counters = report["counters"]
    lines = [
        "# SLO incident digest",
        "",
        f"- Lines: {counters['lines']} (blank {counters['blank']}, malformed {counters['malformed']})",
        f"- Accepted: {counters['accepted']}, late rejected: {counters['late_rejected']}",
        "",
        "## Alerts",
        "",
    ]
    alerts = evaluate_alerts(analyzer)
    if not alerts:
        lines.append("No burn-rate alerts firing.")
    else:
        lines.append("| Service | Route | Severity | Windows | Burn rates |")
        lines.append("| --- | --- | --- | --- | --- |")
        for alert in alerts:
            rates = ", ".join(f"{rate:.2f}" for rate in alert.burn_rates)
            lines.append(
                f"| {alert.service} | {alert.route} | {alert.severity} | "
                f"{alert.windows[0]}/{alert.windows[1]} | {rates} |"
            )
    lines.extend(["", "## Groups", ""])
    if not report["groups"]:
        lines.append("No groups observed.")
    for group in report["groups"]:
        lines.append(f"### {group['service']} {group['route']}")
        lines.append("")
        lines.append("| Window | Count | Errors | p50 ms | p95 ms | p99 ms | Burn rate |")
        lines.append("| --- | --- | --- | --- | --- | --- | --- |")
        for name in WINDOW_NAMES:
            w = group["windows"][name]
            lines.append(
                f"| {name} | {w['count']} | {w['errors']} | {_fmt(w['p50_ms'])} | "
                f"{_fmt(w['p95_ms'])} | {_fmt(w['p99_ms'])} | {w['burn_rate']:.2f} |"
            )
        lines.append("")
    return "\n".join(lines) + "\n"
