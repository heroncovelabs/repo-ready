"""Streaming JSONL service-log analyzer with multi-window burn-rate SLO alerts.

Pure standard library.  :class:`ServiceLogAnalyzer` consumes JSONL lines one
at a time (:meth:`ServiceLogAnalyzer.ingest_lines`) and keeps one
:class:`~repo_ready.slo_windows_l23_b03.SlidingWindows` store per
``(service, route)`` pair.  Each well-formed record needs:

- ``timestamp``: finite number of epoch seconds;
- ``service`` and ``route``: non-empty strings;
- ``latency_ms``: finite number >= 0;
- ``status``: integer HTTP status, where ``>= 500`` is an error, or an
  optional boolean ``error`` field when ``status`` is absent.

Malformed lines (bad JSON, non-object, missing or invalid fields) are counted
by reason in :attr:`ServiceLogAnalyzer.malformed` and never abort ingestion.

Alerting uses two multi-window burn-rate rules against the SLO error budget:

- ``page`` when the 5m and 1h burn rates both reach :data:`PAGE_BURN_RATE`;
- ``ticket`` when the 1h and 6h burn rates both reach :data:`TICKET_BURN_RATE`;
- ``ok`` otherwise.

All windows are evaluated at one shared "now": the newest timestamp accepted
across every group.  :func:`render_markdown` and :func:`render_json` produce
deterministic digests sorted by service, then route.
"""

from __future__ import annotations

import json
import math
from collections.abc import Iterable
from dataclasses import dataclass
from typing import Any

from repo_ready.slo_windows_l23_b03 import SlidingWindows, WindowStats, burn_rate

__all__ = [
    "PAGE_BURN_RATE",
    "TICKET_BURN_RATE",
    "GroupReport",
    "ServiceLogAnalyzer",
    "render_json",
    "render_markdown",
]

#: Burn rate that pages when confirmed by both the 5m and 1h windows.
PAGE_BURN_RATE = 14.4
#: Burn rate that opens a ticket when confirmed by both the 1h and 6h windows.
TICKET_BURN_RATE = 6.0

_ALERT_OK = "ok"
_ALERT_TICKET = "ticket"
_ALERT_PAGE = "page"


@dataclass(frozen=True)
class GroupReport:
    """Windowed stats, burn rates and alert severity of one service route."""

    service: str
    route: str
    windows: dict[str, WindowStats]
    burn_rates: dict[str, float]
    severity: str

    def to_dict(self) -> dict[str, Any]:
        return {
            "service": self.service,
            "route": self.route,
            "severity": self.severity,
            "burn_rates": dict(self.burn_rates),
            "windows": {name: stats.to_dict() for name, stats in self.windows.items()},
        }


def _is_number(value: object) -> bool:
    return isinstance(value, (int, float)) and not isinstance(value, bool) and math.isfinite(value)


def _non_blank(value: object) -> bool:
    return isinstance(value, str) and bool(value.strip())


class ServiceLogAnalyzer:
    """Aggregate JSONL request logs per service and route against an SLO."""

    def __init__(
        self,
        slo_target: float = 0.999,
        lateness_seconds: float = 0.0,
        windows: dict[str, int] | None = None,
    ) -> None:
        # Validate the target eagerly; burn_rate checks it again per evaluation.
        burn_rate(0, 0, slo_target)
        self.slo_target = float(slo_target)
        self.lateness_seconds = lateness_seconds
        self._window_config = windows
        # Validate the window configuration eagerly as well.
        SlidingWindows(lateness_seconds, windows)
        self._groups: dict[tuple[str, str], SlidingWindows] = {}
        self.lines_read = 0
        self.accepted = 0
        self.late_dropped = 0
        self.malformed: dict[str, int] = {}

    def _reject(self, reason: str) -> None:
        self.malformed[reason] = self.malformed.get(reason, 0) + 1

    def _parse(self, line: str) -> tuple[str, str, float, float, bool] | str:
        """Return the parsed record, or the malformed reason string."""
        try:
            record = json.loads(line)
        except (ValueError, RecursionError):
            return "invalid_json"
        if not isinstance(record, dict):
            return "not_an_object"
        timestamp = record.get("timestamp")
        if not _is_number(timestamp):
            return "invalid_timestamp"
        service = record.get("service")
        if not _non_blank(service):
            return "invalid_service"
        route = record.get("route")
        if not _non_blank(route):
            return "invalid_route"
        latency = record.get("latency_ms")
        if not _is_number(latency) or latency < 0:
            return "invalid_latency"
        if "status" in record:
            status = record["status"]
            if isinstance(status, bool) or not isinstance(status, int):
                return "invalid_status"
            error = status >= 500
        elif "error" in record:
            if not isinstance(record["error"], bool):
                return "invalid_error_flag"
            error = record["error"]
        else:
            return "missing_status"
        return service.strip(), route.strip(), float(timestamp), float(latency), error

    def ingest_line(self, line: str) -> bool:
        """Consume one JSONL line; return ``True`` when it was accepted."""
        self.lines_read += 1
        if not line.strip():
            self._reject("blank_line")
            return False
        parsed = self._parse(line)
        if isinstance(parsed, str):
            self._reject(parsed)
            return False
        service, route, timestamp, latency, error = parsed
        key = (service, route)
        group = self._groups.get(key)
        if group is None:
            group = SlidingWindows(self.lateness_seconds, self._window_config)
            self._groups[key] = group
        if not group.add(timestamp, latency, error):
            self.late_dropped += 1
            return False
        self.accepted += 1
        return True

    def ingest_lines(self, lines: Iterable[str]) -> int:
        """Consume an iterable of lines (e.g. a file object); return accepted count."""
        accepted = 0
        for line in lines:
            if self.ingest_line(line.rstrip("\r\n")):
                accepted += 1
        return accepted

    @property
    def now(self) -> float | None:
        """Shared evaluation time: the newest accepted timestamp, or ``None``."""
        marks = [group.watermark for group in self._groups.values() if group.watermark is not None]
        return max(marks) if marks else None

    def _window_names(self) -> list[str]:
        if self._window_config is None:
            return list(SlidingWindows(self.lateness_seconds).windows)
        return list(self._window_config)

    def report(self) -> list[GroupReport]:
        """Return one :class:`GroupReport` per group, sorted by service then route."""
        now = self.now
        names = self._window_names()
        reports: list[GroupReport] = []
        for service, route in sorted(self._groups):
            store = self._groups[(service, route)]
            windows = {name: store.stats(name, now) for name in names}
            rates = {
                name: burn_rate(stats.errors, stats.total, self.slo_target)
                for name, stats in windows.items()
            }
            reports.append(
                GroupReport(service, route, windows, rates, _severity(rates))
            )
        return reports


def _severity(rates: dict[str, float]) -> str:
    if rates.get("5m", 0.0) >= PAGE_BURN_RATE and rates.get("1h", 0.0) >= PAGE_BURN_RATE:
        return _ALERT_PAGE
    if rates.get("1h", 0.0) >= TICKET_BURN_RATE and rates.get("6h", 0.0) >= TICKET_BURN_RATE:
        return _ALERT_TICKET
    return _ALERT_OK


def _fmt(value: float | None) -> str:
    return "-" if value is None else f"{value:.3f}"


def render_json(analyzer: ServiceLogAnalyzer) -> str:
    """Return a deterministic JSON incident digest."""
    reports = analyzer.report()
    payload = {
        "slo_target": analyzer.slo_target,
        "lines_read": analyzer.lines_read,
        "accepted": analyzer.accepted,
        "late_dropped": analyzer.late_dropped,
        "malformed": dict(sorted(analyzer.malformed.items())),
        "now": analyzer.now,
        "groups": [report.to_dict() for report in reports],
        "alerts": [
            {"service": r.service, "route": r.route, "severity": r.severity}
            for r in reports
            if r.severity != _ALERT_OK
        ],
    }
    return json.dumps(payload, sort_keys=True, indent=2) + "\n"


def render_markdown(analyzer: ServiceLogAnalyzer) -> str:
    """Return a deterministic Markdown incident digest."""
    reports = analyzer.report()
    lines = [
        "# SLO incident digest",
        "",
        f"- SLO target: {analyzer.slo_target}",
        f"- Lines read: {analyzer.lines_read}",
        f"- Accepted: {analyzer.accepted}",
        f"- Late dropped: {analyzer.late_dropped}",
        f"- Malformed: {sum(analyzer.malformed.values())}",
    ]
    for reason, count in sorted(analyzer.malformed.items()):
        lines.append(f"  - {reason}: {count}")
    alerts = [r for r in reports if r.severity != _ALERT_OK]
    lines += ["", "## Alerts", ""]
    if not alerts:
        lines.append("No alerts.")
    else:
        lines += ["| Service | Route | Severity |", "| --- | --- | --- |"]
        lines += [f"| {r.service} | {r.route} | {r.severity} |" for r in alerts]
    lines += ["", "## Groups", ""]
    if not reports:
        lines.append("No groups.")
    for r in reports:
        lines += [f"### {r.service} {r.route}", "", f"Severity: {r.severity}", ""]
        lines += ["| Window | Total | Errors | p50 ms | p95 ms | p99 ms | Burn rate |",
                  "| --- | --- | --- | --- | --- | --- | --- |"]
        for name, stats in r.windows.items():
            lines.append(
                f"| {name} | {stats.total} | {stats.errors} | {_fmt(stats.p50_ms)} | "
                f"{_fmt(stats.p95_ms)} | {_fmt(stats.p99_ms)} | {_fmt(r.burn_rates[name])} |"
            )
        lines.append("")
    return "\n".join(lines).rstrip("\n") + "\n"
