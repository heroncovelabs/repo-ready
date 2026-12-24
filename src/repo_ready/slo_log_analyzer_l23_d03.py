"""Stream JSONL service logs, track latency per service/route and raise SLO alerts.

Pure standard library.  Each log line must be a JSON object with:

- ``service``: non-empty string;
- ``route``: non-empty string;
- ``ts``: epoch seconds (number) or an ISO-8601 string (a naive value is UTC);
- ``latency_ms``: finite number >= 0;
- ``status``: integer HTTP status in 100..599; ``>= 500`` counts as an error.

Lines that are not valid JSON, not objects or missing/invalid fields are counted
in ``malformed`` (with a reason tally) and never raise.  Each (service, route)
pair gets its own :class:`~repo_ready.slo_windows_l23_d03.SlidingWindowAggregator`.

Alert policy (multi-window burn rate, both windows must breach):

- ``page`` when the 5m and 1h burn rates are both ``>= page_burn`` (default 14.4);
- ``ticket`` when the 1h and 6h burn rates are both ``>= ticket_burn`` (default 6.0);
- otherwise no alert.  Zero traffic burns at 0.0 and never alerts.

:func:`render_json` and :func:`render_markdown` produce byte-identical output
for identical input because every collection is sorted and no wall clock is used.
"""

from __future__ import annotations

import json
import math
from collections.abc import Iterable, Iterator
from dataclasses import asdict, dataclass, field
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Optional, Union

from repo_ready.slo_windows_l23_d03 import SlidingWindowAggregator, WindowStats

__all__ = [
    "Alert",
    "AnalyzerReport",
    "SloLogAnalyzer",
    "render_json",
    "render_markdown",
]

PAGE = "page"
TICKET = "ticket"


class _Malformed(ValueError):
    """Internal: a record failed validation; ``args[0]`` is the reason code."""


def _parse_ts(value: Any) -> float:
    if isinstance(value, bool):
        raise _Malformed("bad_timestamp")
    if isinstance(value, (int, float)):
        if not math.isfinite(value):
            raise _Malformed("bad_timestamp")
        return float(value)
    if isinstance(value, str):
        text = value.strip()
        if text.endswith(("Z", "z")):
            text = text[:-1] + "+00:00"
        try:
            parsed = datetime.fromisoformat(text)
        except ValueError:
            raise _Malformed("bad_timestamp") from None
        if parsed.tzinfo is None:
            parsed = parsed.replace(tzinfo=timezone.utc)
        return parsed.timestamp()
    raise _Malformed("bad_timestamp")


def _parse_record(line: str) -> tuple[str, str, float, float, bool]:
    try:
        record = json.loads(line)
    except (json.JSONDecodeError, RecursionError):
        raise _Malformed("invalid_json") from None
    if not isinstance(record, dict):
        raise _Malformed("not_an_object")
    service = record.get("service")
    if not isinstance(service, str) or not service.strip():
        raise _Malformed("bad_service")
    route = record.get("route")
    if not isinstance(route, str) or not route.strip():
        raise _Malformed("bad_route")
    ts = _parse_ts(record.get("ts"))
    latency = record.get("latency_ms")
    if isinstance(latency, bool) or not isinstance(latency, (int, float)):
        raise _Malformed("bad_latency")
    if not math.isfinite(latency) or latency < 0:
        raise _Malformed("bad_latency")
    status = record.get("status")
    if isinstance(status, bool) or not isinstance(status, int) or not 100 <= status <= 599:
        raise _Malformed("bad_status")
    return service.strip(), route.strip(), ts, float(latency), status >= 500


@dataclass(frozen=True)
class Alert:
    """A breached multi-window burn-rate rule for one service/route."""

    service: str
    route: str
    severity: str
    burn_5m: float
    burn_1h: float
    burn_6h: float


@dataclass(frozen=True)
class AnalyzerReport:
    """Snapshot of ingestion counters, per-group window stats and alerts."""

    lines: int
    accepted: int
    malformed: dict[str, int]
    late_dropped: int
    groups: dict[str, dict[str, list[WindowStats]]]
    alerts: list[Alert] = field(default_factory=list)


class SloLogAnalyzer:
    """Ingest JSONL records and evaluate burn-rate alerts per service and route."""

    def __init__(
        self,
        slo_target: float = 0.999,
        lateness_seconds: float = 0.0,
        page_burn: float = 14.4,
        ticket_burn: float = 6.0,
    ) -> None:
        for name, value in (("page_burn", page_burn), ("ticket_burn", ticket_burn)):
            if isinstance(value, bool) or not isinstance(value, (int, float)):
                raise TypeError(f"{name} must be a number")
            if not math.isfinite(value) or value <= 0:
                raise ValueError(f"{name} must be a positive finite number, got {value!r}")
        self.page_burn = float(page_burn)
        self.ticket_burn = float(ticket_burn)
        self.slo_target = slo_target
        self.lateness_seconds = lateness_seconds
        # Validate the aggregator arguments eagerly.
        SlidingWindowAggregator(slo_target, lateness_seconds)
        self._groups: dict[tuple[str, str], SlidingWindowAggregator] = {}
        self.lines = 0
        self.accepted = 0
        self.malformed: dict[str, int] = {}

    def ingest_line(self, line: str) -> bool:
        """Process one raw line.  Returns ``True`` if the record was accepted."""
        self.lines += 1
        if not line.strip():
            self._count_malformed("empty_line")
            return False
        try:
            service, route, ts, latency, is_error = _parse_record(line)
        except _Malformed as exc:
            self._count_malformed(str(exc.args[0]))
            return False
        key = (service, route)
        aggregator = self._groups.get(key)
        if aggregator is None:
            aggregator = SlidingWindowAggregator(self.slo_target, self.lateness_seconds)
            self._groups[key] = aggregator
        if aggregator.add(ts, latency, is_error):
            self.accepted += 1
            return True
        return False

    def ingest_lines(self, lines: Iterable[str]) -> None:
        """Process an iterable of lines (a file object works) one at a time."""
        for line in lines:
            self.ingest_line(line)

    def ingest_file(self, path: Union[str, Path]) -> None:
        """Stream a JSONL file without loading it whole."""
        with open(path, encoding="utf-8", errors="replace") as handle:
            self.ingest_lines(handle)

    def _count_malformed(self, reason: str) -> None:
        self.malformed[reason] = self.malformed.get(reason, 0) + 1

    def report(self) -> AnalyzerReport:
        """Compute window stats and alerts for every group, sorted by key."""
        groups: dict[str, dict[str, list[WindowStats]]] = {}
        alerts: list[Alert] = []
        late = 0
        for (service, route) in sorted(self._groups):
            aggregator = self._groups[(service, route)]
            late += aggregator.late_dropped
            stats = aggregator.all_stats()
            groups.setdefault(service, {})[route] = list(stats)
            severity = self._severity(stats)
            if severity is not None:
                by_label = {s.window: s.burn_rate for s in stats}
                alerts.append(
                    Alert(
                        service=service,
                        route=route,
                        severity=severity,
                        burn_5m=by_label["5m"],
                        burn_1h=by_label["1h"],
                        burn_6h=by_label["6h"],
                    )
                )
        return AnalyzerReport(
            lines=self.lines,
            accepted=self.accepted,
            malformed=dict(sorted(self.malformed.items())),
            late_dropped=late,
            groups=groups,
            alerts=alerts,
        )

    def _severity(self, stats: list[WindowStats]) -> Optional[str]:
        by_label = {s.window: s.burn_rate for s in stats}
        if by_label["5m"] >= self.page_burn and by_label["1h"] >= self.page_burn:
            return PAGE
        if by_label["1h"] >= self.ticket_burn and by_label["6h"] >= self.ticket_burn:
            return TICKET
        return None


def _report_dict(report: AnalyzerReport) -> dict[str, Any]:
    return {
        "lines": report.lines,
        "accepted": report.accepted,
        "malformed": report.malformed,
        "late_dropped": report.late_dropped,
        "groups": {
            service: {
                route: [asdict(s) for s in stats] for route, stats in routes.items()
            }
            for service, routes in sorted(report.groups.items())
        },
        "alerts": [asdict(a) for a in report.alerts],
    }


def render_json(report: AnalyzerReport) -> str:
    """Deterministic JSON digest (sorted keys, two-space indent)."""
    return json.dumps(_report_dict(report), indent=2, sort_keys=True) + "\n"


def _fmt(value: Optional[float]) -> str:
    return "-" if value is None else f"{value:.3f}"


def render_markdown(report: AnalyzerReport) -> str:
    """Deterministic Markdown incident digest."""
    lines = [
        "# SLO incident digest",
        "",
        f"- Lines read: {report.lines}",
        f"- Accepted: {report.accepted}",
        f"- Malformed: {sum(report.malformed.values())}",
        f"- Late dropped: {report.late_dropped}",
        "",
        "## Alerts",
        "",
    ]
    if not report.alerts:
        lines.append("No alerts.")
    else:
        lines += [
            "| Severity | Service | Route | Burn 5m | Burn 1h | Burn 6h |",
            "| --- | --- | --- | --- | --- | --- |",
        ]
        for a in report.alerts:
            lines.append(
                f"| {a.severity} | {a.service} | {a.route} | "
                f"{_fmt(a.burn_5m)} | {_fmt(a.burn_1h)} | {_fmt(a.burn_6h)} |"
            )
    lines += ["", "## Malformed records", ""]
    if not report.malformed:
        lines.append("None.")
    else:
        lines += ["| Reason | Count |", "| --- | --- |"]
        lines += [f"| {reason} | {count} |" for reason, count in report.malformed.items()]
    lines += ["", "## Latency by service and route", ""]
    if not report.groups:
        lines.append("No traffic.")
    else:
        lines += [
            "| Service | Route | Window | Total | Errors | p50 ms | p95 ms | p99 ms | Burn |",
            "| --- | --- | --- | --- | --- | --- | --- | --- | --- |",
        ]
        for service, routes in sorted(report.groups.items()):
            for route, stats in sorted(routes.items()):
                for s in stats:
                    lines.append(
                        f"| {service} | {route} | {s.window} | {s.total} | {s.errors} | "
                        f"{_fmt(s.p50_ms)} | {_fmt(s.p95_ms)} | {_fmt(s.p99_ms)} | "
                        f"{_fmt(s.burn_rate)} |"
                    )
    return "\n".join(lines) + "\n"
