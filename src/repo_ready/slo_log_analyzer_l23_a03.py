"""Stream a JSONL service log, group metrics per service and route, and alert.

Pure standard library.  :class:`LogAnalyzer` consumes JSON Lines one at a time
(any iterable of strings, so files are never loaded whole).  Each record is a
JSON object with:

- ``ts``: POSIX timestamp in seconds (finite number);
- ``service``: non-empty string;
- ``route``: non-empty string;
- ``latency_ms``: finite number ``>= 0``;
- ``status``: integer HTTP status; ``>= 500`` counts as an error.

Blank lines are skipped.  Anything else that cannot be used (invalid JSON,
non-object, missing or mistyped field, late timestamp beyond the lateness
horizon) is counted in :attr:`LogAnalyzer.malformed` or
:attr:`LogAnalyzer.late` and never raises.

Alerting is multi-window burn-rate, following the usual SRE pattern:

- ``page`` when both the 5m and 1h burn rates reach ``page_burn`` (default 14.4);
- ``ticket`` when both the 1h and 6h burn rates reach ``ticket_burn`` (default 6.0);
- otherwise ``ok``.

:func:`render_markdown` and :func:`render_json` build deterministic digests:
groups are sorted by service then route, and no wall-clock time is included.
"""

from __future__ import annotations

import json
import math
from dataclasses import dataclass
from typing import Any, Iterable, Optional

from .slo_windows_l23_a03 import SlidingWindowAggregator, WindowStats

__all__ = [
    "SEVERITY_OK",
    "SEVERITY_TICKET",
    "SEVERITY_PAGE",
    "GroupReport",
    "LogAnalyzer",
    "evaluate_alert",
    "render_json",
    "render_markdown",
]

SEVERITY_OK = "ok"
SEVERITY_TICKET = "ticket"
SEVERITY_PAGE = "page"


@dataclass(frozen=True)
class GroupReport:
    """Windowed metrics and alert severity for one ``(service, route)`` pair."""

    service: str
    route: str
    windows: dict[str, WindowStats]
    severity: str

    def to_dict(self) -> dict[str, Any]:
        return {
            "service": self.service,
            "route": self.route,
            "severity": self.severity,
            "windows": {name: stats.to_dict() for name, stats in self.windows.items()},
        }


def evaluate_alert(
    burn_5m: float,
    burn_1h: float,
    burn_6h: float,
    page_burn: float = 14.4,
    ticket_burn: float = 6.0,
) -> str:
    """Return ``page``, ``ticket`` or ``ok`` from three window burn rates.

    A window pair must BOTH reach its threshold, so a short spike alone
    (5m high but 1h low) does not page, and a slow leak alone (6h high but 1h
    low) does not ticket.  Thresholds are inclusive.

    Raises:
        ValueError: When a threshold is not a finite positive number or a
            burn rate is not a finite number ``>= 0``.
    """
    for label, value in (("page_burn", page_burn), ("ticket_burn", ticket_burn)):
        if isinstance(value, bool) or not isinstance(value, (int, float)) or not math.isfinite(value) or value <= 0:
            raise ValueError(f"{label} must be a finite number > 0, got {value!r}")
    for label, value in (("burn_5m", burn_5m), ("burn_1h", burn_1h), ("burn_6h", burn_6h)):
        if isinstance(value, bool) or not isinstance(value, (int, float)) or not math.isfinite(value) or value < 0:
            raise ValueError(f"{label} must be a finite number >= 0, got {value!r}")
    if burn_5m >= page_burn and burn_1h >= page_burn:
        return SEVERITY_PAGE
    if burn_1h >= ticket_burn and burn_6h >= ticket_burn:
        return SEVERITY_TICKET
    return SEVERITY_OK


def _is_finite_number(value: object) -> bool:
    return isinstance(value, (int, float)) and not isinstance(value, bool) and math.isfinite(value)


class LogAnalyzer:
    """Ingest JSONL lines and report per-group SLO state.

    Args:
        slo_target: Availability objective in ``(0, 1)``.
        lateness_seconds: Lateness horizon for out-of-order records (``>= 0``).
        page_burn: Burn-rate threshold for ``page`` alerts.
        ticket_burn: Burn-rate threshold for ``ticket`` alerts.
    """

    def __init__(
        self,
        slo_target: float = 0.999,
        lateness_seconds: float = 60.0,
        page_burn: float = 14.4,
        ticket_burn: float = 6.0,
    ) -> None:
        # Validate thresholds eagerly; the aggregator validates slo_target and lateness.
        evaluate_alert(0.0, 0.0, 0.0, page_burn, ticket_burn)
        self.slo_target = slo_target
        self.page_burn = page_burn
        self.ticket_burn = ticket_burn
        self.lateness_seconds = lateness_seconds
        self.lines = 0
        self.accepted = 0
        self.malformed = 0
        self.late = 0
        self.errors: list[str] = []
        self._groups: dict[tuple[str, str], SlidingWindowAggregator] = {}
        # Validate the aggregator settings now so bad config fails at construction.
        SlidingWindowAggregator(slo_target, lateness_seconds)

    def ingest_lines(self, lines: Iterable[str]) -> None:
        """Consume an iterable of JSONL lines, one record at a time."""
        for raw in lines:
            self.ingest_line(raw)

    def ingest_line(self, raw: str) -> bool:
        """Parse and record one line; return ``True`` when it was accepted."""
        if not isinstance(raw, str):
            self.lines += 1
            return self._reject(f"line {self.lines}: not a string")
        text = raw.strip()
        if not text:
            return False  # blank lines are not records and are not counted
        self.lines += 1
        try:
            record = json.loads(text)
        except ValueError:
            return self._reject(f"line {self.lines}: invalid JSON")
        if not isinstance(record, dict):
            return self._reject(f"line {self.lines}: record is not an object")
        ts = record.get("ts")
        service = record.get("service")
        route = record.get("route")
        latency = record.get("latency_ms")
        status = record.get("status")
        if not _is_finite_number(ts):
            return self._reject(f"line {self.lines}: ts must be a finite number")
        if not isinstance(service, str) or not service.strip():
            return self._reject(f"line {self.lines}: service must be a non-empty string")
        if not isinstance(route, str) or not route.strip():
            return self._reject(f"line {self.lines}: route must be a non-empty string")
        if not _is_finite_number(latency) or latency < 0:
            return self._reject(f"line {self.lines}: latency_ms must be a finite number >= 0")
        if isinstance(status, bool) or not isinstance(status, int):
            return self._reject(f"line {self.lines}: status must be an integer")
        key = (service.strip(), route.strip())
        group = self._groups.get(key)
        if group is None:
            group = SlidingWindowAggregator(self.slo_target, self.lateness_seconds)
            self._groups[key] = group
        kept = group.add(ts, latency, status < 500)
        if not kept:
            self.late += 1
            return False
        self.accepted += 1
        return True

    def _reject(self, message: str) -> bool:
        # Keep only the first few messages so a huge bad log stays bounded in memory.
        self.malformed += 1
        if len(self.errors) < 20:
            self.errors.append(message)
        return False

    def reports(self, end: Optional[float] = None) -> list[GroupReport]:
        """Return one :class:`GroupReport` per group, sorted by service then route.

        ``end`` fixes the window end for every group; by default each group
        is evaluated at its own newest timestamp.
        """
        reports: list[GroupReport] = []
        for service, route in sorted(self._groups):
            windows = self._groups[(service, route)].windows(end)
            severity = evaluate_alert(
                windows["5m"].burn_rate,
                windows["1h"].burn_rate,
                windows["6h"].burn_rate,
                self.page_burn,
                self.ticket_burn,
            )
            reports.append(GroupReport(service, route, windows, severity))
        return reports

    def summary(self) -> dict[str, Any]:
        """Return ingestion counters and the first parse error messages."""
        return {
            "lines": self.lines,
            "accepted": self.accepted,
            "malformed": self.malformed,
            "late": self.late,
            "errors": list(self.errors),
        }


def render_json(analyzer: LogAnalyzer, end: Optional[float] = None) -> str:
    """Return a deterministic JSON incident digest (sorted keys, fixed layout)."""
    payload = {
        "summary": analyzer.summary(),
        "groups": [report.to_dict() for report in analyzer.reports(end)],
    }
    return json.dumps(payload, sort_keys=True, indent=2)


def render_markdown(analyzer: LogAnalyzer, end: Optional[float] = None) -> str:
    """Return a deterministic Markdown incident digest."""
    summary = analyzer.summary()
    lines = [
        "# SLO incident digest",
        "",
        f"- Lines: {summary['lines']}",
        f"- Accepted: {summary['accepted']}",
        f"- Malformed: {summary['malformed']}",
        f"- Late: {summary['late']}",
        "",
        "| Service | Route | Severity | Burn 5m | Burn 1h | Burn 6h | p99 1h (ms) |",
        "| --- | --- | --- | --- | --- | --- | --- |",
    ]
    for report in analyzer.reports(end):
        one_hour = report.windows["1h"]
        p99 = "n/a" if one_hour.p99_ms is None else f"{one_hour.p99_ms:.1f}"
        lines.append(
            f"| {report.service} | {report.route} | {report.severity.upper()} "
            f"| {report.windows['5m'].burn_rate:.2f} | {one_hour.burn_rate:.2f} "
            f"| {report.windows['6h'].burn_rate:.2f} | {p99} |"
        )
    return "\n".join(lines) + "\n"
