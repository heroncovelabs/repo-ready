"""Streaming JSONL service-log analyzer with multi-window burn-rate SLO alerts.

Pure standard library.  :class:`SloLogAnalyzer` consumes JSON Lines one record
at a time (any iterable of strings, e.g. a file object).  Each well-formed
record must be a JSON object with:

- ``ts``: epoch seconds (finite number) or an ISO 8601 string; a string without
  an offset is taken as UTC;
- ``service``: non-empty string;
- ``route``: non-empty string;
- ``latency_ms``: finite, non-negative number;
- ``status``: integer HTTP status in ``100..599``.  ``status >= 500`` is an error.

Malformed lines never raise; they are counted under a reason in
``malformed_reasons``.  Events are grouped per ``(service, route)``.

Out-of-order handling: the watermark is the newest timestamp seen.  An event
older than ``watermark - lateness_seconds`` is counted as ``late`` and ignored;
anything newer than that horizon is accepted in any order.

Alerting (multi-window, per SLO burn-rate pattern):

- ``page`` when burn rate >= ``page_burn`` in both the 5m and 1h windows;
- ``ticket`` when burn rate >= ``ticket_burn`` in both the 1h and 6h windows;
- ``none`` otherwise.  Zero-traffic windows have burn rate 0 and never alert.

:meth:`SloLogAnalyzer.report` returns a plain dict and :func:`render_markdown` /
:func:`render_json` produce byte-identical digests for identical input.
"""

from __future__ import annotations

import json
import math
from dataclasses import dataclass
from datetime import datetime, timezone
from typing import Any, Iterable, Optional

from .slo_windows_l23_c03 import (
    WINDOW_ORDER,
    WINDOW_SECONDS,
    SlidingWindowAggregator,
    WindowStats,
    validate_slo_target,
)

__all__ = [
    "SEVERITY_NONE",
    "SEVERITY_PAGE",
    "SEVERITY_TICKET",
    "AlertDecision",
    "SloLogAnalyzer",
    "evaluate_alerts",
    "parse_record",
    "render_json",
    "render_markdown",
]

SEVERITY_PAGE = "page"
SEVERITY_TICKET = "ticket"
SEVERITY_NONE = "none"
_SEVERITY_RANK = {SEVERITY_NONE: 0, SEVERITY_TICKET: 1, SEVERITY_PAGE: 2}

DEFAULT_PAGE_BURN = 14.4
DEFAULT_TICKET_BURN = 6.0


class MalformedRecord(ValueError):
    """Raised internally by :func:`parse_record`; carries a short reason code."""

    def __init__(self, reason: str) -> None:
        super().__init__(reason)
        self.reason = reason


@dataclass(frozen=True)
class ParsedRecord:
    """A validated log record."""

    timestamp: float
    service: str
    route: str
    latency_ms: float
    status: int

    @property
    def error(self) -> bool:
        return self.status >= 500


@dataclass(frozen=True)
class AlertDecision:
    """Severity for one service/route group and the windows that triggered it."""

    severity: str
    reasons: tuple[str, ...]


def _parse_timestamp(value: Any) -> float:
    if isinstance(value, bool):
        raise MalformedRecord("bad_timestamp")
    if isinstance(value, (int, float)):
        if not math.isfinite(value):
            raise MalformedRecord("bad_timestamp")
        return float(value)
    if isinstance(value, str):
        text = value.strip()
        if text.endswith(("Z", "z")):
            text = text[:-1] + "+00:00"
        try:
            parsed = datetime.fromisoformat(text)
        except ValueError:
            raise MalformedRecord("bad_timestamp") from None
        if parsed.tzinfo is None:
            parsed = parsed.replace(tzinfo=timezone.utc)
        return parsed.timestamp()
    raise MalformedRecord("bad_timestamp")


def _parse_name(value: Any, reason: str) -> str:
    if not isinstance(value, str) or not value.strip():
        raise MalformedRecord(reason)
    return value


def parse_record(line: str) -> ParsedRecord:
    """Parse one JSONL line into a :class:`ParsedRecord`.

    Raises :class:`MalformedRecord` (a :class:`ValueError`) with a reason code
    such as ``invalid_json``, ``not_object``, ``missing_field``,
    ``bad_timestamp``, ``bad_service``, ``bad_route``, ``bad_latency`` or
    ``bad_status``.
    """
    try:
        data = json.loads(line)
    except (ValueError, RecursionError):
        raise MalformedRecord("invalid_json") from None
    if not isinstance(data, dict):
        raise MalformedRecord("not_object")
    for field in ("ts", "service", "route", "latency_ms", "status"):
        if field not in data:
            raise MalformedRecord("missing_field")
    timestamp = _parse_timestamp(data["ts"])
    service = _parse_name(data["service"], "bad_service")
    route = _parse_name(data["route"], "bad_route")
    latency = data["latency_ms"]
    if isinstance(latency, bool) or not isinstance(latency, (int, float)):
        raise MalformedRecord("bad_latency")
    if not math.isfinite(latency) or latency < 0:
        raise MalformedRecord("bad_latency")
    status = data["status"]
    if isinstance(status, bool) or not isinstance(status, int) or not 100 <= status <= 599:
        raise MalformedRecord("bad_status")
    return ParsedRecord(timestamp, service, route, float(latency), status)


def evaluate_alerts(
    stats: dict[str, WindowStats],
    page_burn: float = DEFAULT_PAGE_BURN,
    ticket_burn: float = DEFAULT_TICKET_BURN,
) -> AlertDecision:
    """Return the multi-window severity for ``stats`` (keyed by window name)."""
    reasons: list[str] = []
    severity = SEVERITY_NONE
    if stats["5m"].burn_rate >= page_burn and stats["1h"].burn_rate >= page_burn:
        severity = SEVERITY_PAGE
        reasons.append(f"5m and 1h burn rate >= {page_burn:g}")
    if stats["1h"].burn_rate >= ticket_burn and stats["6h"].burn_rate >= ticket_burn:
        if _SEVERITY_RANK[SEVERITY_TICKET] > _SEVERITY_RANK[severity]:
            severity = SEVERITY_TICKET
        reasons.append(f"1h and 6h burn rate >= {ticket_burn:g}")
    return AlertDecision(severity, tuple(reasons))


class SloLogAnalyzer:
    """Ingest JSONL records and report per-route SLO windows and alerts."""

    def __init__(
        self,
        slo_target: float = 0.999,
        lateness_seconds: float = 60.0,
        page_burn: float = DEFAULT_PAGE_BURN,
        ticket_burn: float = DEFAULT_TICKET_BURN,
    ) -> None:
        self.slo_target = validate_slo_target(slo_target)
        if isinstance(lateness_seconds, bool) or not isinstance(lateness_seconds, (int, float)):
            raise TypeError("lateness_seconds must be a number")
        if not math.isfinite(lateness_seconds) or lateness_seconds < 0:
            raise ValueError("lateness_seconds must be a finite non-negative number")
        self.lateness_seconds = float(lateness_seconds)
        self.page_burn = float(page_burn)
        self.ticket_burn = float(ticket_burn)
        self._groups: dict[tuple[str, str], SlidingWindowAggregator] = {}
        self.watermark: Optional[float] = None
        self.total_lines = 0
        self.accepted = 0
        self.late = 0
        self.malformed = 0
        self.malformed_reasons: dict[str, int] = {}

    def _reject(self, reason: str) -> None:
        self.malformed += 1
        self.malformed_reasons[reason] = self.malformed_reasons.get(reason, 0) + 1

    def ingest_line(self, line: str) -> bool:
        """Process one line; return ``True`` only if it was accepted."""
        self.total_lines += 1
        if not line.strip():
            self._reject("blank_line")
            return False
        try:
            record = parse_record(line)
        except MalformedRecord as exc:
            self._reject(exc.reason)
            return False
        if self.watermark is not None and record.timestamp < self.watermark - self.lateness_seconds:
            self.late += 1
            return False
        key = (record.service, record.route)
        aggregator = self._groups.get(key)
        if aggregator is None:
            aggregator = SlidingWindowAggregator(self.slo_target)
            self._groups[key] = aggregator
        aggregator.add(record.timestamp, record.latency_ms, record.error)
        if self.watermark is None or record.timestamp > self.watermark:
            self.watermark = record.timestamp
            horizon = self.watermark - self.lateness_seconds - WINDOW_SECONDS[WINDOW_ORDER[-1]]
            for group in self._groups.values():
                group.prune(horizon)
        self.accepted += 1
        return True

    def ingest(self, lines: Iterable[str]) -> int:
        """Process every line (streaming); return the number accepted."""
        accepted = 0
        for line in lines:
            if self.ingest_line(line):
                accepted += 1
        return accepted

    def report(self) -> dict[str, Any]:
        """Return a deterministic dict describing ingestion, windows and alerts."""
        now = self.watermark if self.watermark is not None else 0.0
        routes = []
        for service, route in sorted(self._groups):
            stats = self._groups[(service, route)].all_stats(now)
            decision = evaluate_alerts(stats, self.page_burn, self.ticket_burn)
            routes.append(
                {
                    "service": service,
                    "route": route,
                    "windows": {
                        name: {
                            "requests": s.requests,
                            "errors": s.errors,
                            "error_rate": s.error_rate,
                            "burn_rate": s.burn_rate,
                            "p50_ms": s.p50_ms,
                            "p95_ms": s.p95_ms,
                            "p99_ms": s.p99_ms,
                        }
                        for name, s in stats.items()
                    },
                    "severity": decision.severity,
                    "reasons": list(decision.reasons),
                }
            )
        return {
            "slo_target": self.slo_target,
            "watermark": self.watermark,
            "ingest": {
                "total_lines": self.total_lines,
                "accepted": self.accepted,
                "late": self.late,
                "malformed": self.malformed,
                "malformed_reasons": dict(sorted(self.malformed_reasons.items())),
            },
            "routes": routes,
            "summary": {
                "page": sum(1 for r in routes if r["severity"] == SEVERITY_PAGE),
                "ticket": sum(1 for r in routes if r["severity"] == SEVERITY_TICKET),
                "none": sum(1 for r in routes if r["severity"] == SEVERITY_NONE),
            },
        }


def render_json(report: dict[str, Any]) -> str:
    """Render ``report`` as deterministic JSON (sorted keys, 2-space indent)."""
    return json.dumps(report, sort_keys=True, indent=2) + "\n"


def _fmt(value: Optional[float]) -> str:
    return "n/a" if value is None else f"{value:.4f}" if isinstance(value, float) else str(value)


def render_markdown(report: dict[str, Any]) -> str:
    """Render ``report`` as a deterministic Markdown incident digest."""
    lines = [
        "# SLO incident digest",
        "",
        f"- SLO target: {report['slo_target']:g}",
        f"- Watermark: {_fmt(report['watermark'])}",
        f"- Lines: {report['ingest']['total_lines']}, accepted: {report['ingest']['accepted']}, "
        f"late: {report['ingest']['late']}, malformed: {report['ingest']['malformed']}",
        f"- Alerts: page={report['summary']['page']}, ticket={report['summary']['ticket']}, "
        f"none={report['summary']['none']}",
        "",
        "## Routes",
        "",
        "| Service | Route | Severity | Window | Requests | Errors | Burn | p50 ms | p95 ms | p99 ms |",
        "|---|---|---|---|---|---|---|---|---|---|",
    ]
    for route in report["routes"]:
        for name in WINDOW_ORDER:
            w = route["windows"][name]
            lines.append(
                f"| {route['service']} | {route['route']} | {route['severity']} | {name} | "
                f"{w['requests']} | {w['errors']} | {w['burn_rate']:.4f} | "
                f"{_fmt(w['p50_ms'])} | {_fmt(w['p95_ms'])} | {_fmt(w['p99_ms'])} |"
            )
    flagged = [r for r in report["routes"] if r["severity"] != SEVERITY_NONE]
    lines += ["", "## Alerts", ""]
    if not flagged:
        lines.append("No alerts.")
    for route in flagged:
        lines.append(f"- **{route['severity'].upper()}** {route['service']} {route['route']}")
        for reason in route["reasons"]:
            lines.append(f"  - {reason}")
    return "\n".join(lines) + "\n"
