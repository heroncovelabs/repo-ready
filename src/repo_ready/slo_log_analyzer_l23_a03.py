"""Stream JSONL service logs, track latency per service and route, and alert on SLO burn.

Pure standard library.  :class:`SloLogAnalyzer` consumes JSON Lines one line
at a time (any iterable of strings, so files stream without being loaded).
Each record is a JSON object with:

- ``timestamp``: finite number (epoch seconds);
- ``service`` and ``route``: non-empty strings;
- ``latency_ms``: finite number >= 0;
- ``status``: integer HTTP status; ``>= 500`` counts as an error.

Malformed lines (bad JSON, non-object, missing or invalid fields) are counted
in :attr:`SloLogAnalyzer.malformed` together with a reason, and never raise.
Records older than the lateness horizon are counted in ``late_dropped``.

Alerting uses the multi-window burn-rate pattern.  A ``page`` fires when the
5m and 1h windows both burn at or above :data:`PAGE_BURN_RATE`; a ``ticket``
fires when the 1h and 6h windows both burn at or above
:data:`TICKET_BURN_RATE`.  :func:`render_markdown` and :func:`render_json`
produce byte-identical digests for identical inputs.
"""

from __future__ import annotations

import json
import math
from collections.abc import Iterable
from dataclasses import dataclass, field
from typing import Any

from .slo_windows_l23_a03 import WINDOWS, SlidingWindowAggregator, WindowStats

__all__ = [
    "PAGE",
    "PAGE_BURN_RATE",
    "TICKET",
    "TICKET_BURN_RATE",
    "Alert",
    "Digest",
    "MalformedLine",
    "SloLogAnalyzer",
    "evaluate_alerts",
    "render_json",
    "render_markdown",
]

PAGE = "page"
TICKET = "ticket"
#: Classic multi-window burn-rate thresholds (fast burn pages, slow burn tickets).
PAGE_BURN_RATE = 14.4
TICKET_BURN_RATE = 6.0
#: Window pairs (short, long) that must both breach for each severity.
_PAGE_WINDOWS = ("5m", "1h")
_TICKET_WINDOWS = ("1h", "6h")


@dataclass(frozen=True)
class MalformedLine:
    """One rejected input line: its 1-based number and the reason."""

    line_number: int
    reason: str

    def to_dict(self) -> dict[str, Any]:
        return {"line_number": self.line_number, "reason": self.reason}


@dataclass(frozen=True)
class Alert:
    """A fired burn-rate alert for one service/route key."""

    service: str
    route: str
    severity: str
    windows: tuple[str, str]
    burn_rates: tuple[float, float]
    threshold: float

    def to_dict(self) -> dict[str, Any]:
        return {
            "service": self.service,
            "route": self.route,
            "severity": self.severity,
            "windows": list(self.windows),
            "burn_rates": list(self.burn_rates),
            "threshold": self.threshold,
        }


def _is_finite_real(value: object) -> bool:
    return isinstance(value, (int, float)) and not isinstance(value, bool) and math.isfinite(value)


def _non_empty_str(record: dict[str, Any], key: str) -> str:
    value = record.get(key)
    if not isinstance(value, str) or not value.strip():
        raise ValueError(f"{key} must be a non-empty string")
    return value.strip()


def _parse_record(line: str) -> tuple[str, str, float, float, bool]:
    """Validate one JSONL line; return (service, route, timestamp, latency, is_error)."""
    try:
        record = json.loads(line)
    except json.JSONDecodeError as exc:
        raise ValueError(f"invalid JSON: {exc.msg}") from exc
    if not isinstance(record, dict):
        raise ValueError("record must be a JSON object")
    service = _non_empty_str(record, "service")
    route = _non_empty_str(record, "route")
    timestamp = record.get("timestamp")
    if not _is_finite_real(timestamp):
        raise ValueError("timestamp must be a finite number")
    latency = record.get("latency_ms")
    if not _is_finite_real(latency) or latency < 0:
        raise ValueError("latency_ms must be a finite number >= 0")
    status = record.get("status")
    if not isinstance(status, int) or isinstance(status, bool):
        raise ValueError("status must be an integer")
    return service, route, float(timestamp), float(latency), status >= 500


class SloLogAnalyzer:
    """Stream JSONL records into per-(service, route) sliding-window aggregators.

    Args:
        slo_target: Availability objective in ``(0, 1)``.
        lateness_seconds: Out-of-order horizon, passed to each aggregator.
    """

    def __init__(self, slo_target: float, lateness_seconds: float = 0.0) -> None:
        # Validation is delegated to the aggregator so both modules agree on bounds.
        SlidingWindowAggregator(slo_target, lateness_seconds)
        self.slo_target = slo_target
        self.lateness_seconds = lateness_seconds
        self.accepted = 0
        self.malformed: list[MalformedLine] = []
        self._aggregators: dict[tuple[str, str], SlidingWindowAggregator] = {}

    @property
    def late_dropped(self) -> int:
        return sum(agg.late_dropped for agg in self._aggregators.values())

    def keys(self) -> list[tuple[str, str]]:
        """Return the (service, route) keys seen so far, sorted."""
        return sorted(self._aggregators)

    def ingest_line(self, line: str, line_number: int | None = None) -> bool:
        """Consume one JSONL line.  Returns ``True`` if the record was kept.

        Malformed lines are recorded in :attr:`malformed`, never raised.
        """
        number = line_number if line_number is not None else len(self.malformed) + self.accepted + 1
        if not line.strip():
            self.malformed.append(MalformedLine(number, "blank line"))
            return False
        try:
            service, route, timestamp, latency, is_error = _parse_record(line)
        except ValueError as exc:
            self.malformed.append(MalformedLine(number, str(exc)))
            return False
        key = (service, route)
        if key not in self._aggregators:
            self._aggregators[key] = SlidingWindowAggregator(self.slo_target, self.lateness_seconds)
        kept = self._aggregators[key].add(timestamp, latency, is_error)
        if kept:
            self.accepted += 1
        return kept

    def ingest(self, lines: Iterable[str]) -> None:
        """Consume an iterable of JSONL lines (e.g. an open file) one at a time."""
        for number, line in enumerate(lines, start=1):
            self.ingest_line(line.rstrip("\r\n"), number)

    def aggregator(self, service: str, route: str) -> SlidingWindowAggregator | None:
        return self._aggregators.get((service, route))

    def window_stats(
        self, end: float | None = None
    ) -> dict[tuple[str, str], dict[str, WindowStats]]:
        """Return every key's standard-window stats, evaluated at a shared ``end``.

        A shared reference time keeps all keys comparable.  When ``end`` is
        ``None`` each key uses its own newest timestamp.
        """
        return {key: agg.windows(end) for key, agg in sorted(self._aggregators.items())}


def _breaches(stats: dict[str, WindowStats], pair: tuple[str, str], threshold: float) -> bool:
    # Zero traffic yields burn 0.0, so an idle window never satisfies a threshold.
    return all(stats[name].requests > 0 and stats[name].burn_rate >= threshold for name in pair)


def evaluate_alerts(
    windows: dict[tuple[str, str], dict[str, WindowStats]],
) -> list[Alert]:
    """Evaluate page and ticket burn-rate rules for every key.

    A page fires when the 5m and 1h burn rates both reach
    :data:`PAGE_BURN_RATE`; a ticket fires when the 1h and 6h burn rates both
    reach :data:`TICKET_BURN_RATE`.  Each key yields at most one alert; a
    page takes precedence over a ticket.
    Output is sorted by service, route, then severity (page first).
    """
    alerts: list[Alert] = []
    for (service, route), stats in sorted(windows.items()):
        page_pair = _PAGE_WINDOWS
        ticket_pair = _TICKET_WINDOWS
        if _breaches(stats, page_pair, PAGE_BURN_RATE):
            alerts.append(
                Alert(
                    service,
                    route,
                    PAGE,
                    page_pair,
                    (stats[page_pair[0]].burn_rate, stats[page_pair[1]].burn_rate),
                    PAGE_BURN_RATE,
                )
            )
        elif _breaches(stats, ticket_pair, TICKET_BURN_RATE):
            alerts.append(
                Alert(
                    service,
                    route,
                    TICKET,
                    ticket_pair,
                    (stats[ticket_pair[0]].burn_rate, stats[ticket_pair[1]].burn_rate),
                    TICKET_BURN_RATE,
                )
            )
    return alerts


@dataclass(frozen=True)
class Digest:
    """Incident digest: windows per key, fired alerts and malformed-line summary."""

    end: float | None
    windows: dict[tuple[str, str], dict[str, WindowStats]]
    alerts: list[Alert]
    malformed: list[MalformedLine] = field(default_factory=list)
    late_dropped: int = 0

    def to_dict(self) -> dict[str, Any]:
        return {
            "end": self.end,
            "late_dropped": self.late_dropped,
            "malformed_count": len(self.malformed),
            "malformed": [m.to_dict() for m in self.malformed],
            "alerts": [a.to_dict() for a in self.alerts],
            "services": [
                {
                    "service": service,
                    "route": route,
                    "windows": {name: stats[name].to_dict() for name in WINDOWS},
                }
                for (service, route), stats in sorted(self.windows.items())
            ],
        }


def build_digest(analyzer: SloLogAnalyzer, end: float | None = None) -> Digest:
    """Build a digest from ``analyzer`` evaluated at a shared ``end`` time."""
    windows = analyzer.window_stats(end)
    return Digest(
        end=end,
        windows=windows,
        alerts=evaluate_alerts(windows),
        malformed=list(analyzer.malformed),
        late_dropped=analyzer.late_dropped,
    )


def render_json(digest: Digest) -> str:
    """Render the digest as sorted, indented JSON (deterministic)."""
    return json.dumps(digest.to_dict(), indent=2, sort_keys=True) + "\n"


def _fmt(value: float | None) -> str:
    return "n/a" if value is None else f"{value:.3f}"


def render_markdown(digest: Digest) -> str:
    """Render the digest as Markdown with a stable row order."""
    lines = ["# SLO incident digest", ""]
    lines.append(f"- Evaluated at: {_fmt(digest.end) if digest.end is not None else 'newest'}")
    lines.append(f"- Late dropped: {digest.late_dropped}")
    lines.append(f"- Malformed lines: {len(digest.malformed)}")
    lines.append("")
    lines.append("## Alerts")
    lines.append("")
    if not digest.alerts:
        lines.append("No alerts fired.")
    else:
        lines.append("| Service | Route | Severity | Windows | Burn rates | Threshold |")
        lines.append("| --- | --- | --- | --- | --- | --- |")
        for a in digest.alerts:
            lines.append(
                f"| {a.service} | {a.route} | {a.severity} | {a.windows[0]}+{a.windows[1]} "
                f"| {_fmt(a.burn_rates[0])}, {_fmt(a.burn_rates[1])} | {a.threshold} |"
            )
    lines.append("")
    lines.append("## Windows")
    lines.append("")
    lines.append("| Service | Route | Window | Requests | Errors | p50 ms | p95 ms | p99 ms | Burn |")
    lines.append("| --- | --- | --- | --- | --- | --- | --- | --- | --- |")
    for (service, route), stats in sorted(digest.windows.items()):
        for name in WINDOWS:
            s = stats[name]
            lines.append(
                f"| {service} | {route} | {name} | {s.requests} | {s.errors} "
                f"| {_fmt(s.p50_ms)} | {_fmt(s.p95_ms)} | {_fmt(s.p99_ms)} | {_fmt(s.burn_rate)} |"
            )
    if digest.malformed:
        lines.append("")
        lines.append("## Malformed lines")
        lines.append("")
        for m in digest.malformed:
            lines.append(f"- line {m.line_number}: {m.reason}")
    return "\n".join(lines) + "\n"
