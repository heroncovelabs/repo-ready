"""Streaming JSONL service-log analyzer with multi-window burn-rate alerts.

Pure standard library.  Each non-blank input line must be a JSON object with:

- ``ts``: finite epoch seconds (number, not bool, >= 0);
- ``service`` and ``route``: non-empty strings;
- ``latency_ms``: finite number >= 0;
- ``status``: integer HTTP status in 100..599.  Statuses >= 500 are errors.

Lines that are not valid JSON or violate this shape are counted as malformed
and skipped; they never raise.  An event is *late* when its timestamp is more
than ``lateness_seconds`` behind the newest timestamp seen so far (the
watermark); late events are counted and dropped, while in-horizon out-of-order
events are kept.

Alerting uses two multi-window rules evaluated per (service, route) group at
the watermark:

- ``page`` when the 5m and 1h burn rates both reach :data:`PAGE_BURN_RATE`;
- ``ticket`` when the 1h and 6h burn rates both reach :data:`TICKET_BURN_RATE`
  (and no page fired).
"""

from __future__ import annotations

import json
import math
from collections import defaultdict
from collections.abc import Iterable
from dataclasses import asdict, dataclass, field
from typing import Any

from repo_ready.slo_windows_l23_a03 import (
    LONGEST_WINDOW_SECONDS,
    WindowStats,
    validate_slo_target,
    window_stats,
)

__all__ = [
    "PAGE_BURN_RATE",
    "PAGE_WINDOWS",
    "TICKET_BURN_RATE",
    "TICKET_WINDOWS",
    "Alert",
    "GroupReport",
    "SloLogAnalyzer",
]

PAGE_BURN_RATE: float = 14.4
PAGE_WINDOWS: tuple[str, str] = ("5m", "1h")
TICKET_BURN_RATE: float = 6.0
TICKET_WINDOWS: tuple[str, str] = ("1h", "6h")

_SEVERITY_ORDER = {"page": 0, "ticket": 1}


class _Malformed(ValueError):
    """Internal: a record failed validation; the message is the reason."""


@dataclass(frozen=True)
class Alert:
    """A burn-rate alert for one group."""

    severity: str
    service: str
    route: str
    windows: tuple[str, str]
    burn_rates: dict[str, float]
    threshold: float


@dataclass(frozen=True)
class GroupReport:
    """Per-group window aggregates at the evaluation time."""

    service: str
    route: str
    windows: tuple[WindowStats, ...]


def _is_real(value: object) -> bool:
    return isinstance(value, (int, float)) and not isinstance(value, bool) and math.isfinite(value)


def _parse_record(line: str) -> tuple[str, str, float, float, bool]:
    try:
        obj: Any = json.loads(line)
    except ValueError as exc:
        raise _Malformed("invalid_json") from exc
    if not isinstance(obj, dict):
        raise _Malformed("not_an_object")
    ts = obj.get("ts")
    if not _is_real(ts) or ts < 0:
        raise _Malformed("bad_ts")
    service = obj.get("service")
    if not isinstance(service, str) or not service:
        raise _Malformed("bad_service")
    route = obj.get("route")
    if not isinstance(route, str) or not route:
        raise _Malformed("bad_route")
    latency = obj.get("latency_ms")
    if not _is_real(latency) or latency < 0:
        raise _Malformed("bad_latency")
    status = obj.get("status")
    if not isinstance(status, int) or isinstance(status, bool) or not 100 <= status <= 599:
        raise _Malformed("bad_status")
    return service, route, float(ts), float(latency), status >= 500


@dataclass
class SloLogAnalyzer:
    """Stateful analyzer fed with JSONL lines via :meth:`ingest_lines`."""

    slo_target: float = 0.999
    lateness_seconds: float = 60.0
    accepted: int = 0
    malformed: int = 0
    late: int = 0
    malformed_reasons: dict[str, int] = field(default_factory=dict)
    watermark: float | None = None
    _events: dict[tuple[str, str], list[tuple[float, float, bool]]] = field(
        default_factory=lambda: defaultdict(list), repr=False
    )

    def __post_init__(self) -> None:
        self.slo_target = validate_slo_target(self.slo_target)
        if not _is_real(self.lateness_seconds) or self.lateness_seconds < 0:
            raise ValueError(
                f"lateness_seconds must be a finite number >= 0, got {self.lateness_seconds!r}"
            )
        self.lateness_seconds = float(self.lateness_seconds)

    def ingest_lines(self, lines: Iterable[str]) -> None:
        """Consume an iterable of JSONL lines (a file object works too)."""
        for raw in lines:
            line = raw.strip()
            if not line:
                continue
            try:
                service, route, ts, latency, is_error = _parse_record(line)
            except _Malformed as exc:
                self.malformed += 1
                reason = str(exc)
                self.malformed_reasons[reason] = self.malformed_reasons.get(reason, 0) + 1
                continue
            if self.watermark is None or ts > self.watermark:
                self.watermark = ts
            if ts < self.watermark - self.lateness_seconds:
                self.late += 1
                continue
            self.accepted += 1
            events = self._events[(service, route)]
            events.append((ts, latency, is_error))
            cutoff = self.watermark - LONGEST_WINDOW_SECONDS
            if len(events) > 1 and events[0][0] <= cutoff:
                events[:] = [e for e in events if e[0] > cutoff]

    def groups(self) -> tuple[GroupReport, ...]:
        """Window stats for every group seen, sorted by (service, route)."""
        if self.watermark is None:
            return ()
        return tuple(
            GroupReport(service, route, window_stats(self._events[(service, route)], self.watermark, self.slo_target))
            for service, route in sorted(self._events)
        )

    def alerts(self) -> tuple[Alert, ...]:
        """Alerts for all groups, page before ticket, then by (service, route)."""
        found: list[Alert] = []
        for group in self.groups():
            by_name = {w.name: w for w in group.windows}
            for severity, windows, threshold in (
                ("page", PAGE_WINDOWS, PAGE_BURN_RATE),
                ("ticket", TICKET_WINDOWS, TICKET_BURN_RATE),
            ):
                rates = {name: by_name[name].burn_rate for name in windows}
                if all(rate >= threshold for rate in rates.values()):
                    found.append(Alert(severity, group.service, group.route, windows, rates, threshold))
                    break
        found.sort(key=lambda a: (_SEVERITY_ORDER[a.severity], a.service, a.route))
        return tuple(found)

    def report(self) -> dict[str, Any]:
        """A JSON-ready dict; identical inputs always give identical output."""
        return {
            "slo_target": self.slo_target,
            "lateness_seconds": self.lateness_seconds,
            "evaluated_at": self.watermark,
            "counts": {
                "accepted": self.accepted,
                "malformed": self.malformed,
                "late": self.late,
                "malformed_reasons": dict(sorted(self.malformed_reasons.items())),
            },
            "groups": [
                {
                    "service": g.service,
                    "route": g.route,
                    "windows": [_window_dict(w) for w in g.windows],
                }
                for g in self.groups()
            ],
            "alerts": [asdict(a) | {"windows": list(a.windows)} for a in self.alerts()],
        }

    def to_json(self) -> str:
        """Deterministic JSON digest."""
        return json.dumps(self.report(), indent=2, sort_keys=True) + "\n"

    def to_markdown(self) -> str:
        """Deterministic Markdown incident digest."""
        rep = self.report()
        lines = [
            "# SLO incident digest",
            "",
            f"- SLO target: {self.slo_target}",
            f"- Lateness horizon: {self.lateness_seconds}s",
            f"- Evaluated at: {self.watermark if self.watermark is not None else 'n/a'}",
            f"- Accepted: {self.accepted}, late: {self.late}, malformed: {self.malformed}",
            "",
            "## Alerts",
            "",
        ]
        if not rep["alerts"]:
            lines.append("No alerts.")
        else:
            lines += ["| Severity | Service | Route | Burn rates |", "| --- | --- | --- | --- |"]
            for a in rep["alerts"]:
                rates = ", ".join(f"{k}={a['burn_rates'][k]:.2f}" for k in a["windows"])
                lines.append(f"| {a['severity']} | {a['service']} | {a['route']} | {rates} |")
        lines += ["", "## Groups", ""]
        if not rep["groups"]:
            lines.append("No traffic.")
        for g in rep["groups"]:
            lines += [f"### {g['service']} {g['route']}", "", "| Window | Total | Errors | Burn | p50 ms | p95 ms | p99 ms |", "| --- | --- | --- | --- | --- | --- | --- |"]
            for w in g["windows"]:
                pct = [
                    "n/a" if w[k] is None else f"{w[k]:.2f}"
                    for k in ("p50_ms", "p95_ms", "p99_ms")
                ]
                lines.append(
                    f"| {w['name']} | {w['total']} | {w['errors']} | {w['burn_rate']:.2f} | {pct[0]} | {pct[1]} | {pct[2]} |"
                )
            lines.append("")
        return "\n".join(lines).rstrip("\n") + "\n"


def _window_dict(w: WindowStats) -> dict[str, Any]:
    return asdict(w)
