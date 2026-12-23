"""Streaming JSONL service-log analyzer with multi-window burn-rate alerts.

Pure standard library.  :class:`SloLogAnalyzer` consumes JSON Lines one line
at a time (any iterable of strings, so files stream without being loaded).
Each record must be a JSON object with:

- ``service``: non-empty string;
- ``route``: non-empty string;
- ``ts``: finite number, event time in epoch seconds;
- ``latency_ms``: finite number >= 0;
- ``status``: integer HTTP status in ``[100, 599]``; ``>= 500`` is an error.

Blank lines are skipped silently.  Anything else that cannot be used is counted
as malformed and never raises.  Records older than the newest accepted event
minus ``lateness_seconds`` are counted as late and dropped; records within the
horizon are accepted out of order.

Alert rules (multi-window, multi-burn-rate):

- ``page``: burn rate >= :data:`PAGE_BURN_RATE` over both 5m and 1h;
- ``ticket``: burn rate >= :data:`TICKET_BURN_RATE` over both 1h and 6h.

Page takes precedence over ticket.  :meth:`SloLogAnalyzer.digest` renders the
result as Markdown or JSON with sorted keys so output is deterministic.
"""

from __future__ import annotations

import json
import math
from dataclasses import dataclass
from typing import Any, Iterable, Optional

from repo_ready.slo_windows_l23_b03 import (
    WINDOW_SECONDS,
    SlidingWindowAggregator,
    WindowStats,
)

__all__ = [
    "PAGE_BURN_RATE",
    "TICKET_BURN_RATE",
    "Alert",
    "SloLogAnalyzer",
    "parse_record",
]

#: Burn-rate threshold for a page (fast burn, checked on 5m and 1h).
PAGE_BURN_RATE: float = 14.4
#: Burn-rate threshold for a ticket (slow burn, checked on 1h and 6h).
TICKET_BURN_RATE: float = 6.0

_PAGE_WINDOWS = ("5m", "1h")
_TICKET_WINDOWS = ("1h", "6h")


class RecordError(ValueError):
    """Raised by :func:`parse_record` for a malformed record."""


@dataclass(frozen=True)
class Record:
    service: str
    route: str
    timestamp: float
    latency_ms: float
    is_error: bool


@dataclass(frozen=True)
class Alert:
    service: str
    route: str
    severity: str
    windows: tuple[str, str]
    burn_rates: tuple[float, float]


def _number(name: str, value: Any) -> float:
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise RecordError(f"{name} must be a number")
    number = float(value)
    if not math.isfinite(number):
        raise RecordError(f"{name} must be finite")
    return number


def _text(name: str, value: Any) -> str:
    if not isinstance(value, str) or not value.strip():
        raise RecordError(f"{name} must be a non-empty string")
    return value


def parse_record(line: str) -> Record:
    """Parse one JSONL line into a :class:`Record`.

    Raises :class:`RecordError` for invalid JSON, a non-object payload, or any
    missing or ill-typed field.
    """
    try:
        payload = json.loads(line)
    except (TypeError, ValueError) as exc:
        raise RecordError(f"invalid JSON: {exc}") from None
    if not isinstance(payload, dict):
        raise RecordError("record must be a JSON object")
    for key in ("service", "route", "ts", "latency_ms", "status"):
        if key not in payload:
            raise RecordError(f"missing field {key!r}")
    service = _text("service", payload["service"])
    route = _text("route", payload["route"])
    timestamp = _number("ts", payload["ts"])
    latency = _number("latency_ms", payload["latency_ms"])
    if latency < 0.0:
        raise RecordError("latency_ms must be >= 0")
    status = payload["status"]
    if isinstance(status, bool) or not isinstance(status, int):
        raise RecordError("status must be an integer")
    if not 100 <= status <= 599:
        raise RecordError("status must be in [100, 599]")
    return Record(service, route, timestamp, latency, status >= 500)


class SloLogAnalyzer:
    """Group JSONL observations by ``(service, route)`` and evaluate SLOs."""

    def __init__(self, slo_target: float = 0.999, lateness_seconds: float = 60.0) -> None:
        # Validation happens inside the aggregator on first use; check here too
        # so a bad configuration fails at construction time.
        probe = SlidingWindowAggregator(lateness_seconds)
        probe.stats(300, slo_target, now=0.0)
        self._slo_target = float(slo_target)
        self._lateness = float(lateness_seconds)
        self._groups: dict[tuple[str, str], SlidingWindowAggregator] = {}
        self.accepted = 0
        self.malformed = 0
        self.late = 0
        self.blank = 0
        self.malformed_reasons: dict[str, int] = {}
        self._latest: Optional[float] = None

    @property
    def slo_target(self) -> float:
        return self._slo_target

    def ingest_line(self, line: str) -> bool:
        """Process one raw line.  Return ``True`` if it was accepted."""
        if not line.strip():
            self.blank += 1
            return False
        try:
            record = parse_record(line)
        except RecordError as exc:
            self.malformed += 1
            key = str(exc)
            self.malformed_reasons[key] = self.malformed_reasons.get(key, 0) + 1
            return False
        key = (record.service, record.route)
        group = self._groups.get(key)
        if group is None:
            group = SlidingWindowAggregator(self._lateness)
            self._groups[key] = group
        if not group.add(record.timestamp, record.latency_ms, record.is_error):
            self.late += 1
            return False
        self.accepted += 1
        if self._latest is None or record.timestamp > self._latest:
            self._latest = record.timestamp
        return True

    def ingest(self, lines: Iterable[str]) -> int:
        """Process many lines; return the number accepted."""
        return sum(1 for line in lines if self.ingest_line(line))

    @property
    def latest(self) -> Optional[float]:
        """Newest accepted event time across all groups, or ``None``."""
        return self._latest

    def groups(self) -> list[tuple[str, str]]:
        """Sorted ``(service, route)`` keys seen so far."""
        return sorted(self._groups)

    def window_stats(self, service: str, route: str) -> dict[str, WindowStats]:
        """Stats for every named window, evaluated at the global latest time."""
        group = self._groups.get((service, route))
        now = self._latest if self._latest is not None else 0.0
        result: dict[str, WindowStats] = {}
        for name, seconds in WINDOW_SECONDS.items():
            if group is None:
                empty = SlidingWindowAggregator(self._lateness)
                result[name] = empty.stats(seconds, self._slo_target, now=now)
            else:
                result[name] = group.stats(seconds, self._slo_target, now=now)
        return result

    def evaluate(self) -> list[Alert]:
        """Return alerts for every group, sorted by service then route."""
        alerts: list[Alert] = []
        for service, route in self.groups():
            stats = self.window_stats(service, route)
            page = self._check(stats, _PAGE_WINDOWS, PAGE_BURN_RATE)
            ticket = self._check(stats, _TICKET_WINDOWS, TICKET_BURN_RATE)
            if page is not None:
                alerts.append(Alert(service, route, "page", *page))
            elif ticket is not None:
                alerts.append(Alert(service, route, "ticket", *ticket))
        return alerts

    @staticmethod
    def _check(
        stats: dict[str, WindowStats],
        windows: tuple[str, str],
        threshold: float,
    ) -> Optional[tuple[tuple[str, str], tuple[float, float]]]:
        rates = (stats[windows[0]].burn_rate, stats[windows[1]].burn_rate)
        if rates[0] >= threshold and rates[1] >= threshold:
            return windows, rates
        return None

    def digest(self, fmt: str = "markdown") -> str:
        """Render the incident digest as ``"markdown"`` or ``"json"``."""
        if fmt == "json":
            return json.dumps(self._digest_data(), sort_keys=True, indent=2) + "\n"
        if fmt == "markdown":
            return self._digest_markdown()
        raise ValueError("fmt must be 'markdown' or 'json'")

    def _digest_data(self) -> dict[str, Any]:
        alerts = self.evaluate()
        services: list[dict[str, Any]] = []
        for service, route in self.groups():
            stats = self.window_stats(service, route)
            services.append(
                {
                    "service": service,
                    "route": route,
                    "windows": {
                        name: {
                            "total": s.total,
                            "errors": s.errors,
                            "error_rate": s.error_rate,
                            "burn_rate": s.burn_rate,
                            "p50": s.p50,
                            "p95": s.p95,
                            "p99": s.p99,
                        }
                        for name, s in stats.items()
                    },
                }
            )
        return {
            "slo_target": self._slo_target,
            "lateness_seconds": self._lateness,
            "latest": self._latest,
            "accepted": self.accepted,
            "late": self.late,
            "malformed": self.malformed,
            "blank": self.blank,
            "malformed_reasons": dict(sorted(self.malformed_reasons.items())),
            "alerts": [
                {
                    "service": a.service,
                    "route": a.route,
                    "severity": a.severity,
                    "windows": list(a.windows),
                    "burn_rates": list(a.burn_rates),
                }
                for a in alerts
            ],
            "routes": services,
        }

    def _digest_markdown(self) -> str:
        data = self._digest_data()
        lines = [
            "# SLO incident digest",
            "",
            f"- SLO target: {data['slo_target']}",
            f"- Lateness horizon (s): {data['lateness_seconds']}",
            f"- Accepted: {data['accepted']}",
            f"- Late (dropped): {data['late']}",
            f"- Malformed: {data['malformed']}",
            "",
            "## Alerts",
            "",
        ]
        if not data["alerts"]:
            lines.append("No alerts.")
        else:
            lines.append("| Service | Route | Severity | Burn (short) | Burn (long) |")
            lines.append("| --- | --- | --- | --- | --- |")
            for a in data["alerts"]:
                lines.append(
                    f"| {a['service']} | {a['route']} | {a['severity']} | "
                    f"{a['burn_rates'][0]:.2f} ({a['windows'][0]}) | "
                    f"{a['burn_rates'][1]:.2f} ({a['windows'][1]}) |"
                )
        lines += ["", "## Routes", ""]
        for entry in data["routes"]:
            lines.append(f"### {entry['service']} {entry['route']}")
            lines.append("")
            lines.append("| Window | Total | Errors | Error rate | Burn | p50 | p95 | p99 |")
            lines.append("| --- | --- | --- | --- | --- | --- | --- | --- |")
            for name, w in entry["windows"].items():
                lines.append(
                    f"| {name} | {w['total']} | {w['errors']} | {w['error_rate']:.4f} | "
                    f"{w['burn_rate']:.2f} | {_fmt(w['p50'])} | {_fmt(w['p95'])} | {_fmt(w['p99'])} |"
                )
            lines.append("")
        return "\n".join(lines).rstrip("\n") + "\n"


def _fmt(value: Optional[float]) -> str:
    return "-" if value is None else f"{value:.3f}"
