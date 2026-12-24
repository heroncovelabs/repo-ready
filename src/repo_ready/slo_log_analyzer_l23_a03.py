"""Streaming JSONL service log analyzer with multi-window burn-rate alerts.

Pure standard library.  Each non-blank line is one JSON object with:

- ``service``: non-empty string;
- ``route``: non-empty string;
- ``ts``: finite epoch-seconds number;
- ``latency_ms``: finite number, ``>= 0``;
- ``status``: integer HTTP status in ``100..599``; ``>= 500`` is an error.

:class:`LogAnalyzer` groups events per ``(service, route)`` into
:class:`~repo_ready.slo_windows_l23_a03.SlidingWindowTracker` instances.
Malformed lines are counted by reason and never raise.  Events later than the
lateness horizon are dropped and counted.

Alert evaluation uses the ``5m``, ``1h`` and ``6h`` windows:

- ``page`` when burn rate over 5m and 1h are both ``>= PAGE_BURN_RATE``;
- ``ticket`` when burn rate over 1h and 6h are both ``>= TICKET_BURN_RATE``;
- otherwise no alert (``None``).

:func:`render_markdown` and :func:`render_json` are deterministic: groups are
sorted by service and route, and JSON keys are sorted.
"""

from __future__ import annotations

import json
import math
from collections.abc import Iterable
from typing import Any

from repo_ready.slo_windows_l23_a03 import SlidingWindowTracker, WindowStats

__all__ = [
    "PAGE_BURN_RATE",
    "SEVERITY_PAGE",
    "SEVERITY_TICKET",
    "TICKET_BURN_RATE",
    "LogAnalyzer",
    "evaluate_alerts",
    "parse_record",
    "render_json",
    "render_markdown",
]

#: Burn-rate thresholds (multiples of the budget consumption rate).
PAGE_BURN_RATE = 14.4
TICKET_BURN_RATE = 6.0

SEVERITY_PAGE = "page"
SEVERITY_TICKET = "ticket"

_REQUIRED_WINDOWS = ("5m", "1h", "6h")


class _Malformed(ValueError):
    """Internal: a record failed validation; ``reason`` is the counter key."""

    def __init__(self, reason: str) -> None:
        super().__init__(reason)
        self.reason = reason


def _number(record: dict[str, Any], key: str) -> float:
    value = record.get(key)
    if key not in record:
        raise _Malformed(f"missing_{key}")
    if isinstance(value, bool) or not isinstance(value, (int, float)) or not math.isfinite(value):
        raise _Malformed(f"invalid_{key}")
    return float(value)


def _text(record: dict[str, Any], key: str) -> str:
    if key not in record:
        raise _Malformed(f"missing_{key}")
    value = record[key]
    if not isinstance(value, str) or not value.strip():
        raise _Malformed(f"invalid_{key}")
    return value.strip()


def parse_record(line: str) -> tuple[str, str, float, float, bool]:
    """Parse one JSONL line into ``(service, route, ts, latency_ms, is_error)``.

    Raises:
        ValueError: With the malformed reason (``invalid_json``, ``not_object``,
            ``missing_<field>`` or ``invalid_<field>``) when the line is unusable.
    """
    try:
        record = json.loads(line)
    except (json.JSONDecodeError, TypeError):
        raise _Malformed("invalid_json") from None
    if not isinstance(record, dict):
        raise _Malformed("not_object")
    service = _text(record, "service")
    route = _text(record, "route")
    ts = _number(record, "ts")
    latency = _number(record, "latency_ms")
    if latency < 0:
        raise _Malformed("invalid_latency_ms")
    if "status" not in record:
        raise _Malformed("missing_status")
    status = record["status"]
    if isinstance(status, bool) or not isinstance(status, int) or not 100 <= status <= 599:
        raise _Malformed("invalid_status")
    return service, route, ts, latency, status >= 500


def evaluate_alerts(stats: list[WindowStats]) -> str | None:
    """Return ``page``, ``ticket`` or ``None`` from the 5m/1h/6h window stats.

    Raises:
        ValueError: When one of the 5m, 1h or 6h windows is missing.
    """
    by_name = {item.window: item for item in stats}
    missing = [name for name in _REQUIRED_WINDOWS if name not in by_name]
    if missing:
        raise ValueError(f"missing windows for alert evaluation: {', '.join(missing)}")
    short, medium, long = (by_name[name].burn_rate for name in _REQUIRED_WINDOWS)
    if short >= PAGE_BURN_RATE and medium >= PAGE_BURN_RATE:
        return SEVERITY_PAGE
    if medium >= TICKET_BURN_RATE and long >= TICKET_BURN_RATE:
        return SEVERITY_TICKET
    return None


class LogAnalyzer:
    """Ingest JSONL lines and keep one sliding-window tracker per service/route.

    Args:
        slo_target: Availability objective in ``(0, 1)``.
        lateness_seconds: Out-of-order tolerance passed to each tracker.
    """

    def __init__(self, slo_target: float = 0.999, lateness_seconds: float = 60.0) -> None:
        # Validate eagerly so a bad configuration fails before any ingestion.
        SlidingWindowTracker(slo_target, lateness_seconds)
        self.slo_target = slo_target
        self.lateness_seconds = lateness_seconds
        self.groups: dict[tuple[str, str], SlidingWindowTracker] = {}
        self.accepted = 0
        self.malformed = 0
        self.malformed_reasons: dict[str, int] = {}
        self.late_dropped = 0

    def ingest_line(self, line: str) -> bool:
        """Ingest one raw line; return ``True`` when it was accepted."""
        if not line.strip():
            return False
        try:
            service, route, ts, latency, is_error = parse_record(line)
        except ValueError as exc:
            reason = getattr(exc, "reason", "invalid_record")
            self.malformed += 1
            self.malformed_reasons[reason] = self.malformed_reasons.get(reason, 0) + 1
            return False
        key = (service, route)
        tracker = self.groups.get(key)
        if tracker is None:
            tracker = SlidingWindowTracker(self.slo_target, self.lateness_seconds)
            self.groups[key] = tracker
        if not tracker.add(ts, latency, is_error):
            self.late_dropped += 1
            return False
        self.accepted += 1
        return True

    def ingest_lines(self, lines: Iterable[str]) -> int:
        """Ingest an iterable of lines (streaming); return the accepted count."""
        return sum(1 for line in lines if self.ingest_line(line))

    def report(self, now: float | None = None) -> dict[str, Any]:
        """Return a JSON-ready summary of every group, sorted by service and route.

        ``now`` fixes the snapshot time for all groups; when omitted each group
        is evaluated at its own watermark.
        """
        groups = []
        for (service, route) in sorted(self.groups):
            tracker = self.groups[(service, route)]
            windows = tracker.snapshot(now)
            groups.append(
                {
                    "service": service,
                    "route": route,
                    "windows": [item.to_dict() for item in windows],
                    "severity": evaluate_alerts(windows),
                }
            )
        return {
            "accepted": self.accepted,
            "malformed": self.malformed,
            "malformed_reasons": dict(sorted(self.malformed_reasons.items())),
            "late_dropped": self.late_dropped,
            "slo_target": self.slo_target,
            "groups": groups,
        }


def render_json(report: dict[str, Any]) -> str:
    """Serialise a :meth:`LogAnalyzer.report` deterministically."""
    return json.dumps(report, sort_keys=True, indent=2) + "\n"


def _fmt(value: float | None) -> str:
    return "-" if value is None else f"{value:.3f}"


def render_markdown(report: dict[str, Any]) -> str:
    """Render a :meth:`LogAnalyzer.report` as a deterministic Markdown digest."""
    lines = [
        "# SLO Incident Digest",
        "",
        f"- SLO target: {report['slo_target']}",
        f"- Accepted events: {report['accepted']}",
        f"- Malformed lines: {report['malformed']}",
        f"- Late events dropped: {report['late_dropped']}",
        "",
    ]
    alerts = [g for g in report["groups"] if g["severity"] is not None]
    lines.append(f"## Alerts ({len(alerts)})")
    lines.append("")
    if not alerts:
        lines.append("No burn-rate alerts.")
    for group in alerts:
        lines.append(f"- [{group['severity'].upper()}] {group['service']} {group['route']}")
    lines.append("")
    lines.append("## Groups")
    lines.append("")
    lines.append("| Service | Route | Window | Total | Errors | p50 ms | p95 ms | p99 ms | Burn rate |")
    lines.append("|---|---|---|---|---|---|---|---|---|")
    for group in report["groups"]:
        for win in group["windows"]:
            lines.append(
                f"| {group['service']} | {group['route']} | {win['window']} | {win['total']} "
                f"| {win['errors']} | {_fmt(win['p50_ms'])} | {_fmt(win['p95_ms'])} "
                f"| {_fmt(win['p99_ms'])} | {win['burn_rate']:.3f} |"
            )
    return "\n".join(lines) + "\n"
