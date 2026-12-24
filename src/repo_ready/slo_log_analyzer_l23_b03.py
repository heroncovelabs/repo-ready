"""Streaming JSONL service log analyzer with multi-window burn-rate alerts.

Pure standard library.  Each non-blank input line is a JSON object with:

- ``ts``: finite epoch-seconds number of the request;
- ``service``: non-empty string;
- ``route``: non-empty string;
- ``latency_ms``: finite number ``>= 0``;
- ``status``: integer HTTP status; ``>= 500`` counts as an error.

Lines that are not valid JSON, not objects or missing/invalid fields are
counted in :attr:`AnalysisResult.malformed` and skipped; they never raise.
Records are grouped per ``(service, route)`` in a
:class:`~repo_ready.slo_windows_l23_b03.WindowStore`.

Alert evaluation uses the standard multi-window burn-rate pattern.  A
*page* fires when both the 5m and 1h burn rates reach
:data:`PAGE_BURN_RATE`; a *ticket* fires when both the 1h and 6h burn rates
reach :data:`TICKET_BURN_RATE`.  :func:`build_digest` renders the alerts as
deterministic Markdown or JSON.
"""

from __future__ import annotations

import json
import math
from collections.abc import Iterable
from dataclasses import dataclass, field
from typing import Any

from .slo_windows_l23_b03 import WINDOW_SECONDS, WindowStats, WindowStore  # noqa: I001

__all__ = [
    "PAGE_BURN_RATE",
    "TICKET_BURN_RATE",
    "Alert",
    "AnalysisResult",
    "analyze_lines",
    "build_digest",
    "evaluate_alerts",
    "parse_line",
]

#: Burn-rate thresholds for the two severities.
PAGE_BURN_RATE = 14.4
TICKET_BURN_RATE = 6.0

_REQUIRED = ("ts", "service", "route", "latency_ms", "status")


def _is_number(value: object) -> bool:
    return isinstance(value, (int, float)) and not isinstance(value, bool) and math.isfinite(value)


def parse_line(line: str) -> dict[str, Any] | None:
    """Parse one JSONL line into a normalised record, or return ``None``.

    The record has keys ``ts`` (float), ``service``, ``route`` (stripped
    strings), ``latency_ms`` (float) and ``ok`` (bool, status below 500).
    """
    try:
        raw = json.loads(line)
    except (TypeError, ValueError):
        return None
    if not isinstance(raw, dict) or any(key not in raw for key in _REQUIRED):
        return None
    ts, service, route = raw["ts"], raw["service"], raw["route"]
    latency, status = raw["latency_ms"], raw["status"]
    if not _is_number(ts) or not _is_number(latency) or latency < 0:
        return None
    if not isinstance(service, str) or not service.strip():
        return None
    if not isinstance(route, str) or not route.strip():
        return None
    if isinstance(status, bool) or not isinstance(status, int) or not 100 <= status <= 999:
        return None
    return {
        "ts": float(ts),
        "service": service.strip(),
        "route": route.strip(),
        "latency_ms": float(latency),
        "ok": status < 500,
    }


@dataclass
class AnalysisResult:
    """Outcome of analysing a log stream.

    ``stores`` maps ``(service, route)`` to its window store; ``lines`` counts
    every line read (blank lines excluded), ``malformed`` the rejected ones,
    and ``late_dropped`` the records older than the lateness horizon.
    """

    stores: dict[tuple[str, str], WindowStore] = field(default_factory=dict)
    lines: int = 0
    accepted: int = 0
    malformed: int = 0
    late_dropped: int = 0
    newest: float | None = None


def analyze_lines(
    lines: Iterable[str],
    *,
    slo_target: float = 0.999,
    lateness_seconds: float = 0.0,
) -> AnalysisResult:
    """Stream ``lines`` into per-(service, route) window stores.

    Blank lines are ignored.  Malformed lines are counted, never raised.
    Raises ``ValueError`` only for invalid ``slo_target``/``lateness_seconds``.
    """
    result = AnalysisResult()
    # Validate the configuration up front, even when the stream is empty.
    WindowStore(slo_target=slo_target, lateness_seconds=lateness_seconds)
    for raw_line in lines:
        if not raw_line.strip():
            continue
        result.lines += 1
        record = parse_line(raw_line)
        if record is None:
            result.malformed += 1
            continue
        key = (record["service"], record["route"])
        store = result.stores.get(key)
        if store is None:
            store = WindowStore(slo_target=slo_target, lateness_seconds=lateness_seconds)
            result.stores[key] = store
        if store.add(record["ts"], record["latency_ms"], record["ok"]):
            result.accepted += 1
        else:
            result.late_dropped += 1
    for store in result.stores.values():
        if store.newest is not None and (result.newest is None or store.newest > result.newest):
            result.newest = store.newest
    return result


@dataclass(frozen=True)
class Alert:
    """A burn-rate alert for one ``(service, route)`` group."""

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


def evaluate_alerts(result: AnalysisResult, now: float) -> list[Alert]:
    """Evaluate page and ticket burn-rate alerts at reference time ``now``.

    Returns alerts sorted by service, route, then severity (``page`` first).
    Groups with no traffic in a window never alert for that window.
    """
    if not _is_number(now):
        raise ValueError("now must be a finite number")
    alerts: list[Alert] = []
    for (service, route), store in sorted(result.stores.items()):
        stats = store.all_windows(now)
        short, mid, long_ = stats["5m"], stats["1h"], stats["6h"]
        if _burning(short, mid, PAGE_BURN_RATE):
            alerts.append(
                Alert(service, route, "page", ("5m", "1h"), (short.burn_rate, mid.burn_rate))
            )
        if _burning(mid, long_, TICKET_BURN_RATE):
            alerts.append(
                Alert(service, route, "ticket", ("1h", "6h"), (mid.burn_rate, long_.burn_rate))
            )
    return alerts


def _burning(first: WindowStats, second: WindowStats, threshold: float) -> bool:
    # Both windows must carry traffic and burn at or above the threshold.
    return (
        first.total > 0
        and second.total > 0
        and first.burn_rate >= threshold
        and second.burn_rate >= threshold
    )


def _digest_payload(result: AnalysisResult, alerts: list[Alert], now: float) -> dict[str, Any]:
    groups = []
    for (service, route), store in sorted(result.stores.items()):
        stats = store.all_windows(now)
        groups.append(
            {
                "service": service,
                "route": route,
                "windows": [stats[label].to_dict() for label in WINDOW_SECONDS],
            }
        )
    return {
        "now": now,
        "lines": result.lines,
        "accepted": result.accepted,
        "malformed": result.malformed,
        "late_dropped": result.late_dropped,
        "alerts": [alert.to_dict() for alert in alerts],
        "groups": groups,
    }


def build_digest(result: AnalysisResult, now: float, fmt: str = "markdown") -> str:
    """Render an incident digest as ``"markdown"`` or ``"json"``.

    Output is deterministic: groups and alerts are sorted and JSON keys are
    sorted.  Raises ``ValueError`` for an unknown ``fmt``.
    """
    if fmt not in ("markdown", "json"):
        raise ValueError(f"fmt must be 'markdown' or 'json', got {fmt!r}")
    alerts = evaluate_alerts(result, now)
    payload = _digest_payload(result, alerts, now)
    if fmt == "json":
        return json.dumps(payload, sort_keys=True, indent=2) + "\n"
    lines = [
        "# SLO incident digest",
        "",
        f"- Reference time: {now}",
        f"- Lines: {result.lines}",
        f"- Accepted: {result.accepted}",
        f"- Malformed: {result.malformed}",
        f"- Late dropped: {result.late_dropped}",
        "",
        "## Alerts",
        "",
    ]
    if not alerts:
        lines.append("No burn-rate alerts.")
    else:
        lines.append("| Service | Route | Severity | Windows | Burn rates |")
        lines.append("| --- | --- | --- | --- | --- |")
        for alert in alerts:
            rates = ", ".join(f"{rate:.2f}" for rate in alert.burn_rates)
            windows = " / ".join(alert.windows)
            lines.append(
                f"| {alert.service} | {alert.route} | {alert.severity} | {windows} | {rates} |"
            )
    lines.extend(["", "## Groups", ""])
    if not payload["groups"]:
        lines.append("No traffic.")
    for group in payload["groups"]:
        lines.append(f"### {group['service']} {group['route']}")
        lines.append("")
        lines.append("| Window | Total | Errors | Error rate | p50 | p95 | p99 | Burn rate |")
        lines.append("| --- | --- | --- | --- | --- | --- | --- | --- |")
        for window in group["windows"]:
            lines.append(
                "| {window} | {total} | {errors} | {error_rate:.4f} | {p50} | {p95} | {p99} "
                "| {burn_rate:.2f} |".format(
                    window=window["window"],
                    total=window["total"],
                    errors=window["errors"],
                    error_rate=window["error_rate"],
                    p50=_fmt_ms(window["p50"]),
                    p95=_fmt_ms(window["p95"]),
                    p99=_fmt_ms(window["p99"]),
                    burn_rate=window["burn_rate"],
                )
            )
        lines.append("")
    return "\n".join(lines).rstrip("\n") + "\n"


def _fmt_ms(value: float | None) -> str:
    return "-" if value is None else f"{value:.1f}"
