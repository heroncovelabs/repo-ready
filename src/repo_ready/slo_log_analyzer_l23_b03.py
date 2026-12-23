"""Streaming JSONL service log analyzer with multi-window SLO alerts.

Each input line is a JSON object describing one request::

    {"ts": "2026-01-01T00:00:00Z", "service": "api", "route": "/users",
     "latency_ms": 12.5, "status": 200}

``ts`` is either epoch seconds or an ISO-8601 string (naive values are read as
UTC). A request counts as an error when ``status`` is 500 or higher. Lines are
processed one at a time, so arbitrarily large files can be analysed. Lines that
are not valid records are counted per reason instead of raising; blank lines
are ignored.

Events may arrive out of order. The analyzer tracks a watermark, the newest
timestamp seen so far, and accepts older events as long as they are no more
than ``lateness_s`` seconds behind it; anything older is counted as late and
dropped. All windows are evaluated at the watermark.

``SloLogAnalyzer.digest`` returns a JSON-ready summary per service and route,
and ``render_json`` / ``render_markdown`` turn it into byte-for-byte stable
incident reports for the same input.
"""

from __future__ import annotations

import json
import math
from collections import Counter
from collections.abc import Iterable, Mapping, Sequence
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path

from repo_ready.slo_windows_l23_b03 import (
    DEFAULT_POLICIES,
    PAGE,
    TICKET,
    WINDOWS,
    AlertPolicy,
    SlidingWindowAggregator,
    evaluate_alerts,
)

OK = "ok"
_SEVERITY_ORDER = (PAGE, TICKET)


class MalformedRecord(ValueError):
    """Raised by ``parse_record`` with a short, countable ``reason``."""

    def __init__(self, reason: str) -> None:
        super().__init__(reason)
        self.reason = reason


@dataclass(frozen=True)
class LogRecord:
    ts: float
    service: str
    route: str
    latency_ms: float
    is_error: bool


def _is_number(value: object) -> bool:
    return isinstance(value, (int, float)) and not isinstance(value, bool) and math.isfinite(value)


def _parse_ts(value: object) -> float:
    if _is_number(value):
        return float(value)
    if isinstance(value, str):
        try:
            parsed = datetime.fromisoformat(value)
        except ValueError:
            raise MalformedRecord("invalid_field:ts") from None
        if parsed.tzinfo is None:
            parsed = parsed.replace(tzinfo=timezone.utc)
        return parsed.timestamp()
    raise MalformedRecord("invalid_field:ts")


def parse_record(line: str) -> LogRecord:
    """Parse one JSONL line, raising ``MalformedRecord`` if it is unusable."""
    try:
        data = json.loads(line)
    except json.JSONDecodeError:
        raise MalformedRecord("invalid_json") from None
    if not isinstance(data, dict):
        raise MalformedRecord("not_object")
    for field in ("ts", "service", "route", "latency_ms", "status"):
        if field not in data:
            raise MalformedRecord(f"missing_field:{field}")
    ts = _parse_ts(data["ts"])
    for field in ("service", "route"):
        if not isinstance(data[field], str) or not data[field]:
            raise MalformedRecord(f"invalid_field:{field}")
    latency = data["latency_ms"]
    if not _is_number(latency) or latency < 0:
        raise MalformedRecord("invalid_field:latency_ms")
    status = data["status"]
    if not isinstance(status, int) or isinstance(status, bool) or not 100 <= status <= 599:
        raise MalformedRecord("invalid_field:status")
    return LogRecord(
        ts=ts,
        service=data["service"],
        route=data["route"],
        latency_ms=latency,
        is_error=status >= 500,
    )


class SloLogAnalyzer:
    """Aggregates request logs per (service, route) and evaluates SLO alerts."""

    def __init__(
        self,
        slo_target: float = 0.999,
        lateness_s: float = 60.0,
        windows: Mapping[str, int] = WINDOWS,
        policies: Sequence[AlertPolicy] = DEFAULT_POLICIES,
    ) -> None:
        if not 0 < slo_target < 1:
            raise ValueError(f"slo_target must be in (0, 1), got {slo_target}")
        if lateness_s < 0:
            raise ValueError(f"lateness_s must be non-negative, got {lateness_s}")
        self.slo_target = slo_target
        self.lateness_s = lateness_s
        self.windows = dict(windows)
        self.policies = tuple(policies)
        self.watermark: float | None = None
        self.lines = 0
        self.accepted = 0
        self.late = 0
        self.malformed: Counter[str] = Counter()
        self._groups: dict[tuple[str, str], SlidingWindowAggregator] = {}

    def ingest_line(self, line: str) -> bool:
        """Process one line; return True if it was accepted into the windows."""
        if not line.strip():
            return False
        self.lines += 1
        try:
            record = parse_record(line)
        except MalformedRecord as exc:
            self.malformed[exc.reason] += 1
            return False
        if self.watermark is not None and record.ts < self.watermark - self.lateness_s:
            self.late += 1
            return False
        self.watermark = record.ts if self.watermark is None else max(self.watermark, record.ts)
        key = (record.service, record.route)
        group = self._groups.get(key)
        if group is None:
            group = self._groups[key] = SlidingWindowAggregator(self.windows)
        group.add(record.ts, record.latency_ms, record.is_error)
        group.prune(self.watermark)
        self.accepted += 1
        return True

    def ingest(self, lines: Iterable[str]) -> SloLogAnalyzer:
        for line in lines:
            self.ingest_line(line)
        return self

    def digest(self) -> dict[str, object]:
        """Return a deterministic, JSON-serialisable summary of the stream."""
        groups = []
        for (service, route), aggregator in sorted(self._groups.items()):
            stats = aggregator.snapshot(self.watermark, self.slo_target)
            alerts = evaluate_alerts(stats, self.policies)
            fired = {alert.severity for alert in alerts}
            severity = next((s for s in _SEVERITY_ORDER if s in fired), OK)
            groups.append(
                {
                    "service": service,
                    "route": route,
                    "severity": severity,
                    "windows": {name: window.to_dict() for name, window in stats.items()},
                    "alerts": [alert.to_dict() for alert in alerts],
                }
            )
        return {
            "slo_target": self.slo_target,
            "lateness_s": self.lateness_s,
            "evaluated_at": self.watermark,
            "ingest": {
                "lines": self.lines,
                "accepted": self.accepted,
                "late": self.late,
                "malformed": sum(self.malformed.values()),
                "malformed_reasons": dict(sorted(self.malformed.items())),
            },
            "groups": groups,
        }


def analyze_file(path: str | Path, **options: object) -> dict[str, object]:
    """Stream a JSONL file through a new analyzer and return its digest."""
    analyzer = SloLogAnalyzer(**options)
    with open(path, encoding="utf-8", errors="replace") as handle:
        analyzer.ingest(handle)
    return analyzer.digest()


def render_json(digest: Mapping[str, object]) -> str:
    return json.dumps(digest, indent=2, sort_keys=True) + "\n"


def _fmt(value: float | None) -> str:
    return "n/a" if value is None else f"{value:g}"


def _fmt_time(ts: float | None) -> str:
    if ts is None:
        return "n/a"
    return datetime.fromtimestamp(ts, tz=timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")


def render_markdown(digest: Mapping[str, object]) -> str:
    ingest = digest["ingest"]
    reasons = ", ".join(f"{reason}: {count}" for reason, count in ingest["malformed_reasons"].items())
    lines = [
        "# SLO incident digest",
        "",
        f"- Evaluated at: {_fmt_time(digest['evaluated_at'])}",
        f"- SLO target: {_fmt(digest['slo_target'] * 100)}%",
        f"- Lateness horizon: {_fmt(digest['lateness_s'])}s",
        f"- Lines: {ingest['lines']} (accepted {ingest['accepted']}, late {ingest['late']}, "
        f"malformed {ingest['malformed']}{f': {reasons}' if reasons else ''})",
        "",
        "## Alerts",
        "",
    ]
    alert_rows = [
        f"| {alert['severity']} | {group['service']} | {group['route']} | "
        f"{alert['long_window']}/{alert['short_window']} | "
        f"{_fmt(alert['long_burn_rate'])}/{_fmt(alert['short_burn_rate'])} | "
        f"{_fmt(alert['threshold'])} |"
        for group in digest["groups"]
        for alert in group["alerts"]
    ]
    if alert_rows:
        lines += [
            "| Severity | Service | Route | Windows | Burn rate | Threshold |",
            "| --- | --- | --- | --- | --- | --- |",
            *alert_rows,
        ]
    else:
        lines.append("No SLO alerts firing.")
    lines += ["", "## Latency and burn rate", ""]
    if digest["groups"]:
        lines += [
            "| Service | Route | Window | Requests | Errors | p50 ms | p95 ms | p99 ms | Burn rate |",
            "| --- | --- | --- | --- | --- | --- | --- | --- | --- |",
        ]
        for group in digest["groups"]:
            for name, window in group["windows"].items():
                lines.append(
                    f"| {group['service']} | {group['route']} | {name} | {window['total']} | "
                    f"{window['errors']} | {_fmt(window['p50_ms'])} | {_fmt(window['p95_ms'])} | "
                    f"{_fmt(window['p99_ms'])} | {_fmt(window['burn_rate'])} |"
                )
    else:
        lines.append("No traffic recorded.")
    return "\n".join(lines) + "\n"
