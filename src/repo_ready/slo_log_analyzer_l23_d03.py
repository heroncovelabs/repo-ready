"""Streaming JSONL service log analyzer with multi-window burn-rate alerts.

Pure standard library.  :class:`LogAnalyzer` consumes JSON Lines one record at
a time (:meth:`LogAnalyzer.ingest_line` / :meth:`LogAnalyzer.ingest`), so a
log of any length is processed in bounded memory.  Each record is a JSON
object with:

- ``ts``: epoch seconds (int or float) or an ISO-8601 string; a string
  without an offset is taken as UTC;
- ``service`` and ``route``: non-empty strings;
- ``latency_ms``: a finite non-negative number;
- ``status``: an integer HTTP status (``>= 500`` counts as an error), and/or
  ``error``: a boolean that, when present, overrides the status.

Metrics are grouped per ``(service, route)`` in a
:class:`~repo_ready.slo_windows_l23_d03.SlidingWindowAggregator`.  Lines that
are not valid JSON objects or miss/garble a field are counted as malformed
(with a per-reason tally) and never raise.  Blank lines are skipped.

Out-of-order records are accepted while they are no older than
``max_seen_ts - lateness_s`` (``max_seen_ts`` across the whole stream);
older ones are counted in ``late_dropped``.

:func:`evaluate_alerts` applies the multi-window, multi-burn-rate policy in
:data:`DEFAULT_POLICIES`: a ``page`` fires when both the 1h and 5m burn
rates reach 14.4, a ``ticket`` when both the 6h and 1h burn rates reach 6.
Only the most severe matching alert is reported per group.

:meth:`LogAnalyzer.digest` builds a deterministic incident digest;
:func:`render_json` and :func:`render_markdown` serialize it byte-for-byte
reproducibly (groups sorted by service then route, fixed float rounding).
"""

from __future__ import annotations

import json
import math
from collections.abc import Iterable, Mapping
from dataclasses import dataclass
from datetime import datetime, timezone

from repo_ready.slo_windows_l23_d03 import (
    DEFAULT_WINDOWS,
    SlidingWindowAggregator,
    WindowStats,
)

SEVERITIES: tuple[str, ...] = ("page", "ticket")


@dataclass(frozen=True)
class AlertPolicy:
    """Fire ``severity`` when every window in ``windows`` burns >= ``threshold``."""

    severity: str
    threshold: float
    windows: tuple[str, ...]


DEFAULT_POLICIES: tuple[AlertPolicy, ...] = (
    AlertPolicy("page", 14.4, ("1h", "5m")),
    AlertPolicy("ticket", 6.0, ("6h", "1h")),
)


@dataclass(frozen=True)
class Alert:
    service: str
    route: str
    severity: str
    threshold: float
    burn_rates: tuple[tuple[str, float], ...]

    def to_dict(self) -> dict[str, object]:
        return {
            "service": self.service,
            "route": self.route,
            "severity": self.severity,
            "threshold": self.threshold,
            "burn_rates": {name: _round(rate) for name, rate in self.burn_rates},
        }


@dataclass(frozen=True)
class Record:
    ts: float
    service: str
    route: str
    latency_ms: float
    error: bool


class MalformedRecord(ValueError):
    """Raised by :func:`parse_record` with a short machine-readable reason."""

    def __init__(self, reason: str) -> None:
        super().__init__(reason)
        self.reason = reason


def _is_number(value: object) -> bool:
    return isinstance(value, (int, float)) and not isinstance(value, bool)


def parse_timestamp(value: object) -> float:
    """Return epoch seconds for a numeric or ISO-8601 ``value``."""
    if _is_number(value):
        ts = float(value)  # type: ignore[arg-type]
    elif isinstance(value, str) and value.strip():
        text = value.strip()
        if text.endswith(("Z", "z")):
            text = text[:-1] + "+00:00"
        try:
            parsed = datetime.fromisoformat(text)
        except ValueError:
            raise MalformedRecord("bad_ts") from None
        if parsed.tzinfo is None:
            parsed = parsed.replace(tzinfo=timezone.utc)
        ts = parsed.timestamp()
    else:
        raise MalformedRecord("bad_ts")
    if not math.isfinite(ts):
        raise MalformedRecord("bad_ts")
    return ts


def parse_record(obj: object) -> Record:
    """Validate a decoded JSON value into a :class:`Record`."""
    if not isinstance(obj, Mapping):
        raise MalformedRecord("not_object")
    if "ts" not in obj:
        raise MalformedRecord("missing_ts")
    ts = parse_timestamp(obj["ts"])
    service = obj.get("service")
    if not isinstance(service, str) or not service.strip():
        raise MalformedRecord("bad_service")
    route = obj.get("route")
    if not isinstance(route, str) or not route.strip():
        raise MalformedRecord("bad_route")
    latency = obj.get("latency_ms")
    if not _is_number(latency) or not math.isfinite(latency) or latency < 0:  # type: ignore[arg-type]
        raise MalformedRecord("bad_latency")
    if "error" in obj:
        error = obj["error"]
        if not isinstance(error, bool):
            raise MalformedRecord("bad_error")
    else:
        status = obj.get("status")
        if isinstance(status, bool) or not isinstance(status, int):
            raise MalformedRecord("bad_status")
        error = status >= 500
    return Record(ts, service.strip(), route.strip(), float(latency), error)  # type: ignore[arg-type]


def _round(value: float | None) -> float | None:
    return None if value is None else round(value, 6)


def evaluate_alerts(
    service: str,
    route: str,
    stats: Mapping[str, WindowStats],
    policies: Iterable[AlertPolicy] = DEFAULT_POLICIES,
) -> list[Alert]:
    """Return at most one alert (the most severe firing policy) for a group.

    A policy fires when every one of its windows has traffic and a burn rate
    at or above its threshold.  Policies naming an unknown window never fire.
    """
    ordered = sorted(policies, key=lambda p: (SEVERITIES.index(p.severity) if p.severity in SEVERITIES else len(SEVERITIES), -p.threshold))
    for policy in ordered:
        window_stats = [stats.get(name) for name in policy.windows]
        if any(ws is None or ws.total == 0 for ws in window_stats):
            continue
        if all(ws.burn_rate >= policy.threshold for ws in window_stats):  # type: ignore[union-attr]
            rates = tuple((ws.window, ws.burn_rate) for ws in window_stats)  # type: ignore[union-attr]
            return [Alert(service, route, policy.severity, policy.threshold, rates)]
    return []


class LogAnalyzer:
    """Streaming per-(service, route) SLO analyzer."""

    def __init__(
        self,
        *,
        slo_target: float = 0.999,
        lateness_s: float = 60.0,
        windows: Mapping[str, int] | None = None,
        policies: Iterable[AlertPolicy] = DEFAULT_POLICIES,
    ) -> None:
        self.windows = dict(DEFAULT_WINDOWS if windows is None else windows)
        self.slo_target = slo_target
        self.lateness_s = float(lateness_s)
        self.policies = tuple(policies)
        # Validate parameters eagerly.
        SlidingWindowAggregator(self.windows, lateness_s=self.lateness_s, slo_target=slo_target)
        self.groups: dict[tuple[str, str], SlidingWindowAggregator] = {}
        self.max_seen_ts: float | None = None
        self.lines = 0
        self.blank = 0
        self.records = 0
        self.malformed = 0
        self.malformed_reasons: dict[str, int] = {}
        self.late_dropped = 0

    def _malformed(self, reason: str) -> None:
        self.malformed += 1
        self.malformed_reasons[reason] = self.malformed_reasons.get(reason, 0) + 1

    def ingest_line(self, line: str | bytes) -> bool:
        """Process one JSONL line; return ``True`` if a record was accepted."""
        self.lines += 1
        if isinstance(line, bytes):
            try:
                line = line.decode("utf-8")
            except UnicodeDecodeError:
                self._malformed("bad_encoding")
                return False
        if not line.strip():
            self.blank += 1
            return False
        try:
            obj = json.loads(line)
        except (ValueError, RecursionError):
            self._malformed("bad_json")
            return False
        try:
            record = parse_record(obj)
        except MalformedRecord as exc:
            self._malformed(exc.reason)
            return False
        return self.add_record(record)

    def add_record(self, record: Record) -> bool:
        if self.max_seen_ts is not None and record.ts < self.max_seen_ts - self.lateness_s:
            self.late_dropped += 1
            return False
        key = (record.service, record.route)
        agg = self.groups.get(key)
        if agg is None:
            agg = SlidingWindowAggregator(
                self.windows, lateness_s=self.lateness_s, slo_target=self.slo_target
            )
            self.groups[key] = agg
        if self.max_seen_ts is not None:
            agg.advance(self.max_seen_ts)
        if not agg.add(record.ts, record.latency_ms, record.error):
            self.late_dropped += 1
            return False
        if self.max_seen_ts is None or record.ts > self.max_seen_ts:
            self.max_seen_ts = record.ts
        self.records += 1
        return True

    def ingest(self, lines: Iterable[str | bytes]) -> LogAnalyzer:
        """Process every line of an iterable (e.g. an open file)."""
        for line in lines:
            self.ingest_line(line)
        return self

    def group_stats(self, now: float | None = None) -> dict[tuple[str, str], dict[str, WindowStats]]:
        """Window statistics for every group, sorted by (service, route)."""
        if now is None:
            now = self.max_seen_ts
        return {key: self.groups[key].all_stats(now) for key in sorted(self.groups)}

    def alerts(self, now: float | None = None) -> list[Alert]:
        found: list[Alert] = []
        for (service, route), stats in self.group_stats(now).items():
            found.extend(evaluate_alerts(service, route, stats, self.policies))
        found.sort(key=lambda a: (SEVERITIES.index(a.severity) if a.severity in SEVERITIES else len(SEVERITIES), a.service, a.route))
        return found

    def digest(self, now: float | None = None) -> dict[str, object]:
        """Return a deterministic, JSON-serializable incident digest."""
        if now is None:
            now = self.max_seen_ts
        groups = []
        for (service, route), stats in self.group_stats(now).items():
            groups.append(
                {
                    "service": service,
                    "route": route,
                    "windows": {
                        name: {
                            "total": ws.total,
                            "errors": ws.errors,
                            "error_rate": _round(ws.error_rate),
                            "burn_rate": _round(ws.burn_rate),
                            "p50": _round(ws.p50),
                            "p95": _round(ws.p95),
                            "p99": _round(ws.p99),
                        }
                        for name, ws in stats.items()
                    },
                }
            )
        return {
            "evaluated_at": now,
            "slo_target": self.slo_target,
            "lateness_s": self.lateness_s,
            "ingest": {
                "lines": self.lines,
                "records": self.records,
                "blank": self.blank,
                "malformed": self.malformed,
                "malformed_reasons": dict(sorted(self.malformed_reasons.items())),
                "late_dropped": self.late_dropped,
            },
            "alerts": [alert.to_dict() for alert in self.alerts(now)],
            "groups": groups,
        }


def render_json(digest: Mapping[str, object]) -> str:
    """Serialize a digest as stable, sorted, indented JSON."""
    return json.dumps(digest, indent=2, sort_keys=True) + "\n"


def _fmt(value: object) -> str:
    if value is None:
        return "-"
    if isinstance(value, float):
        return f"{value:.3f}"
    return str(value)


def _fmt_ts(ts: object) -> str:
    if not _is_number(ts):
        return "n/a"
    return datetime.fromtimestamp(float(ts), tz=timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")  # type: ignore[arg-type]


def render_markdown(digest: Mapping[str, object]) -> str:
    """Render a digest as a deterministic Markdown incident report."""
    ingest = digest["ingest"]
    alerts = digest["alerts"]
    groups = digest["groups"]
    assert isinstance(ingest, Mapping) and isinstance(alerts, list) and isinstance(groups, list)
    lines = [
        "# SLO Incident Digest",
        "",
        f"- Evaluated at: {_fmt_ts(digest.get('evaluated_at'))}",
        f"- SLO target: {digest.get('slo_target')}",
        f"- Lateness horizon: {_fmt(digest.get('lateness_s'))}s",
        f"- Lines: {ingest['lines']} (records {ingest['records']}, blank {ingest['blank']}, "
        f"malformed {ingest['malformed']}, late dropped {ingest['late_dropped']})",
    ]
    reasons = ingest.get("malformed_reasons") or {}
    if reasons:
        lines.append(
            "- Malformed reasons: " + ", ".join(f"{k}={v}" for k, v in sorted(reasons.items()))
        )
    lines += ["", "## Alerts", ""]
    if not alerts:
        lines.append("No alerts firing.")
    else:
        lines += ["| Severity | Service | Route | Threshold | Burn rates |", "|---|---|---|---|---|"]
        for alert in alerts:
            rates = ", ".join(f"{k}={_fmt(v)}" for k, v in alert["burn_rates"].items())
            lines.append(
                f"| {alert['severity'].upper()} | {alert['service']} | {alert['route']} "
                f"| {_fmt(float(alert['threshold']))} | {rates} |"
            )
    lines += ["", "## Groups", ""]
    if not groups:
        lines.append("No traffic recorded.")
    for group in groups:
        lines += [
            f"### {group['service']} {group['route']}",
            "",
            "| Window | Requests | Errors | Error rate | Burn rate | p50 ms | p95 ms | p99 ms |",
            "|---|---|---|---|---|---|---|---|",
        ]
        for name, ws in group["windows"].items():
            lines.append(
                f"| {name} | {ws['total']} | {ws['errors']} | {_fmt(ws['error_rate'])} "
                f"| {_fmt(ws['burn_rate'])} | {_fmt(ws['p50'])} | {_fmt(ws['p95'])} | {_fmt(ws['p99'])} |"
            )
        lines.append("")
    return "\n".join(lines).rstrip("\n") + "\n"


def analyze_lines(lines: Iterable[str | bytes], **kwargs: object) -> LogAnalyzer:
    """Convenience wrapper: build a :class:`LogAnalyzer` and ingest ``lines``."""
    return LogAnalyzer(**kwargs).ingest(lines)  # type: ignore[arg-type]
