"""Roll up structured JSONL log events by level, service, and minute bucket.

Each non-blank input line must be a JSON object with these members:

- ``ts``: timezone-aware ISO 8601 timestamp (converted to UTC for bucketing);
- ``level``: one of ``DEBUG``, ``INFO``, ``WARNING``, ``ERROR``, ``CRITICAL``;
- ``service``: non-empty string;
- ``message``: string (optional, defaults to ``""``).

Other members are ignored.  ``rollup_lines`` produces a ``RollupReport`` whose
tuples are sorted deterministically, so identical input always yields an equal
report.  Wrong Python types for arguments raise ``TypeError``; malformed log
content raises ``LogRollupError`` (a ``ValueError``) that names the line number
or field but never echoes the offending value.
"""

from __future__ import annotations

import json
from collections import Counter
from collections.abc import Iterable
from dataclasses import dataclass, field
from datetime import datetime, timezone

LEVELS: tuple[str, ...] = ("DEBUG", "INFO", "WARNING", "ERROR", "CRITICAL")
ERROR_LEVELS: frozenset[str] = frozenset({"ERROR", "CRITICAL"})
_LEVEL_RANK: dict[str, int] = {name: index for index, name in enumerate(LEVELS)}


class LogRollupError(ValueError):
    """Raised when a log record or aggregation argument has invalid content."""


@dataclass(frozen=True)
class LogEvent:
    """One validated log event."""

    timestamp: datetime
    level: str
    service: str
    message: str = ""

    def __post_init__(self) -> None:
        if not isinstance(self.timestamp, datetime):
            raise TypeError("timestamp must be a datetime")
        if self.timestamp.tzinfo is None or self.timestamp.utcoffset() is None:
            raise LogRollupError("timestamp must be timezone-aware")
        if not isinstance(self.level, str) or self.level not in _LEVEL_RANK:
            raise LogRollupError("level must be one of " + ", ".join(LEVELS))
        if not isinstance(self.service, str):
            raise TypeError("service must be a str")
        if not self.service.strip():
            raise LogRollupError("service must be a non-empty string")
        if not isinstance(self.message, str):
            raise TypeError("message must be a str")

    @property
    def minute(self) -> str:
        """UTC minute bucket formatted as ``YYYY-MM-DDTHH:MMZ``."""
        try:
            utc = self.timestamp.astimezone(timezone.utc)
        except (OverflowError, ValueError) as exc:
            raise LogRollupError("timestamp is out of range") from exc
        return utc.strftime("%Y-%m-%dT%H:%MZ")


@dataclass(frozen=True)
class LevelCount:
    level: str
    count: int


@dataclass(frozen=True)
class ServiceCount:
    service: str
    count: int


@dataclass(frozen=True)
class MinuteBucket:
    """Event count for one (UTC minute, service, level) combination."""

    minute: str
    service: str
    level: str
    count: int


@dataclass(frozen=True)
class ErrorSummary:
    """Count of ERROR/CRITICAL events sharing one service and message."""

    service: str
    message: str
    count: int


@dataclass(frozen=True)
class RollupReport:
    total: int
    by_level: tuple[LevelCount, ...] = ()
    by_service: tuple[ServiceCount, ...] = ()
    buckets: tuple[MinuteBucket, ...] = ()
    top_errors: tuple[ErrorSummary, ...] = field(default=())


def parse_event(line: str, line_number: int = 1) -> LogEvent:
    """Parse one JSONL line into a validated ``LogEvent``."""
    if not isinstance(line, str):
        raise TypeError("line must be a str")
    if isinstance(line_number, bool) or not isinstance(line_number, int):
        raise TypeError("line_number must be an int")
    if line_number < 1:
        raise ValueError("line_number must be >= 1")
    where = f"line {line_number}"
    try:
        record = json.loads(line, parse_constant=_reject_constant)
    except (ValueError, RecursionError) as exc:
        raise LogRollupError(f"{where}: not valid JSON") from exc
    if not isinstance(record, dict):
        raise LogRollupError(f"{where}: record must be a JSON object")

    raw_ts = record.get("ts")
    if not isinstance(raw_ts, str):
        raise LogRollupError(f"{where}: 'ts' must be a string")
    try:
        timestamp = datetime.fromisoformat(raw_ts)
    except ValueError as exc:
        raise LogRollupError(f"{where}: 'ts' is not ISO 8601") from exc

    level = record.get("level")
    if not isinstance(level, str) or level not in _LEVEL_RANK:
        raise LogRollupError(f"{where}: 'level' must be one of {', '.join(LEVELS)}")
    service = record.get("service")
    if not isinstance(service, str) or not service.strip():
        raise LogRollupError(f"{where}: 'service' must be a non-empty string")
    message = record.get("message", "")
    if not isinstance(message, str):
        raise LogRollupError(f"{where}: 'message' must be a string")

    try:
        return LogEvent(timestamp, level, service, message)
    except LogRollupError as exc:
        raise LogRollupError(f"{where}: {exc}") from exc


def _reject_constant(name: str) -> None:
    raise ValueError(f"non-standard JSON constant {name}")


def rollup_events(events: Iterable[LogEvent], top_n: int = 5) -> RollupReport:
    """Aggregate already-validated events into a ``RollupReport``."""
    if isinstance(top_n, bool) or not isinstance(top_n, int):
        raise TypeError("top_n must be an int")
    if top_n < 0:
        raise ValueError("top_n must be >= 0")
    if isinstance(events, (str, bytes)) or not isinstance(events, Iterable):
        raise TypeError("events must be an iterable of LogEvent")

    total = 0
    levels: Counter[str] = Counter()
    services: Counter[str] = Counter()
    buckets: Counter[tuple[str, str, str]] = Counter()
    errors: Counter[tuple[str, str]] = Counter()
    for event in events:
        if not isinstance(event, LogEvent):
            raise TypeError("events must contain only LogEvent instances")
        minute = event.minute
        total += 1
        levels[event.level] += 1
        services[event.service] += 1
        buckets[(minute, event.service, event.level)] += 1
        if event.level in ERROR_LEVELS:
            errors[(event.service, event.message)] += 1

    return RollupReport(
        total=total,
        by_level=tuple(
            LevelCount(name, levels[name]) for name in LEVELS if levels[name]
        ),
        by_service=tuple(ServiceCount(name, services[name]) for name in sorted(services)),
        buckets=tuple(
            MinuteBucket(minute, service, level, count)
            for (minute, service, level), count in sorted(
                buckets.items(), key=lambda item: (item[0][0], item[0][1], _LEVEL_RANK[item[0][2]])
            )
        ),
        top_errors=tuple(
            ErrorSummary(service, message, count)
            for (service, message), count in sorted(
                errors.items(), key=lambda item: (-item[1], item[0][0], item[0][1])
            )[:top_n]
        ),
    )


def rollup_lines(lines: Iterable[str], top_n: int = 5) -> RollupReport:
    """Parse JSONL lines and aggregate them.

    Blank or whitespace-only lines are skipped.  Line numbers in errors count
    every physical line, including skipped ones.
    """
    if isinstance(lines, (str, bytes)) or not isinstance(lines, Iterable):
        raise TypeError("lines must be an iterable of str")
    if isinstance(top_n, bool) or not isinstance(top_n, int):
        raise TypeError("top_n must be an int")
    if top_n < 0:
        raise ValueError("top_n must be >= 0")

    def parsed() -> Iterable[LogEvent]:
        for number, line in enumerate(lines, start=1):
            if not isinstance(line, str):
                raise TypeError("lines must contain only str values")
            if not line.strip():
                continue
            yield parse_event(line, number)

    return rollup_events(parsed(), top_n)
