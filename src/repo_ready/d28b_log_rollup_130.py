"""Aggregate structured JSONL log events (variant d28b-130).

``parse_events`` reads one JSON object per line with the string fields
``ts`` (timezone-aware ISO 8601 timestamp), ``level``, ``service`` and
``message``.  ``rollup`` groups validated events by minute bucket (UTC),
service and level, and summarises the most frequent ERROR/CRITICAL messages.

Output is deterministic: buckets are sorted by ``(minute, service, level)``
and top errors by ``(-count, service, message)``.  Malformed input raises
``LogRollupError`` (a ``ValueError``); arguments of the wrong Python type
raise ``TypeError``.  Only the standard library is used.
"""

from __future__ import annotations

import json
from collections import Counter
from collections.abc import Iterable
from dataclasses import dataclass
from datetime import datetime, timezone

__all__ = [
    "LEVELS",
    "ERROR_LEVELS",
    "LogEvent",
    "LogRollupError",
    "MinuteBucket",
    "ErrorSummary",
    "Rollup",
    "parse_line",
    "parse_events",
    "rollup",
]

LEVELS: tuple[str, ...] = ("DEBUG", "INFO", "WARNING", "ERROR", "CRITICAL")
ERROR_LEVELS: frozenset[str] = frozenset({"ERROR", "CRITICAL"})
_REQUIRED_FIELDS = ("ts", "level", "service", "message")


class LogRollupError(ValueError):
    """Raised when a log line or event carries malformed or invalid data."""


@dataclass(frozen=True)
class LogEvent:
    """A single validated log event. ``timestamp`` is normalised to UTC."""

    timestamp: datetime
    level: str
    service: str
    message: str

    def __post_init__(self) -> None:
        if not isinstance(self.timestamp, datetime):
            raise LogRollupError("timestamp must be a datetime")
        if self.timestamp.tzinfo is None or self.timestamp.utcoffset() is None:
            raise LogRollupError("timestamp must be timezone-aware")
        try:
            utc = self.timestamp.astimezone(timezone.utc)
        except (OverflowError, ValueError) as exc:
            raise LogRollupError("timestamp is out of range") from exc
        object.__setattr__(self, "timestamp", utc)
        if not isinstance(self.level, str) or self.level not in LEVELS:
            raise LogRollupError(f"level must be one of {', '.join(LEVELS)}")
        if not isinstance(self.service, str) or not self.service.strip():
            raise LogRollupError("service must be a non-empty string")
        if not isinstance(self.message, str):
            raise LogRollupError("message must be a string")


@dataclass(frozen=True)
class MinuteBucket:
    """Event count for one (UTC minute, service, level) combination."""

    minute: datetime
    service: str
    level: str
    count: int


@dataclass(frozen=True)
class ErrorSummary:
    """Occurrences of one ERROR/CRITICAL message within one service."""

    service: str
    message: str
    count: int


@dataclass(frozen=True)
class Rollup:
    """Result of ``rollup``: minute buckets, per-level totals and top errors."""

    buckets: tuple[MinuteBucket, ...]
    level_totals: tuple[tuple[str, int], ...]
    top_errors: tuple[ErrorSummary, ...]
    total_events: int


def parse_line(line: str, line_number: int = 1) -> LogEvent:
    """Parse one JSONL line into a ``LogEvent``.

    The level is case-insensitive and is stored upper-cased.
    """
    if not isinstance(line, str):
        raise TypeError("line must be a str")
    if not isinstance(line_number, int) or isinstance(line_number, bool):
        raise TypeError("line_number must be an int")
    if line_number < 1:
        raise ValueError("line_number must be a positive int")
    where = f"line {line_number}"
    try:
        record = json.loads(line)
    except (json.JSONDecodeError, RecursionError) as exc:
        raise LogRollupError(f"{where}: invalid JSON") from exc
    if not isinstance(record, dict):
        raise LogRollupError(f"{where}: record must be a JSON object")
    missing = [name for name in _REQUIRED_FIELDS if name not in record]
    if missing:
        raise LogRollupError(f"{where}: missing field(s) {', '.join(missing)}")
    ts, level, service, message = (record[name] for name in _REQUIRED_FIELDS)
    if not isinstance(ts, str):
        raise LogRollupError(f"{where}: ts must be a string")
    try:
        timestamp = datetime.fromisoformat(ts)
    except ValueError as exc:
        raise LogRollupError(f"{where}: ts is not a valid ISO 8601 timestamp") from exc
    if not isinstance(level, str):
        raise LogRollupError(f"{where}: level must be a string")
    try:
        return LogEvent(timestamp, level.upper(), service, message)
    except LogRollupError as exc:
        raise LogRollupError(f"{where}: {exc}") from exc


def parse_events(lines: Iterable[str]) -> list[LogEvent]:
    """Parse JSONL lines, skipping blank lines. Line numbers are 1-based."""
    if isinstance(lines, (str, bytes)) or not isinstance(lines, Iterable):
        raise TypeError("lines must be an iterable of str, not a single string")
    events: list[LogEvent] = []
    for number, line in enumerate(lines, start=1):
        if not isinstance(line, str):
            raise TypeError("each line must be a str")
        if not line.strip():
            continue
        events.append(parse_line(line, number))
    return events


def _minute_of(event: LogEvent) -> datetime:
    return event.timestamp.replace(second=0, microsecond=0)


def rollup(events: Iterable[LogEvent], top_n: int = 5) -> Rollup:
    """Aggregate events by minute, service and level, and rank error messages.

    ``top_n`` must be a positive int; it limits ``Rollup.top_errors``.
    """
    if isinstance(events, (str, bytes)) or not isinstance(events, Iterable):
        raise TypeError("events must be an iterable of LogEvent")
    if not isinstance(top_n, int) or isinstance(top_n, bool):
        raise TypeError("top_n must be an int")
    if top_n < 1:
        raise ValueError("top_n must be at least 1")

    bucket_counts: Counter[tuple[datetime, str, str]] = Counter()
    level_counts: Counter[str] = Counter()
    error_counts: Counter[tuple[str, str]] = Counter()
    total = 0
    for event in events:
        if not isinstance(event, LogEvent):
            raise TypeError("events must contain only LogEvent instances")
        total += 1
        bucket_counts[(_minute_of(event), event.service, event.level)] += 1
        level_counts[event.level] += 1
        if event.level in ERROR_LEVELS:
            error_counts[(event.service, event.message)] += 1

    buckets = tuple(
        MinuteBucket(minute, service, level, count)
        for (minute, service, level), count in sorted(bucket_counts.items())
    )
    totals = tuple((level, level_counts[level]) for level in LEVELS if level_counts[level])
    ranked = sorted(error_counts.items(), key=lambda item: (-item[1], item[0][0], item[0][1]))
    top_errors = tuple(
        ErrorSummary(service, message, count) for (service, message), count in ranked[:top_n]
    )
    return Rollup(buckets, totals, top_errors, total)
