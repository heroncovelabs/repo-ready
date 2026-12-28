"""Roll up structured JSONL log events by minute, service, and level (variant d28b-110).

Each non-blank input line must be a JSON object with these fields:

- ``ts``: ISO 8601 timestamp string with an explicit UTC offset;
- ``level``: one of ``LEVELS`` (case-insensitive, normalised to upper case);
- ``service``: non-empty string;
- ``message``: string.

Extra fields are ignored.  ``rollup_jsonl`` counts events per
``(minute, service, level)`` bucket, where the minute is the UTC timestamp
truncated to the minute, and summarises the most frequent ``ERROR`` and
``CRITICAL`` messages per service.  Results are sorted so the same events
always produce an identical ``LogRollup`` regardless of input order.  Invalid
input raises ``LogRollupError`` whose message names the offending line number
and field, never the line contents.
"""

from __future__ import annotations

import json
from collections import Counter
from collections.abc import Iterable
from dataclasses import dataclass
from datetime import datetime, timezone

LEVELS = ("DEBUG", "INFO", "WARNING", "ERROR", "CRITICAL")
ERROR_LEVELS = frozenset({"ERROR", "CRITICAL"})
DEFAULT_TOP_N = 5

_LEVEL_RANK = {level: rank for rank, level in enumerate(LEVELS)}


class LogRollupError(ValueError):
    """Raised when a log line or rollup argument is invalid."""


@dataclass(frozen=True)
class LogEvent:
    """One validated log event; ``timestamp`` is always timezone-aware UTC."""

    timestamp: datetime
    level: str
    service: str
    message: str


@dataclass(frozen=True)
class BucketCount:
    """Number of events for one service and level within one UTC minute."""

    minute: str
    service: str
    level: str
    count: int


@dataclass(frozen=True)
class ErrorSummary:
    """How often one error message was logged by one service."""

    service: str
    message: str
    count: int


@dataclass(frozen=True)
class LogRollup:
    """Aggregated view of a log stream.

    ``buckets`` is sorted by minute, service, then level severity;
    ``level_totals`` and ``service_totals`` are sorted by severity and name;
    ``top_errors`` is sorted by descending count, then service and message.
    """

    total_events: int
    buckets: tuple[BucketCount, ...]
    level_totals: tuple[tuple[str, int], ...]
    service_totals: tuple[tuple[str, int], ...]
    top_errors: tuple[ErrorSummary, ...]


def parse_event(line: str, line_number: int = 1) -> LogEvent:
    """Parse and validate one JSONL line into a ``LogEvent``."""
    where = f"line {line_number}"
    try:
        record = json.loads(line)
    except json.JSONDecodeError:
        raise LogRollupError(f"{where}: not valid JSON") from None
    if not isinstance(record, dict):
        raise LogRollupError(f"{where}: expected a JSON object")

    timestamp = _parse_timestamp(_require_str(record, "ts", where), where)
    level = _require_str(record, "level", where).upper()
    if level not in _LEVEL_RANK:
        raise LogRollupError(f"{where}: unknown level")
    service = _require_str(record, "service", where).strip()
    if not service:
        raise LogRollupError(f"{where}: 'service' must not be empty")
    message = _require_str(record, "message", where)
    return LogEvent(timestamp, level, service, message)


def parse_jsonl(lines: Iterable[str]) -> list[LogEvent]:
    """Parse every non-blank line; line numbers in errors are 1-based."""
    if isinstance(lines, (str, bytes)):
        raise LogRollupError("lines must be an iterable of strings, not a single string")
    events = []
    for line_number, line in enumerate(lines, start=1):
        if not isinstance(line, str):
            raise LogRollupError(f"line {line_number}: expected a string")
        if line.strip():
            events.append(parse_event(line, line_number))
    return events


def rollup_events(events: Iterable[LogEvent], top_n: int = DEFAULT_TOP_N) -> LogRollup:
    """Aggregate already-parsed events; ``top_n`` caps the error summary."""
    if isinstance(top_n, bool) or not isinstance(top_n, int) or top_n < 0:
        raise LogRollupError("top_n must be a non-negative integer")

    buckets: Counter[tuple[str, str, str]] = Counter()
    levels: Counter[str] = Counter()
    services: Counter[str] = Counter()
    errors: Counter[tuple[str, str]] = Counter()
    for event in events:
        if not isinstance(event, LogEvent):
            raise LogRollupError("events must be LogEvent instances")
        if event.timestamp.utcoffset() is None:
            raise LogRollupError("event timestamps must be timezone-aware")
        if event.level not in _LEVEL_RANK:
            raise LogRollupError("event level must be one of LEVELS")
        buckets[(_minute_key(event.timestamp), event.service, event.level)] += 1
        levels[event.level] += 1
        services[event.service] += 1
        if event.level in ERROR_LEVELS:
            errors[(event.service, event.message)] += 1

    ordered_buckets = sorted(
        (BucketCount(minute, service, level, count) for (minute, service, level), count in buckets.items()),
        key=lambda bucket: (bucket.minute, bucket.service, _LEVEL_RANK[bucket.level]),
    )
    ordered_errors = sorted(
        (ErrorSummary(service, message, count) for (service, message), count in errors.items()),
        key=lambda summary: (-summary.count, summary.service, summary.message),
    )
    return LogRollup(
        total_events=sum(levels.values()),
        buckets=tuple(ordered_buckets),
        level_totals=tuple((level, levels[level]) for level in LEVELS if levels[level]),
        service_totals=tuple(sorted(services.items())),
        top_errors=tuple(ordered_errors[:top_n]),
    )


def rollup_jsonl(lines: Iterable[str], top_n: int = DEFAULT_TOP_N) -> LogRollup:
    """Parse JSONL ``lines`` and aggregate them with ``rollup_events``."""
    return rollup_events(parse_jsonl(lines), top_n=top_n)


def _require_str(record: dict[str, object], field: str, where: str) -> str:
    if field not in record:
        raise LogRollupError(f"{where}: missing field '{field}'")
    value = record[field]
    if not isinstance(value, str):
        raise LogRollupError(f"{where}: field '{field}' must be a string")
    return value


def _parse_timestamp(value: str, where: str) -> datetime:
    try:
        parsed = datetime.fromisoformat(value)
    except ValueError:
        raise LogRollupError(f"{where}: 'ts' is not an ISO 8601 timestamp") from None
    if parsed.tzinfo is None or parsed.utcoffset() is None:
        raise LogRollupError(f"{where}: 'ts' must include a UTC offset")
    return parsed.astimezone(timezone.utc)


def _minute_key(timestamp: datetime) -> str:
    return timestamp.astimezone(timezone.utc).strftime("%Y-%m-%dT%H:%MZ")
