"""Roll up structured JSONL log events by level, service, and minute bucket.

Each input line is a JSON object with at least these keys:

- ``timestamp``: ISO 8601 string with an explicit UTC offset (``Z`` allowed);
- ``level``: one of ``LEVELS`` (case-insensitive);
- ``service``: non-empty string;
- ``message``: string.

Other keys are ignored.  Blank lines are skipped.  ``rollup_events`` counts
events per ``(minute, level, service)`` bucket, per level and per service, and
summarises the most frequent ``ERROR``/``CRITICAL`` messages.  All results are
sorted so the same events always produce an identical ``LogRollup`` regardless
of input order.  Malformed input raises ``LogRollupError`` naming the line and
field at fault, never echoing log contents.
"""

from __future__ import annotations

import json
from collections import Counter
from collections.abc import Iterable, Mapping
from dataclasses import dataclass
from datetime import datetime, timezone
from typing import Any

LEVELS = ("DEBUG", "INFO", "WARNING", "ERROR", "CRITICAL")
ERROR_LEVELS = frozenset({"ERROR", "CRITICAL"})
DEFAULT_TOP_N = 5

_MINUTE_FORMAT = "%Y-%m-%dT%H:%MZ"


class LogRollupError(ValueError):
    """Raised when a log line or argument is malformed."""


@dataclass(frozen=True)
class LogEvent:
    """One validated log event; ``timestamp`` is always timezone-aware UTC."""

    timestamp: datetime
    level: str
    service: str
    message: str

    @property
    def minute(self) -> str:
        """The event's UTC minute bucket, e.g. ``2026-01-02T03:04Z``."""
        return self.timestamp.strftime(_MINUTE_FORMAT)


@dataclass(frozen=True)
class BucketCount:
    """Number of events sharing a minute, level, and service."""

    minute: str
    level: str
    service: str
    count: int


@dataclass(frozen=True)
class ErrorSummary:
    """How often one service logged one error message."""

    service: str
    message: str
    count: int


@dataclass(frozen=True)
class LogRollup:
    """Aggregated view of a set of log events.

    ``buckets`` is sorted by minute, then level (in ``LEVELS`` order), then
    service; ``by_level`` follows ``LEVELS`` order and ``by_service`` is sorted
    by name, both omitting zero counts; ``top_errors`` is sorted by descending
    count, then service, then message.
    """

    total: int
    buckets: tuple[BucketCount, ...]
    by_level: tuple[tuple[str, int], ...]
    by_service: tuple[tuple[str, int], ...]
    top_errors: tuple[ErrorSummary, ...]


def parse_event(record: Mapping[str, Any]) -> LogEvent:
    """Validate one decoded log record and return it as a ``LogEvent``."""
    if not isinstance(record, Mapping):
        raise LogRollupError("record must be a JSON object")
    return LogEvent(
        timestamp=_parse_timestamp(_require(record, "timestamp")),
        level=_parse_level(_require(record, "level")),
        service=_parse_service(_require(record, "service")),
        message=_parse_message(_require(record, "message")),
    )


def parse_jsonl(lines: Iterable[str]) -> list[LogEvent]:
    """Parse JSONL lines into events, skipping blank lines.

    Errors are prefixed with the 1-based line number.
    """
    if isinstance(lines, (str, bytes)):
        raise LogRollupError("lines must be an iterable of strings, not a single string")
    events = []
    for number, line in enumerate(lines, start=1):
        if not isinstance(line, str):
            raise LogRollupError(f"line {number}: must be a string")
        if not line.strip():
            continue
        try:
            record = json.loads(line)
        except json.JSONDecodeError:
            raise LogRollupError(f"line {number}: invalid JSON") from None
        try:
            events.append(parse_event(record))
        except LogRollupError as exc:
            raise LogRollupError(f"line {number}: {exc}") from None
    return events


def rollup_events(events: Iterable[LogEvent], top_n: int = DEFAULT_TOP_N) -> LogRollup:
    """Aggregate events into a deterministic ``LogRollup``.

    ``top_n`` caps the number of error summaries; ``0`` disables them.
    """
    if isinstance(top_n, bool) or not isinstance(top_n, int) or top_n < 0:
        raise LogRollupError("top_n must be a non-negative integer")
    buckets: Counter[tuple[str, str, str]] = Counter()
    levels: Counter[str] = Counter()
    services: Counter[str] = Counter()
    errors: Counter[tuple[str, str]] = Counter()
    for event in events:
        if not isinstance(event, LogEvent):
            raise LogRollupError("events must be LogEvent instances")
        buckets[(event.minute, event.level, event.service)] += 1
        levels[event.level] += 1
        services[event.service] += 1
        if event.level in ERROR_LEVELS:
            errors[(event.service, event.message)] += 1

    ordered_buckets = sorted(
        buckets.items(), key=lambda item: (item[0][0], LEVELS.index(item[0][1]), item[0][2])
    )
    ordered_errors = sorted(errors.items(), key=lambda item: (-item[1], item[0]))
    return LogRollup(
        total=sum(levels.values()),
        buckets=tuple(
            BucketCount(minute, level, service, count)
            for (minute, level, service), count in ordered_buckets
        ),
        by_level=tuple((level, levels[level]) for level in LEVELS if levels[level]),
        by_service=tuple(sorted(services.items())),
        top_errors=tuple(
            ErrorSummary(service, message, count)
            for (service, message), count in ordered_errors[:top_n]
        ),
    )


def rollup_jsonl(lines: Iterable[str], top_n: int = DEFAULT_TOP_N) -> LogRollup:
    """Parse JSONL lines and aggregate them in one step."""
    return rollup_events(parse_jsonl(lines), top_n=top_n)


def _require(record: Mapping[str, Any], key: str) -> Any:
    if key not in record:
        raise LogRollupError(f"missing field {key!r}")
    return record[key]


def _parse_timestamp(value: Any) -> datetime:
    if not isinstance(value, str):
        raise LogRollupError("field 'timestamp' must be a string")
    try:
        parsed = datetime.fromisoformat(value)
    except ValueError:
        raise LogRollupError("field 'timestamp' is not ISO 8601") from None
    if parsed.tzinfo is None or parsed.utcoffset() is None:
        raise LogRollupError("field 'timestamp' must include a UTC offset")
    return parsed.astimezone(timezone.utc)


def _parse_level(value: Any) -> str:
    if not isinstance(value, str):
        raise LogRollupError("field 'level' must be a string")
    level = value.upper()
    if level not in LEVELS:
        raise LogRollupError(f"field 'level' must be one of {', '.join(LEVELS)}")
    return level


def _parse_service(value: Any) -> str:
    if not isinstance(value, str):
        raise LogRollupError("field 'service' must be a string")
    if not value.strip():
        raise LogRollupError("field 'service' must not be empty")
    return value


def _parse_message(value: Any) -> str:
    if not isinstance(value, str):
        raise LogRollupError("field 'message' must be a string")
    return value
