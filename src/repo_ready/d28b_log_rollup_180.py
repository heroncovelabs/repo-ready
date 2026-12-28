"""Roll up structured JSONL log events (variant d28b-180).

Each input line is a JSON object with these keys:

- ``timestamp``: ISO 8601 string with an explicit UTC offset (``Z`` allowed);
- ``level``: one of ``DEBUG``, ``INFO``, ``WARNING``, ``ERROR``, ``CRITICAL``
  (case-insensitive);
- ``service``: non-empty service name without surrounding whitespace;
- ``message``: string.

``rollup_jsonl`` parses the text and ``rollup_events`` aggregates events into
counts per (minute, service, level) bucket, totals per level and per service,
and the most frequent ``ERROR``/``CRITICAL`` messages. All output ordering is
deterministic and independent of input order.
"""

from __future__ import annotations

import json
from collections import Counter
from collections.abc import Iterable, Mapping
from dataclasses import dataclass
from datetime import datetime, timezone

LEVELS: tuple[str, ...] = ("DEBUG", "INFO", "WARNING", "ERROR", "CRITICAL")
ERROR_LEVELS: frozenset[str] = frozenset({"ERROR", "CRITICAL"})
REQUIRED_KEYS: tuple[str, ...] = ("timestamp", "level", "service", "message")
DEFAULT_TOP_N = 5

_LEVEL_RANK = {level: rank for rank, level in enumerate(LEVELS)}


class LogRollupError(ValueError):
    """Raised when log input or rollup options are invalid."""


@dataclass(frozen=True)
class LogEvent:
    timestamp: datetime
    level: str
    service: str
    message: str

    @property
    def minute(self) -> str:
        """UTC minute bucket such as ``2024-05-01T12:34Z``."""
        return self.timestamp.strftime("%Y-%m-%dT%H:%MZ")


@dataclass(frozen=True)
class RollupBucket:
    minute: str
    service: str
    level: str
    count: int


@dataclass(frozen=True)
class ErrorSummary:
    service: str
    message: str
    count: int
    first_seen: datetime
    last_seen: datetime


@dataclass(frozen=True)
class Rollup:
    total: int
    buckets: tuple[RollupBucket, ...]
    level_totals: dict[str, int]
    service_totals: dict[str, int]
    top_errors: tuple[ErrorSummary, ...]


def _parse_timestamp(value: object) -> datetime:
    if not isinstance(value, str) or not value.strip():
        raise LogRollupError("timestamp must be a non-empty string")
    try:
        parsed = datetime.fromisoformat(value)
    except ValueError as exc:
        raise LogRollupError(f"invalid timestamp: {value!r}") from exc
    if parsed.tzinfo is None or parsed.utcoffset() is None:
        raise LogRollupError(f"timestamp must include a UTC offset: {value!r}")
    return parsed.astimezone(timezone.utc)


def parse_event(record: Mapping[str, object]) -> LogEvent:
    """Validate one decoded log record and return it as a ``LogEvent``."""
    if not isinstance(record, Mapping):
        raise LogRollupError("log record must be a JSON object")
    missing = [key for key in REQUIRED_KEYS if key not in record]
    if missing:
        raise LogRollupError(f"log record missing keys: {', '.join(missing)}")

    level = record["level"]
    if not isinstance(level, str) or level.upper() not in _LEVEL_RANK:
        raise LogRollupError(f"unknown level: {level!r}")

    service = record["service"]
    if not isinstance(service, str) or not service or service != service.strip():
        raise LogRollupError(f"service must be a non-empty trimmed string: {service!r}")

    message = record["message"]
    if not isinstance(message, str):
        raise LogRollupError("message must be a string")

    return LogEvent(
        timestamp=_parse_timestamp(record["timestamp"]),
        level=level.upper(),
        service=service,
        message=message,
    )


def parse_jsonl(text: str) -> list[LogEvent]:
    """Parse JSONL text into events; blank lines are skipped."""
    if not isinstance(text, str):
        raise TypeError("text must be a string")
    events: list[LogEvent] = []
    for number, line in enumerate(text.splitlines(), start=1):
        if not line.strip():
            continue
        try:
            record = json.loads(line)
        except json.JSONDecodeError as exc:
            raise LogRollupError(f"line {number}: invalid JSON: {exc.msg}") from exc
        try:
            events.append(parse_event(record))
        except LogRollupError as exc:
            raise LogRollupError(f"line {number}: {exc}") from exc
    return events


def rollup_events(events: Iterable[LogEvent], *, top_n: int = DEFAULT_TOP_N) -> Rollup:
    """Aggregate events by minute, service and level, plus top error messages.

    Buckets are ordered by minute, service, then severity. Top errors are the
    ``top_n`` most frequent (service, message) pairs at ``ERROR`` or above,
    ordered by count descending, then service and message.
    """
    if isinstance(top_n, bool) or not isinstance(top_n, int) or top_n < 0:
        raise LogRollupError(f"top_n must be a non-negative integer: {top_n!r}")

    bucket_counts: Counter[tuple[str, str, str]] = Counter()
    level_counts: Counter[str] = Counter()
    service_counts: Counter[str] = Counter()
    error_counts: Counter[tuple[str, str]] = Counter()
    error_seen: dict[tuple[str, str], tuple[datetime, datetime]] = {}
    total = 0

    for event in events:
        if not isinstance(event, LogEvent):
            raise LogRollupError(f"expected LogEvent, got {type(event).__name__}")
        total += 1
        bucket_counts[(event.minute, event.service, event.level)] += 1
        level_counts[event.level] += 1
        service_counts[event.service] += 1
        if event.level in ERROR_LEVELS:
            key = (event.service, event.message)
            error_counts[key] += 1
            first, last = error_seen.get(key, (event.timestamp, event.timestamp))
            error_seen[key] = (min(first, event.timestamp), max(last, event.timestamp))

    buckets = tuple(
        RollupBucket(minute=minute, service=service, level=level, count=count)
        for (minute, service, level), count in sorted(
            bucket_counts.items(), key=lambda item: (item[0][0], item[0][1], _LEVEL_RANK[item[0][2]])
        )
    )
    ranked_errors = sorted(error_counts.items(), key=lambda item: (-item[1], item[0][0], item[0][1]))
    top_errors = tuple(
        ErrorSummary(
            service=service,
            message=message,
            count=count,
            first_seen=error_seen[(service, message)][0],
            last_seen=error_seen[(service, message)][1],
        )
        for (service, message), count in ranked_errors[:top_n]
    )
    return Rollup(
        total=total,
        buckets=buckets,
        level_totals={level: level_counts[level] for level in LEVELS},
        service_totals={service: service_counts[service] for service in sorted(service_counts)},
        top_errors=top_errors,
    )


def rollup_jsonl(text: str, *, top_n: int = DEFAULT_TOP_N) -> Rollup:
    """Parse JSONL text and roll up its events."""
    return rollup_events(parse_jsonl(text), top_n=top_n)
