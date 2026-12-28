"""Roll up structured JSONL log events by level, service, and minute bucket.

Each JSONL line is an object with ``timestamp`` (ISO 8601 with a UTC offset),
``level``, ``service``, and ``message`` keys. Events are counted per level, per
service, and per ``(minute, level, service)`` bucket, and ERROR/CRITICAL events
are grouped by ``(service, message)`` into a ranked top-error summary. All
output ordering is deterministic. Standard library only.
"""

from __future__ import annotations

import json
from collections import Counter
from collections.abc import Iterable, Mapping
from dataclasses import dataclass
from datetime import datetime, timezone

LEVELS: tuple[str, ...] = ("DEBUG", "INFO", "WARNING", "ERROR", "CRITICAL")
ERROR_LEVELS: frozenset[str] = frozenset({"ERROR", "CRITICAL"})
DEFAULT_TOP_N = 5

_LEVEL_RANK = {level: rank for rank, level in enumerate(LEVELS)}
_REQUIRED_KEYS = ("timestamp", "level", "service", "message")


class LogRollupError(ValueError):
    """Raised when log input or rollup options are invalid."""


@dataclass(frozen=True)
class LogEvent:
    """A validated log event with a UTC timestamp and canonical level."""

    timestamp: datetime
    level: str
    service: str
    message: str


@dataclass(frozen=True)
class BucketCount:
    """Number of events for one level and service within one UTC minute."""

    minute: str
    level: str
    service: str
    count: int


@dataclass(frozen=True)
class ErrorSummary:
    """Occurrences of one error message emitted by one service."""

    service: str
    message: str
    count: int
    first_seen: datetime
    last_seen: datetime


@dataclass(frozen=True)
class LogRollup:
    """Aggregated view of a batch of log events."""

    total: int
    by_level: tuple[tuple[str, int], ...]
    by_service: tuple[tuple[str, int], ...]
    buckets: tuple[BucketCount, ...]
    top_errors: tuple[ErrorSummary, ...]


def _parse_timestamp(value: object) -> datetime:
    if not isinstance(value, str) or not value.strip():
        raise LogRollupError("timestamp must be a non-empty ISO 8601 string")
    try:
        parsed = datetime.fromisoformat(value.strip())
    except ValueError as exc:
        raise LogRollupError(f"invalid timestamp: {value!r}") from exc
    if parsed.tzinfo is None:
        raise LogRollupError(f"timestamp must include a UTC offset: {value!r}")
    return parsed.astimezone(timezone.utc)


def _parse_level(value: object) -> str:
    if not isinstance(value, str):
        raise LogRollupError("level must be a string")
    level = value.strip().upper()
    if level not in _LEVEL_RANK:
        raise LogRollupError(f"unknown level {value!r}; expected one of {', '.join(LEVELS)}")
    return level


def _parse_service(value: object) -> str:
    if not isinstance(value, str) or not value.strip():
        raise LogRollupError("service must be a non-empty string")
    return value.strip()


def parse_event(record: Mapping[str, object]) -> LogEvent:
    """Validate one decoded log record and return it as a :class:`LogEvent`."""
    if not isinstance(record, Mapping):
        raise LogRollupError("log record must be a JSON object")
    missing = [key for key in _REQUIRED_KEYS if key not in record]
    if missing:
        raise LogRollupError(f"log record is missing keys: {', '.join(missing)}")
    message = record["message"]
    if not isinstance(message, str):
        raise LogRollupError("message must be a string")
    return LogEvent(
        timestamp=_parse_timestamp(record["timestamp"]),
        level=_parse_level(record["level"]),
        service=_parse_service(record["service"]),
        message=message,
    )


def parse_jsonl(text: str) -> list[LogEvent]:
    """Parse JSONL text into events, skipping blank lines.

    Errors name the 1-based line number of the offending record.
    """
    if not isinstance(text, str):
        raise TypeError("text must be a string")
    events: list[LogEvent] = []
    for lineno, line in enumerate(text.splitlines(), start=1):
        if not line.strip():
            continue
        try:
            record = json.loads(line)
        except json.JSONDecodeError as exc:
            raise LogRollupError(f"line {lineno}: invalid JSON: {exc.msg}") from exc
        try:
            events.append(parse_event(record))
        except LogRollupError as exc:
            raise LogRollupError(f"line {lineno}: {exc}") from exc
    return events


def minute_bucket(timestamp: datetime) -> str:
    """Return the UTC minute containing ``timestamp`` as ``YYYY-MM-DDTHH:MMZ``."""
    if not isinstance(timestamp, datetime) or timestamp.tzinfo is None:
        raise LogRollupError("timestamp must be a timezone-aware datetime")
    return timestamp.astimezone(timezone.utc).strftime("%Y-%m-%dT%H:%MZ")


def rollup_events(events: Iterable[LogEvent], top_n: int = DEFAULT_TOP_N) -> LogRollup:
    """Aggregate events into level, service, minute-bucket, and top-error views.

    Levels are ordered by severity, services by name, buckets by
    ``(minute, level severity, service)``, and top errors by descending count,
    then service and message. ``top_n`` limits the error summaries; ``0``
    disables them.
    """
    if isinstance(top_n, bool) or not isinstance(top_n, int) or top_n < 0:
        raise LogRollupError("top_n must be a non-negative integer")

    level_counts: Counter[str] = Counter()
    service_counts: Counter[str] = Counter()
    bucket_counts: Counter[tuple[str, str, str]] = Counter()
    errors: dict[tuple[str, str], list[datetime]] = {}
    total = 0

    for event in events:
        if not isinstance(event, LogEvent):
            raise LogRollupError("events must be LogEvent instances")
        total += 1
        level_counts[event.level] += 1
        service_counts[event.service] += 1
        bucket_counts[(minute_bucket(event.timestamp), event.level, event.service)] += 1
        if event.level in ERROR_LEVELS:
            errors.setdefault((event.service, event.message), []).append(event.timestamp)

    buckets = tuple(
        BucketCount(minute=minute, level=level, service=service, count=count)
        for (minute, level, service), count in sorted(
            bucket_counts.items(), key=lambda item: (item[0][0], _LEVEL_RANK[item[0][1]], item[0][2])
        )
    )
    summaries = sorted(
        (
            ErrorSummary(
                service=service,
                message=message,
                count=len(seen),
                first_seen=min(seen),
                last_seen=max(seen),
            )
            for (service, message), seen in errors.items()
        ),
        key=lambda summary: (-summary.count, summary.service, summary.message),
    )
    return LogRollup(
        total=total,
        by_level=tuple((level, level_counts[level]) for level in LEVELS if level_counts[level]),
        by_service=tuple(sorted(service_counts.items())),
        buckets=buckets,
        top_errors=tuple(summaries[:top_n]),
    )


def rollup_jsonl(text: str, top_n: int = DEFAULT_TOP_N) -> LogRollup:
    """Parse JSONL ``text`` and aggregate it with :func:`rollup_events`."""
    return rollup_events(parse_jsonl(text), top_n=top_n)
