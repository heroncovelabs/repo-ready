"""Log rollup: aggregate structured JSONL log events (variant d28b-160).

Each JSONL line is an object with a ``timestamp`` (ISO 8601 string carrying a
UTC offset or ``Z``), a ``level`` (one of :data:`LEVELS`, case-insensitive), a
non-empty ``service`` name and a string ``message``.  Extra keys are ignored.

:func:`rollup` counts events per ``(minute, service, level)`` bucket, where the
minute is the UTC timestamp truncated to the minute, and summarizes the most
frequent ``error``/``critical`` messages per service.  All output ordering is
deterministic: buckets sort by minute, service, then level severity; top
errors sort by descending count, then service, then message.

Invalid input raises :class:`LogRollupError`; JSONL errors name the 1-based
line number.
"""

from __future__ import annotations

import json
from collections import Counter
from collections.abc import Iterable, Mapping
from dataclasses import dataclass
from datetime import datetime, timezone
from typing import Any

LEVELS = ("debug", "info", "warning", "error", "critical")
ERROR_LEVELS = frozenset({"error", "critical"})
DEFAULT_TOP_N = 5

_LEVEL_RANK = {level: rank for rank, level in enumerate(LEVELS)}


class LogRollupError(ValueError):
    """Raised when log events or rollup options are invalid."""


@dataclass(frozen=True)
class LogEvent:
    """A single validated log event; ``timestamp`` is timezone-aware UTC."""

    timestamp: datetime
    level: str
    service: str
    message: str


@dataclass(frozen=True)
class RollupBucket:
    """Number of events for one service and level within one UTC minute."""

    minute: datetime
    service: str
    level: str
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
class Rollup:
    """Result of :func:`rollup`."""

    total_events: int
    buckets: tuple[RollupBucket, ...]
    level_totals: tuple[tuple[str, int], ...]
    top_errors: tuple[ErrorSummary, ...]


def parse_event(record: Mapping[str, Any]) -> LogEvent:
    """Validate ``record`` and return it as a :class:`LogEvent`."""
    if not isinstance(record, Mapping):
        raise LogRollupError("event must be a JSON object")

    timestamp = _parse_timestamp(record.get("timestamp"))

    level = record.get("level")
    if not isinstance(level, str):
        raise LogRollupError("event field 'level' must be a string")
    level = level.strip().lower()
    if level not in _LEVEL_RANK:
        raise LogRollupError(f"event field 'level' must be one of {', '.join(LEVELS)}")

    service = record.get("service")
    if not isinstance(service, str) or not service.strip():
        raise LogRollupError("event field 'service' must be a non-empty string")

    message = record.get("message")
    if not isinstance(message, str):
        raise LogRollupError("event field 'message' must be a string")

    return LogEvent(timestamp, level, service.strip(), message)


def parse_jsonl(text: str) -> list[LogEvent]:
    """Parse JSONL ``text`` into events, skipping blank lines."""
    if not isinstance(text, str):
        raise LogRollupError("JSONL input must be a string")
    events = []
    for number, line in enumerate(text.splitlines(), start=1):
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


def rollup(events: Iterable[LogEvent], *, top_n: int = DEFAULT_TOP_N) -> Rollup:
    """Aggregate ``events`` into minute buckets and top error summaries.

    ``top_n`` limits the number of error summaries and must be a
    non-negative integer; ``0`` disables them.
    """
    if isinstance(top_n, bool) or not isinstance(top_n, int) or top_n < 0:
        raise LogRollupError("top_n must be a non-negative integer")

    bucket_counts: Counter[tuple[datetime, str, str]] = Counter()
    level_counts: Counter[str] = Counter()
    error_counts: Counter[tuple[str, str]] = Counter()
    error_first: dict[tuple[str, str], datetime] = {}
    error_last: dict[tuple[str, str], datetime] = {}
    total = 0

    for event in events:
        if not isinstance(event, LogEvent):
            raise LogRollupError("events must be LogEvent instances")
        total += 1
        minute = event.timestamp.replace(second=0, microsecond=0)
        bucket_counts[(minute, event.service, event.level)] += 1
        level_counts[event.level] += 1
        if event.level in ERROR_LEVELS:
            key = (event.service, event.message)
            error_counts[key] += 1
            error_first[key] = min(error_first.get(key, event.timestamp), event.timestamp)
            error_last[key] = max(error_last.get(key, event.timestamp), event.timestamp)

    buckets = tuple(
        RollupBucket(minute, service, level, count)
        for (minute, service, level), count in sorted(
            bucket_counts.items(),
            key=lambda item: (item[0][0], item[0][1], _LEVEL_RANK[item[0][2]]),
        )
    )
    level_totals = tuple((level, level_counts[level]) for level in LEVELS if level_counts[level])
    ranked = sorted(error_counts.items(), key=lambda item: (-item[1], item[0]))
    top_errors = tuple(
        ErrorSummary(service, message, count, error_first[(service, message)], error_last[(service, message)])
        for (service, message), count in ranked[:top_n]
    )
    return Rollup(total, buckets, level_totals, top_errors)


def rollup_jsonl(text: str, *, top_n: int = DEFAULT_TOP_N) -> Rollup:
    """Parse JSONL ``text`` and aggregate it with :func:`rollup`."""
    return rollup(parse_jsonl(text), top_n=top_n)


def _parse_timestamp(value: object) -> datetime:
    if not isinstance(value, str) or not value.strip():
        raise LogRollupError("event field 'timestamp' must be a non-empty ISO 8601 string")
    try:
        parsed = datetime.fromisoformat(value.strip())
    except ValueError:
        raise LogRollupError("event field 'timestamp' is not valid ISO 8601") from None
    if parsed.tzinfo is None or parsed.utcoffset() is None:
        raise LogRollupError("event field 'timestamp' must include a UTC offset")
    return parsed.astimezone(timezone.utc)
