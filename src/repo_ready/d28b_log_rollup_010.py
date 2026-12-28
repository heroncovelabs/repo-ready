"""Aggregate structured JSONL log events (variant d28b-010).

Each input line is a JSON object with the keys ``timestamp`` (ISO 8601 with a
timezone offset, or ``Z``), ``level`` (one of :data:`LEVELS`), ``service``
(non-empty string) and ``message`` (string).  :func:`parse_jsonl` validates
every line strictly and raises :class:`LogRollupError` naming the 1-based line
number on the first malformed entry.

:func:`rollup` aggregates validated events by minute bucket (UTC), level and
service, and reports the most frequent error messages (``ERROR`` and
``CRITICAL`` events).  All output is sorted, so identical inputs always give an
identical :class:`LogRollup`.  Standard library only.
"""

from __future__ import annotations

import json
from collections import Counter
from dataclasses import dataclass
from datetime import datetime, timezone
from typing import Any, Iterable

LEVELS: tuple[str, ...] = ("DEBUG", "INFO", "WARNING", "ERROR", "CRITICAL")
ERROR_LEVELS: frozenset[str] = frozenset({"ERROR", "CRITICAL"})

_REQUIRED_KEYS: frozenset[str] = frozenset({"timestamp", "level", "service", "message"})


class LogRollupError(ValueError):
    """Raised for malformed log lines, invalid events or invalid arguments."""


@dataclass(frozen=True)
class LogEvent:
    """One validated log event. ``timestamp`` is normalised to UTC."""

    timestamp: datetime
    level: str
    service: str
    message: str

    def __post_init__(self) -> None:
        if not isinstance(self.timestamp, datetime):
            raise LogRollupError("timestamp must be a datetime")
        if self.timestamp.tzinfo is None or self.timestamp.utcoffset() is None:
            raise LogRollupError("timestamp must be timezone-aware")
        if not isinstance(self.level, str) or self.level not in LEVELS:
            raise LogRollupError(f"level must be one of {', '.join(LEVELS)}")
        if not isinstance(self.service, str) or not self.service.strip():
            raise LogRollupError("service must be a non-empty string")
        if not isinstance(self.message, str):
            raise LogRollupError("message must be a string")
        object.__setattr__(self, "timestamp", self.timestamp.astimezone(timezone.utc))

    @property
    def minute_bucket(self) -> datetime:
        """Timestamp truncated to the start of its UTC minute."""
        return self.timestamp.replace(second=0, microsecond=0)


@dataclass(frozen=True)
class BucketCount:
    """Number of events for one (minute, service, level) combination."""

    minute: datetime
    service: str
    level: str
    count: int


@dataclass(frozen=True)
class ErrorSummary:
    """Occurrences of one error message for one service."""

    service: str
    message: str
    count: int


@dataclass(frozen=True)
class LogRollup:
    """Deterministic aggregation of a set of log events."""

    total: int
    by_level: tuple[tuple[str, int], ...]
    by_service: tuple[tuple[str, int], ...]
    buckets: tuple[BucketCount, ...]
    top_errors: tuple[ErrorSummary, ...]


def parse_line(line: str, line_number: int = 1) -> LogEvent:
    """Parse and validate one JSON object line into a :class:`LogEvent`."""
    try:
        obj: Any = json.loads(line)
    except (json.JSONDecodeError, TypeError) as exc:
        raise LogRollupError(f"line {line_number}: invalid JSON") from exc
    if not isinstance(obj, dict):
        raise LogRollupError(f"line {line_number}: expected a JSON object")
    keys = set(obj)
    missing = _REQUIRED_KEYS - keys
    if missing:
        raise LogRollupError(f"line {line_number}: missing keys {sorted(missing)}")
    extra = keys - _REQUIRED_KEYS
    if extra:
        raise LogRollupError(f"line {line_number}: unexpected keys {sorted(extra)}")
    raw_ts = obj["timestamp"]
    if not isinstance(raw_ts, str):
        raise LogRollupError(f"line {line_number}: timestamp must be a string")
    try:
        timestamp = datetime.fromisoformat(raw_ts)
    except ValueError as exc:
        raise LogRollupError(f"line {line_number}: invalid timestamp") from exc
    try:
        return LogEvent(
            timestamp=timestamp,
            level=obj["level"],
            service=obj["service"],
            message=obj["message"],
        )
    except LogRollupError as exc:
        raise LogRollupError(f"line {line_number}: {exc}") from None


def parse_jsonl(lines: Iterable[str]) -> tuple[LogEvent, ...]:
    """Parse JSONL lines. Blank (whitespace-only) lines are skipped."""
    if isinstance(lines, str):
        raise LogRollupError("lines must be an iterable of strings, not a single string")
    events: list[LogEvent] = []
    for number, line in enumerate(lines, start=1):
        if not isinstance(line, str):
            raise LogRollupError(f"line {number}: must be a string")
        if not line.strip():
            continue
        events.append(parse_line(line, number))
    return tuple(events)


def rollup(events: Iterable[LogEvent], top_n: int = 5) -> LogRollup:
    """Aggregate events by level, service, minute bucket and top error messages.

    ``top_n`` (>= 0) caps the number of entries in ``top_errors``.  Ordering:
    ``by_level`` follows :data:`LEVELS`; ``by_service`` and ``buckets`` are
    sorted ascending; ``top_errors`` by descending count, then service and
    message.
    """
    if isinstance(top_n, bool) or not isinstance(top_n, int):
        raise LogRollupError("top_n must be an int")
    if top_n < 0:
        raise LogRollupError("top_n must be >= 0")

    materialised = list(events)
    for event in materialised:
        if not isinstance(event, LogEvent):
            raise LogRollupError("events must be LogEvent instances")

    level_counts: Counter[str] = Counter(e.level for e in materialised)
    service_counts: Counter[str] = Counter(e.service for e in materialised)
    bucket_counts: Counter[tuple[datetime, str, str]] = Counter(
        (e.minute_bucket, e.service, e.level) for e in materialised
    )
    error_counts: Counter[tuple[str, str]] = Counter(
        (e.service, e.message) for e in materialised if e.level in ERROR_LEVELS
    )

    top = sorted(error_counts.items(), key=lambda item: (-item[1], item[0][0], item[0][1]))
    return LogRollup(
        total=len(materialised),
        by_level=tuple((lvl, level_counts[lvl]) for lvl in LEVELS if level_counts[lvl]),
        by_service=tuple(sorted(service_counts.items())),
        buckets=tuple(
            BucketCount(minute=minute, service=svc, level=lvl, count=count)
            for (minute, svc, lvl), count in sorted(bucket_counts.items())
        ),
        top_errors=tuple(
            ErrorSummary(service=svc, message=msg, count=count)
            for (svc, msg), count in top[:top_n]
        ),
    )


__all__ = [
    "ERROR_LEVELS",
    "LEVELS",
    "BucketCount",
    "ErrorSummary",
    "LogEvent",
    "LogRollup",
    "LogRollupError",
    "parse_jsonl",
    "parse_line",
    "rollup",
]
