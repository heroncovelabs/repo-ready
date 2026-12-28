"""Roll up structured JSONL log events by level, service and minute bucket.

Each input line is a JSON object with at least these fields:

``timestamp``
    ISO 8601 string with an explicit UTC offset (``Z`` is accepted).
``level``
    One of :data:`LEVELS`, matched case-insensitively.
``service``
    Non-empty service name; surrounding whitespace is stripped.
``message``
    The log message string.

Other fields are ignored.  :func:`parse_jsonl` turns JSONL text into
:class:`LogEvent` values (blank lines are skipped) and :func:`rollup`
aggregates them into a :class:`LogRollup`.  Every collection in the result is
sorted deterministically, so equal inputs always produce equal rollups
regardless of event order.  Malformed input raises :class:`LogRollupError`.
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

_SEVERITY = {level: rank for rank, level in enumerate(LEVELS)}
_REQUIRED_FIELDS = ("timestamp", "level", "service", "message")


class LogRollupError(ValueError):
    """Raised for malformed log events or rollup options."""


@dataclass(frozen=True)
class LogEvent:
    """A validated log event; ``timestamp`` is always timezone-aware UTC."""

    timestamp: datetime
    level: str
    service: str
    message: str

    def __post_init__(self) -> None:
        if not isinstance(self.timestamp, datetime) or self.timestamp.utcoffset() is None:
            raise LogRollupError("timestamp must be a timezone-aware datetime")
        if not isinstance(self.level, str) or self.level.upper() not in _SEVERITY:
            raise LogRollupError(f"level must be one of {', '.join(LEVELS)}: {self.level!r}")
        if not isinstance(self.service, str) or not self.service.strip():
            raise LogRollupError("service must be a non-empty string")
        if not isinstance(self.message, str):
            raise LogRollupError("message must be a string")
        object.__setattr__(self, "timestamp", self.timestamp.astimezone(timezone.utc))
        object.__setattr__(self, "level", self.level.upper())
        object.__setattr__(self, "service", self.service.strip())

    @property
    def minute(self) -> datetime:
        """The UTC minute bucket this event falls into."""
        return self.timestamp.replace(second=0, microsecond=0)


@dataclass(frozen=True)
class BucketCount:
    """Number of events for one minute, service and level."""

    minute: datetime
    service: str
    level: str
    count: int


@dataclass(frozen=True)
class ErrorSummary:
    """A repeated error message from one service."""

    service: str
    message: str
    count: int
    first_seen: datetime
    last_seen: datetime


@dataclass(frozen=True)
class LogRollup:
    """Aggregated view of a set of log events.

    ``by_level`` follows severity order, ``by_service`` is sorted by name,
    ``buckets`` by minute, service and severity, and ``top_errors`` by
    descending count, then service and message.  Only non-zero counts appear.
    """

    total: int
    by_level: tuple[tuple[str, int], ...]
    by_service: tuple[tuple[str, int], ...]
    buckets: tuple[BucketCount, ...]
    top_errors: tuple[ErrorSummary, ...]


def parse_timestamp(value: object) -> datetime:
    """Parse an ISO 8601 timestamp with an explicit offset into UTC."""
    if not isinstance(value, str) or not value.strip():
        raise LogRollupError("timestamp must be a non-empty ISO 8601 string")
    try:
        parsed = datetime.fromisoformat(value.strip())
    except ValueError as exc:
        raise LogRollupError(f"invalid timestamp: {value!r}") from exc
    if parsed.utcoffset() is None:
        raise LogRollupError(f"timestamp must include a UTC offset: {value!r}")
    return parsed.astimezone(timezone.utc)


def parse_event(record: object) -> LogEvent:
    """Validate one decoded JSON object and return a :class:`LogEvent`."""
    if not isinstance(record, Mapping):
        raise LogRollupError("log event must be a JSON object")
    missing = [field for field in _REQUIRED_FIELDS if field not in record]
    if missing:
        raise LogRollupError(f"log event is missing field(s): {', '.join(missing)}")
    return LogEvent(
        timestamp=parse_timestamp(record["timestamp"]),
        level=record["level"],
        service=record["service"],
        message=record["message"],
    )


def parse_jsonl(text: str) -> tuple[LogEvent, ...]:
    """Parse JSONL text into events, skipping blank lines.

    Errors name the 1-based line number of the offending line.
    """
    if not isinstance(text, str):
        raise LogRollupError("JSONL input must be a string")
    events = []
    for number, line in enumerate(text.splitlines(), start=1):
        if not line.strip():
            continue
        try:
            events.append(parse_event(json.loads(line)))
        except json.JSONDecodeError as exc:
            raise LogRollupError(f"line {number}: invalid JSON: {exc.msg}") from exc
        except LogRollupError as exc:
            raise LogRollupError(f"line {number}: {exc}") from exc
    return tuple(events)


def rollup(events: Iterable[LogEvent], *, top_n: int = DEFAULT_TOP_N) -> LogRollup:
    """Aggregate ``events`` and keep the ``top_n`` most frequent errors."""
    if isinstance(top_n, bool) or not isinstance(top_n, int) or top_n < 0:
        raise LogRollupError("top_n must be a non-negative integer")
    if isinstance(events, (str, bytes, Mapping)):
        raise LogRollupError("events must be an iterable of LogEvent")
    events = tuple(events)
    for event in events:
        if not isinstance(event, LogEvent):
            raise LogRollupError(f"expected LogEvent, got {type(event).__name__}")

    levels = Counter(event.level for event in events)
    services = Counter(event.service for event in events)
    buckets = Counter((event.minute, event.service, event.level) for event in events)

    errors: dict[tuple[str, str], list[datetime]] = {}
    for event in events:
        if event.level in ERROR_LEVELS:
            errors.setdefault((event.service, event.message), []).append(event.timestamp)
    summaries = sorted(
        (
            ErrorSummary(service, message, len(seen), min(seen), max(seen))
            for (service, message), seen in errors.items()
        ),
        key=lambda summary: (-summary.count, summary.service, summary.message),
    )

    return LogRollup(
        total=len(events),
        by_level=tuple((level, levels[level]) for level in LEVELS if levels[level]),
        by_service=tuple(sorted(services.items())),
        buckets=tuple(
            BucketCount(minute, service, level, count)
            for (minute, service, level), count in sorted(
                buckets.items(), key=lambda item: (item[0][0], item[0][1], _SEVERITY[item[0][2]])
            )
        ),
        top_errors=tuple(summaries[:top_n]),
    )


def rollup_jsonl(text: str, *, top_n: int = DEFAULT_TOP_N) -> LogRollup:
    """Parse JSONL ``text`` and aggregate it with :func:`rollup`."""
    return rollup(parse_jsonl(text), top_n=top_n)
