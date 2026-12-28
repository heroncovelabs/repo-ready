"""Roll up structured JSONL log events by level, service, and minute bucket.

Each non-blank input line must be a JSON object with these fields:

- ``timestamp``: ISO 8601 string with a UTC offset (``Z`` is accepted);
- ``level``: one of ``LEVELS``, case-insensitive;
- ``service``: non-empty string (surrounding whitespace is stripped);
- ``message``: string.

Extra fields are ignored.  ``rollup_events`` counts events per
``(minute, service, level)`` bucket, with minutes floored in UTC, and
summarises the most frequent ``error``/``critical`` messages per service.
Every result is sorted so the same events always produce an identical
``LogRollup``, regardless of input order.  Malformed input raises
``LogRollupError`` whose message names the line and field, never log contents.
"""

from __future__ import annotations

import json
from collections import Counter
from collections.abc import Iterable
from dataclasses import dataclass
from datetime import datetime, timezone

LEVELS = ("debug", "info", "warning", "error", "critical")
ERROR_LEVELS = frozenset({"error", "critical"})
DEFAULT_TOP_N = 5

_LEVEL_RANK = {level: rank for rank, level in enumerate(LEVELS)}
_MINUTE_FORMAT = "%Y-%m-%dT%H:%MZ"


class LogRollupError(ValueError):
    """Raised when a log line or rollup argument is malformed."""


@dataclass(frozen=True)
class LogEvent:
    """One validated log event; ``timestamp`` is always timezone-aware UTC."""

    timestamp: datetime
    level: str
    service: str
    message: str

    @property
    def minute(self) -> str:
        """The UTC minute bucket, e.g. ``2024-01-02T03:04Z``."""
        return self.timestamp.strftime(_MINUTE_FORMAT)


@dataclass(frozen=True)
class RollupBucket:
    """Number of events for one service and level within one minute."""

    minute: str
    service: str
    level: str
    count: int


@dataclass(frozen=True)
class ErrorSummary:
    """How often one service logged one error message, and when first/last."""

    service: str
    message: str
    count: int
    first_seen: datetime
    last_seen: datetime


@dataclass(frozen=True)
class LogRollup:
    """Aggregated view of a set of log events.

    ``buckets`` is sorted by minute, service, then position in ``LEVELS``;
    ``level_counts`` follows ``LEVELS`` order and ``service_counts`` is sorted
    by service, both omitting zero counts; ``top_errors`` is sorted by
    descending count, then service, then message.
    """

    total_events: int
    buckets: tuple[RollupBucket, ...]
    level_counts: tuple[tuple[str, int], ...]
    service_counts: tuple[tuple[str, int], ...]
    top_errors: tuple[ErrorSummary, ...]


def parse_line(line: str, line_number: int = 1) -> LogEvent:
    """Validate one JSONL line and return it as a ``LogEvent``."""
    where = f"line {line_number}"
    if not isinstance(line, str):
        raise LogRollupError(f"{where}: expected a str")
    try:
        record = json.loads(line)
    except json.JSONDecodeError:
        raise LogRollupError(f"{where}: not valid JSON") from None
    if not isinstance(record, dict):
        raise LogRollupError(f"{where}: expected a JSON object")
    return LogEvent(
        timestamp=_parse_timestamp(_require_str(record, "timestamp", where), where),
        level=_parse_level(_require_str(record, "level", where), where),
        service=_parse_service(_require_str(record, "service", where), where),
        message=_require_str(record, "message", where),
    )


def parse_jsonl(text: str) -> tuple[LogEvent, ...]:
    """Parse every non-blank line of ``text``; line numbers start at 1."""
    if not isinstance(text, str):
        raise LogRollupError("text must be a str")
    return tuple(
        parse_line(line, number)
        for number, line in enumerate(text.splitlines(), start=1)
        if line.strip()
    )


def rollup_events(events: Iterable[LogEvent], top_n: int = DEFAULT_TOP_N) -> LogRollup:
    """Aggregate ``events``, keeping at most ``top_n`` error summaries."""
    if isinstance(top_n, bool) or not isinstance(top_n, int) or top_n < 0:
        raise LogRollupError("top_n must be a non-negative int")
    events = tuple(events)
    for event in events:
        if not isinstance(event, LogEvent):
            raise LogRollupError("events must contain only LogEvent instances")

    buckets = Counter((e.minute, e.service, e.level) for e in events)
    levels = Counter(e.level for e in events)
    services = Counter(e.service for e in events)

    errors: dict[tuple[str, str], list[datetime]] = {}
    for event in events:
        if event.level in ERROR_LEVELS:
            errors.setdefault((event.service, event.message), []).append(event.timestamp)
    summaries = sorted(
        (
            ErrorSummary(service, message, len(seen), min(seen), max(seen))
            for (service, message), seen in errors.items()
        ),
        key=lambda s: (-s.count, s.service, s.message),
    )

    return LogRollup(
        total_events=len(events),
        buckets=tuple(
            RollupBucket(minute, service, level, count)
            for (minute, service, level), count in sorted(
                buckets.items(),
                key=lambda item: (item[0][0], item[0][1], _LEVEL_RANK[item[0][2]]),
            )
        ),
        level_counts=tuple((level, levels[level]) for level in LEVELS if levels[level]),
        service_counts=tuple(sorted(services.items())),
        top_errors=tuple(summaries[:top_n]),
    )


def rollup_jsonl(text: str, top_n: int = DEFAULT_TOP_N) -> LogRollup:
    """Parse JSONL ``text`` and aggregate its events."""
    return rollup_events(parse_jsonl(text), top_n=top_n)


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
        raise LogRollupError(f"{where}: field 'timestamp' is not ISO 8601") from None
    if parsed.tzinfo is None:
        raise LogRollupError(f"{where}: field 'timestamp' must include a UTC offset")
    return parsed.astimezone(timezone.utc)


def _parse_level(value: str, where: str) -> str:
    level = value.lower()
    if level not in _LEVEL_RANK:
        raise LogRollupError(f"{where}: field 'level' must be one of {', '.join(LEVELS)}")
    return level


def _parse_service(value: str, where: str) -> str:
    service = value.strip()
    if not service:
        raise LogRollupError(f"{where}: field 'service' must not be empty")
    return service
