"""Roll up structured JSONL log events by level, service, and minute bucket.

Each non-blank input line must be a JSON object with string fields
``timestamp`` (ISO-8601 with a UTC offset), ``level`` (one of ``LEVELS``,
case-insensitive), ``service``, and ``message``.  Extra keys are ignored.
Blank lines are skipped, so empty input yields an empty ``LogRollup``.

``rollup_jsonl`` reports counts per level, per service, and per
(minute, service, level) bucket, plus the most frequent ``ERROR``/``CRITICAL``
messages.  Every collection is sorted so the same events always produce an
identical result regardless of input order.  Malformed input raises
``LogRollupError`` whose message names the line number and the problem, never
the line contents.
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

_REQUIRED_FIELDS = ("timestamp", "level", "service", "message")
_SEVERITY = {level: rank for rank, level in enumerate(LEVELS)}
_MINUTE_FORMAT = "%Y-%m-%dT%H:%MZ"


class LogRollupError(ValueError):
    """Raised when a log line or rollup argument is invalid."""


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
class BucketCount:
    """Number of events for one service and level within one UTC minute."""

    minute: str
    service: str
    level: str
    count: int


@dataclass(frozen=True)
class ErrorSummary:
    """A distinct error message of one service and how often it occurred."""

    service: str
    message: str
    count: int
    first_seen: datetime
    last_seen: datetime


@dataclass(frozen=True)
class LogRollup:
    """Aggregated view of a set of log events.

    ``by_level`` follows severity order (``LEVELS``) and omits absent levels;
    ``by_service`` is sorted by service name; ``buckets`` is sorted by minute,
    service, then severity; ``top_errors`` is sorted by descending count, then
    service and message.
    """

    total: int
    by_level: tuple[tuple[str, int], ...]
    by_service: tuple[tuple[str, int], ...]
    buckets: tuple[BucketCount, ...]
    top_errors: tuple[ErrorSummary, ...]


def parse_event(line: str, line_number: int = 1) -> LogEvent:
    """Parse and validate one JSONL log line."""
    if not isinstance(line, str):
        raise LogRollupError(f"line {line_number}: expected str, got {type(line).__name__}")
    try:
        record = json.loads(line)
    except json.JSONDecodeError:
        raise LogRollupError(f"line {line_number}: invalid JSON") from None
    if not isinstance(record, dict):
        raise LogRollupError(f"line {line_number}: expected a JSON object")
    for field in _REQUIRED_FIELDS:
        value = record.get(field)
        if not isinstance(value, str) or not value.strip():
            raise LogRollupError(f"line {line_number}: field {field!r} must be a non-empty string")

    level = record["level"].strip().upper()
    if level not in _SEVERITY:
        raise LogRollupError(f"line {line_number}: unknown level")
    return LogEvent(
        timestamp=_parse_timestamp(record["timestamp"], line_number),
        level=level,
        service=record["service"].strip(),
        message=record["message"],
    )


def rollup_events(events: Iterable[LogEvent], top_n: int = DEFAULT_TOP_N) -> LogRollup:
    """Aggregate already-validated events; ``top_n`` caps ``top_errors``."""
    if isinstance(top_n, bool) or not isinstance(top_n, int) or top_n < 0:
        raise LogRollupError("top_n must be a non-negative integer")

    levels: Counter[str] = Counter()
    services: Counter[str] = Counter()
    buckets: Counter[tuple[str, str, str]] = Counter()
    errors: dict[tuple[str, str], list[datetime]] = {}
    for event in events:
        if not isinstance(event, LogEvent):
            raise LogRollupError(f"expected LogEvent, got {type(event).__name__}")
        levels[event.level] += 1
        services[event.service] += 1
        buckets[(event.minute, event.service, event.level)] += 1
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
        total=sum(levels.values()),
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


def rollup_jsonl(lines: Iterable[str], top_n: int = DEFAULT_TOP_N) -> LogRollup:
    """Parse JSONL lines (blank lines skipped) and aggregate them."""
    if isinstance(lines, (str, bytes)):
        raise LogRollupError("lines must be an iterable of strings, not a single string")
    events = [
        parse_event(line, number)
        for number, line in enumerate(lines, start=1)
        if not (isinstance(line, str) and not line.strip())
    ]
    return rollup_events(events, top_n)


def _parse_timestamp(value: str, line_number: int) -> datetime:
    try:
        parsed = datetime.fromisoformat(value.strip())
    except ValueError:
        raise LogRollupError(f"line {line_number}: invalid ISO-8601 timestamp") from None
    if parsed.tzinfo is None or parsed.utcoffset() is None:
        raise LogRollupError(f"line {line_number}: timestamp must include a UTC offset")
    return parsed.astimezone(timezone.utc)
