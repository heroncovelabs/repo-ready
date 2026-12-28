"""Roll up structured JSONL log events by level, service, and minute bucket.

Each non-blank input line must be a JSON object with exactly these fields:

- ``ts``: ISO-8601 timestamp string with an explicit UTC offset (``Z`` allowed);
- ``level``: one of ``LEVELS`` (case-sensitive);
- ``service``: non-empty string;
- ``message``: string.

``rollup_events`` counts events per level, per service, and per
``(minute, level, service)`` bucket, where minutes are truncated UTC
timestamps rendered as ``YYYY-MM-DDTHH:MMZ``.  It also summarises the most
frequent ``ERROR``/``CRITICAL`` messages.  Every collection in the result is
sorted so the same events always produce an identical ``LogRollup``, whatever
their input order.  Malformed lines raise ``LogRollupError`` naming the
1-based line number and the problem.
"""

from __future__ import annotations

import json
from collections import Counter, defaultdict
from collections.abc import Iterable
from dataclasses import dataclass
from datetime import datetime, timezone

LEVELS = ("DEBUG", "INFO", "WARNING", "ERROR", "CRITICAL")
ERROR_LEVELS = frozenset({"ERROR", "CRITICAL"})
DEFAULT_TOP_N = 5

_FIELDS = frozenset({"ts", "level", "service", "message"})
_LEVEL_RANK = {level: rank for rank, level in enumerate(LEVELS)}


class LogRollupError(ValueError):
    """Raised when a log line or rollup argument is invalid."""


@dataclass(frozen=True)
class LogEvent:
    """One validated log event; ``timestamp`` is timezone-aware UTC."""

    timestamp: datetime
    level: str
    service: str
    message: str

    @property
    def minute(self) -> str:
        return self.timestamp.strftime("%Y-%m-%dT%H:%MZ")


@dataclass(frozen=True)
class BucketCount:
    minute: str
    level: str
    service: str
    count: int


@dataclass(frozen=True)
class ErrorSummary:
    message: str
    count: int
    services: tuple[str, ...]


@dataclass(frozen=True)
class LogRollup:
    total: int
    by_level: tuple[tuple[str, int], ...]
    by_service: tuple[tuple[str, int], ...]
    buckets: tuple[BucketCount, ...]
    top_errors: tuple[ErrorSummary, ...]


def parse_event(line: str, line_number: int = 1) -> LogEvent:
    """Parse and validate a single JSONL log line."""
    if not isinstance(line, str):
        raise LogRollupError(f"line {line_number}: expected str, got {type(line).__name__}")
    try:
        record = json.loads(line)
    except json.JSONDecodeError:
        raise LogRollupError(f"line {line_number}: invalid JSON") from None
    if not isinstance(record, dict):
        raise LogRollupError(f"line {line_number}: expected a JSON object")
    missing = sorted(_FIELDS - record.keys())
    if missing:
        raise LogRollupError(f"line {line_number}: missing field(s) {', '.join(missing)}")
    unknown = sorted(record.keys() - _FIELDS)
    if unknown:
        raise LogRollupError(f"line {line_number}: unknown field(s) {', '.join(unknown)}")

    ts, level, service, message = (record[k] for k in ("ts", "level", "service", "message"))
    if not isinstance(ts, str):
        raise LogRollupError(f"line {line_number}: ts must be a string")
    try:
        timestamp = datetime.fromisoformat(ts)
    except ValueError:
        raise LogRollupError(f"line {line_number}: ts is not an ISO-8601 timestamp") from None
    if timestamp.utcoffset() is None:
        raise LogRollupError(f"line {line_number}: ts must include a UTC offset")
    if not isinstance(level, str) or level not in _LEVEL_RANK:
        raise LogRollupError(f"line {line_number}: level must be one of {', '.join(LEVELS)}")
    if not isinstance(service, str) or not service.strip():
        raise LogRollupError(f"line {line_number}: service must be a non-empty string")
    if not isinstance(message, str):
        raise LogRollupError(f"line {line_number}: message must be a string")
    return LogEvent(timestamp.astimezone(timezone.utc), level, service, message)


def parse_events(lines: Iterable[str]) -> list[LogEvent]:
    """Parse JSONL lines, skipping blank ones; line numbers are 1-based."""
    if isinstance(lines, (str, bytes)):
        raise LogRollupError("lines must be an iterable of strings, not a single string")
    events = []
    for number, line in enumerate(lines, start=1):
        if isinstance(line, str) and not line.strip():
            continue
        events.append(parse_event(line, number))
    return events


def rollup_events(lines: Iterable[str], top_n: int = DEFAULT_TOP_N) -> LogRollup:
    """Aggregate JSONL log lines; ``top_n`` bounds the error summary length."""
    if isinstance(top_n, bool) or not isinstance(top_n, int) or top_n < 0:
        raise LogRollupError("top_n must be a non-negative integer")
    events = parse_events(lines)

    levels = Counter(event.level for event in events)
    services = Counter(event.service for event in events)
    buckets = Counter((event.minute, event.level, event.service) for event in events)
    error_counts: Counter[str] = Counter()
    error_services: defaultdict[str, set[str]] = defaultdict(set)
    for event in events:
        if event.level in ERROR_LEVELS:
            error_counts[event.message] += 1
            error_services[event.message].add(event.service)

    ranked_errors = sorted(error_counts.items(), key=lambda item: (-item[1], item[0]))
    return LogRollup(
        total=len(events),
        by_level=tuple(sorted(levels.items(), key=lambda item: _LEVEL_RANK[item[0]])),
        by_service=tuple(sorted(services.items())),
        buckets=tuple(
            BucketCount(minute, level, service, count)
            for (minute, level, service), count in sorted(
                buckets.items(), key=lambda item: (item[0][0], _LEVEL_RANK[item[0][1]], item[0][2])
            )
        ),
        top_errors=tuple(
            ErrorSummary(message, count, tuple(sorted(error_services[message])))
            for message, count in ranked_errors[:top_n]
        ),
    )
