"""Roll up structured JSONL log events (variant d28b-100).

Each non-blank input line is a JSON object with string fields::

    {"ts": "2026-01-01T12:00:30Z", "level": "error", "service": "api", "message": "db timeout"}

``ts`` is an ISO 8601 timestamp with an explicit UTC offset, ``level`` is one of
``LEVELS`` (case-insensitive, ``WARN`` and ``FATAL`` are accepted as aliases),
``service`` is a non-empty name and ``message`` is free text.  Malformed lines
raise ``LogRollupError`` naming the offending line number.

``rollup_events`` counts events per level, per service and per
(minute, service, level) bucket, and summarises the most frequent error
messages.  All output ordering is deterministic and independent of input order.
"""

from __future__ import annotations

import json
from collections import Counter
from collections.abc import Iterable, Mapping
from dataclasses import dataclass
from datetime import datetime, timezone

LEVELS = ("DEBUG", "INFO", "WARNING", "ERROR", "CRITICAL")
LEVEL_ALIASES = {"WARN": "WARNING", "FATAL": "CRITICAL"}
ERROR_LEVELS = frozenset({"ERROR", "CRITICAL"})
REQUIRED_FIELDS = ("ts", "level", "service", "message")
DEFAULT_TOP_N = 5

_LEVEL_RANK = {level: rank for rank, level in enumerate(LEVELS)}


class LogRollupError(ValueError):
    """Raised when log input or rollup options are invalid."""


@dataclass(frozen=True)
class LogEvent:
    """One validated log event with its timestamp normalised to UTC."""

    timestamp: datetime
    level: str
    service: str
    message: str

    @property
    def minute(self) -> str:
        """The event's UTC minute bucket, e.g. ``2026-01-01T12:00Z``."""
        return self.timestamp.strftime("%Y-%m-%dT%H:%MZ")


@dataclass(frozen=True)
class BucketCount:
    """Number of events for one (minute, service, level) bucket."""

    minute: str
    service: str
    level: str
    count: int


@dataclass(frozen=True)
class ErrorSummary:
    """A frequently occurring error message."""

    message: str
    count: int
    services: tuple[str, ...]
    first_seen: str
    last_seen: str


@dataclass(frozen=True)
class LogRollup:
    """Aggregated view of a batch of log events."""

    total: int
    by_level: dict[str, int]
    by_service: dict[str, int]
    buckets: tuple[BucketCount, ...]
    top_errors: tuple[ErrorSummary, ...]


def parse_event(record: object, line_number: int = 1) -> LogEvent:
    """Validate one decoded JSON record and return it as a ``LogEvent``."""
    where = f"line {line_number}"
    if not isinstance(record, Mapping):
        raise LogRollupError(f"{where}: expected a JSON object")
    for field in REQUIRED_FIELDS:
        if field not in record:
            raise LogRollupError(f"{where}: missing field {field!r}")
        if not isinstance(record[field], str):
            raise LogRollupError(f"{where}: field {field!r} must be a string")

    return LogEvent(
        timestamp=_parse_timestamp(record["ts"], where),
        level=_parse_level(record["level"], where),
        service=_parse_service(record["service"], where),
        message=record["message"].strip(),
    )


def parse_jsonl(lines: Iterable[str]) -> list[LogEvent]:
    """Parse JSONL lines into events, skipping blank lines."""
    if isinstance(lines, (str, bytes)):
        raise LogRollupError("lines must be an iterable of strings, not a single string")
    events = []
    for line_number, line in enumerate(lines, start=1):
        if not isinstance(line, str):
            raise LogRollupError(f"line {line_number}: expected a string")
        if not line.strip():
            continue
        try:
            record = json.loads(line)
        except json.JSONDecodeError as exc:
            raise LogRollupError(f"line {line_number}: invalid JSON ({exc.msg})") from None
        events.append(parse_event(record, line_number))
    return events


def rollup_events(events: Iterable[LogEvent], top_n: int = DEFAULT_TOP_N) -> LogRollup:
    """Aggregate events by level, service and minute bucket."""
    if isinstance(top_n, bool) or not isinstance(top_n, int) or top_n < 0:
        raise LogRollupError("top_n must be a non-negative integer")

    by_level: Counter[str] = Counter()
    by_service: Counter[str] = Counter()
    buckets: Counter[tuple[str, str, str]] = Counter()
    errors: dict[str, list[LogEvent]] = {}
    total = 0
    for event in events:
        if not isinstance(event, LogEvent):
            raise LogRollupError("events must be LogEvent instances")
        total += 1
        by_level[event.level] += 1
        by_service[event.service] += 1
        buckets[(event.minute, event.service, event.level)] += 1
        if event.level in ERROR_LEVELS:
            errors.setdefault(event.message, []).append(event)

    return LogRollup(
        total=total,
        by_level={level: by_level[level] for level in LEVELS},
        by_service={service: by_service[service] for service in sorted(by_service)},
        buckets=tuple(
            BucketCount(minute, service, level, count)
            for (minute, service, level), count in sorted(
                buckets.items(), key=lambda item: (item[0][0], item[0][1], _LEVEL_RANK[item[0][2]])
            )
        ),
        top_errors=_top_errors(errors, top_n),
    )


def rollup_jsonl(lines: Iterable[str], top_n: int = DEFAULT_TOP_N) -> LogRollup:
    """Parse JSONL lines and aggregate them in one step."""
    return rollup_events(parse_jsonl(lines), top_n=top_n)


def _parse_timestamp(value: str, where: str) -> datetime:
    text = value.strip()
    if text.endswith(("Z", "z")):
        text = text[:-1] + "+00:00"
    try:
        parsed = datetime.fromisoformat(text)
    except ValueError:
        raise LogRollupError(f"{where}: 'ts' is not an ISO 8601 timestamp") from None
    if parsed.tzinfo is None:
        raise LogRollupError(f"{where}: 'ts' must include a UTC offset")
    return parsed.astimezone(timezone.utc)


def _parse_level(value: str, where: str) -> str:
    level = value.strip().upper()
    level = LEVEL_ALIASES.get(level, level)
    if level not in _LEVEL_RANK:
        raise LogRollupError(f"{where}: unknown level")
    return level


def _parse_service(value: str, where: str) -> str:
    service = value.strip()
    if not service:
        raise LogRollupError(f"{where}: 'service' must not be empty")
    return service


def _top_errors(errors: Mapping[str, list[LogEvent]], top_n: int) -> tuple[ErrorSummary, ...]:
    summaries = []
    for message, occurrences in errors.items():
        timestamps = [event.timestamp for event in occurrences]
        summaries.append(
            ErrorSummary(
                message=message,
                count=len(occurrences),
                services=tuple(sorted({event.service for event in occurrences})),
                first_seen=_format_timestamp(min(timestamps)),
                last_seen=_format_timestamp(max(timestamps)),
            )
        )
    summaries.sort(key=lambda summary: (-summary.count, summary.message))
    return tuple(summaries[:top_n])


def _format_timestamp(value: datetime) -> str:
    return value.isoformat().replace("+00:00", "Z")
