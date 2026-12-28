"""Aggregate structured JSONL log events (variant d28b-190).

Each JSONL line is an object with string fields ``timestamp`` (ISO 8601 with
an explicit UTC offset), ``level``, ``service`` and ``message``. Events are
counted by level, by service and by (minute, service, level) bucket, and the
most frequent ERROR/CRITICAL messages are summarised. All output ordering is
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
REQUIRED_FIELDS: tuple[str, ...] = ("timestamp", "level", "service", "message")
DEFAULT_TOP_N = 5

_LEVEL_RANK = {level: rank for rank, level in enumerate(LEVELS)}


class LogRollupError(ValueError):
    """Raised when log input or rollup parameters are invalid."""


@dataclass(frozen=True)
class LogEvent:
    timestamp: datetime
    level: str
    service: str
    message: str

    def __post_init__(self) -> None:
        if not isinstance(self.timestamp, datetime) or self.timestamp.utcoffset() is None:
            raise LogRollupError("timestamp must be a timezone-aware datetime")
        if self.level not in _LEVEL_RANK:
            raise LogRollupError(f"level must be one of {', '.join(LEVELS)}")

    @property
    def minute(self) -> str:
        """UTC minute bucket label, e.g. ``2024-01-02T03:04Z``."""
        return self.timestamp.astimezone(timezone.utc).strftime("%Y-%m-%dT%H:%MZ")


@dataclass(frozen=True)
class MinuteBucket:
    minute: str
    service: str
    level: str
    count: int


@dataclass(frozen=True)
class ErrorSummary:
    message: str
    count: int
    services: tuple[str, ...]
    first_seen: str


@dataclass(frozen=True)
class LogRollup:
    total: int
    by_level: tuple[tuple[str, int], ...]
    by_service: tuple[tuple[str, int], ...]
    buckets: tuple[MinuteBucket, ...]
    top_errors: tuple[ErrorSummary, ...]


def _require_text(record: Mapping[str, object], field: str, where: str) -> str:
    if field not in record:
        raise LogRollupError(f"{where}: missing field '{field}'")
    value = record[field]
    if not isinstance(value, str):
        raise LogRollupError(f"{where}: field '{field}' must be a string")
    value = value.strip()
    if not value:
        raise LogRollupError(f"{where}: field '{field}' must not be empty")
    return value


def parse_event(record: Mapping[str, object], where: str = "event") -> LogEvent:
    """Validate one decoded log record and convert it to a :class:`LogEvent`."""
    if not isinstance(record, Mapping):
        raise LogRollupError(f"{where}: expected a JSON object")
    raw_timestamp, raw_level, service, message = (
        _require_text(record, field, where) for field in REQUIRED_FIELDS
    )
    try:
        timestamp = datetime.fromisoformat(raw_timestamp)
    except ValueError:
        raise LogRollupError(f"{where}: field 'timestamp' is not ISO 8601") from None
    if timestamp.utcoffset() is None:
        raise LogRollupError(f"{where}: field 'timestamp' must include a UTC offset")
    level = raw_level.upper()
    if level not in _LEVEL_RANK:
        raise LogRollupError(f"{where}: field 'level' must be one of {', '.join(LEVELS)}")
    return LogEvent(timestamp.astimezone(timezone.utc), level, service, message)


def parse_jsonl(lines: str | Iterable[str]) -> list[LogEvent]:
    """Parse JSONL text (or an iterable of lines); blank lines are skipped."""
    if isinstance(lines, str):
        lines = lines.splitlines()
    events: list[LogEvent] = []
    for number, line in enumerate(lines, start=1):
        if not isinstance(line, str):
            raise LogRollupError(f"line {number}: expected a string")
        if not line.strip():
            continue
        where = f"line {number}"
        try:
            record = json.loads(line)
        except json.JSONDecodeError:
            raise LogRollupError(f"{where}: invalid JSON") from None
        events.append(parse_event(record, where))
    return events


def rollup_events(events: Iterable[LogEvent], top_n: int = DEFAULT_TOP_N) -> LogRollup:
    """Aggregate events by level, service and minute bucket."""
    if isinstance(top_n, bool) or not isinstance(top_n, int) or top_n < 0:
        raise LogRollupError("top_n must be a non-negative integer")
    levels: Counter[str] = Counter()
    services: Counter[str] = Counter()
    buckets: Counter[tuple[str, str, str]] = Counter()
    error_counts: Counter[str] = Counter()
    error_services: dict[str, set[str]] = {}
    error_first_seen: dict[str, datetime] = {}
    for event in events:
        if not isinstance(event, LogEvent):
            raise LogRollupError("events must be LogEvent instances")
        levels[event.level] += 1
        services[event.service] += 1
        buckets[(event.minute, event.service, event.level)] += 1
        if event.level in ERROR_LEVELS:
            error_counts[event.message] += 1
            error_services.setdefault(event.message, set()).add(event.service)
            seen = error_first_seen.get(event.message)
            if seen is None or event.timestamp < seen:
                error_first_seen[event.message] = event.timestamp

    ordered_errors = sorted(error_counts.items(), key=lambda item: (-item[1], item[0]))
    top_errors = tuple(
        ErrorSummary(
            message=message,
            count=count,
            services=tuple(sorted(error_services[message])),
            first_seen=error_first_seen[message].isoformat(),
        )
        for message, count in ordered_errors[:top_n]
    )
    return LogRollup(
        total=sum(levels.values()),
        by_level=tuple((level, levels[level]) for level in LEVELS if levels[level]),
        by_service=tuple(sorted(services.items())),
        buckets=tuple(
            MinuteBucket(minute, service, level, count)
            for (minute, service, level), count in sorted(
                buckets.items(),
                key=lambda item: (item[0][0], item[0][1], _LEVEL_RANK[item[0][2]]),
            )
        ),
        top_errors=top_errors,
    )


def rollup_jsonl(lines: str | Iterable[str], top_n: int = DEFAULT_TOP_N) -> LogRollup:
    """Parse JSONL input and aggregate it in one step."""
    return rollup_events(parse_jsonl(lines), top_n=top_n)
