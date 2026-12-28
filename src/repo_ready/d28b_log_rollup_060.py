"""Deterministic rollup of structured JSONL log events (variant d28b-060).

Each non-blank JSONL line must be a JSON object with these keys:

``timestamp``
    ISO 8601 string with an explicit UTC offset (``Z`` is accepted).
``level``
    One of ``DEBUG``, ``INFO``, ``WARNING``, ``ERROR`` or ``CRITICAL``
    (case-insensitive).
``service``
    Non-empty service name; surrounding whitespace is stripped.
``message``
    Message text.

Other keys are ignored.  :func:`rollup_events` counts events per level, per
service and per ``(minute, level, service)`` bucket, and summarises the most
frequent ``ERROR``/``CRITICAL`` messages.  All output ordering is fixed so the
same input always yields the same result.
"""

from __future__ import annotations

import json
from collections.abc import Iterable, Mapping
from dataclasses import dataclass
from datetime import datetime, timezone

LEVELS: tuple[str, ...] = ("DEBUG", "INFO", "WARNING", "ERROR", "CRITICAL")
ERROR_LEVELS: frozenset[str] = frozenset({"ERROR", "CRITICAL"})
DEFAULT_TOP_N = 5

_LEVEL_RANK = {level: rank for rank, level in enumerate(LEVELS)}


class LogRollupError(ValueError):
    """Raised when log input or rollup options are invalid."""


@dataclass(frozen=True)
class LogEvent:
    """One validated log event; ``timestamp`` is always in UTC."""

    timestamp: datetime
    level: str
    service: str
    message: str


@dataclass(frozen=True)
class RollupBucket:
    """Number of events sharing a minute, level and service."""

    minute: datetime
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

    total_events: int
    level_counts: dict[str, int]
    service_counts: dict[str, int]
    buckets: tuple[RollupBucket, ...]
    top_errors: tuple[ErrorSummary, ...]


def _parse_timestamp(value: object) -> datetime:
    if not isinstance(value, str):
        raise LogRollupError("timestamp must be a string")
    try:
        parsed = datetime.fromisoformat(value.strip())
    except ValueError as exc:
        raise LogRollupError(f"invalid timestamp: {value!r}") from exc
    if parsed.tzinfo is None or parsed.utcoffset() is None:
        raise LogRollupError(f"timestamp must include a UTC offset: {value!r}")
    return parsed.astimezone(timezone.utc)


def _parse_level(value: object) -> str:
    if not isinstance(value, str):
        raise LogRollupError("level must be a string")
    level = value.strip().upper()
    if level not in _LEVEL_RANK:
        raise LogRollupError(f"unknown level: {value!r}")
    return level


def _parse_service(value: object) -> str:
    if not isinstance(value, str):
        raise LogRollupError("service must be a string")
    service = value.strip()
    if not service:
        raise LogRollupError("service must not be empty")
    return service


def parse_event(record: Mapping[str, object]) -> LogEvent:
    """Validate one decoded log record and return it as a :class:`LogEvent`."""
    if not isinstance(record, Mapping):
        raise LogRollupError("log record must be a JSON object")
    missing = [key for key in ("timestamp", "level", "service", "message") if key not in record]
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
    """Parse JSONL ``text`` into events, skipping blank lines.

    Errors name the offending 1-based line number.
    """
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


def rollup_events(events: Iterable[LogEvent], *, top_n: int = DEFAULT_TOP_N) -> LogRollup:
    """Aggregate ``events`` by level, service and minute bucket.

    ``level_counts`` follows severity order, ``service_counts`` is sorted by
    name and ``buckets`` by ``(minute, severity, service)``.  ``top_errors``
    keeps at most ``top_n`` summaries ordered by descending count, then
    service and message.
    """
    if isinstance(top_n, bool) or not isinstance(top_n, int) or top_n < 0:
        raise LogRollupError("top_n must be a non-negative integer")

    level_counts: dict[str, int] = {}
    service_counts: dict[str, int] = {}
    bucket_counts: dict[tuple[datetime, str, str], int] = {}
    errors: dict[tuple[str, str], list[datetime]] = {}
    total = 0
    for event in events:
        if not isinstance(event, LogEvent):
            raise LogRollupError("events must be LogEvent instances")
        total += 1
        level_counts[event.level] = level_counts.get(event.level, 0) + 1
        service_counts[event.service] = service_counts.get(event.service, 0) + 1
        minute = event.timestamp.replace(second=0, microsecond=0)
        key = (minute, event.level, event.service)
        bucket_counts[key] = bucket_counts.get(key, 0) + 1
        if event.level in ERROR_LEVELS:
            errors.setdefault((event.service, event.message), []).append(event.timestamp)

    buckets = tuple(
        RollupBucket(minute=minute, level=level, service=service, count=count)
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
        total_events=total,
        level_counts={level: level_counts[level] for level in LEVELS if level in level_counts},
        service_counts=dict(sorted(service_counts.items())),
        buckets=buckets,
        top_errors=tuple(summaries[:top_n]),
    )


def rollup_jsonl(text: str, *, top_n: int = DEFAULT_TOP_N) -> LogRollup:
    """Parse JSONL ``text`` and aggregate it with :func:`rollup_events`."""
    return rollup_events(parse_jsonl(text), top_n=top_n)
