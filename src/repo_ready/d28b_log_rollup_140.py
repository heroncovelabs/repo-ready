"""Aggregate structured JSONL log events by level, service and minute bucket.

Input
-----
Each non-blank line of a JSONL document is one JSON object with the keys:

``ts``
    ISO 8601 timestamp that carries a timezone (``2024-05-01T10:00:30+02:00``
    or ``...Z``). Naive timestamps are rejected. Values are normalised to UTC.
``level``
    One of ``DEBUG``, ``INFO``, ``WARNING``, ``ERROR``, ``CRITICAL``. Case is
    ignored when parsing.
``service``
    Non-blank service name.
``message``
    Log message string (may be empty).

Extra keys on a record are ignored. Blank lines are skipped. Every other line
must be a valid record, otherwise :class:`LogRollupError` is raised with the
1-based line number.

Output
------
:func:`rollup_events` (or :func:`rollup_jsonl`) returns a :class:`LogRollup`:

* ``buckets`` - event counts per ``(minute, service, level)``, sorted by minute,
  then service, then level severity (``DEBUG`` first).
* ``top_errors`` - ``ERROR`` and ``CRITICAL`` events grouped by
  ``(service, message)``, sorted by count (descending), then service, then
  message, truncated to ``top_n`` entries.

Only the Python standard library is used. Output is fully deterministic.
"""

from __future__ import annotations

import json
from collections.abc import Iterable
from dataclasses import dataclass
from datetime import datetime, timezone

__all__ = [
    "DEFAULT_TOP_N",
    "ERROR_LEVELS",
    "LEVELS",
    "ErrorSummary",
    "LogEvent",
    "LogRollup",
    "LogRollupError",
    "MinuteBucket",
    "parse_jsonl",
    "rollup_events",
    "rollup_jsonl",
]

LEVELS: tuple[str, ...] = ("DEBUG", "INFO", "WARNING", "ERROR", "CRITICAL")
ERROR_LEVELS: frozenset[str] = frozenset({"ERROR", "CRITICAL"})
DEFAULT_TOP_N = 5

_LEVEL_RANK = {level: rank for rank, level in enumerate(LEVELS)}
_REQUIRED_KEYS = ("ts", "level", "service", "message")


class LogRollupError(ValueError):
    """Raised when log input is malformed or violates the documented contract."""


@dataclass(frozen=True)
class LogEvent:
    """One validated log event. ``timestamp`` is always timezone-aware UTC."""

    timestamp: datetime
    level: str
    service: str
    message: str

    def __post_init__(self) -> None:
        if not isinstance(self.timestamp, datetime):
            raise TypeError(f"timestamp must be a datetime, got {type(self.timestamp).__name__}")
        if self.timestamp.utcoffset() is None:
            raise LogRollupError("timestamp must be timezone-aware")
        try:
            utc = self.timestamp.astimezone(timezone.utc)
        except OverflowError:
            raise LogRollupError("timestamp is out of range after conversion to UTC") from None
        object.__setattr__(self, "timestamp", utc)
        if not isinstance(self.level, str):
            raise TypeError(f"level must be a str, got {type(self.level).__name__}")
        if self.level not in _LEVEL_RANK:
            raise LogRollupError(f"unknown level: {self.level!r}")
        _check_service(self.service)
        if not isinstance(self.message, str):
            raise TypeError(f"message must be a str, got {type(self.message).__name__}")


@dataclass(frozen=True)
class MinuteBucket:
    """Event count for one ``minute`` (``YYYY-MM-DDTHH:MMZ``), service and level."""

    minute: str
    service: str
    level: str
    count: int


@dataclass(frozen=True)
class ErrorSummary:
    """Grouped ``ERROR``/``CRITICAL`` events sharing one service and message."""

    service: str
    message: str
    count: int
    first_seen: datetime
    last_seen: datetime


@dataclass(frozen=True)
class LogRollup:
    """Aggregated view of a batch of log events."""

    total_events: int
    buckets: tuple[MinuteBucket, ...]
    top_errors: tuple[ErrorSummary, ...]


def _check_service(service: object) -> None:
    if not isinstance(service, str):
        raise TypeError(f"service must be a str, got {type(service).__name__}")
    if not service.strip():
        raise LogRollupError("service must not be blank")


def _reject_constant(name: str) -> None:
    raise LogRollupError(f"non-finite JSON constant is not allowed: {name}")


def _parse_record(record: object) -> LogEvent:
    if not isinstance(record, dict):
        raise LogRollupError(f"record must be a JSON object, got {type(record).__name__}")
    missing = [key for key in _REQUIRED_KEYS if key not in record]
    if missing:
        raise LogRollupError(f"record is missing keys: {', '.join(missing)}")
    ts, level, service, message = (record[key] for key in _REQUIRED_KEYS)
    if not isinstance(ts, str):
        raise LogRollupError(f"ts must be a string, got {type(ts).__name__}")
    try:
        timestamp = datetime.fromisoformat(ts)
    except ValueError:
        raise LogRollupError(f"ts is not an ISO 8601 timestamp: {ts!r}") from None
    if not isinstance(level, str):
        raise LogRollupError(f"level must be a string, got {type(level).__name__}")
    if not isinstance(message, str):
        raise LogRollupError(f"message must be a string, got {type(message).__name__}")
    if not isinstance(service, str):
        raise LogRollupError(f"service must be a string, got {type(service).__name__}")
    if not service.strip():
        raise LogRollupError("service must not be blank")
    return LogEvent(timestamp, level.upper(), service, message)


def parse_jsonl(text: str) -> tuple[LogEvent, ...]:
    """Parse and validate every record of a JSONL document, in input order."""
    if not isinstance(text, str):
        raise TypeError(f"text must be a str, got {type(text).__name__}")
    events: list[LogEvent] = []
    for number, line in enumerate(text.splitlines(), start=1):
        if not line.strip():
            continue
        try:
            record = json.loads(line, parse_constant=_reject_constant)
        except (ValueError, RecursionError) as exc:
            raise LogRollupError(f"line {number}: invalid JSON: {exc}") from None
        try:
            events.append(_parse_record(record))
        except LogRollupError as exc:
            raise LogRollupError(f"line {number}: {exc}") from None
    return tuple(events)


def _validate_top_n(top_n: object) -> int:
    if isinstance(top_n, bool) or not isinstance(top_n, int):
        raise TypeError(f"top_n must be an int, got {type(top_n).__name__}")
    if top_n < 0:
        raise LogRollupError("top_n must not be negative")
    return top_n


def _minute_key(timestamp: datetime) -> str:
    return timestamp.replace(second=0, microsecond=0, tzinfo=None).isoformat(timespec="minutes") + "Z"


def rollup_events(events: Iterable[LogEvent], *, top_n: int = DEFAULT_TOP_N) -> LogRollup:
    """Aggregate validated events into minute buckets and top-error summaries."""
    if not isinstance(events, Iterable):
        raise TypeError(f"events must be an iterable, got {type(events).__name__}")
    limit = _validate_top_n(top_n)

    total = 0
    counts: dict[tuple[str, str, str], int] = {}
    error_counts: dict[tuple[str, str], int] = {}
    first_seen: dict[tuple[str, str], datetime] = {}
    last_seen: dict[tuple[str, str], datetime] = {}
    for event in events:
        if not isinstance(event, LogEvent):
            raise TypeError(f"events must contain LogEvent objects, got {type(event).__name__}")
        total += 1
        key = (_minute_key(event.timestamp), event.service, event.level)
        counts[key] = counts.get(key, 0) + 1
        if event.level in ERROR_LEVELS:
            group = (event.service, event.message)
            error_counts[group] = error_counts.get(group, 0) + 1
            first_seen[group] = min(first_seen.get(group, event.timestamp), event.timestamp)
            last_seen[group] = max(last_seen.get(group, event.timestamp), event.timestamp)

    buckets = tuple(
        MinuteBucket(minute, service, level, count)
        for (minute, service, level), count in sorted(
            counts.items(), key=lambda item: (item[0][0], item[0][1], _LEVEL_RANK[item[0][2]])
        )
    )
    summaries = sorted(
        (
            ErrorSummary(service, message, count, first_seen[(service, message)], last_seen[(service, message)])
            for (service, message), count in error_counts.items()
        ),
        key=lambda item: (-item.count, item.service, item.message),
    )
    return LogRollup(total_events=total, buckets=buckets, top_errors=tuple(summaries[:limit]))


def rollup_jsonl(text: str, *, top_n: int = DEFAULT_TOP_N) -> LogRollup:
    """Parse a JSONL document and aggregate it in one step."""
    _validate_top_n(top_n)
    return rollup_events(parse_jsonl(text), top_n=top_n)
