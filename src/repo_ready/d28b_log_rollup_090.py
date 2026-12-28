"""Aggregate structured JSONL log events (variant d28b-090).

Each non-blank input line must be a JSON object with these members:

- ``timestamp``: ISO 8601 string that includes a timezone (``Z`` or an offset);
- ``level``: one of ``DEBUG``, ``INFO``, ``WARNING``, ``ERROR``, ``CRITICAL``
  (case-insensitive);
- ``service``: non-empty string;
- ``message``: optional string, defaults to ``""``.

``rollup_jsonl`` parses the lines and ``rollup_events`` aggregates already
parsed events into:

- per ``(minute, level, service)`` counts, where ``minute`` is the UTC timestamp
  truncated to the minute;
- the top error summaries, i.e. the most frequent ``(service, message)`` pairs
  among ``ERROR`` and ``CRITICAL`` events.

Output is sorted deterministically.  Malformed input raises ``LogRollupError``
(a ``ValueError``) naming the offending line number or argument; wrong Python
types raise ``TypeError``.  Only the standard library is used.
"""

from __future__ import annotations

import json
from collections import Counter
from collections.abc import Iterable
from dataclasses import dataclass, field
from datetime import datetime, timezone

LEVELS: tuple[str, ...] = ("DEBUG", "INFO", "WARNING", "ERROR", "CRITICAL")
ERROR_LEVELS: frozenset[str] = frozenset({"ERROR", "CRITICAL"})
DEFAULT_TOP_N = 5


class LogRollupError(ValueError):
    """Raised when a log line or argument is malformed or out of range."""


def _require_str(value: object, name: str) -> str:
    if not isinstance(value, str):
        raise TypeError(f"{name} must be a str, not {type(value).__name__}")
    return value


def _normalize_level(value: object, name: str) -> str:
    level = _require_str(value, name).strip().upper()
    if level not in LEVELS:
        raise LogRollupError(f"{name} must be one of {', '.join(LEVELS)}")
    return level


def _parse_timestamp(value: object, name: str) -> datetime:
    text = _require_str(value, name).strip()
    if not text:
        raise LogRollupError(f"{name} must not be empty")
    try:
        parsed = datetime.fromisoformat(text)
    except ValueError as exc:
        raise LogRollupError(f"{name} is not an ISO 8601 timestamp") from exc
    return _to_utc(parsed, name)


def _to_utc(value: datetime, name: str) -> datetime:
    if value.tzinfo is None or value.utcoffset() is None:
        raise LogRollupError(f"{name} must include a timezone")
    try:
        return value.astimezone(timezone.utc)
    except (OverflowError, ValueError) as exc:
        raise LogRollupError(f"{name} is outside the supported range") from exc


@dataclass(frozen=True)
class LogEvent:
    """One validated structured log event."""

    timestamp: datetime
    level: str
    service: str
    message: str = ""

    def __post_init__(self) -> None:
        if not isinstance(self.timestamp, datetime):
            raise TypeError(
                f"timestamp must be a datetime, not {type(self.timestamp).__name__}"
            )
        object.__setattr__(self, "timestamp", _to_utc(self.timestamp, "timestamp"))
        object.__setattr__(self, "level", _normalize_level(self.level, "level"))
        service = _require_str(self.service, "service")
        if not service.strip():
            raise LogRollupError("service must not be empty")
        object.__setattr__(self, "service", service)
        object.__setattr__(self, "message", _require_str(self.message, "message"))


@dataclass(frozen=True)
class RollupEntry:
    """Event count for one UTC minute, level, and service."""

    minute: datetime
    level: str
    service: str
    count: int


@dataclass(frozen=True)
class ErrorSummary:
    """Frequency of one error message from one service."""

    service: str
    message: str
    count: int


@dataclass(frozen=True)
class LogRollup:
    """Aggregated view of a batch of log events."""

    total_events: int = 0
    entries: tuple[RollupEntry, ...] = field(default_factory=tuple)
    top_errors: tuple[ErrorSummary, ...] = field(default_factory=tuple)


def parse_event_line(line: object, line_number: int = 1) -> LogEvent:
    """Parse one JSONL line into a ``LogEvent``."""
    text = _require_str(line, "line")
    if not isinstance(line_number, int) or isinstance(line_number, bool):
        raise TypeError("line_number must be an int")
    try:
        record = json.loads(text)
    except (json.JSONDecodeError, RecursionError) as exc:
        raise LogRollupError(f"line {line_number}: invalid JSON") from exc
    if not isinstance(record, dict):
        raise LogRollupError(f"line {line_number}: expected a JSON object")
    for key in ("timestamp", "level", "service"):
        if key not in record:
            raise LogRollupError(f"line {line_number}: missing field {key!r}")
    message = record.get("message", "")
    try:
        return LogEvent(
            timestamp=_parse_timestamp(record["timestamp"], "timestamp"),
            level=record["level"],
            service=record["service"],
            message=message,
        )
    except LogRollupError as exc:
        raise LogRollupError(f"line {line_number}: {exc}") from exc
    except TypeError as exc:
        raise TypeError(f"line {line_number}: {exc}") from exc


def parse_jsonl(lines: str | Iterable[str]) -> list[LogEvent]:
    """Parse JSONL text (or an iterable of lines); blank lines are skipped."""
    if isinstance(lines, str):
        lines = lines.splitlines()
    elif isinstance(lines, (bytes, bytearray)):
        raise TypeError("lines must be str or an iterable of str, not bytes")
    events: list[LogEvent] = []
    for number, line in enumerate(lines, start=1):
        text = _require_str(line, "line")
        if not text.strip():
            continue
        events.append(parse_event_line(text, number))
    return events


def rollup_events(
    events: Iterable[LogEvent], *, top_n: int = DEFAULT_TOP_N
) -> LogRollup:
    """Aggregate events by minute/level/service and summarize top errors."""
    if isinstance(events, (str, bytes, bytearray)):
        raise TypeError("events must be an iterable of LogEvent, not text")
    if isinstance(top_n, bool) or not isinstance(top_n, int):
        raise TypeError(f"top_n must be an int, not {type(top_n).__name__}")
    if top_n < 0:
        raise LogRollupError("top_n must be >= 0")

    counts: Counter[tuple[datetime, str, str]] = Counter()
    errors: Counter[tuple[str, str]] = Counter()
    total = 0
    for event in events:
        if not isinstance(event, LogEvent):
            raise TypeError(
                f"events must contain LogEvent, not {type(event).__name__}"
            )
        total += 1
        minute = event.timestamp.replace(second=0, microsecond=0)
        counts[(minute, event.level, event.service)] += 1
        if event.level in ERROR_LEVELS:
            errors[(event.service, event.message)] += 1

    entries = tuple(
        RollupEntry(minute=minute, level=level, service=service, count=count)
        for (minute, level, service), count in sorted(
            counts.items(),
            key=lambda item: (item[0][0], LEVELS.index(item[0][1]), item[0][2]),
        )
    )
    ranked = sorted(errors.items(), key=lambda item: (-item[1], item[0][0], item[0][1]))
    top_errors = tuple(
        ErrorSummary(service=service, message=message, count=count)
        for (service, message), count in ranked[:top_n]
    )
    return LogRollup(total_events=total, entries=entries, top_errors=top_errors)


def rollup_jsonl(
    lines: str | Iterable[str], *, top_n: int = DEFAULT_TOP_N
) -> LogRollup:
    """Parse JSONL input and aggregate it in one step."""
    return rollup_events(parse_jsonl(lines), top_n=top_n)


__all__ = [
    "DEFAULT_TOP_N",
    "ERROR_LEVELS",
    "LEVELS",
    "ErrorSummary",
    "LogEvent",
    "LogRollup",
    "LogRollupError",
    "RollupEntry",
    "parse_event_line",
    "parse_jsonl",
    "rollup_events",
    "rollup_jsonl",
]
