"""Roll up structured JSONL log events (variant d28b-080).

Each input line is a JSON object with these keys (extra keys are ignored):

- ``timestamp``: ISO 8601 string with an explicit UTC offset (``Z`` allowed);
- ``level``: one of ``DEBUG``, ``INFO``, ``WARNING``, ``ERROR``, ``CRITICAL``
  (case-insensitive);
- ``service``: non-empty service name;
- ``message``: log message text.

``rollup`` counts events by level, by service and by (minute, service, level)
bucket, and summarises the most frequent ``ERROR``/``CRITICAL`` messages.
Every output is ordered deterministically so that identical input always
produces an identical result, regardless of input order.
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
MINUTE_FORMAT = "%Y-%m-%dT%H:%MZ"

_LEVEL_RANK = {level: rank for rank, level in enumerate(LEVELS)}


class LogRollupError(ValueError):
    """Raised when log input or rollup options are invalid."""


@dataclass(frozen=True)
class LogEvent:
    """A single validated log event; ``timestamp`` is normalised to UTC."""

    timestamp: datetime
    level: str
    service: str
    message: str

    def __post_init__(self) -> None:
        if not isinstance(self.timestamp, datetime) or self.timestamp.utcoffset() is None:
            raise LogRollupError("timestamp must be a timezone-aware datetime")
        if self.level not in _LEVEL_RANK:
            raise LogRollupError(f"level must be one of {', '.join(LEVELS)}, got {self.level!r}")
        if not isinstance(self.service, str) or not self.service.strip():
            raise LogRollupError("service must be a non-empty string")
        if not isinstance(self.message, str):
            raise LogRollupError("message must be a string")
        object.__setattr__(self, "timestamp", self.timestamp.astimezone(timezone.utc))

    @property
    def minute(self) -> str:
        """The UTC minute bucket this event falls in, e.g. ``2024-05-01T12:03Z``."""
        return self.timestamp.strftime(MINUTE_FORMAT)


@dataclass(frozen=True)
class BucketCount:
    """Number of events for one (minute, service, level) bucket."""

    minute: str
    service: str
    level: str
    count: int


@dataclass(frozen=True)
class ErrorSummary:
    """Occurrences of one error message from one service."""

    service: str
    message: str
    count: int
    first_seen: datetime
    last_seen: datetime


@dataclass(frozen=True)
class LogRollup:
    """Aggregated view of a set of log events."""

    total: int
    by_level: tuple[tuple[str, int], ...]
    by_service: tuple[tuple[str, int], ...]
    buckets: tuple[BucketCount, ...]
    top_errors: tuple[ErrorSummary, ...]


def _require_str(record: Mapping[str, object], key: str, where: str) -> str:
    if key not in record:
        raise LogRollupError(f"{where}missing required key {key!r}")
    value = record[key]
    if not isinstance(value, str):
        raise LogRollupError(f"{where}{key!r} must be a string")
    return value


def parse_event(record: Mapping[str, object], *, where: str = "") -> LogEvent:
    """Validate one decoded JSON object and return it as a ``LogEvent``.

    ``where`` is an optional prefix (such as ``"line 3: "``) for error messages.
    """
    if not isinstance(record, Mapping):
        raise LogRollupError(f"{where}event must be a JSON object")
    raw_timestamp = _require_str(record, "timestamp", where)
    level = _require_str(record, "level", where).strip().upper()
    service = _require_str(record, "service", where).strip()
    message = _require_str(record, "message", where)
    try:
        timestamp = datetime.fromisoformat(raw_timestamp)
    except ValueError:
        raise LogRollupError(f"{where}invalid timestamp {raw_timestamp!r}") from None
    if timestamp.utcoffset() is None:
        raise LogRollupError(f"{where}timestamp {raw_timestamp!r} has no UTC offset")
    try:
        return LogEvent(timestamp=timestamp, level=level, service=service, message=message)
    except LogRollupError as exc:
        raise LogRollupError(f"{where}{exc}") from None


def parse_jsonl(text: str) -> tuple[LogEvent, ...]:
    """Parse JSONL text into events; blank lines are skipped."""
    if not isinstance(text, str):
        raise TypeError("text must be a string")
    events = []
    for number, line in enumerate(text.splitlines(), start=1):
        if not line.strip():
            continue
        where = f"line {number}: "
        try:
            record = json.loads(line)
        except json.JSONDecodeError as exc:
            raise LogRollupError(f"{where}invalid JSON ({exc.msg})") from None
        if not isinstance(record, dict):
            raise LogRollupError(f"{where}event must be a JSON object")
        events.append(parse_event(record, where=where))
    return tuple(events)


def rollup(events: Iterable[LogEvent], *, top_n: int = DEFAULT_TOP_N) -> LogRollup:
    """Aggregate ``events`` and keep the ``top_n`` most frequent errors.

    Ordering: levels by severity, services alphabetically, buckets by minute
    then service then severity, and errors by descending count, then service,
    then message.
    """
    if isinstance(top_n, bool) or not isinstance(top_n, int) or top_n < 0:
        raise LogRollupError("top_n must be a non-negative integer")
    level_counts: Counter[str] = Counter()
    service_counts: Counter[str] = Counter()
    bucket_counts: Counter[tuple[str, str, str]] = Counter()
    errors: dict[tuple[str, str], list[datetime]] = {}
    for event in events:
        if not isinstance(event, LogEvent):
            raise LogRollupError(f"expected LogEvent, got {type(event).__name__}")
        level_counts[event.level] += 1
        service_counts[event.service] += 1
        bucket_counts[(event.minute, event.service, event.level)] += 1
        if event.level in ERROR_LEVELS:
            errors.setdefault((event.service, event.message), []).append(event.timestamp)

    buckets = tuple(
        BucketCount(minute=minute, service=service, level=level, count=count)
        for (minute, service, level), count in sorted(
            bucket_counts.items(), key=lambda item: (item[0][0], item[0][1], _LEVEL_RANK[item[0][2]])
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
        total=sum(level_counts.values()),
        by_level=tuple((level, level_counts[level]) for level in LEVELS if level_counts[level]),
        by_service=tuple(sorted(service_counts.items())),
        buckets=buckets,
        top_errors=tuple(summaries[:top_n]),
    )


def rollup_jsonl(text: str, *, top_n: int = DEFAULT_TOP_N) -> LogRollup:
    """Parse JSONL ``text`` and roll it up; see ``parse_jsonl`` and ``rollup``."""
    return rollup(parse_jsonl(text), top_n=top_n)
