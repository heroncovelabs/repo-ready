"""Roll up structured JSONL log events by level, service and minute bucket.

Each non-blank input line must be a JSON object with these fields::

    {"timestamp": "2024-05-01T12:00:30Z", "level": "error",
     "service": "api", "message": "db timeout"}

``timestamp`` is an ISO 8601 string with an explicit UTC offset, ``level`` is
one of :data:`LEVELS` (case-insensitive), ``service`` is a non-blank string and
``message`` is a string.  Extra fields are ignored.

Validation is strict: the first malformed line raises :class:`LogRollupError`
naming the line number and field, without echoing the offending value.  All
output ordering is deterministic and independent of input order.
"""

from __future__ import annotations

import json
from collections import Counter
from collections.abc import Iterable, Mapping
from dataclasses import dataclass
from datetime import datetime, timezone
from typing import Any

LEVELS = ("DEBUG", "INFO", "WARNING", "ERROR", "CRITICAL")
ERROR_LEVELS = frozenset({"ERROR", "CRITICAL"})
DEFAULT_TOP_N = 5
_MINUTE_FORMAT = "%Y-%m-%dT%H:%MZ"


class LogRollupError(ValueError):
    """Raised when log input or rollup options are invalid."""


@dataclass(frozen=True)
class LogEvent:
    """One validated log event; ``timestamp`` is timezone-aware UTC."""

    timestamp: datetime
    level: str
    service: str
    message: str

    @property
    def minute(self) -> str:
        """The UTC minute bucket, e.g. ``2024-05-01T12:00Z``."""
        return self.timestamp.strftime(_MINUTE_FORMAT)


@dataclass(frozen=True)
class BucketCount:
    """Number of events sharing a minute bucket, service and level."""

    minute: str
    service: str
    level: str
    count: int


@dataclass(frozen=True)
class ErrorSummary:
    """An ``ERROR``/``CRITICAL`` message grouped by service."""

    service: str
    message: str
    count: int
    first_seen: str
    last_seen: str


@dataclass(frozen=True)
class LogRollup:
    """Result of :func:`rollup_events`.

    ``by_level`` lists every level in severity order, ``by_service`` is sorted
    by service name, ``buckets`` is sorted by minute, service and severity, and
    ``top_errors`` is ordered by descending count, then service and message.
    """

    total: int
    by_level: dict[str, int]
    by_service: dict[str, int]
    buckets: tuple[BucketCount, ...]
    top_errors: tuple[ErrorSummary, ...]


def parse_event(record: Any, *, line: int | None = None) -> LogEvent:
    """Validate one decoded JSON ``record`` and return a :class:`LogEvent`."""
    where = f"line {line}: " if line is not None else ""
    if not isinstance(record, Mapping):
        raise LogRollupError(f"{where}event must be a JSON object")

    timestamp = _require_str(record, "timestamp", where)
    try:
        parsed = datetime.fromisoformat(timestamp)
    except ValueError:
        raise LogRollupError(f"{where}'timestamp' is not ISO 8601") from None
    if parsed.tzinfo is None or parsed.utcoffset() is None:
        raise LogRollupError(f"{where}'timestamp' must include a UTC offset")

    level = _require_str(record, "level", where).upper()
    if level not in LEVELS:
        raise LogRollupError(f"{where}'level' must be one of {', '.join(LEVELS)}")

    service = _require_str(record, "service", where).strip()
    if not service:
        raise LogRollupError(f"{where}'service' must not be blank")

    message = _require_str(record, "message", where)
    return LogEvent(parsed.astimezone(timezone.utc), level, service, message)


def parse_jsonl(text: str) -> list[LogEvent]:
    """Parse JSONL ``text`` into events, skipping blank lines."""
    if not isinstance(text, str):
        raise LogRollupError("JSONL input must be a string")
    events = []
    for number, raw in enumerate(text.splitlines(), start=1):
        if not raw.strip():
            continue
        try:
            record = json.loads(raw)
        except json.JSONDecodeError:
            raise LogRollupError(f"line {number}: invalid JSON") from None
        events.append(parse_event(record, line=number))
    return events


def rollup_events(events: Iterable[LogEvent], *, top_n: int = DEFAULT_TOP_N) -> LogRollup:
    """Aggregate ``events`` and keep the ``top_n`` most frequent errors."""
    if isinstance(top_n, bool) or not isinstance(top_n, int) or top_n < 0:
        raise LogRollupError("top_n must be a non-negative integer")
    if isinstance(events, (str, bytes)):
        raise LogRollupError("events must be an iterable of LogEvent")

    levels: Counter[str] = Counter()
    services: Counter[str] = Counter()
    buckets: Counter[tuple[str, str, str]] = Counter()
    errors: dict[tuple[str, str], list[datetime]] = {}
    for event in events:
        if not isinstance(event, LogEvent):
            raise LogRollupError("events must be an iterable of LogEvent")
        levels[event.level] += 1
        services[event.service] += 1
        buckets[(event.minute, event.service, event.level)] += 1
        if event.level in ERROR_LEVELS:
            errors.setdefault((event.service, event.message), []).append(event.timestamp)

    severity = {level: rank for rank, level in enumerate(LEVELS)}
    bucket_counts = tuple(
        BucketCount(minute, service, level, count)
        for (minute, service, level), count in sorted(
            buckets.items(), key=lambda item: (item[0][0], item[0][1], severity[item[0][2]])
        )
    )
    summaries = sorted(
        (
            ErrorSummary(service, message, len(seen), _iso(min(seen)), _iso(max(seen)))
            for (service, message), seen in errors.items()
        ),
        key=lambda summary: (-summary.count, summary.service, summary.message),
    )
    return LogRollup(
        total=sum(levels.values()),
        by_level={level: levels[level] for level in LEVELS},
        by_service=dict(sorted(services.items())),
        buckets=bucket_counts,
        top_errors=tuple(summaries[:top_n]),
    )


def rollup_jsonl(text: str, *, top_n: int = DEFAULT_TOP_N) -> LogRollup:
    """Parse JSONL ``text`` and aggregate it with :func:`rollup_events`."""
    return rollup_events(parse_jsonl(text), top_n=top_n)


def _require_str(record: Mapping[str, Any], field: str, where: str) -> str:
    value = record.get(field)
    if not isinstance(value, str):
        raise LogRollupError(f"{where}'{field}' must be a string")
    return value


def _iso(moment: datetime) -> str:
    return moment.isoformat().replace("+00:00", "Z")
