"""Plan which timestamped build artifacts to keep under GFS retention.

``plan_retention`` takes a sequence of artifact mappings::

    {"name": "build-42", "created_at": datetime(..., tzinfo=timezone.utc),
     "size_bytes": 1024, "pinned": False}

``created_at`` must be a timezone-aware ``datetime``; it is converted to UTC
before bucketing.  ``pinned`` is optional and defaults to ``False``.

Retention keeps, in addition to every pinned artifact:

- the newest artifact of each of the ``hourly`` most recent UTC hours;
- the newest artifact of each of the ``daily`` most recent UTC days;
- the newest artifact of each of the ``weekly`` most recent ISO weeks
  (Monday to Sunday, UTC);
- the newest artifact of each of the ``monthly`` most recent UTC months;
- the ``latest`` newest artifacts, a safety floor that applies even when all
  counts are zero.

Everything else is marked for pruning.  The result holds ``keep`` and
``prune`` (artifact names, newest first), ``kept_bytes`` and
``reclaimed_bytes`` (the total size of the pruned artifacts).
"""

from __future__ import annotations

from collections.abc import Hashable, Mapping, Sequence
from dataclasses import dataclass
from datetime import datetime, timezone
from typing import Any

__all__ = ["plan_retention"]


@dataclass(frozen=True)
class _Artifact:
    name: str
    when: datetime
    size: int
    pinned: bool


def plan_retention(
    artifacts: Any,
    *,
    hourly: int = 0,
    daily: int = 0,
    weekly: int = 0,
    monthly: int = 0,
    latest: int = 1,
) -> dict[str, Any]:
    """Classify artifacts into ``keep`` and ``prune`` lists under GFS retention.

    Raises ``TypeError`` or ``ValueError`` for malformed input: a non-sequence
    ``artifacts``, a missing or malformed field, a naive timestamp, a negative
    or non-integer count or size, a blank or duplicate name, or a non-boolean
    ``pinned`` flag.
    """
    for label, value in (
        ("hourly", hourly),
        ("daily", daily),
        ("weekly", weekly),
        ("monthly", monthly),
        ("latest", latest),
    ):
        _count(label, value)

    records = [_record(item) for item in _sequence(artifacts)]
    names = [record.name for record in records]
    duplicates = sorted({name for name in names if names.count(name) > 1})
    if duplicates:
        raise ValueError(f"duplicate artifact names: {', '.join(duplicates)}")

    # Newest first; name breaks ties so the order is deterministic.
    order = sorted(records, key=lambda record: (record.when, record.name), reverse=True)

    keep: set[int] = {index for index, record in enumerate(order) if record.pinned}
    keep.update(range(min(latest, len(order))))
    for bucket_of, count in (
        (_hour_bucket, hourly),
        (_day_bucket, daily),
        (_week_bucket, weekly),
        (_month_bucket, monthly),
    ):
        keep.update(_newest_per_bucket(order, bucket_of, count))

    keep_records = [record for index, record in enumerate(order) if index in keep]
    prune_records = [record for index, record in enumerate(order) if index not in keep]
    return {
        "keep": [record.name for record in keep_records],
        "prune": [record.name for record in prune_records],
        "kept_bytes": sum(record.size for record in keep_records),
        "reclaimed_bytes": sum(record.size for record in prune_records),
    }


def _newest_per_bucket(order: Sequence[_Artifact], bucket_of: Any, count: int) -> list[int]:
    """Indexes of the newest artifact in each of the ``count`` newest buckets."""
    if count == 0:
        return []
    newest_index: dict[Hashable, int] = {}
    for index, record in enumerate(order):
        newest_index.setdefault(bucket_of(record.when), index)
    # ``order`` is newest first, so ascending indexes walk buckets newest first.
    return sorted(newest_index.values())[:count]


def _hour_bucket(when: datetime) -> tuple[int, int, int, int]:
    return (when.year, when.month, when.day, when.hour)


def _day_bucket(when: datetime) -> tuple[int, int, int]:
    return (when.year, when.month, when.day)


def _week_bucket(when: datetime) -> tuple[int, int]:
    iso_year, iso_week, _ = when.isocalendar()
    return (iso_year, iso_week)


def _month_bucket(when: datetime) -> tuple[int, int]:
    return (when.year, when.month)


def _sequence(artifacts: Any) -> Sequence[Any]:
    if isinstance(artifacts, (str, bytes, Mapping)) or not isinstance(artifacts, Sequence):
        raise TypeError("artifacts must be a sequence of artifact mappings")
    return artifacts


def _count(label: str, value: Any) -> None:
    if isinstance(value, bool) or not isinstance(value, int):
        raise TypeError(f"{label} must be an integer")
    if value < 0:
        raise ValueError(f"{label} must be >= 0")


def _record(item: Any) -> _Artifact:
    if not isinstance(item, Mapping):
        raise TypeError("each artifact must be a mapping")
    for key in ("name", "created_at", "size_bytes"):
        if key not in item:
            raise ValueError(f"artifact is missing '{key}'")

    name = item["name"]
    if not isinstance(name, str) or not name.strip():
        raise ValueError("artifact name must be a non-empty string")

    when = item["created_at"]
    if not isinstance(when, datetime) or when.tzinfo is None or when.utcoffset() is None:
        raise ValueError(f"artifact {name!r} needs a timezone-aware created_at datetime")
    when = when.astimezone(timezone.utc)

    size = item["size_bytes"]
    if isinstance(size, bool) or not isinstance(size, int):
        raise TypeError(f"artifact {name!r} size_bytes must be an integer")
    if size < 0:
        raise ValueError(f"artifact {name!r} size_bytes must be >= 0")

    pinned = item.get("pinned", False)
    if not isinstance(pinned, bool):
        raise TypeError(f"artifact {name!r} pinned must be a boolean")

    return _Artifact(name=name, when=when, size=size, pinned=pinned)
