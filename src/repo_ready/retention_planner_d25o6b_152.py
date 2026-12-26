"""Plan which timestamped build artifacts to keep under GFS retention rules.

``plan_retention`` takes an iterable of artifact mappings shaped like::

    {"name": "build-42", "created_at": datetime(..., tzinfo=timezone.utc),
     "size_bytes": 1048576, "pinned": False}

``pinned`` is optional and defaults to ``False``.  Timestamps must be
timezone-aware; they are converted to UTC before bucketing.

Retention is grandfather-father-son style.  For each of the ``hourly``,
``daily``, ``weekly`` and ``monthly`` counts, the newest artifact of each of the
most recent N distinct UTC buckets is kept (hours by date and hour, days by
date, weeks by ISO year and week, months by year and month).  Independently of
those counts:

- the ``min_latest`` newest artifacts are always kept (safety floor);
- every pinned artifact is always kept.

The result holds ``keep`` and ``prune`` name lists (newest first),
``reclaimed_bytes`` (total size of pruned artifacts) and ``kept_bytes``.
Invalid input raises ``TypeError`` or ``ValueError``.
"""

from __future__ import annotations

from collections.abc import Hashable, Iterable, Mapping
from datetime import datetime, timezone
from typing import Any

__all__ = ["plan_retention"]

_DEFAULT_MIN_LATEST = 1


def plan_retention(
    artifacts: Iterable[Mapping[str, Any]],
    *,
    hourly: int = 0,
    daily: int = 0,
    weekly: int = 0,
    monthly: int = 0,
    min_latest: int = _DEFAULT_MIN_LATEST,
) -> dict[str, Any]:
    """Split ``artifacts`` into ``keep`` and ``prune`` sets.

    Raises ``TypeError`` when ``artifacts`` is not an iterable of mappings or a
    ``pinned`` value is not a boolean, and ``ValueError`` for empty or duplicate
    names, naive timestamps, negative or non-integer sizes and counts.
    """
    if isinstance(artifacts, (str, bytes, Mapping)) or not isinstance(artifacts, Iterable):
        raise TypeError("artifacts must be an iterable of artifact mappings")
    counts = {
        "hourly": _count("hourly", hourly),
        "daily": _count("daily", daily),
        "weekly": _count("weekly", weekly),
        "monthly": _count("monthly", monthly),
    }
    floor = _count("min_latest", min_latest)

    records = [_artifact(item) for item in artifacts]
    names = [record["name"] for record in records]
    if len(set(names)) != len(names):
        raise ValueError("artifact names must be unique")
    records.sort(key=lambda record: (record["created_at"], record["name"]), reverse=True)

    keep: set[str] = {record["name"] for record in records[:floor]}
    keep.update(record["name"] for record in records if record["pinned"])
    for period, limit in counts.items():
        keep.update(_bucket_keepers(records, _BUCKET_KEYS[period], limit))

    kept = [record for record in records if record["name"] in keep]
    pruned = [record for record in records if record["name"] not in keep]
    return {
        "keep": [record["name"] for record in kept],
        "prune": [record["name"] for record in pruned],
        "kept_bytes": sum(record["size_bytes"] for record in kept),
        "reclaimed_bytes": sum(record["size_bytes"] for record in pruned),
    }


def _count(name: str, value: Any) -> int:
    if isinstance(value, bool) or not isinstance(value, int) or value < 0:
        raise ValueError(f"{name} must be a non-negative integer")
    return value


def _artifact(item: Any) -> dict[str, Any]:
    if not isinstance(item, Mapping):
        raise TypeError("each artifact must be a mapping")
    name = item.get("name")
    if not isinstance(name, str) or not name.strip():
        raise ValueError("artifact name must be a non-empty string")
    name = name.strip()
    created = item.get("created_at")
    if not isinstance(created, datetime) or created.utcoffset() is None:
        raise ValueError(f"{name}: created_at must be a timezone-aware datetime")
    size = item.get("size_bytes")
    if isinstance(size, bool) or not isinstance(size, int) or size < 0:
        raise ValueError(f"{name}: size_bytes must be a non-negative integer")
    pinned = item.get("pinned", False)
    if not isinstance(pinned, bool):
        raise TypeError(f"{name}: pinned must be a boolean")
    return {
        "name": name,
        "created_at": created.astimezone(timezone.utc),
        "size_bytes": size,
        "pinned": pinned,
    }


def _hour_key(moment: datetime) -> Hashable:
    return (moment.year, moment.month, moment.day, moment.hour)


def _day_key(moment: datetime) -> Hashable:
    return (moment.year, moment.month, moment.day)


def _week_key(moment: datetime) -> Hashable:
    iso_year, iso_week, _ = moment.isocalendar()
    return (iso_year, iso_week)


def _month_key(moment: datetime) -> Hashable:
    return (moment.year, moment.month)


_BUCKET_KEYS = {
    "hourly": _hour_key,
    "daily": _day_key,
    "weekly": _week_key,
    "monthly": _month_key,
}


def _bucket_keepers(records: list[dict[str, Any]], key: Any, limit: int) -> list[str]:
    """Return the newest artifact name of each of the ``limit`` newest buckets.

    ``records`` must be sorted newest first.
    """
    seen: set[Hashable] = set()
    chosen: list[str] = []
    for record in records:
        bucket = key(record["created_at"])
        if bucket in seen:
            continue
        if len(seen) == limit:
            break
        seen.add(bucket)
        chosen.append(record["name"])
    return chosen
