"""Plan which timestamped build artifacts to keep under GFS retention.

``plan_retention`` takes a sequence of artifact mappings::

    {"name": "build-42", "created_at": datetime(..., tzinfo=timezone.utc),
     "size_bytes": 1024, "pinned": False}

``pinned`` is optional and defaults to ``False``.  ``created_at`` must be a
timezone-aware ``datetime``; all bucketing is done in UTC.

Retention is grandfather-father-son style.  Artifacts are ordered newest
first and, for each granularity (hourly, daily, weekly, monthly) with a
non-zero count, the newest artifact of each of the most recent ``count``
distinct UTC buckets is kept.  ISO weeks start on Monday.

Independently of the counts, the following are always kept:

- every pinned artifact;
- the ``min_latest`` newest artifacts (a safety floor, default 1), even when
  every retention count is zero.

Everything else is marked for pruning.  The result lists ``keep`` and
``prune`` names newest first, ``protected`` names (pinned or floor-kept
artifacts, newest first) and ``reclaimed_bytes``, the total size of the
artifacts marked for pruning.
"""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from datetime import datetime, timezone
from typing import Any

__all__ = ["DEFAULT_MIN_LATEST", "plan_retention"]

DEFAULT_MIN_LATEST = 1
GRANULARITIES = ("hourly", "daily", "weekly", "monthly")


@dataclass(frozen=True)
class _Artifact:
    name: str
    created: datetime
    size: int
    pinned: bool


def plan_retention(
    artifacts: Any,
    *,
    hourly: int = 0,
    daily: int = 0,
    weekly: int = 0,
    monthly: int = 0,
    min_latest: int = DEFAULT_MIN_LATEST,
) -> dict[str, Any]:
    """Classify artifacts into keep and prune sets.

    Returns a dict with ``keep`` and ``prune`` (artifact names, newest first),
    ``protected`` (names kept by pin or by the latest-N floor, newest first)
    and ``reclaimed_bytes`` (sum of sizes of artifacts marked for pruning).

    Raises ``TypeError`` for malformed containers or field types, and
    ``ValueError`` for empty or duplicate names, naive timestamps, negative
    sizes, and negative counts.
    """
    counts = {
        "hourly": _count("hourly", hourly),
        "daily": _count("daily", daily),
        "weekly": _count("weekly", weekly),
        "monthly": _count("monthly", monthly),
    }
    floor = _count("min_latest", min_latest)
    records = _records(artifacts)

    protected = {record.name for record in records[:floor]}
    protected.update(record.name for record in records if record.pinned)
    kept = set(protected)
    for granularity in GRANULARITIES:
        kept.update(_gfs_keep(records, granularity, counts[granularity]))

    keep = [record.name for record in records if record.name in kept]
    prune = [record for record in records if record.name not in kept]
    # Invariant check: a protected artifact must never be marked for deletion.
    if any(record.name in protected for record in prune):
        raise RuntimeError("retention invariant violated: protected artifact marked for pruning")
    return {
        "keep": keep,
        "prune": [record.name for record in prune],
        "protected": [record.name for record in records if record.name in protected],
        "reclaimed_bytes": sum(record.size for record in prune),
    }


def _count(label: str, value: Any) -> int:
    if isinstance(value, bool) or not isinstance(value, int):
        raise TypeError(f"{label} must be an int, got {type(value).__name__}")
    if value < 0:
        raise ValueError(f"{label} must be >= 0, got {value}")
    return value


def _records(artifacts: Any) -> list[_Artifact]:
    if isinstance(artifacts, (str, bytes, Mapping)) or not isinstance(artifacts, Sequence):
        raise TypeError("artifacts must be a sequence of mappings")
    records = [_record(item, index) for index, item in enumerate(artifacts)]
    names = [record.name for record in records]
    duplicates = sorted({name for name in names if names.count(name) > 1})
    if duplicates:
        raise ValueError(f"duplicate artifact names: {', '.join(duplicates)}")
    # Newest first; ties broken by name ascending (stable sort on reverse).
    records.sort(key=lambda record: record.name)
    records.sort(key=lambda record: record.created, reverse=True)
    return records


def _record(item: Any, index: int) -> _Artifact:
    if not isinstance(item, Mapping):
        raise TypeError(f"artifact {index} must be a mapping")
    for key in ("name", "created_at", "size_bytes"):
        if key not in item:
            raise ValueError(f"artifact {index} is missing '{key}'")

    name = item["name"]
    if not isinstance(name, str) or not name.strip():
        raise ValueError(f"artifact {index} needs a non-empty string name")
    name = name.strip()

    created = item["created_at"]
    if not isinstance(created, datetime):
        raise TypeError(f"artifact {name!r} created_at must be a datetime")
    if created.tzinfo is None or created.utcoffset() is None:
        raise ValueError(f"artifact {name!r} created_at must be timezone-aware")

    size = item["size_bytes"]
    if isinstance(size, bool) or not isinstance(size, int):
        raise TypeError(f"artifact {name!r} size_bytes must be an int")
    if size < 0:
        raise ValueError(f"artifact {name!r} size_bytes must be >= 0")

    pinned = item.get("pinned", False)
    if not isinstance(pinned, bool):
        raise TypeError(f"artifact {name!r} pinned must be a bool")

    return _Artifact(
        name=name,
        created=created.astimezone(timezone.utc),
        size=size,
        pinned=pinned,
    )


def _bucket(created: datetime, granularity: str) -> tuple[int, ...]:
    if granularity == "hourly":
        return (created.year, created.month, created.day, created.hour)
    if granularity == "daily":
        return (created.year, created.month, created.day)
    if granularity == "weekly":
        iso = created.isocalendar()
        return (iso[0], iso[1])
    return (created.year, created.month)


def _gfs_keep(records: list[_Artifact], granularity: str, count: int) -> list[str]:
    """Names of the newest artifact in each of the ``count`` newest buckets."""
    if count == 0:
        return []
    seen: set[tuple[int, ...]] = set()
    chosen: list[str] = []
    for record in records:
        bucket = _bucket(record.created, granularity)
        if bucket in seen:
            continue
        if len(seen) >= count:
            break
        seen.add(bucket)
        chosen.append(record.name)
    return chosen
