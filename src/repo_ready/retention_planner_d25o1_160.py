"""Plan which timestamped build artifacts to keep under a GFS retention policy.

``plan_retention`` classifies artifacts into ``keep`` and ``prune`` sets using
Grandfather-Father-Son style buckets (hourly, daily, weekly, monthly).  Each
artifact is a mapping::

    {
        "name": "build-2024-05-01T10-00Z.tar.gz",
        "created_at": datetime(2024, 5, 1, 10, tzinfo=timezone.utc),
        "size_bytes": 1048576,
        "pinned": False,          # optional, defaults to False
    }

Rules, applied together:

- ``pinned`` artifacts are always kept.
- The ``min_latest`` newest artifacts are always kept (safety floor), even
  when every retention count is zero.
- For each granularity with count ``N``, the newest artifact of each of the
  ``N`` most recent UTC buckets that contain artifacts is kept.  Buckets are
  UTC hours, UTC calendar days, ISO weeks (Monday start) and UTC calendar
  months.

Timestamps must be timezone-aware; they are normalised to UTC.  Naive
datetimes are rejected rather than guessed at.
"""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from datetime import datetime, timezone
from typing import Any

__all__ = ["DEFAULT_MIN_LATEST", "plan_retention"]

DEFAULT_MIN_LATEST = 1
_GRANULARITIES = ("hourly", "daily", "weekly", "monthly")


def _count(value: Any, label: str) -> int:
    if isinstance(value, bool) or not isinstance(value, int):
        raise TypeError(f"{label} must be an int, got {type(value).__name__}")
    if value < 0:
        raise ValueError(f"{label} must be >= 0, got {value}")
    return value


def _bucket(moment: datetime, granularity: str) -> tuple[int, ...]:
    """Return the UTC bucket key of ``moment`` for ``granularity``."""
    if granularity == "hourly":
        return (moment.year, moment.month, moment.day, moment.hour)
    if granularity == "daily":
        return (moment.year, moment.month, moment.day)
    if granularity == "weekly":
        iso_year, iso_week, _ = moment.isocalendar()
        return (iso_year, iso_week)
    return (moment.year, moment.month)


def _normalise(index: int, artifact: Any, seen: set[str]) -> dict[str, Any]:
    """Validate one artifact mapping and return a normalised copy."""
    label = f"artifacts[{index}]"
    if not isinstance(artifact, Mapping):
        raise TypeError(f"{label} must be a mapping, got {type(artifact).__name__}")
    name = artifact.get("name")
    if not isinstance(name, str) or not name.strip():
        raise ValueError(f"{label} needs a non-empty string 'name'")
    if name in seen:
        raise ValueError(f"duplicate artifact name {name!r}")
    seen.add(name)

    created = artifact.get("created_at")
    if not isinstance(created, datetime):
        raise TypeError(f"{label} 'created_at' must be a datetime")
    if created.tzinfo is None or created.utcoffset() is None:
        raise ValueError(f"{label} 'created_at' must be timezone-aware")

    size = artifact.get("size_bytes")
    if isinstance(size, bool) or not isinstance(size, int):
        raise TypeError(f"{label} 'size_bytes' must be an int")
    if size < 0:
        raise ValueError(f"{label} 'size_bytes' must be >= 0, got {size}")

    pinned = artifact.get("pinned", False)
    if not isinstance(pinned, bool):
        raise TypeError(f"{label} 'pinned' must be a bool")

    return {
        "name": name,
        "created_at": created.astimezone(timezone.utc),
        "size_bytes": size,
        "pinned": pinned,
    }


def plan_retention(
    artifacts: Sequence[Any],
    *,
    hourly: int = 0,
    daily: int = 0,
    weekly: int = 0,
    monthly: int = 0,
    min_latest: int = DEFAULT_MIN_LATEST,
) -> dict[str, Any]:
    """Classify artifacts into ``keep`` and ``prune`` under GFS retention.

    ``hourly``, ``daily``, ``weekly`` and ``monthly`` are the number of most
    recent UTC buckets of each granularity to keep (newest artifact per
    bucket).  ``min_latest`` is the number of newest artifacts always kept.
    Pinned artifacts are always kept.

    Returns a dict with:

    - ``keep`` / ``prune``: artifact names, newest first;
    - ``protected``: names kept only because they are pinned or within the
      ``min_latest`` floor (a subset of ``keep``);
    - ``reclaimed_bytes``: total size of the pruned artifacts;
    - ``kept_bytes``: total size of the kept artifacts.

    Raises ``TypeError`` for non-sequence input, non-mapping artifacts,
    wrong field types or non-int counts; ``ValueError`` for empty or
    duplicate names, naive timestamps, negative sizes or negative counts.
    """
    if isinstance(artifacts, (str, bytes, Mapping)) or not isinstance(artifacts, Sequence):
        raise TypeError("artifacts must be a sequence of mappings")
    counts = {
        "hourly": _count(hourly, "hourly"),
        "daily": _count(daily, "daily"),
        "weekly": _count(weekly, "weekly"),
        "monthly": _count(monthly, "monthly"),
    }
    floor = _count(min_latest, "min_latest")

    seen: set[str] = set()
    items = [_normalise(i, artifact, seen) for i, artifact in enumerate(artifacts)]
    # Newest first; name breaks exact timestamp ties deterministically.
    items.sort(key=lambda item: (item["created_at"], item["name"]), reverse=True)

    kept: set[str] = set()
    protected: set[str] = set()
    for item in items[:floor]:
        kept.add(item["name"])
        protected.add(item["name"])
    for item in items:
        if item["pinned"]:
            kept.add(item["name"])
            protected.add(item["name"])

    for granularity in _GRANULARITIES:
        limit = counts[granularity]
        if limit == 0:
            continue
        newest_per_bucket: dict[tuple[int, ...], str] = {}
        for item in items:  # newest first, so first hit is the bucket's newest
            key = _bucket(item["created_at"], granularity)
            newest_per_bucket.setdefault(key, item["name"])
        chosen = sorted(newest_per_bucket, reverse=True)[:limit]
        for key in chosen:
            kept.add(newest_per_bucket[key])

    keep = [item["name"] for item in items if item["name"] in kept]
    prune = [item["name"] for item in items if item["name"] not in kept]
    sizes = {item["name"]: item["size_bytes"] for item in items}
    return {
        "keep": keep,
        "prune": prune,
        "protected": [item["name"] for item in items if item["name"] in protected],
        "reclaimed_bytes": sum(sizes[name] for name in prune),
        "kept_bytes": sum(sizes[name] for name in keep),
    }
