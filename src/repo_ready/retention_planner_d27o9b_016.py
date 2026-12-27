"""Plan which timestamped build artifacts to keep under GFS retention rules.

``plan_retention`` classifies artifacts into a ``keep`` set and a ``prune`` set.
Each artifact is a mapping::

    {
        "name": "build-42",
        "created_at": datetime(2024, 1, 31, 23, 45, tzinfo=timezone.utc),
        "size_bytes": 2048,
        "pinned": False,  # optional, defaults to False
    }

``created_at`` must be timezone-aware; it is converted to UTC before bucketing.
An artifact is kept when at least one of these holds:

- it is pinned (``pinned`` is true);
- it is one of the ``latest`` newest artifacts (the safety floor);
- it is the newest artifact of one of the ``hourly`` most recent UTC hours,
  ``daily`` most recent UTC days, ``weekly`` most recent ISO weeks (Monday
  start) or ``monthly`` most recent UTC months that contain artifacts.

Everything else is pruned.  The plan reports the kept and pruned names (newest
first), the reason each kept artifact was retained, and the bytes reclaimed by
pruning.
"""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from datetime import datetime, timezone
from typing import Any

__all__ = ["plan_retention"]

_REQUIRED_KEYS = ("name", "created_at", "size_bytes")


def plan_retention(
    artifacts: Any,
    *,
    hourly: int = 0,
    daily: int = 0,
    weekly: int = 0,
    monthly: int = 0,
    latest: int = 1,
) -> dict[str, Any]:
    """Return the keep/prune classification for ``artifacts``.

    ``hourly``, ``daily``, ``weekly``, ``monthly`` and ``latest`` are
    non-negative integers; ``latest`` is the minimum number of newest artifacts
    always kept.  The result holds:

    - ``keep``: names of kept artifacts, newest first;
    - ``prune``: names of artifacts marked for deletion, newest first;
    - ``reasons``: mapping of each kept name to its sorted reason list
      (``"hourly"``, ``"daily"``, ``"weekly"``, ``"monthly"``, ``"latest"``,
      ``"pinned"``);
    - ``kept_bytes``: total size of kept artifacts;
    - ``reclaimed_bytes``: total size of artifacts marked for deletion;
    - ``total_bytes``: total size of all artifacts.

    Raises ``TypeError`` for wrongly typed inputs and ``ValueError`` for
    malformed values (naive timestamps, negative sizes or counts, empty or
    duplicate names, missing keys).
    """
    floors = {
        "hourly": _count("hourly", hourly),
        "daily": _count("daily", daily),
        "weekly": _count("weekly", weekly),
        "monthly": _count("monthly", monthly),
    }
    latest = _count("latest", latest)
    records = _records(artifacts)

    # Newest first; equal timestamps are ordered by name for determinism.
    records.sort(key=lambda record: record["name"])
    records.sort(key=lambda record: record["created_at"], reverse=True)

    reasons: dict[str, set[str]] = {record["name"]: set() for record in records}

    for index, record in enumerate(records):
        if index < latest:
            reasons[record["name"]].add("latest")
        if record["pinned"]:
            reasons[record["name"]].add("pinned")

    for granularity, count in floors.items():
        if count == 0:
            continue
        newest_in_bucket: dict[tuple[int, ...], str] = {}
        for record in records:
            key = _bucket(record["created_at"], granularity)
            # Records are newest first, so the first hit is the newest.
            newest_in_bucket.setdefault(key, record["name"])
        for key in sorted(newest_in_bucket, reverse=True)[:count]:
            reasons[newest_in_bucket[key]].add(granularity)

    keep = [record["name"] for record in records if reasons[record["name"]]]
    prune = [record["name"] for record in records if not reasons[record["name"]]]
    sizes = {record["name"]: record["size_bytes"] for record in records}
    return {
        "keep": keep,
        "prune": prune,
        "reasons": {name: sorted(reasons[name]) for name in keep},
        "kept_bytes": sum(sizes[name] for name in keep),
        "reclaimed_bytes": sum(sizes[name] for name in prune),
        "total_bytes": sum(sizes.values()),
    }


def _count(label: str, value: Any) -> int:
    if isinstance(value, bool) or not isinstance(value, int):
        raise TypeError(f"{label} must be an integer, got {type(value).__name__}")
    if value < 0:
        raise ValueError(f"{label} must be non-negative, got {value}")
    return value


def _records(artifacts: Any) -> list[dict[str, Any]]:
    if isinstance(artifacts, (str, bytes)) or not isinstance(artifacts, Sequence):
        raise TypeError("artifacts must be a sequence of mappings")
    records = []
    names: set[str] = set()
    for item in artifacts:
        if not isinstance(item, Mapping):
            raise TypeError("each artifact must be a mapping")
        for key in _REQUIRED_KEYS:
            if key not in item:
                raise ValueError(f"artifact is missing required key '{key}'")
        name = item["name"]
        if not isinstance(name, str):
            raise TypeError("artifact name must be a string")
        if not name.strip():
            raise ValueError("artifact name must not be empty")
        if name in names:
            raise ValueError(f"duplicate artifact name '{name}'")
        names.add(name)
        records.append(
            {
                "name": name,
                "created_at": _utc(name, item["created_at"]),
                "size_bytes": _size(name, item["size_bytes"]),
                "pinned": _pinned(name, item.get("pinned", False)),
            }
        )
    return records


def _utc(name: str, value: Any) -> datetime:
    if not isinstance(value, datetime):
        raise TypeError(f"artifact '{name}': created_at must be a datetime")
    if value.tzinfo is None or value.utcoffset() is None:
        raise ValueError(f"artifact '{name}': created_at must be timezone-aware")
    return value.astimezone(timezone.utc)


def _size(name: str, value: Any) -> int:
    if isinstance(value, bool) or not isinstance(value, int):
        raise TypeError(f"artifact '{name}': size_bytes must be an integer")
    if value < 0:
        raise ValueError(f"artifact '{name}': size_bytes must be non-negative")
    return value


def _pinned(name: str, value: Any) -> bool:
    if not isinstance(value, bool):
        raise TypeError(f"artifact '{name}': pinned must be a boolean")
    return value


def _bucket(moment: datetime, granularity: str) -> tuple[int, ...]:
    if granularity == "hourly":
        return (moment.year, moment.month, moment.day, moment.hour)
    if granularity == "daily":
        return (moment.year, moment.month, moment.day)
    if granularity == "weekly":
        iso = moment.isocalendar()
        return (iso[0], iso[1])
    return (moment.year, moment.month)
