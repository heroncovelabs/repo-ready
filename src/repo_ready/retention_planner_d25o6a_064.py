"""Plan which timestamped build artifacts to keep under a GFS retention policy.

GFS means grandfather-father-son: keep the newest artifact of each of the most
recent ``hourly`` hours, ``daily`` days, ``weekly`` ISO weeks and ``monthly``
calendar months (all bucketed in UTC).  On top of that, the newest ``latest``
artifacts are always kept as a safety floor, and any artifact marked ``pinned``
is always kept, even when every retention count is zero.

Each artifact is a mapping with:

- ``name``: non-empty string, unique within one plan;
- ``created_at``: timezone-aware ``datetime`` (any offset; compared in UTC);
- ``size_bytes``: non-negative integer;
- ``pinned``: optional bool (defaults to ``False``).

``plan_retention`` returns a mapping with ``keep`` and ``prune`` (artifact
names, newest first), ``protected`` (names kept by a pin or the safety floor),
``reclaimed_bytes`` (total size of pruned artifacts) and ``kept_bytes``.
"""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from datetime import datetime, timezone
from typing import Any

__all__ = ["plan_retention"]

_BUCKET_FIELDS = ("hourly", "daily", "weekly", "monthly")


def plan_retention(
    artifacts: Any,
    *,
    hourly: int = 0,
    daily: int = 0,
    weekly: int = 0,
    monthly: int = 0,
    latest: int = 1,
) -> dict[str, Any]:
    """Classify artifacts into keep and prune sets under a GFS policy.

    ``hourly``, ``daily``, ``weekly`` and ``monthly`` are how many of the most
    recent buckets of each kind keep their newest artifact; ``latest`` is the
    minimum number of newest artifacts always kept.  Pinned artifacts are
    always kept.

    Raises ``TypeError`` for a non-sequence ``artifacts`` or a non-integer
    count, ``ValueError`` for a negative count, an empty or duplicate name,
    a naive or non-datetime ``created_at``, or a negative or non-integer
    ``size_bytes``.
    """
    counts = {"hourly": hourly, "daily": daily, "weekly": weekly, "monthly": monthly}
    for field in _BUCKET_FIELDS:
        _check_count(field, counts[field])
    _check_count("latest", latest)

    items = _normalize(artifacts)
    # Newest first; name breaks ties so the output is deterministic.
    items.sort(key=lambda item: (item["created_at"], item["name"]), reverse=True)

    pinned_names = {item["name"] for item in items if item["pinned"]}
    floor_names = {item["name"] for item in items[:latest]}
    gfs_names: set[str] = set()
    for field in _BUCKET_FIELDS:
        gfs_names.update(_gfs_keep(items, field, counts[field]))

    protected_names = pinned_names | floor_names
    keep_names = protected_names | gfs_names

    keep = [item["name"] for item in items if item["name"] in keep_names]
    prune = [item for item in items if item["name"] not in keep_names]
    return {
        "keep": keep,
        "prune": [item["name"] for item in prune],
        "protected": [item["name"] for item in items if item["name"] in protected_names],
        "reclaimed_bytes": sum(item["size_bytes"] for item in prune),
        "kept_bytes": sum(item["size_bytes"] for item in items if item["name"] in keep_names),
    }


def _check_count(field: str, value: Any) -> None:
    if isinstance(value, bool) or not isinstance(value, int):
        raise TypeError(f"{field} must be an integer")
    if value < 0:
        raise ValueError(f"{field} must be non-negative")


def _normalize(artifacts: Any) -> list[dict[str, Any]]:
    if isinstance(artifacts, (str, bytes, Mapping)) or not isinstance(artifacts, Sequence):
        raise TypeError("artifacts must be a sequence of mappings")
    items: list[dict[str, Any]] = []
    seen: set[str] = set()
    for index, artifact in enumerate(artifacts):
        if not isinstance(artifact, Mapping):
            raise TypeError(f"artifact {index} must be a mapping")
        name = artifact.get("name")
        if not isinstance(name, str) or not name.strip():
            raise ValueError(f"artifact {index} needs a non-empty string name")
        if name in seen:
            raise ValueError(f"duplicate artifact name {name!r}")
        seen.add(name)
        created = artifact.get("created_at")
        if not isinstance(created, datetime):
            raise TypeError(f"artifact {name!r} created_at must be a datetime")
        if created.tzinfo is None or created.utcoffset() is None:
            raise ValueError(f"artifact {name!r} created_at must be timezone-aware")
        size = artifact.get("size_bytes")
        if isinstance(size, bool) or not isinstance(size, int):
            raise TypeError(f"artifact {name!r} size_bytes must be an integer")
        if size < 0:
            raise ValueError(f"artifact {name!r} size_bytes must be non-negative")
        pinned = artifact.get("pinned", False)
        if not isinstance(pinned, bool):
            raise TypeError(f"artifact {name!r} pinned must be a bool")
        items.append(
            {
                "name": name,
                "created_at": created.astimezone(timezone.utc),
                "size_bytes": size,
                "pinned": pinned,
            }
        )
    return items


def _bucket(field: str, when: datetime) -> tuple[int, ...]:
    """Return the UTC bucket identifier of ``when`` for a GFS ``field``."""
    if field == "hourly":
        return (when.year, when.month, when.day, when.hour)
    if field == "daily":
        return (when.year, when.month, when.day)
    if field == "weekly":
        iso = when.isocalendar()
        return (iso[0], iso[1])
    return (when.year, when.month)


def _gfs_keep(items: list[dict[str, Any]], field: str, count: int) -> list[str]:
    """Names of the newest artifact in each of the ``count`` most recent buckets.

    ``items`` must be sorted newest first, so the first artifact seen in a
    bucket is that bucket's newest one.
    """
    kept: list[str] = []
    buckets: set[tuple[int, ...]] = set()
    for item in items:
        if len(buckets) >= count:
            break
        key = _bucket(field, item["created_at"])
        if key not in buckets:
            buckets.add(key)
            kept.append(item["name"])
    return kept
