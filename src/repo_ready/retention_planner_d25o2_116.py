"""Plan which timestamped build artifacts to keep under a GFS retention policy.

``plan_retention`` takes a sequence of artifact mappings::

    {"name": "build-42", "timestamp": datetime(..., tzinfo=timezone.utc),
     "size_bytes": 1024, "pinned": False}

``pinned`` is optional (default ``False``).  Timestamps must be timezone-aware;
they are normalised to UTC before bucketing.

Retention is grandfather-father-son style.  Artifacts are ordered newest first
and, for each of the hourly, daily, weekly and monthly granularities, the
newest artifact of each of the N most recent buckets is kept.  Buckets are
UTC hours, UTC dates, ISO weeks (Monday start) and UTC calendar months.

Two kinds of artifact are protected regardless of the counts:

- every artifact marked ``pinned``;
- the ``latest`` newest artifacts (a safety floor, which may be zero).

Protected artifacts are never placed in ``prune``.  The result holds ``keep``
and ``prune`` (artifact names, newest first), ``protected`` (names kept by pin
or safety floor), and ``reclaimed_bytes`` (total size of the pruned artifacts).
"""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from datetime import datetime, timezone
from typing import Any

__all__ = ["plan_retention"]

_GRANULARITIES = ("hourly", "daily", "weekly", "monthly")


def plan_retention(
    artifacts: Any,
    *,
    hourly: int = 0,
    daily: int = 0,
    weekly: int = 0,
    monthly: int = 0,
    latest: int = 0,
) -> dict[str, Any]:
    """Classify artifacts into keep and prune sets under GFS retention counts.

    Raises ``TypeError`` for a non-sequence input, a non-mapping artifact, a
    non-integer count or size, or a non-datetime timestamp.  Raises
    ``ValueError`` for an empty or duplicate name, a naive timestamp, a
    negative count or size, or a non-boolean ``pinned``.
    """
    counts = {
        "hourly": _count("hourly", hourly),
        "daily": _count("daily", daily),
        "weekly": _count("weekly", weekly),
        "monthly": _count("monthly", monthly),
    }
    floor = _count("latest", latest)
    items = _artifacts(artifacts)

    items.sort(key=lambda item: (item["utc"], item["name"]), reverse=True)
    keep: set[str] = set()
    for granularity in _GRANULARITIES:
        keep.update(_gfs_keep(items, granularity, counts[granularity]))

    protected = {item["name"] for item in items if item["pinned"]}
    protected.update(item["name"] for item in items[:floor])
    keep.update(protected)

    prune = [item for item in items if item["name"] not in keep]

    return {
        "keep": [item["name"] for item in items if item["name"] in keep],
        "prune": [item["name"] for item in prune],
        "protected": [item["name"] for item in items if item["name"] in protected],
        "reclaimed_bytes": sum(item["size_bytes"] for item in prune),
    }


def _gfs_keep(items: list[dict[str, Any]], granularity: str, count: int) -> list[str]:
    """Return names of the newest artifact in each of the ``count`` most recent buckets."""
    if count == 0:
        return []
    seen: set[Any] = set()
    kept: list[str] = []
    for item in items:  # newest first, so the first hit per bucket is its newest artifact
        key = _bucket(item["utc"], granularity)
        if key in seen:
            continue
        if len(seen) >= count:
            break
        seen.add(key)
        kept.append(item["name"])
    return kept


def _bucket(moment: datetime, granularity: str) -> Any:
    if granularity == "hourly":
        return (moment.year, moment.month, moment.day, moment.hour)
    if granularity == "daily":
        return (moment.year, moment.month, moment.day)
    if granularity == "weekly":
        iso = moment.isocalendar()
        return (iso[0], iso[1])
    return (moment.year, moment.month)


def _count(name: str, value: Any) -> int:
    if isinstance(value, bool) or not isinstance(value, int):
        raise TypeError(f"{name} must be an integer")
    if value < 0:
        raise ValueError(f"{name} must be non-negative")
    return value


def _artifacts(artifacts: Any) -> list[dict[str, Any]]:
    if isinstance(artifacts, (str, bytes, Mapping)) or not isinstance(artifacts, Sequence):
        raise TypeError("artifacts must be a sequence of mappings")
    items: list[dict[str, Any]] = []
    seen_names: set[str] = set()
    for artifact in artifacts:
        item = _artifact(artifact)
        if item["name"] in seen_names:
            raise ValueError(f"duplicate artifact name: {item['name']!r}")
        seen_names.add(item["name"])
        items.append(item)
    return items


def _artifact(artifact: Any) -> dict[str, Any]:
    if not isinstance(artifact, Mapping):
        raise TypeError("each artifact must be a mapping")
    name = artifact.get("name")
    if not isinstance(name, str) or not name.strip():
        raise ValueError("artifact name must be a non-empty string")
    timestamp = artifact.get("timestamp")
    if not isinstance(timestamp, datetime):
        raise TypeError(f"timestamp of {name!r} must be a datetime")
    if timestamp.tzinfo is None or timestamp.utcoffset() is None:
        raise ValueError(f"timestamp of {name!r} must be timezone-aware")
    size = artifact.get("size_bytes")
    if isinstance(size, bool) or not isinstance(size, int):
        raise TypeError(f"size_bytes of {name!r} must be an integer")
    if size < 0:
        raise ValueError(f"size_bytes of {name!r} must be non-negative")
    pinned = artifact.get("pinned", False)
    if not isinstance(pinned, bool):
        raise ValueError(f"pinned of {name!r} must be a boolean")
    return {
        "name": name.strip(),
        "utc": timestamp.astimezone(timezone.utc),
        "size_bytes": size,
        "pinned": pinned,
    }
