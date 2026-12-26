"""Plan which timestamped build artifacts to keep under a GFS retention policy.

``plan_retention`` takes a sequence of artifact mappings::

    {"name": "build-1", "created_at": datetime(..., tzinfo=timezone.utc),
     "size_bytes": 1024, "pinned": False}

``pinned`` is optional and defaults to ``False``.  ``created_at`` must be a
timezone-aware ``datetime``; it is compared in UTC.

Grandfather-father-son (GFS) rules, applied newest first:

- ``hourly``: keep the newest artifact in each of the ``hourly`` most recent
  UTC hours that contain artifacts;
- ``daily``, ``weekly`` (ISO week), ``monthly``: the same, per UTC day, ISO
  week and calendar month.

Protection overrides every count:

- the ``latest`` newest artifacts are always kept (safety floor);
- every pinned artifact is always kept.

The result holds ``keep`` and ``prune`` (artifact names, newest first),
``reclaimed_bytes`` (total size of pruned artifacts), ``kept_bytes`` and
``reasons`` (kept name -> sorted reasons such as ``"pinned"`` or ``"daily"``).
"""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from datetime import datetime, timezone
from typing import Any

__all__ = ["plan_retention"]

_POLICIES = ("hourly", "daily", "weekly", "monthly")


def _bucket(policy: str, moment: datetime) -> tuple[int, ...]:
    if policy == "hourly":
        return (moment.year, moment.month, moment.day, moment.hour)
    if policy == "daily":
        return (moment.year, moment.month, moment.day)
    if policy == "weekly":
        iso_year, iso_week, _ = moment.isocalendar()
        return (iso_year, iso_week)
    return (moment.year, moment.month)


def _count(label: str, value: Any) -> int:
    if isinstance(value, bool) or not isinstance(value, int) or value < 0:
        raise ValueError(f"{label} must be a non-negative integer")
    return value


def _records(artifacts: Any) -> list[dict[str, Any]]:
    """Validate artifacts and return them normalised, newest first."""
    if isinstance(artifacts, (str, bytes, Mapping)) or not isinstance(artifacts, Sequence):
        raise TypeError("artifacts must be a sequence of mappings")
    records: list[dict[str, Any]] = []
    names: set[str] = set()
    for index, item in enumerate(artifacts):
        if not isinstance(item, Mapping):
            raise TypeError(f"artifact {index} must be a mapping")
        name = item.get("name")
        if not isinstance(name, str) or not name.strip():
            raise ValueError(f"artifact {index} needs a non-empty string name")
        name = name.strip()
        if name in names:
            raise ValueError(f"duplicate artifact name: {name!r}")
        names.add(name)
        created = item.get("created_at")
        if not isinstance(created, datetime) or created.utcoffset() is None:
            raise ValueError(f"artifact {name!r} needs a timezone-aware created_at datetime")
        size = item.get("size_bytes")
        if isinstance(size, bool) or not isinstance(size, int) or size < 0:
            raise ValueError(f"artifact {name!r} needs a non-negative integer size_bytes")
        pinned = item.get("pinned", False)
        if not isinstance(pinned, bool):
            raise ValueError(f"artifact {name!r} pinned must be a boolean")
        records.append(
            {
                "name": name,
                "created_at": created.astimezone(timezone.utc),
                "size_bytes": size,
                "pinned": pinned,
            }
        )
    records.sort(key=lambda record: (record["created_at"], record["name"]), reverse=True)
    return records


def plan_retention(
    artifacts: Any,
    *,
    hourly: int = 0,
    daily: int = 0,
    weekly: int = 0,
    monthly: int = 0,
    latest: int = 0,
) -> dict[str, Any]:
    """Classify artifacts into keep and prune sets under GFS retention.

    Raises ``TypeError`` for a malformed artifact container or item and
    ``ValueError`` for invalid counts, names, timestamps, sizes or pins.
    """
    counts = {
        "hourly": _count("hourly", hourly),
        "daily": _count("daily", daily),
        "weekly": _count("weekly", weekly),
        "monthly": _count("monthly", monthly),
    }
    floor = _count("latest", latest)
    records = _records(artifacts)

    reasons: dict[str, set[str]] = {record["name"]: set() for record in records}
    for record in records[:floor]:
        reasons[record["name"]].add("latest")
    for record in records:
        if record["pinned"]:
            reasons[record["name"]].add("pinned")

    for policy in _POLICIES:
        limit = counts[policy]
        if limit == 0:
            continue
        buckets: set[tuple[int, ...]] = set()
        for record in records:
            bucket = _bucket(policy, record["created_at"])
            if bucket in buckets:
                continue
            if len(buckets) >= limit:
                break
            buckets.add(bucket)
            reasons[record["name"]].add(policy)

    keep = [record for record in records if reasons[record["name"]]]
    prune = [record for record in records if not reasons[record["name"]]]
    for record in prune:
        if record["pinned"]:
            raise RuntimeError(f"pinned artifact {record['name']!r} must not be pruned")

    return {
        "keep": [record["name"] for record in keep],
        "prune": [record["name"] for record in prune],
        "reclaimed_bytes": sum(record["size_bytes"] for record in prune),
        "kept_bytes": sum(record["size_bytes"] for record in keep),
        "reasons": {
            record["name"]: sorted(reasons[record["name"]]) for record in keep
        },
    }
