"""Plan which timestamped build artifacts to keep under a GFS retention policy.

``plan_retention`` takes a sequence of artifact mappings::

    {"name": "build-42", "created_at": datetime(..., tzinfo=timezone.utc),
     "size_bytes": 1024, "pinned": False}

``pinned`` is optional and defaults to ``False``.  ``created_at`` must be a
timezone-aware ``datetime``; it is converted to UTC before bucketing.

Retention is grandfather-father-son style.  Artifacts are ranked newest first
and, for each of ``hourly``, ``daily``, ``weekly`` and ``monthly``, the newest
artifact of each of the most recent N distinct UTC buckets is kept (hours are
clock hours, days are UTC dates, weeks are ISO weeks starting Monday, months
are calendar months).  Two safety rules apply on top of the counts:

- every pinned artifact is kept, and
- the ``min_latest`` newest artifacts are kept, even when every count is zero.

Artifacts that no rule keeps are pruned.  The result holds ``keep`` and
``prune`` (both newest first), ``reclaimed_bytes`` (sum of pruned sizes),
``kept_bytes`` and ``reasons`` (for each kept name, the rules that kept it:
``"pinned"``, ``"latest"``, ``"hourly"``, ``"daily"``, ``"weekly"`` or
``"monthly"``).

Raises ``TypeError`` for wrongly typed input and ``ValueError`` for empty
names, negative counts or sizes, naive timestamps and duplicate names.
"""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from datetime import datetime, timezone
from typing import Any

__all__ = ["PERIODS", "plan_retention"]

PERIODS = ("hourly", "daily", "weekly", "monthly")


def plan_retention(
    artifacts: Sequence[Mapping[str, Any]],
    *,
    hourly: int = 0,
    daily: int = 0,
    weekly: int = 0,
    monthly: int = 0,
    min_latest: int = 1,
) -> dict[str, Any]:
    """Return the keep/prune classification for ``artifacts``.

    ``hourly``, ``daily``, ``weekly``, ``monthly`` and ``min_latest`` are
    non-negative integers; ``min_latest`` is the safety floor of newest
    artifacts that are always kept.
    """
    limits = {period: _count(value, period) for period, value in zip(PERIODS, (hourly, daily, weekly, monthly))}
    floor = _count(min_latest, "min_latest")
    if isinstance(artifacts, (str, bytes)) or not isinstance(artifacts, Sequence):
        raise TypeError("artifacts must be a sequence of mappings")

    items = [_parse(entry, index) for index, entry in enumerate(artifacts)]
    seen: set[str] = set()
    for item in items:
        if item["name"] in seen:
            raise ValueError(f"duplicate artifact name: {item['name']!r}")
        seen.add(item["name"])

    ordered = sorted(items, key=lambda item: (item["created"], item["name"]), reverse=True)
    reasons: dict[str, list[str]] = {item["name"]: [] for item in ordered}

    for rank, item in enumerate(ordered):
        if item["pinned"]:
            reasons[item["name"]].append("pinned")
        if rank < floor:
            reasons[item["name"]].append("latest")

    for period in PERIODS:
        limit = limits[period]
        if limit == 0:
            continue
        buckets: set[Any] = set()
        for item in ordered:
            bucket = _bucket(item["created"], period)
            if bucket in buckets:
                continue
            if len(buckets) == limit:
                break
            buckets.add(bucket)
            reasons[item["name"]].append(period)

    keep = [item["name"] for item in ordered if reasons[item["name"]]]
    prune = [item["name"] for item in ordered if not reasons[item["name"]]]
    sizes = {item["name"]: item["size"] for item in ordered}
    return {
        "keep": keep,
        "prune": prune,
        "reclaimed_bytes": sum(sizes[name] for name in prune),
        "kept_bytes": sum(sizes[name] for name in keep),
        "reasons": {name: reasons[name] for name in keep},
    }


def _count(value: Any, label: str) -> int:
    if isinstance(value, bool) or not isinstance(value, int):
        raise TypeError(f"{label} must be an integer")
    if value < 0:
        raise ValueError(f"{label} must be >= 0")
    return value


def _parse(entry: Any, index: int) -> dict[str, Any]:
    if not isinstance(entry, Mapping):
        raise TypeError(f"artifact {index} must be a mapping")

    name = entry.get("name")
    if not isinstance(name, str):
        raise TypeError(f"artifact {index} name must be a string")
    if not name.strip():
        raise ValueError(f"artifact {index} name must not be empty")

    created = entry.get("created_at")
    if not isinstance(created, datetime):
        raise TypeError(f"artifact {name!r} created_at must be a datetime")
    if created.utcoffset() is None:
        raise ValueError(f"artifact {name!r} created_at must be timezone-aware")

    size = entry.get("size_bytes")
    if isinstance(size, bool) or not isinstance(size, int):
        raise TypeError(f"artifact {name!r} size_bytes must be an integer")
    if size < 0:
        raise ValueError(f"artifact {name!r} size_bytes must be >= 0")

    pinned = entry.get("pinned", False)
    if not isinstance(pinned, bool):
        raise TypeError(f"artifact {name!r} pinned must be a bool")

    return {
        "name": name,
        "created": created.astimezone(timezone.utc),
        "size": size,
        "pinned": pinned,
    }


def _bucket(created: datetime, period: str) -> Any:
    """Return the UTC bucket identifier of ``created`` for ``period``."""
    if period == "hourly":
        return created.replace(minute=0, second=0, microsecond=0)
    if period == "daily":
        return created.date()
    if period == "weekly":
        iso = created.isocalendar()
        return (iso[0], iso[1])
    return (created.year, created.month)
