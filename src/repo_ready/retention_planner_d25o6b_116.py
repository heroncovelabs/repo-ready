"""Plan which timestamped build artifacts to keep under GFS retention.

``plan_retention`` takes artifacts shaped like::

    {"name": "build-42", "timestamp": datetime(..., tzinfo=timezone.utc),
     "size_bytes": 1024, "pinned": False}

``pinned`` is optional and defaults to ``False``.  Timestamps must be
timezone-aware; they are converted to UTC before bucketing.

Retention is grandfather-father-son style.  For each tier (``hourly``,
``daily``, ``weekly``, ``monthly``) with a count ``N``, the planner looks at the
UTC buckets that contain artifacts, takes the ``N`` most recent buckets, and
keeps the newest artifact of each.  ISO weeks start on Monday.

Protection rules that apply regardless of the counts:

- every pinned artifact is kept;
- the ``min_keep`` newest artifacts are kept (the safety floor).

Everything not kept is pruned, and ``reclaimed_bytes`` is the sum of the pruned
artifacts' sizes.  Output lists are ordered newest first.
"""

from __future__ import annotations

from collections.abc import Iterable, Mapping
from dataclasses import dataclass
from datetime import datetime, timezone
from typing import Any

__all__ = ["plan_retention"]

_TIERS = ("hourly", "daily", "weekly", "monthly")


@dataclass(frozen=True)
class _Artifact:
    name: str
    when: datetime
    size_bytes: int
    pinned: bool


def plan_retention(
    artifacts: Iterable[Mapping[str, Any]],
    *,
    hourly: int = 0,
    daily: int = 0,
    weekly: int = 0,
    monthly: int = 0,
    min_keep: int = 1,
) -> dict[str, Any]:
    """Classify artifacts into ``keep`` and ``prune`` sets.

    Returns a dict with ``keep`` and ``prune`` (artifact names, newest first),
    ``reclaimed_bytes`` (total size of pruned artifacts) and ``pinned`` (names
    of pinned artifacts, which are always kept).

    Raises ``TypeError`` for wrongly typed input, and ``ValueError`` for empty
    or duplicate names, naive timestamps, negative sizes or negative counts.
    """
    counts = {
        "hourly": _count(hourly, "hourly"),
        "daily": _count(daily, "daily"),
        "weekly": _count(weekly, "weekly"),
        "monthly": _count(monthly, "monthly"),
    }
    floor = _count(min_keep, "min_keep")
    items = sorted(_normalize(artifacts), key=lambda item: (item.when, item.name), reverse=True)

    keep: set[str] = set()
    for tier in _TIERS:
        keep |= _representatives(items, tier, counts[tier])
    keep |= {item.name for item in items[:floor]}
    pinned = [item.name for item in items if item.pinned]
    keep.update(pinned)

    prune = [item for item in items if item.name not in keep]
    return {
        "keep": [item.name for item in items if item.name in keep],
        "prune": [item.name for item in prune],
        "reclaimed_bytes": sum(item.size_bytes for item in prune),
        "pinned": pinned,
    }


def _count(value: Any, label: str) -> int:
    if isinstance(value, bool) or not isinstance(value, int):
        raise TypeError(f"{label} must be an integer")
    if value < 0:
        raise ValueError(f"{label} must be zero or greater")
    return value


def _normalize(artifacts: Iterable[Mapping[str, Any]]) -> list[_Artifact]:
    if isinstance(artifacts, (str, bytes, Mapping)) or not isinstance(artifacts, Iterable):
        raise TypeError("artifacts must be an iterable of mappings")
    items: list[_Artifact] = []
    seen: set[str] = set()
    for raw in artifacts:
        if not isinstance(raw, Mapping):
            raise TypeError("each artifact must be a mapping")
        name = raw.get("name")
        if not isinstance(name, str):
            raise TypeError("artifact name must be a string")
        if not name.strip():
            raise ValueError("artifact name must not be empty")
        if name in seen:
            raise ValueError(f"duplicate artifact name: {name!r}")
        seen.add(name)

        when = raw.get("timestamp")
        if not isinstance(when, datetime):
            raise TypeError(f"{name}: timestamp must be a datetime")
        if when.tzinfo is None or when.utcoffset() is None:
            raise ValueError(f"{name}: timestamp must be timezone-aware")

        size = raw.get("size_bytes")
        if isinstance(size, bool) or not isinstance(size, int):
            raise TypeError(f"{name}: size_bytes must be an integer")
        if size < 0:
            raise ValueError(f"{name}: size_bytes must be zero or greater")

        pinned = raw.get("pinned", False)
        if not isinstance(pinned, bool):
            raise TypeError(f"{name}: pinned must be a boolean")

        items.append(_Artifact(name, when.astimezone(timezone.utc), size, pinned))
    return items


def _representatives(items: list[_Artifact], tier: str, count: int) -> set[str]:
    """Return the newest artifact of each of the ``count`` most recent buckets.

    ``items`` must be sorted newest first, so the first artifact seen in a
    bucket is that bucket's newest.
    """
    if count == 0:
        return set()
    newest: dict[tuple[int, ...], _Artifact] = {}
    for item in items:
        newest.setdefault(_bucket(item.when, tier), item)
    keys = sorted(newest, reverse=True)[:count]
    return {newest[key].name for key in keys}


def _bucket(when: datetime, tier: str) -> tuple[int, ...]:
    if tier == "hourly":
        return (when.year, when.month, when.day, when.hour)
    if tier == "daily":
        return (when.year, when.month, when.day)
    if tier == "weekly":
        iso = when.isocalendar()
        return (iso[0], iso[1])
    return (when.year, when.month)
