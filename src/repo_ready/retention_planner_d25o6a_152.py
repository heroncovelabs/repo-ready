"""Plan which timestamped build artifacts to keep under GFS retention.

``plan_retention`` takes artifacts shaped like::

    {"name": "build-42", "created_at": datetime(..., tzinfo=timezone.utc),
     "size_bytes": 1024, "pinned": False}

``created_at`` must be timezone-aware (a ``datetime`` or an ISO 8601 string
with an offset).  Buckets are computed in UTC.  ``pinned`` is optional and
defaults to ``False``.

Retention works as a grandfather-father-son scheme.  Unpinned artifacts are
grouped into hourly, daily (ISO date), weekly (ISO week) and monthly buckets.
For each granularity the newest artifact of each of the ``N`` most recent
buckets is kept.  Independently, the ``min_latest`` newest artifacts overall
are always kept, and pinned artifacts are always kept.  Everything else is
pruned.

The result is a mapping with:

- ``keep``: names of kept artifacts, newest first;
- ``prune``: names of artifacts to delete, newest first;
- ``reclaimed_bytes``: total ``size_bytes`` of the pruned artifacts;
- ``reasons``: for every artifact name, the list of reasons it is kept
  (``"pinned"``, ``"latest"``, ``"hourly"``, ``"daily"``, ``"weekly"``,
  ``"monthly"``); empty for pruned artifacts;
- ``total``: number of artifacts planned.
"""

from __future__ import annotations

from collections.abc import Iterable, Mapping
from dataclasses import dataclass
from datetime import datetime, timezone
from typing import Any

__all__ = ["GFS_BUCKETS", "plan_retention"]

GFS_BUCKETS = ("hourly", "daily", "weekly", "monthly")


@dataclass(frozen=True)
class _Record:
    name: str
    created_at: datetime
    size_bytes: int
    pinned: bool


def plan_retention(
    artifacts: Iterable[Mapping[str, Any]],
    *,
    hourly: int = 0,
    daily: int = 0,
    weekly: int = 0,
    monthly: int = 0,
    min_latest: int = 1,
) -> dict[str, Any]:
    """Classify artifacts into keep and prune sets.

    Raises ``TypeError`` when ``artifacts`` is not an iterable of mappings or a
    count is not an integer, and ``ValueError`` for malformed artifacts (blank
    or duplicate names, naive timestamps, negative sizes), negative counts or
    duplicate names.
    """
    counts = {
        "hourly": _count(hourly, "hourly"),
        "daily": _count(daily, "daily"),
        "weekly": _count(weekly, "weekly"),
        "monthly": _count(monthly, "monthly"),
    }
    floor = _count(min_latest, "min_latest")
    if isinstance(artifacts, (str, bytes, Mapping)) or not isinstance(artifacts, Iterable):
        raise TypeError("artifacts must be an iterable of mappings")

    records = [_record(item, index) for index, item in enumerate(artifacts)]
    seen_names: set[str] = set()
    for record in records:
        if record.name in seen_names:
            raise ValueError(f"duplicate artifact name: {record.name!r}")
        seen_names.add(record.name)

    # Newest first; ties broken by name so the plan is independent of input order.
    ordered = sorted(records, key=lambda record: record.name)
    ordered = sorted(ordered, key=lambda record: record.created_at, reverse=True)

    reasons: dict[str, list[str]] = {record.name: [] for record in ordered}
    for record in ordered:
        if record.pinned:
            reasons[record.name].append("pinned")
    for record in ordered[:floor]:
        reasons[record.name].append("latest")

    unpinned = [record for record in ordered if not record.pinned]
    for granularity in GFS_BUCKETS:
        limit = counts[granularity]
        taken: set[Any] = set()
        for record in unpinned:
            key = _bucket_key(record.created_at, granularity)
            if key in taken:
                continue
            if len(taken) >= limit:
                break
            taken.add(key)
            reasons[record.name].append(granularity)

    keep = [record.name for record in ordered if reasons[record.name]]
    pruned = [record for record in ordered if not reasons[record.name]]
    return {
        "keep": keep,
        "prune": [record.name for record in pruned],
        "reclaimed_bytes": sum(record.size_bytes for record in pruned),
        "reasons": reasons,
        "total": len(ordered),
    }


def _count(value: Any, label: str) -> int:
    if isinstance(value, bool) or not isinstance(value, int):
        raise TypeError(f"{label} must be an integer")
    if value < 0:
        raise ValueError(f"{label} must be non-negative")
    return value


def _record(item: Any, index: int) -> _Record:
    if not isinstance(item, Mapping):
        raise TypeError(f"artifact {index} must be a mapping")
    name = item.get("name")
    if not isinstance(name, str) or not name.strip():
        raise ValueError(f"artifact {index} needs a non-empty name")
    size = item.get("size_bytes")
    if isinstance(size, bool) or not isinstance(size, int) or size < 0:
        raise ValueError(f"artifact {name!r} needs a non-negative integer size_bytes")
    pinned = item.get("pinned", False)
    if not isinstance(pinned, bool):
        raise ValueError(f"artifact {name!r} pinned must be a boolean")
    return _Record(
        name=name,
        created_at=_timestamp(item.get("created_at"), name),
        size_bytes=size,
        pinned=pinned,
    )


def _timestamp(value: Any, name: str) -> datetime:
    """Return ``value`` as an aware UTC datetime; reject naive or malformed input."""
    if isinstance(value, str):
        text = value.strip()
        if text.endswith(("Z", "z")):
            text = text[:-1] + "+00:00"
        try:
            value = datetime.fromisoformat(text)
        except ValueError as exc:
            raise ValueError(f"artifact {name!r} has an invalid created_at") from exc
    if not isinstance(value, datetime):
        raise ValueError(f"artifact {name!r} needs a created_at datetime")
    if value.tzinfo is None or value.utcoffset() is None:
        raise ValueError(f"artifact {name!r} created_at must be timezone-aware")
    return value.astimezone(timezone.utc)


def _bucket_key(moment: datetime, granularity: str) -> tuple[int, ...]:
    """Return the UTC bucket identifier of ``moment`` for ``granularity``."""
    if granularity == "hourly":
        return (moment.year, moment.month, moment.day, moment.hour)
    if granularity == "daily":
        return (moment.year, moment.month, moment.day)
    if granularity == "weekly":
        iso = moment.isocalendar()
        return (iso[0], iso[1])
    return (moment.year, moment.month)
