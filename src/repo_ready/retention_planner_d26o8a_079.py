"""Plan which timestamped build artifacts to keep under a GFS retention policy.

``plan_retention`` takes artifacts shaped like::

    {"name": "build-42", "created_at": datetime(..., tzinfo=timezone.utc),
     "size_bytes": 1024, "pinned": False}

``pinned`` is optional and defaults to ``False``.  ``created_at`` must be a
timezone-aware ``datetime``; naive datetimes are rejected.

Retention is grandfather-father-son style.  Buckets are computed in UTC:

- ``hourly``: one bucket per UTC hour;
- ``daily``: one bucket per UTC calendar day;
- ``weekly``: one bucket per ISO week (Monday starts the week);
- ``monthly``: one bucket per UTC calendar month.

For each granularity the newest artifact of each of the ``N`` most recent
buckets is kept.  The ``latest`` newest artifacts are always kept (the safety
floor), and pinned artifacts are always kept whatever the counts are.

The result holds ``keep`` and ``prune`` (artifact names, newest first) and
``reclaimed_bytes``, the sum of sizes of the pruned artifacts.  Nothing is
deleted here; the caller decides what to do with ``prune``.
"""

from __future__ import annotations

from collections.abc import Iterable, Mapping
from dataclasses import dataclass
from datetime import datetime, timezone
from typing import Any

__all__ = ["Artifact", "plan_retention"]

_UTC = timezone.utc


@dataclass(frozen=True)
class Artifact:
    """A validated artifact ready for retention planning."""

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
    latest: int = 1,
) -> dict[str, Any]:
    """Classify artifacts into ``keep`` and ``prune`` and total the reclaimed bytes.

    ``hourly``, ``daily``, ``weekly`` and ``monthly`` count how many of the most
    recent UTC buckets keep their newest artifact.  ``latest`` is the minimum
    number of newest artifacts always kept (default 1).  Pinned artifacts are
    always kept.

    Returns a dict with ``keep`` and ``prune`` (lists of names, newest first)
    and ``reclaimed_bytes`` (sum of pruned sizes).

    Raises ``TypeError`` for a non-iterable input, a non-mapping artifact or a
    non-integer count, and ``ValueError`` for missing or malformed fields,
    naive timestamps, negative counts, negative sizes or duplicate names.
    """
    counts = {"hourly": hourly, "daily": daily, "weekly": weekly, "monthly": monthly}
    for field, value in counts.items():
        _check_count(field, value)
    _check_count("latest", latest)

    if isinstance(artifacts, (str, bytes, Mapping)) or not isinstance(artifacts, Iterable):
        raise TypeError("artifacts must be an iterable of artifact mappings")
    items = [_artifact(raw) for raw in artifacts]

    seen: set[str] = set()
    for item in items:
        if item.name in seen:
            raise ValueError(f"duplicate artifact name: {item.name!r}")
        seen.add(item.name)

    # Newest first; ties broken by name ascending (stable sort on reversed key).
    items.sort(key=lambda item: item.name)
    items.sort(key=lambda item: item.created_at, reverse=True)

    keep: set[str] = set()
    for kind, limit in counts.items():
        if limit == 0:
            continue
        newest_in_bucket: dict[tuple[int, ...], str] = {}
        for item in items:
            newest_in_bucket.setdefault(_bucket(kind, item.created_at), item.name)
        # Dict order is newest-first because items are sorted newest-first.
        keep.update(list(newest_in_bucket.values())[:limit])

    keep.update(item.name for item in items[:latest])
    keep.update(item.name for item in items if item.pinned)

    kept_names = [item.name for item in items if item.name in keep]
    pruned = [item for item in items if item.name not in keep]
    return {
        "keep": kept_names,
        "prune": [item.name for item in pruned],
        "reclaimed_bytes": sum(item.size_bytes for item in pruned),
    }


def _check_count(field: str, value: Any) -> None:
    if isinstance(value, bool) or not isinstance(value, int):
        raise TypeError(f"{field} must be an integer")
    if value < 0:
        raise ValueError(f"{field} must be >= 0, got {value}")


def _artifact(raw: Any) -> Artifact:
    if not isinstance(raw, Mapping):
        raise TypeError("each artifact must be a mapping")
    name = raw.get("name")
    if not isinstance(name, str) or not name.strip():
        raise ValueError("artifact 'name' must be a non-empty string")
    created_at = raw.get("created_at")
    if not isinstance(created_at, datetime):
        raise TypeError(f"artifact {name!r}: 'created_at' must be a datetime")
    if created_at.utcoffset() is None:
        raise ValueError(f"artifact {name!r}: 'created_at' must be timezone-aware")
    size_bytes = raw.get("size_bytes")
    if isinstance(size_bytes, bool) or not isinstance(size_bytes, int):
        raise TypeError(f"artifact {name!r}: 'size_bytes' must be an integer")
    if size_bytes < 0:
        raise ValueError(f"artifact {name!r}: 'size_bytes' must be >= 0")
    pinned = raw.get("pinned", False)
    if not isinstance(pinned, bool):
        raise TypeError(f"artifact {name!r}: 'pinned' must be a bool")
    return Artifact(name=name, created_at=created_at, size_bytes=size_bytes, pinned=pinned)


def _bucket(kind: str, when: datetime) -> tuple[int, ...]:
    utc = when.astimezone(_UTC)
    if kind == "hourly":
        return (utc.year, utc.month, utc.day, utc.hour)
    if kind == "daily":
        return (utc.year, utc.month, utc.day)
    if kind == "weekly":
        iso_year, iso_week, _ = utc.isocalendar()
        return (iso_year, iso_week)
    return (utc.year, utc.month)
