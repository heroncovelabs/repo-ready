"""Plan which timestamped build artifacts to keep under GFS retention.

``plan_retention`` takes a sequence of artifact mappings::

    {"name": "build-1", "created_at": datetime(..., tzinfo=timezone.utc),
     "size_bytes": 1024, "pinned": False}

``pinned`` is optional and defaults to ``False``.  ``created_at`` must be a
timezone-aware ``datetime``; it is converted to UTC before bucketing.

Retention rules (grandfather-father-son):

- ``hourly``: keep the newest artifact in each of the ``hourly`` most recent
  UTC hours that contain artifacts;
- ``daily``, ``weekly``, ``monthly``: the same with UTC calendar days, ISO
  weeks (Monday-start) and calendar months.

On top of the rules, every pinned artifact is kept and the ``latest`` newest
artifacts are kept as a safety floor, even when every count is zero.

The result holds ``keep`` and ``prune`` (artifact names, newest first) and
``reclaimed_bytes``, the sum of sizes of the pruned artifacts.  No pinned or
floor-protected artifact is ever placed in ``prune``.
"""

from __future__ import annotations

from collections.abc import Callable, Mapping, Sequence
from datetime import datetime, timezone
from typing import Any

__all__ = ["plan_retention"]


def _hour_bucket(moment: datetime) -> Any:
    return moment.replace(minute=0, second=0, microsecond=0)


def _day_bucket(moment: datetime) -> Any:
    return moment.date()


def _week_bucket(moment: datetime) -> tuple[int, int]:
    year, week, _ = moment.isocalendar()
    return (year, week)


def _month_bucket(moment: datetime) -> tuple[int, int]:
    return (moment.year, moment.month)


_RULES: tuple[tuple[str, Callable[[datetime], Any]], ...] = (
    ("hourly", _hour_bucket),
    ("daily", _day_bucket),
    ("weekly", _week_bucket),
    ("monthly", _month_bucket),
)


def plan_retention(
    artifacts: Any,
    *,
    hourly: int = 0,
    daily: int = 0,
    weekly: int = 0,
    monthly: int = 0,
    latest: int = 1,
) -> dict[str, Any]:
    """Classify artifacts into ``keep`` and ``prune`` under GFS retention.

    Returns a mapping with ``keep`` and ``prune`` (lists of artifact names,
    newest first) and ``reclaimed_bytes`` (total size of the pruned
    artifacts).

    Raises ``TypeError`` for wrongly typed input and ``ValueError`` for empty
    or out-of-range values, duplicate names, or naive timestamps.
    """
    counts = {"hourly": hourly, "daily": daily, "weekly": weekly, "monthly": monthly}
    for label, value in counts.items():
        _count(label, value)
    _count("latest", latest)

    records = _records(artifacts)
    newest_first = sorted(records, key=lambda rec: (rec["when"], rec["name"]), reverse=True)

    keep = {rec["name"] for rec in newest_first[:latest]}
    keep.update(rec["name"] for rec in newest_first if rec["pinned"])
    for label, bucket_of in _RULES:
        newest_in_bucket: dict[Any, dict[str, Any]] = {}
        for rec in newest_first:
            newest_in_bucket.setdefault(bucket_of(rec["when"]), rec)
        # Dict insertion order follows newest-first traversal, so the first
        # values are the newest artifacts of the most recent buckets.
        for rec in list(newest_in_bucket.values())[: counts[label]]:
            keep.add(rec["name"])

    kept = [rec["name"] for rec in newest_first if rec["name"] in keep]
    pruned = [rec for rec in newest_first if rec["name"] not in keep]
    return {
        "keep": kept,
        "prune": [rec["name"] for rec in pruned],
        "reclaimed_bytes": sum(rec["size_bytes"] for rec in pruned),
    }


def _count(label: str, value: Any) -> None:
    if isinstance(value, bool) or not isinstance(value, int):
        raise TypeError(f"{label} must be an integer")
    if value < 0:
        raise ValueError(f"{label} must be zero or more")


def _records(artifacts: Any) -> list[dict[str, Any]]:
    if isinstance(artifacts, (str, bytes, Mapping)) or not isinstance(artifacts, Sequence):
        raise TypeError("artifacts must be a sequence of mappings")
    records = []
    seen: set[str] = set()
    for item in artifacts:
        rec = _record(item)
        if rec["name"] in seen:
            raise ValueError(f"duplicate artifact name: {rec['name']!r}")
        seen.add(rec["name"])
        records.append(rec)
    return records


def _record(item: Any) -> dict[str, Any]:
    if not isinstance(item, Mapping):
        raise TypeError("each artifact must be a mapping")
    name = item.get("name")
    if not isinstance(name, str):
        raise TypeError("artifact name must be a string")
    name = name.strip()
    if not name:
        raise ValueError("artifact name must not be empty")

    created = item.get("created_at")
    if not isinstance(created, datetime):
        raise TypeError(f"{name}: created_at must be a datetime")
    if created.utcoffset() is None:
        raise ValueError(f"{name}: created_at must be timezone-aware")

    size = item.get("size_bytes")
    if isinstance(size, bool) or not isinstance(size, int):
        raise TypeError(f"{name}: size_bytes must be an integer")
    if size < 0:
        raise ValueError(f"{name}: size_bytes must be zero or more")

    pinned = item.get("pinned", False)
    if not isinstance(pinned, bool):
        raise TypeError(f"{name}: pinned must be a boolean")

    return {
        "name": name,
        "when": created.astimezone(timezone.utc),
        "size_bytes": size,
        "pinned": pinned,
    }
