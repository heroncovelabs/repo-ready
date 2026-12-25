"""Plan which timestamped build artifacts to keep under a GFS retention policy.

``plan_retention`` takes artifacts shaped like::

    {"name": "build-42", "created_at": datetime(..., tzinfo=timezone.utc),
     "size_bytes": 1024, "pinned": False}

``pinned`` is optional and defaults to ``False``.  Timestamps must be
timezone-aware; they are compared and bucketed in UTC.

Keep rules (an artifact is kept when at least one rule selects it):

- ``pinned``: artifacts with ``pinned`` true are always kept.
- ``min_latest``: the newest ``min_latest`` artifacts are always kept, even
  when every retention count is zero.
- ``hourly`` / ``daily`` / ``weekly`` / ``monthly``: for each granularity the
  newest artifact of each of the most recent ``N`` distinct UTC buckets (hour,
  date, ISO week, calendar month) is kept.

Every artifact lands in exactly one of ``keep`` or ``prune``.  Both lists are
ordered newest first (ties broken by name).  ``reclaimed_bytes`` is the total
size of the pruned artifacts and ``kept_bytes`` the total size of the kept ones.
"""

from __future__ import annotations

from collections.abc import Iterable, Mapping
from datetime import datetime, timezone
from typing import Any

__all__ = ["plan_retention"]

_BUCKET_KINDS = ("hourly", "daily", "weekly", "monthly")


def plan_retention(
    artifacts: Any,
    *,
    hourly: int = 0,
    daily: int = 0,
    weekly: int = 0,
    monthly: int = 0,
    min_latest: int = 1,
) -> dict[str, Any]:
    """Classify ``artifacts`` into keep and prune sets.

    Returns a dict with ``keep`` and ``prune`` (lists of artifact names, newest
    first), ``reasons`` (mapping of each kept name to its sorted list of rules
    that kept it: ``pinned``, ``latest``, ``hourly``, ``daily``, ``weekly``,
    ``monthly``), ``reclaimed_bytes`` and ``kept_bytes``.

    Raises ``TypeError`` for wrongly typed input and ``ValueError`` for empty
    or out-of-range values (negative counts or sizes, naive timestamps,
    blank or duplicate names).
    """
    counts = {
        "hourly": _count("hourly", hourly),
        "daily": _count("daily", daily),
        "weekly": _count("weekly", weekly),
        "monthly": _count("monthly", monthly),
    }
    floor = _count("min_latest", min_latest)
    records = _records(artifacts)

    reasons: dict[str, set[str]] = {record["name"]: set() for record in records}
    for index, record in enumerate(records):
        if record["pinned"]:
            reasons[record["name"]].add("pinned")
        if index < floor:
            reasons[record["name"]].add("latest")

    for kind in _BUCKET_KINDS:
        wanted = counts[kind]
        if wanted == 0:
            continue
        seen: set[Any] = set()
        for record in records:
            key = _bucket(kind, record["created_at"])
            if key in seen:
                continue
            if len(seen) >= wanted:
                break
            seen.add(key)
            reasons[record["name"]].add(kind)

    keep: list[str] = []
    prune: list[str] = []
    kept_bytes = 0
    reclaimed_bytes = 0
    for record in records:
        if reasons[record["name"]]:
            keep.append(record["name"])
            kept_bytes += record["size_bytes"]
        else:
            prune.append(record["name"])
            reclaimed_bytes += record["size_bytes"]

    return {
        "keep": keep,
        "prune": prune,
        "reasons": {name: sorted(reasons[name]) for name in keep},
        "reclaimed_bytes": reclaimed_bytes,
        "kept_bytes": kept_bytes,
    }


def _count(label: str, value: Any) -> int:
    if isinstance(value, bool) or not isinstance(value, int):
        raise TypeError(f"{label} must be an int, got {type(value).__name__}")
    if value < 0:
        raise ValueError(f"{label} must be >= 0, got {value}")
    return value


def _records(artifacts: Any) -> list[dict[str, Any]]:
    if isinstance(artifacts, (str, bytes, Mapping)) or not isinstance(artifacts, Iterable):
        raise TypeError("artifacts must be an iterable of mappings")
    records: list[dict[str, Any]] = []
    names: set[str] = set()
    for item in artifacts:
        if not isinstance(item, Mapping):
            raise TypeError("each artifact must be a mapping")
        name = item.get("name")
        if not isinstance(name, str) or not name.strip():
            raise ValueError("artifact name must be a non-empty string")
        if name in names:
            raise ValueError(f"duplicate artifact name: {name!r}")
        names.add(name)
        created_at = item.get("created_at")
        if not isinstance(created_at, datetime):
            raise TypeError(f"{name}: created_at must be a datetime")
        if created_at.utcoffset() is None:
            raise ValueError(f"{name}: created_at must be timezone-aware")
        size = item.get("size_bytes")
        if isinstance(size, bool) or not isinstance(size, int):
            raise TypeError(f"{name}: size_bytes must be an int")
        if size < 0:
            raise ValueError(f"{name}: size_bytes must be >= 0")
        pinned = item.get("pinned", False)
        if not isinstance(pinned, bool):
            raise TypeError(f"{name}: pinned must be a bool")
        records.append(
            {
                "name": name,
                "created_at": created_at.astimezone(timezone.utc),
                "size_bytes": size,
                "pinned": pinned,
            }
        )
    # Newest first; ties broken by name so the plan is independent of input order.
    records.sort(key=lambda record: record["name"])
    records.sort(key=lambda record: record["created_at"], reverse=True)
    return records


def _bucket(kind: str, moment: datetime) -> Any:
    if kind == "hourly":
        return moment.replace(minute=0, second=0, microsecond=0)
    if kind == "daily":
        return moment.date()
    if kind == "weekly":
        iso_year, iso_week, _ = moment.isocalendar()
        return (iso_year, iso_week)
    return (moment.year, moment.month)
