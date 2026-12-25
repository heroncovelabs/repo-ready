"""Plan which timestamped build artifacts to keep under GFS retention.

``plan_retention`` takes a sequence of artifact mappings::

    {"name": "build-42", "created_at": datetime(..., tzinfo=timezone.utc),
     "size_bytes": 1024, "pinned": False}

``pinned`` is optional and defaults to ``False``.  ``created_at`` must be a
timezone-aware ``datetime``; it is normalized to UTC before bucketing.

Retention is grandfather-father-son style.  Counts are measured from the
newest artifact backwards, in UTC:

- ``hourly``: keep the newest artifact in each of the ``hourly`` most recent
  distinct UTC hours;
- ``daily``: the same per UTC calendar day;
- ``weekly``: the same per ISO week (Monday to Sunday);
- ``monthly``: the same per UTC calendar month.

Independently of the counts, the newest ``latest`` artifacts (the safety
floor, default 1) and every pinned artifact are always kept, even when all
counts are zero.  Everything else is marked for pruning.

The result holds ``keep`` and ``prune`` (artifact names, newest first),
``protected`` (names kept by pin or by the latest floor), ``kept_bytes`` and
``reclaimed_bytes`` (total size of the pruned artifacts).

Malformed input raises ``TypeError`` (wrong type) or ``ValueError`` (wrong
value), e.g. negative counts, naive timestamps, or duplicate names.
"""

from __future__ import annotations

from collections.abc import Callable, Mapping, Sequence
from datetime import datetime, timezone
from typing import Any

__all__ = ["plan_retention"]

UTC = timezone.utc


def plan_retention(
    artifacts: Any,
    *,
    hourly: int = 0,
    daily: int = 0,
    weekly: int = 0,
    monthly: int = 0,
    latest: int = 1,
) -> dict[str, Any]:
    """Classify artifacts into keep and prune sets and report reclaimed bytes."""
    counts = {
        "hourly": _count("hourly", hourly),
        "daily": _count("daily", daily),
        "weekly": _count("weekly", weekly),
        "monthly": _count("monthly", monthly),
    }
    floor = _count("latest", latest)
    ordered = _records(artifacts)

    protected = {record["name"] for record in ordered[:floor]}
    protected.update(record["name"] for record in ordered if record["pinned"])

    keep = set(protected)
    for granularity, bucket_of in _BUCKETS:
        if counts[granularity]:
            keep |= _newest_per_bucket(ordered, bucket_of, counts[granularity])

    kept = [record for record in ordered if record["name"] in keep]
    pruned = [record for record in ordered if record["name"] not in keep]
    return {
        "keep": [record["name"] for record in kept],
        "prune": [record["name"] for record in pruned],
        "protected": [record["name"] for record in ordered if record["name"] in protected],
        "kept_bytes": sum(record["size_bytes"] for record in kept),
        "reclaimed_bytes": sum(record["size_bytes"] for record in pruned),
    }


def _bucket_hour(ts: datetime) -> tuple[int, ...]:
    return (ts.year, ts.month, ts.day, ts.hour)


def _bucket_day(ts: datetime) -> tuple[int, ...]:
    return (ts.year, ts.month, ts.day)


def _bucket_week(ts: datetime) -> tuple[int, ...]:
    iso_year, iso_week, _ = ts.isocalendar()
    return (iso_year, iso_week)


def _bucket_month(ts: datetime) -> tuple[int, ...]:
    return (ts.year, ts.month)


_BUCKETS: tuple[tuple[str, Callable[[datetime], tuple[int, ...]]], ...] = (
    ("hourly", _bucket_hour),
    ("daily", _bucket_day),
    ("weekly", _bucket_week),
    ("monthly", _bucket_month),
)


def _newest_per_bucket(
    ordered: list[dict[str, Any]],
    bucket_of: Callable[[datetime], tuple[int, ...]],
    count: int,
) -> set[str]:
    """Return the newest artifact of each of the ``count`` newest buckets."""
    newest: dict[tuple[int, ...], str] = {}
    for record in ordered:
        newest.setdefault(bucket_of(record["created_at"]), record["name"])
    chosen = sorted(newest, reverse=True)[:count]
    return {newest[bucket] for bucket in chosen}


def _count(label: str, value: Any) -> int:
    if isinstance(value, bool) or not isinstance(value, int):
        raise TypeError(f"{label} must be an int")
    if value < 0:
        raise ValueError(f"{label} must be >= 0, got {value}")
    return value


def _records(artifacts: Any) -> list[dict[str, Any]]:
    """Validate artifacts and return normalized records, newest first."""
    if isinstance(artifacts, (str, bytes)) or not isinstance(artifacts, Sequence):
        raise TypeError("artifacts must be a sequence of mappings")
    records: list[dict[str, Any]] = []
    seen: set[str] = set()
    for index, item in enumerate(artifacts):
        if not isinstance(item, Mapping):
            raise TypeError(f"artifact {index} must be a mapping")
        name = _name(item)
        if name in seen:
            raise ValueError(f"duplicate artifact name: {name!r}")
        seen.add(name)
        records.append(
            {
                "name": name,
                "created_at": _timestamp(item.get("created_at"), name),
                "size_bytes": _size(item.get("size_bytes"), name),
                "pinned": _pinned(item.get("pinned", False), name),
            }
        )
    records.sort(key=lambda record: (record["created_at"], record["name"]), reverse=True)
    return records


def _name(item: Mapping[str, Any]) -> str:
    name = item.get("name")
    if not isinstance(name, str):
        raise TypeError("artifact name must be a string")
    if not name.strip():
        raise ValueError("artifact name must not be empty")
    return name


def _timestamp(value: Any, name: str) -> datetime:
    if not isinstance(value, datetime):
        raise TypeError(f"{name}: created_at must be a datetime")
    if value.utcoffset() is None:
        raise ValueError(f"{name}: created_at must be timezone-aware")
    return value.astimezone(UTC)


def _size(value: Any, name: str) -> int:
    if isinstance(value, bool) or not isinstance(value, int):
        raise TypeError(f"{name}: size_bytes must be an int")
    if value < 0:
        raise ValueError(f"{name}: size_bytes must be >= 0")
    return value


def _pinned(value: Any, name: str) -> bool:
    if not isinstance(value, bool):
        raise TypeError(f"{name}: pinned must be a bool")
    return value
