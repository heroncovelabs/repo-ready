"""Plan which timestamped build artifacts to keep under GFS retention.

``plan_retention`` takes a sequence of artifacts, each a mapping::

    {"name": "build-42", "timestamp": aware_datetime, "size_bytes": 1024, "pinned": False}

``pinned`` is optional and defaults to ``False``.  Timestamps must be
timezone-aware; they are converted to UTC before bucketing, so bucket
boundaries are UTC midnight, UTC top-of-hour, ISO weeks (Monday start) and
calendar months.

Retention keeps, for each granularity (``hourly``, ``daily``, ``weekly``,
``monthly``), the newest unpinned artifact of each of the newest N buckets that
contain artifacts.  ``keep_latest`` is a safety floor: the newest that many
artifacts are always kept, even when every count is zero.  Pinned artifacts are
always kept and do not consume bucket slots.

The result holds ``keep`` (newest first, each with its ``reasons``), ``prune``
(newest first), ``kept_bytes`` and ``reclaimed_bytes`` (the total size of the
pruned artifacts).  No artifact that is pinned or protected by the floor is
ever listed in ``prune``.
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
    keep_latest: int = 1,
) -> dict[str, Any]:
    """Classify artifacts into ``keep`` and ``prune`` sets.

    Raises ``TypeError`` for wrongly typed arguments or artifacts, and
    ``ValueError`` for negative counts, empty or duplicate names, naive
    timestamps and negative sizes.
    """
    counts = {
        "hourly": hourly,
        "daily": daily,
        "weekly": weekly,
        "monthly": monthly,
    }
    for label, value in counts.items():
        _validate_count(label, value)
    _validate_count("keep_latest", keep_latest)

    items = _normalize(artifacts)
    ordered = sorted(items, key=lambda item: (item["timestamp"], item["name"]), reverse=True)

    reasons: dict[str, list[str]] = {}

    def mark(item: dict[str, Any], reason: str) -> None:
        reasons.setdefault(item["name"], []).append(reason)

    for item in ordered[:keep_latest]:
        mark(item, "latest")
    for item in ordered:
        if item["pinned"]:
            mark(item, "pinned")

    unpinned = [item for item in ordered if not item["pinned"]]
    for granularity in _GRANULARITIES:
        limit = counts[granularity]
        if limit == 0:
            continue
        newest_by_bucket: dict[tuple[int, ...], dict[str, Any]] = {}
        for item in unpinned:  # newest first, so the first hit is the newest
            key = _bucket(item["timestamp"], granularity)
            newest_by_bucket.setdefault(key, item)
        for key in sorted(newest_by_bucket, reverse=True)[:limit]:
            mark(newest_by_bucket[key], granularity)

    keep = []
    prune = []
    for item in ordered:
        if item["name"] in reasons:
            keep.append(
                {
                    "name": item["name"],
                    "timestamp": item["timestamp"],
                    "size_bytes": item["size_bytes"],
                    "reasons": list(reasons[item["name"]]),
                }
            )
        else:
            prune.append(
                {
                    "name": item["name"],
                    "timestamp": item["timestamp"],
                    "size_bytes": item["size_bytes"],
                }
            )

    return {
        "keep": keep,
        "prune": prune,
        "kept_bytes": sum(entry["size_bytes"] for entry in keep),
        "reclaimed_bytes": sum(entry["size_bytes"] for entry in prune),
    }


def _is_int(value: Any) -> bool:
    return isinstance(value, int) and not isinstance(value, bool)


def _validate_count(label: str, value: Any) -> None:
    if not _is_int(value):
        raise TypeError(f"{label} must be an int")
    if value < 0:
        raise ValueError(f"{label} must be >= 0")


def _normalize(artifacts: Any) -> list[dict[str, Any]]:
    if isinstance(artifacts, (str, bytes, Mapping)) or not isinstance(artifacts, Sequence):
        raise TypeError("artifacts must be a sequence of mappings")
    items: list[dict[str, Any]] = []
    seen: set[str] = set()
    for raw in artifacts:
        if not isinstance(raw, Mapping):
            raise TypeError("each artifact must be a mapping")
        name = raw.get("name")
        if not isinstance(name, str) or not name.strip():
            raise ValueError("artifact name must be a non-empty string")
        if name in seen:
            raise ValueError(f"duplicate artifact name: {name!r}")
        seen.add(name)

        timestamp = raw.get("timestamp")
        if not isinstance(timestamp, datetime):
            raise TypeError(f"timestamp of {name!r} must be a datetime")
        if timestamp.utcoffset() is None:
            raise ValueError(f"timestamp of {name!r} must be timezone-aware")

        size = raw.get("size_bytes")
        if not _is_int(size):
            raise TypeError(f"size_bytes of {name!r} must be an int")
        if size < 0:
            raise ValueError(f"size_bytes of {name!r} must be >= 0")

        pinned = raw.get("pinned", False)
        if not isinstance(pinned, bool):
            raise TypeError(f"pinned of {name!r} must be a bool")

        items.append(
            {
                "name": name,
                "timestamp": timestamp.astimezone(timezone.utc),
                "size_bytes": size,
                "pinned": pinned,
            }
        )
    return items


def _bucket(moment: datetime, granularity: str) -> tuple[int, ...]:
    """Return the sortable bucket key of a UTC ``moment``."""
    if granularity == "hourly":
        return (moment.year, moment.month, moment.day, moment.hour)
    if granularity == "daily":
        return (moment.year, moment.month, moment.day)
    if granularity == "weekly":
        iso = moment.isocalendar()
        return (iso[0], iso[1])
    return (moment.year, moment.month)
