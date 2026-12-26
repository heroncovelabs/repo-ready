"""Plan which timestamped build artifacts to keep under GFS retention.

``plan_retention`` classifies artifacts into a ``keep`` and a ``prune`` set.
Each artifact is a mapping with:

- ``name``: a non-empty, unique string;
- ``created_at``: a timezone-aware ``datetime`` (converted to UTC internally);
- ``size_bytes``: a non-negative integer;
- ``pinned``: optional bool; pinned artifacts are always kept.

A :class:`RetentionPolicy` sets how many hourly, daily, weekly and monthly
buckets to retain (UTC calendar buckets, ISO weeks for weekly) and a
``min_latest`` safety floor that always keeps the N newest artifacts.  In each
granularity the newest artifact of each of the most recent ``count`` buckets
is kept.

The result holds ``keep`` and ``prune`` (artifact names, newest first),
``reclaimed_bytes`` (total size of ``prune``) and ``reasons`` (for every kept
name, the list of why it is kept, in the order ``pinned``, ``latest``,
``hourly``, ``daily``, ``weekly``, ``monthly``).  Pinned and latest-floor
artifacts are never placed in ``prune``.
"""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from datetime import datetime, timezone
from typing import Any

__all__ = ["RetentionPolicy", "plan_retention"]

_UTC = timezone.utc


@dataclass(frozen=True)
class RetentionPolicy:
    """Bucket counts and safety floor for retention.

    All fields are non-negative integers (``bool`` is rejected).
    ``min_latest`` keeps that many newest artifacts regardless of the counts.
    """

    hourly: int = 0
    daily: int = 0
    weekly: int = 0
    monthly: int = 0
    min_latest: int = 1

    def __post_init__(self) -> None:
        for field in ("hourly", "daily", "weekly", "monthly", "min_latest"):
            value = getattr(self, field)
            if isinstance(value, bool) or not isinstance(value, int):
                raise TypeError(f"{field} must be an integer")
            if value < 0:
                raise ValueError(f"{field} must be non-negative")


@dataclass(frozen=True)
class _Item:
    name: str
    created: datetime
    size: int
    pinned: bool


def plan_retention(artifacts: Any, policy: RetentionPolicy | None = None) -> dict[str, Any]:
    """Classify artifacts into ``keep`` and ``prune`` sets.

    Raises ``TypeError`` for a non-sequence input, a non-mapping artifact, a
    non-datetime ``created_at``, a non-int ``size_bytes`` or a non-bool
    ``pinned``.  Raises ``ValueError`` for missing keys, empty or duplicate
    names, naive timestamps and negative sizes.
    """
    if policy is None:
        policy = RetentionPolicy()
    if not isinstance(policy, RetentionPolicy):
        raise TypeError("policy must be a RetentionPolicy")
    if isinstance(artifacts, (str, bytes, Mapping)) or not isinstance(artifacts, Sequence):
        raise TypeError("artifacts must be a sequence of mappings")

    items = [_artifact(raw) for raw in artifacts]
    names = [item.name for item in items]
    if len(set(names)) != len(names):
        raise ValueError("artifact names must be unique")

    # Newest first; the stable sort keeps name order for equal timestamps.
    items.sort(key=lambda item: item.name)
    items.sort(key=lambda item: item.created, reverse=True)

    reasons: dict[str, list[str]] = {item.name: [] for item in items}
    for item in items:
        if item.pinned:
            reasons[item.name].append("pinned")
    for item in items[: policy.min_latest]:
        reasons[item.name].append("latest")

    granularities = (
        ("hourly", policy.hourly, lambda d: (d.year, d.month, d.day, d.hour)),
        ("daily", policy.daily, lambda d: (d.year, d.month, d.day)),
        ("weekly", policy.weekly, lambda d: d.isocalendar()[:2]),
        ("monthly", policy.monthly, lambda d: (d.year, d.month)),
    )
    for label, count, bucket_of in granularities:
        if count == 0:
            continue
        # dict insertion order follows newest-first iteration of items.
        newest_per_bucket: dict[Any, _Item] = {}
        for item in items:
            newest_per_bucket.setdefault(bucket_of(item.created), item)
        for key in list(newest_per_bucket)[:count]:
            reasons[newest_per_bucket[key].name].append(label)

    keep = [item.name for item in items if reasons[item.name]]
    prune = [item.name for item in items if not reasons[item.name]]
    reclaimed = sum(item.size for item in items if not reasons[item.name])
    return {
        "keep": keep,
        "prune": prune,
        "reclaimed_bytes": reclaimed,
        "reasons": {name: reasons[name] for name in keep},
    }


def _artifact(raw: Any) -> _Item:
    if not isinstance(raw, Mapping):
        raise TypeError("each artifact must be a mapping")
    for key in ("name", "created_at", "size_bytes"):
        if key not in raw:
            raise ValueError(f"artifact is missing '{key}'")
    name = raw["name"]
    if not isinstance(name, str) or not name.strip():
        raise ValueError("artifact name must be a non-empty string")
    created = raw["created_at"]
    if not isinstance(created, datetime):
        raise TypeError(f"created_at of {name!r} must be a datetime")
    if created.tzinfo is None or created.utcoffset() is None:
        raise ValueError(f"created_at of {name!r} must be timezone-aware")
    size = raw["size_bytes"]
    if isinstance(size, bool) or not isinstance(size, int):
        raise TypeError(f"size_bytes of {name!r} must be an integer")
    if size < 0:
        raise ValueError(f"size_bytes of {name!r} must be non-negative")
    pinned = raw.get("pinned", False)
    if not isinstance(pinned, bool):
        raise TypeError(f"pinned of {name!r} must be a bool")
    return _Item(name=name, created=created.astimezone(_UTC), size=size, pinned=pinned)
