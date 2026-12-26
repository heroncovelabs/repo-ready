"""GFS (hourly/daily/weekly/monthly) retention planning for build artifacts.

``plan_retention`` classifies timestamped artifacts into a keep set and a
prune set.  For each granularity with a positive count, the newest artifact in
each of the most recent ``N`` distinct UTC buckets is kept:

- hourly:  ``(year, month, day, hour)``
- daily:   calendar date
- weekly:  ISO ``(year, week)``
- monthly: ``(year, month)``

Protected artifacts are never pruned: pinned artifacts, and the ``min_latest``
newest artifacts (a safety floor that applies even when every count is zero).
Timestamps must be timezone-aware; they are normalised to UTC before bucketing.
``RetentionPlan.reclaimed_bytes`` is the total size of the prune set.
"""

from __future__ import annotations

from dataclasses import dataclass
from datetime import datetime, timezone
from typing import Callable, Hashable, Iterable


@dataclass(frozen=True)
class Artifact:
    """A timestamped build artifact.  ``created_at`` must be timezone-aware."""

    name: str
    created_at: datetime
    size_bytes: int
    pinned: bool = False


@dataclass(frozen=True)
class RetentionPolicy:
    """Bucket counts and the latest-N safety floor (all non-negative)."""

    hourly: int = 0
    daily: int = 0
    weekly: int = 0
    monthly: int = 0
    min_latest: int = 1


@dataclass(frozen=True)
class RetentionPlan:
    """Result of a retention plan; ``keep`` and ``prune`` are sorted by name."""

    keep: tuple[str, ...]
    prune: tuple[str, ...]
    reclaimed_bytes: int


def _hour_key(dt: datetime) -> Hashable:
    return (dt.year, dt.month, dt.day, dt.hour)


def _day_key(dt: datetime) -> Hashable:
    return (dt.year, dt.month, dt.day)


def _week_key(dt: datetime) -> Hashable:
    iso = dt.isocalendar()
    return (iso[0], iso[1])


def _month_key(dt: datetime) -> Hashable:
    return (dt.year, dt.month)


_GRANULARITIES: tuple[tuple[str, Callable[[datetime], Hashable]], ...] = (
    ("hourly", _hour_key),
    ("daily", _day_key),
    ("weekly", _week_key),
    ("monthly", _month_key),
)


def _validate(artifacts: Iterable[Artifact], policy: RetentionPolicy) -> list[Artifact]:
    for field in ("hourly", "daily", "weekly", "monthly", "min_latest"):
        value = getattr(policy, field)
        if not isinstance(value, int) or isinstance(value, bool) or value < 0:
            raise ValueError(f"{field} must be a non-negative integer")

    items = list(artifacts)
    seen: set[str] = set()
    for art in items:
        if not isinstance(art.created_at, datetime) or art.created_at.tzinfo is None \
                or art.created_at.utcoffset() is None:
            raise ValueError(f"artifact {art.name!r} must have a timezone-aware created_at")
        if not isinstance(art.size_bytes, int) or isinstance(art.size_bytes, bool) \
                or art.size_bytes < 0:
            raise ValueError(f"artifact {art.name!r} must have a non-negative size_bytes")
        if art.name in seen:
            raise ValueError(f"duplicate artifact name {art.name!r}")
        seen.add(art.name)
    return items


def plan_retention(
    artifacts: Iterable[Artifact], policy: RetentionPolicy = RetentionPolicy()
) -> RetentionPlan:
    """Split ``artifacts`` into keep and prune sets according to ``policy``.

    Raises ``ValueError`` for negative or non-integer counts, naive timestamps,
    negative sizes, or duplicate artifact names.
    """
    items = _validate(artifacts, policy)
    # Newest first; name breaks ties so the result is deterministic.
    items.sort(key=lambda a: (-a.created_at.astimezone(timezone.utc).timestamp(), a.name))
    utc = {a.name: a.created_at.astimezone(timezone.utc) for a in items}

    keep: set[str] = {a.name for a in items if a.pinned}
    keep.update(a.name for a in items[: policy.min_latest])

    for label, key_fn in _GRANULARITIES:
        count = getattr(policy, label)
        if count <= 0:
            continue
        newest_per_bucket: dict[Hashable, str] = {}
        for art in items:  # newest first, so the first hit is the bucket's newest
            newest_per_bucket.setdefault(key_fn(utc[art.name]), art.name)
        # Buckets are ordered newest-first by their newest artifact.
        for bucket in list(newest_per_bucket)[:count]:
            keep.add(newest_per_bucket[bucket])

    prune = [a for a in items if a.name not in keep]
    kept = sorted(keep)
    pruned = sorted(a.name for a in prune)
    return RetentionPlan(
        keep=tuple(kept),
        prune=tuple(pruned),
        reclaimed_bytes=sum(a.size_bytes for a in prune),
    )
