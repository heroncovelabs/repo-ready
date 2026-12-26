"""GFS (hourly/daily/weekly/monthly) retention planning for build artifacts.

``plan_retention`` classifies timestamped artifacts into a keep set and a
prune set.  It never deletes anything itself.

Rules, applied in this order:

1. Pinned artifacts are always kept.
2. The ``min_latest`` newest artifacts are always kept (safety floor), even
   when every retention count is zero.
3. For each granularity (hourly, daily, weekly, monthly) with count ``N``, the
   newest artifact of each of the ``N`` most recent distinct UTC buckets is
   kept.  Buckets are calendar buckets in UTC:

   - hour: ``YYYY-MM-DD HH``
   - day: calendar date
   - week: ISO year and ISO week number (weeks start on Monday)
   - month: calendar year and month

Timestamps must be timezone-aware; they are normalised to UTC.  Naive
datetimes are rejected rather than guessed at.  Results are sorted, so the
same inputs always produce the same plan.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from datetime import datetime, timezone
from typing import Callable, Dict, Iterable, List, Sequence, Tuple

__all__ = [
    "Artifact",
    "RetentionPolicy",
    "RetentionPlan",
    "plan_retention",
    "bucket_key",
]


@dataclass(frozen=True)
class Artifact:
    """A timestamped build artifact.

    ``created_at`` must be timezone-aware.  ``size_bytes`` is the on-disk size
    that would be reclaimed on deletion.  ``pinned`` marks a safety pin.
    """

    name: str
    created_at: datetime
    size_bytes: int = 0
    pinned: bool = False

    def __post_init__(self) -> None:
        if not self.name:
            raise ValueError("artifact name must be non-empty")
        if not isinstance(self.created_at, datetime):
            raise TypeError("created_at must be a datetime")
        if self.created_at.tzinfo is None or self.created_at.utcoffset() is None:
            raise ValueError(f"created_at for {self.name!r} must be timezone-aware")
        if isinstance(self.size_bytes, bool) or not isinstance(self.size_bytes, int):
            raise TypeError("size_bytes must be an int")
        if self.size_bytes < 0:
            raise ValueError("size_bytes must be >= 0")

    @property
    def utc_time(self) -> datetime:
        return self.created_at.astimezone(timezone.utc)


@dataclass(frozen=True)
class RetentionPolicy:
    """Number of recent buckets to keep per granularity, plus a latest-N floor."""

    hourly: int = 0
    daily: int = 0
    weekly: int = 0
    monthly: int = 0
    min_latest: int = 1

    def __post_init__(self) -> None:
        for label in ("hourly", "daily", "weekly", "monthly", "min_latest"):
            value = getattr(self, label)
            if isinstance(value, bool) or not isinstance(value, int):
                raise TypeError(f"{label} must be an int")
            if value < 0:
                raise ValueError(f"{label} must be >= 0")


@dataclass(frozen=True)
class RetentionPlan:
    """Result of ``plan_retention``.

    ``keep`` and ``prune`` are sorted by ``(created_at UTC, name)``.
    ``protected`` is the subset of ``keep`` that is kept by pin or latest-N
    floor rather than by a GFS bucket.  ``reclaimed_bytes`` is the total size
    of ``prune``.
    """

    keep: Tuple[Artifact, ...]
    prune: Tuple[Artifact, ...]
    protected: Tuple[Artifact, ...]
    reclaimed_bytes: int = field(default=0)

    @property
    def keep_names(self) -> Tuple[str, ...]:
        return tuple(a.name for a in self.keep)

    @property
    def prune_names(self) -> Tuple[str, ...]:
        return tuple(a.name for a in self.prune)


def _hour_key(t: datetime) -> tuple:
    return (t.year, t.month, t.day, t.hour)


def _day_key(t: datetime) -> tuple:
    return (t.year, t.month, t.day)


def _week_key(t: datetime) -> tuple:
    iso_year, iso_week, _ = t.isocalendar()
    return (iso_year, iso_week)


def _month_key(t: datetime) -> tuple:
    return (t.year, t.month)


_GRANULARITIES: Dict[str, Callable[[datetime], tuple]] = {
    "hourly": _hour_key,
    "daily": _day_key,
    "weekly": _week_key,
    "monthly": _month_key,
}


def bucket_key(granularity: str, created_at: datetime) -> tuple:
    """Return the UTC bucket identifier for ``created_at`` at ``granularity``."""
    if granularity not in _GRANULARITIES:
        raise ValueError(f"unknown granularity {granularity!r}")
    if created_at.tzinfo is None or created_at.utcoffset() is None:
        raise ValueError("created_at must be timezone-aware")
    return _GRANULARITIES[granularity](created_at.astimezone(timezone.utc))


def _sort_key(a: Artifact) -> tuple:
    return (a.utc_time, a.name)


def _gfs_keep_names(
    ordered_newest_first: Sequence[Artifact], granularity: str, count: int
) -> set:
    """Names of the newest artifact in each of the ``count`` most recent buckets."""
    keep: set = set()
    if count <= 0:
        return keep
    seen_buckets: List[tuple] = []
    for artifact in ordered_newest_first:
        key = bucket_key(granularity, artifact.created_at)
        if key in seen_buckets:
            continue
        seen_buckets.append(key)
        keep.add(artifact.name)
        if len(seen_buckets) >= count:
            break
    return keep


def plan_retention(
    artifacts: Iterable[Artifact], policy: RetentionPolicy
) -> RetentionPlan:
    """Split ``artifacts`` into keep and prune sets according to ``policy``.

    Raises ``ValueError`` on duplicate artifact names.  Never marks a pinned
    or latest-N protected artifact for pruning.
    """
    items = list(artifacts)
    names = [a.name for a in items]
    if len(set(names)) != len(names):
        raise ValueError("duplicate artifact names")

    newest_first = sorted(items, key=_sort_key, reverse=True)

    protected_names = {a.name for a in newest_first if a.pinned}
    protected_names |= {a.name for a in newest_first[: policy.min_latest]}

    gfs_names: set = set()
    counts = {
        "hourly": policy.hourly,
        "daily": policy.daily,
        "weekly": policy.weekly,
        "monthly": policy.monthly,
    }
    for granularity, count in counts.items():
        gfs_names |= _gfs_keep_names(newest_first, granularity, count)

    keep_names = protected_names | gfs_names
    keep = sorted((a for a in items if a.name in keep_names), key=_sort_key)
    prune = sorted((a for a in items if a.name not in keep_names), key=_sort_key)
    protected = sorted(
        (a for a in items if a.name in protected_names), key=_sort_key
    )

    plan = RetentionPlan(
        keep=tuple(keep),
        prune=tuple(prune),
        protected=tuple(protected),
        reclaimed_bytes=sum(a.size_bytes for a in prune),
    )
    _check_invariants(plan, protected_names)
    return plan


def _check_invariants(plan: RetentionPlan, protected_names: set) -> None:
    prune_names = {a.name for a in plan.prune}
    if prune_names & protected_names:
        raise RuntimeError("protected artifact selected for pruning")
    if plan.reclaimed_bytes != sum(a.size_bytes for a in plan.prune):
        raise RuntimeError("reclaimed byte accounting mismatch")
