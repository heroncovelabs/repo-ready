"""Plan which timestamped build artifacts to keep under GFS retention.

``plan_retention`` splits artifacts into a keep set and a prune set using
grandfather-father-son buckets evaluated in UTC:

- ``hourly``: keep the newest artifact in each of the newest ``hourly``
  distinct UTC hours;
- ``daily``: the same, bucketed by UTC calendar day;
- ``weekly``: the same, bucketed by ISO week (Monday start);
- ``monthly``: the same, bucketed by UTC calendar month.

On top of those buckets the plan always keeps every pinned artifact and the
newest ``min_latest`` artifacts (the safety floor), even when all bucket counts
are zero.  Nothing that is kept is ever marked for pruning.

Timestamps must be timezone-aware; naive datetimes are rejected rather than
guessed at.  ``RetentionPlan.reclaimed_bytes`` is the total size of the prune
set.  Ordering is deterministic: newest first, ties broken by name.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from datetime import datetime, timezone
from typing import Callable, Hashable, Iterable

__all__ = [
    "Artifact",
    "RetentionPolicy",
    "RetentionPlan",
    "plan_retention",
]


@dataclass(frozen=True)
class Artifact:
    """A build artifact with a timezone-aware creation timestamp."""

    name: str
    created_at: datetime
    size_bytes: int = 0
    pinned: bool = False

    def __post_init__(self) -> None:
        if not isinstance(self.name, str) or not self.name:
            raise ValueError("artifact name must be a non-empty string")
        if not isinstance(self.created_at, datetime):
            raise TypeError("created_at must be a datetime")
        if self.created_at.tzinfo is None or self.created_at.utcoffset() is None:
            raise ValueError(f"created_at for {self.name!r} must be timezone-aware")
        if isinstance(self.size_bytes, bool) or not isinstance(self.size_bytes, int):
            raise TypeError("size_bytes must be an int")
        if self.size_bytes < 0:
            raise ValueError("size_bytes must be non-negative")


@dataclass(frozen=True)
class RetentionPolicy:
    """Bucket counts and safety floor for ``plan_retention``."""

    hourly: int = 0
    daily: int = 0
    weekly: int = 0
    monthly: int = 0
    min_latest: int = 1

    def __post_init__(self) -> None:
        for field_name in ("hourly", "daily", "weekly", "monthly", "min_latest"):
            value = getattr(self, field_name)
            if isinstance(value, bool) or not isinstance(value, int):
                raise TypeError(f"{field_name} must be an int")
            if value < 0:
                raise ValueError(f"{field_name} must be non-negative")


@dataclass(frozen=True)
class RetentionPlan:
    """Result of ``plan_retention``; both tuples are newest first."""

    keep: tuple[Artifact, ...] = field(default_factory=tuple)
    prune: tuple[Artifact, ...] = field(default_factory=tuple)

    @property
    def reclaimed_bytes(self) -> int:
        return sum(artifact.size_bytes for artifact in self.prune)


def _hour_key(moment: datetime) -> Hashable:
    return (moment.year, moment.month, moment.day, moment.hour)


def _day_key(moment: datetime) -> Hashable:
    return (moment.year, moment.month, moment.day)


def _week_key(moment: datetime) -> Hashable:
    iso_year, iso_week, _ = moment.isocalendar()
    return (iso_year, iso_week)


def _month_key(moment: datetime) -> Hashable:
    return (moment.year, moment.month)


def _bucket_keep(
    newest_first: list[Artifact],
    key: Callable[[datetime], Hashable],
    count: int,
) -> set[str]:
    """Names of the newest artifact in each of the newest ``count`` buckets."""
    if count <= 0:
        return set()
    newest_in_bucket: dict[Hashable, str] = {}
    for artifact in newest_first:
        moment = artifact.created_at.astimezone(timezone.utc)
        newest_in_bucket.setdefault(key(moment), artifact.name)
    # dict preserves insertion order, which is newest-first.
    return set(list(newest_in_bucket.values())[:count])


def plan_retention(
    artifacts: Iterable[Artifact],
    policy: RetentionPolicy | None = None,
) -> RetentionPlan:
    """Split ``artifacts`` into keep and prune sets under ``policy``.

    Pinned artifacts and the newest ``policy.min_latest`` artifacts are always
    kept. Artifact names must be unique.
    """
    if policy is None:
        policy = RetentionPolicy()
    items = list(artifacts)

    names = [artifact.name for artifact in items]
    if len(set(names)) != len(names):
        raise ValueError("artifact names must be unique")

    newest_first = sorted(
        items,
        key=lambda a: (a.created_at.astimezone(timezone.utc), a.name),
        reverse=True,
    )

    protected: set[str] = {a.name for a in newest_first if a.pinned}
    protected.update(a.name for a in newest_first[: policy.min_latest])
    protected |= _bucket_keep(newest_first, _hour_key, policy.hourly)
    protected |= _bucket_keep(newest_first, _day_key, policy.daily)
    protected |= _bucket_keep(newest_first, _week_key, policy.weekly)
    protected |= _bucket_keep(newest_first, _month_key, policy.monthly)

    keep = tuple(a for a in newest_first if a.name in protected)
    prune = tuple(a for a in newest_first if a.name not in protected)
    return RetentionPlan(keep=keep, prune=prune)
