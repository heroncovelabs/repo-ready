"""Plan which timestamped build artifacts to keep under GFS retention.

``plan_retention`` classifies artifacts into a ``keep`` and a ``prune`` set.
Grandfather-father-son (GFS) rules keep the newest artifact in each of the
most recent ``hourly`` hours, ``daily`` days, ``weekly`` ISO weeks and
``monthly`` months (all in UTC).  Two protections always apply, whatever the
counts are:

- artifacts with ``pinned=True`` are never pruned;
- the newest ``min_latest`` artifacts form a safety floor and are never pruned.

Timestamps must be timezone-aware; they are normalised to UTC before bucketing.
Results are deterministic and sorted oldest first by ``(created_at, name)``.
"""

from __future__ import annotations

from dataclasses import dataclass
from datetime import datetime, timezone
from typing import Callable, Hashable


@dataclass(frozen=True)
class Artifact:
    """A build artifact with a timezone-aware creation time and size in bytes."""

    name: str
    created_at: datetime
    size_bytes: int
    pinned: bool = False

    def __post_init__(self) -> None:
        if not self.name:
            raise ValueError("artifact name must be non-empty")
        if self.created_at.tzinfo is None or self.created_at.utcoffset() is None:
            raise ValueError(f"artifact {self.name!r} has a naive timestamp; timezone-aware required")
        if isinstance(self.size_bytes, bool) or not isinstance(self.size_bytes, int):
            raise TypeError("size_bytes must be an int")
        if self.size_bytes < 0:
            raise ValueError("size_bytes must be non-negative")


@dataclass(frozen=True)
class RetentionPolicy:
    """How many hourly/daily/weekly/monthly buckets to keep, and the latest-N floor."""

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
    """Result of ``plan_retention``: disjoint keep and prune sets."""

    keep: tuple[Artifact, ...] = ()
    prune: tuple[Artifact, ...] = ()

    @property
    def reclaimed_bytes(self) -> int:
        """Total size in bytes of the artifacts marked for deletion."""
        return sum(artifact.size_bytes for artifact in self.prune)


def _hour_key(moment: datetime) -> Hashable:
    return (moment.year, moment.month, moment.day, moment.hour)


def _day_key(moment: datetime) -> Hashable:
    return (moment.year, moment.month, moment.day)


def _week_key(moment: datetime) -> Hashable:
    iso = moment.isocalendar()
    return (iso[0], iso[1])


def _month_key(moment: datetime) -> Hashable:
    return (moment.year, moment.month)


def _keep_buckets(
    newest_first: list[Artifact],
    key_fn: Callable[[datetime], Hashable],
    count: int,
    keep: set[int],
) -> None:
    """Keep the newest artifact of each of the ``count`` most recent buckets."""
    seen: set[Hashable] = set()
    for index, artifact in enumerate(newest_first):
        key = key_fn(artifact.created_at.astimezone(timezone.utc))
        if key in seen:
            continue
        if len(seen) == count:
            break
        seen.add(key)
        keep.add(index)


def plan_retention(artifacts: list[Artifact] | tuple[Artifact, ...], policy: RetentionPolicy) -> RetentionPlan:
    """Split ``artifacts`` into keep and prune sets according to ``policy``.

    Raises ``ValueError`` when two artifacts share a name.
    """
    names = [artifact.name for artifact in artifacts]
    if len(set(names)) != len(names):
        raise ValueError("artifact names must be unique")

    # Compare instants, not wall-clock fields, so any aware offset works.
    newest_first = sorted(artifacts, key=lambda a: (a.created_at, a.name), reverse=True)

    keep: set[int] = set()
    for index, artifact in enumerate(newest_first):
        if artifact.pinned:
            keep.add(index)
    keep.update(range(min(policy.min_latest, len(newest_first))))

    _keep_buckets(newest_first, _hour_key, policy.hourly, keep)
    _keep_buckets(newest_first, _day_key, policy.daily, keep)
    _keep_buckets(newest_first, _week_key, policy.weekly, keep)
    _keep_buckets(newest_first, _month_key, policy.monthly, keep)

    kept = []
    pruned = []
    for index in range(len(newest_first) - 1, -1, -1):
        (kept if index in keep else pruned).append(newest_first[index])
    return RetentionPlan(keep=tuple(kept), prune=tuple(pruned))
