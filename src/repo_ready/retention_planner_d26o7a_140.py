"""GFS (grandfather-father-son) retention planner for timestamped build artifacts.

``plan_retention`` classifies artifacts into a keep set and a prune set:

- The newest ``hourly`` distinct UTC hours, ``daily`` distinct UTC days,
  ``weekly`` distinct ISO weeks and ``monthly`` distinct UTC months each keep
  their most recent artifact.
- Every artifact marked ``pinned`` is always kept.
- The ``min_latest`` most recent artifacts are always kept (safety floor),
  even when all retention counts are zero.

Timestamps must be timezone-aware; they are normalised to UTC before bucketing,
so bucket boundaries are UTC midnight/hour/week/month boundaries.  Naive
datetimes are rejected rather than guessed at.

The plan reports reclaimed bytes (the sum of sizes of pruned artifacts) and
guarantees that no pinned or floor-protected artifact appears in the prune set.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from datetime import datetime, timedelta, timezone
from typing import Iterable, List, Optional, Set, Tuple

__all__ = [
    "Artifact",
    "RetentionPolicy",
    "RetentionPlan",
    "plan_retention",
]


@dataclass(frozen=True)
class Artifact:
    """A timestamped build artifact.

    ``created_at`` must be timezone-aware.  ``size_bytes`` must be non-negative.
    """

    name: str
    created_at: datetime
    size_bytes: int = 0
    pinned: bool = False

    def __post_init__(self) -> None:
        if not isinstance(self.created_at, datetime):
            raise TypeError("created_at must be a datetime")
        if self.created_at.tzinfo is None or self.created_at.utcoffset() is None:
            raise ValueError(f"artifact {self.name!r}: created_at must be timezone-aware")
        if self.size_bytes < 0:
            raise ValueError(f"artifact {self.name!r}: size_bytes must be >= 0")


@dataclass(frozen=True)
class RetentionPolicy:
    """Retention counts per GFS tier plus the latest-N safety floor."""

    hourly: int = 0
    daily: int = 0
    weekly: int = 0
    monthly: int = 0
    min_latest: int = 1

    def __post_init__(self) -> None:
        for field_name in ("hourly", "daily", "weekly", "monthly", "min_latest"):
            value = getattr(self, field_name)
            if not isinstance(value, int) or isinstance(value, bool) or value < 0:
                raise ValueError(f"{field_name} must be a non-negative integer")


@dataclass(frozen=True)
class RetentionPlan:
    """Result of planning: artifacts to keep and to prune, sorted newest first."""

    keep: Tuple[Artifact, ...]
    prune: Tuple[Artifact, ...]
    reclaimed_bytes: int = field(default=0)

    @property
    def keep_names(self) -> List[str]:
        return [a.name for a in self.keep]

    @property
    def prune_names(self) -> List[str]:
        return [a.name for a in self.prune]


def _utc(ts: datetime) -> datetime:
    return ts.astimezone(timezone.utc)


def _bucket_keys(ts: datetime) -> Tuple[Tuple[int, ...], Tuple[int, ...], Tuple[int, int], Tuple[int, int]]:
    hour = (ts.year, ts.month, ts.day, ts.hour)
    day = (ts.year, ts.month, ts.day)
    iso_year, iso_week, _ = ts.isocalendar()
    week = (iso_year, iso_week)
    month = (ts.year, ts.month)
    return hour, day, week, month


def _select_tier(ordered: List[Artifact], keyer, count: int) -> Set[str]:
    """Keep the newest artifact of each of the ``count`` most recent buckets."""
    selected: Set[str] = set()
    if count == 0:
        return selected
    seen: List = []
    for artifact in ordered:
        key = keyer(_utc(artifact.created_at))
        if key in seen:
            continue
        seen.append(key)
        selected.add(artifact.name)
        if len(seen) >= count:
            break
    return selected


def plan_retention(
    artifacts: Iterable[Artifact],
    policy: Optional[RetentionPolicy] = None,
) -> RetentionPlan:
    """Split ``artifacts`` into keep and prune sets under ``policy``.

    Artifacts are identified by ``name``; names must be unique.
    """
    policy = policy or RetentionPolicy()
    items = list(artifacts)
    names = [a.name for a in items]
    if len(set(names)) != len(names):
        raise ValueError("artifact names must be unique")

    # Newest first; name as tie-breaker keeps output deterministic.
    ordered = sorted(items, key=lambda a: (_utc(a.created_at), a.name), reverse=True)

    keep_names: Set[str] = set()
    keep_names.update(a.name for a in ordered if a.pinned)
    keep_names.update(a.name for a in ordered[: policy.min_latest])

    tiers = (policy.hourly, policy.daily, policy.weekly, policy.monthly)
    for index, count in enumerate(tiers):
        keep_names |= _select_tier(ordered, lambda ts, i=index: _bucket_keys(ts)[i], count)

    keep = tuple(a for a in ordered if a.name in keep_names)
    prune = tuple(a for a in ordered if a.name not in keep_names)
    reclaimed = sum(a.size_bytes for a in prune)
    return RetentionPlan(keep=keep, prune=prune, reclaimed_bytes=reclaimed)
