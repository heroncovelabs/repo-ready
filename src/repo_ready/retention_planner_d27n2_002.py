"""GFS (hourly/daily/weekly/monthly) retention planning for build artifacts.

``plan_retention`` classifies timestamped artifacts into ``keep`` and
``prune`` sets. Bucketing is done in UTC:

- hourly: the newest artifact in each of the ``hourly`` most recent hour buckets;
- daily: the newest artifact in each of the ``daily`` most recent calendar days;
- weekly: the newest artifact in each of the ``weekly`` most recent ISO weeks;
- monthly: the newest artifact in each of the ``monthly`` most recent months.

On top of the GFS counts, two protections always apply:

- artifacts marked ``pinned`` are never pruned;
- the ``min_latest`` newest artifacts are always kept (safety floor), even when
  every retention count is zero.

Timestamps must be timezone-aware; naive datetimes are rejected rather than
guessed at. Nothing is deleted here: the plan only reports what would be pruned
and how many bytes that would reclaim.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from datetime import datetime, timezone
from typing import Iterable, Sequence

__all__ = [
    "Artifact",
    "RetentionPolicy",
    "RetentionPlan",
    "plan_retention",
]


@dataclass(frozen=True)
class Artifact:
    """A timestamped build artifact.

    ``timestamp`` must be timezone-aware. ``size_bytes`` must be non-negative.
    """

    name: str
    timestamp: datetime
    size_bytes: int = 0
    pinned: bool = False

    def __post_init__(self) -> None:
        if not isinstance(self.timestamp, datetime):
            raise TypeError("timestamp must be a datetime")
        if self.timestamp.tzinfo is None or self.timestamp.utcoffset() is None:
            raise ValueError(f"artifact {self.name!r} has a naive timestamp; timezone-aware required")
        if self.size_bytes < 0:
            raise ValueError(f"artifact {self.name!r} has negative size_bytes")


@dataclass(frozen=True)
class RetentionPolicy:
    """GFS retention counts plus the latest-N safety floor (all non-negative)."""

    hourly: int = 0
    daily: int = 0
    weekly: int = 0
    monthly: int = 0
    min_latest: int = 1

    def __post_init__(self) -> None:
        for field_name in ("hourly", "daily", "weekly", "monthly", "min_latest"):
            if getattr(self, field_name) < 0:
                raise ValueError(f"{field_name} must be non-negative")


@dataclass(frozen=True)
class RetentionPlan:
    """Result of planning. ``keep`` and ``prune`` are sorted by (timestamp, name)."""

    keep: tuple[Artifact, ...] = ()
    prune: tuple[Artifact, ...] = ()
    reclaimed_bytes: int = 0
    protected_names: frozenset[str] = field(default_factory=frozenset)


def _utc(artifact: Artifact) -> datetime:
    return artifact.timestamp.astimezone(timezone.utc)


def _newest_per_bucket(
    ordered: Sequence[Artifact], bucket_key, count: int, keep: set[str]
) -> None:
    """Keep the newest artifact in each of the ``count`` most recent buckets.

    ``ordered`` must be sorted newest first.
    """
    if count <= 0:
        return
    seen: set[object] = set()
    for artifact in ordered:
        key = bucket_key(_utc(artifact))
        if key in seen:
            continue
        seen.add(key)
        keep.add(artifact.name)
        if len(seen) >= count:
            break


def plan_retention(
    artifacts: Iterable[Artifact],
    policy: RetentionPolicy | None = None,
) -> RetentionPlan:
    """Classify ``artifacts`` into keep and prune sets under ``policy``.

    Pinned artifacts and the ``policy.min_latest`` newest artifacts are always
    kept. Artifact names must be unique.
    """
    policy = policy or RetentionPolicy()
    items = list(artifacts)
    names = [a.name for a in items]
    if len(set(names)) != len(names):
        raise ValueError("artifact names must be unique")

    # Newest first; name breaks ties so the result is deterministic.
    ordered = sorted(items, key=lambda a: (_utc(a), a.name), reverse=True)

    keep: set[str] = set()
    protected: set[str] = set()

    for a in ordered:
        if a.pinned:
            keep.add(a.name)
            protected.add(a.name)
    for a in ordered[: policy.min_latest]:
        keep.add(a.name)
        protected.add(a.name)

    _newest_per_bucket(ordered, lambda t: (t.year, t.month, t.day, t.hour), policy.hourly, keep)
    _newest_per_bucket(ordered, lambda t: (t.year, t.month, t.day), policy.daily, keep)
    _newest_per_bucket(
        ordered,
        lambda t: t.isocalendar()[:2],
        policy.weekly,
        keep,
    )
    _newest_per_bucket(ordered, lambda t: (t.year, t.month), policy.monthly, keep)

    kept = sorted((a for a in items if a.name in keep), key=lambda a: (_utc(a), a.name))
    pruned = sorted((a for a in items if a.name not in keep), key=lambda a: (_utc(a), a.name))
    if any(a.pinned or a.name in protected for a in pruned):
        raise RuntimeError("internal error: protected artifact marked for pruning")
    return RetentionPlan(
        keep=tuple(kept),
        prune=tuple(pruned),
        reclaimed_bytes=sum(a.size_bytes for a in pruned),
        protected_names=frozenset(protected),
    )
