"""Plan which timestamped build artifacts to keep under GFS retention.

``plan_retention`` classifies artifacts into a ``keep`` and a ``prune`` set
using grandfather-father-son style rules:

- ``hourly``: keep the newest artifact in each of the most recent N UTC hours
  that contain at least one artifact;
- ``daily``: the same, bucketed by UTC calendar day;
- ``weekly``: the same, bucketed by ISO week (Monday start, UTC);
- ``monthly``: the same, bucketed by UTC calendar month.

Three protections always apply and override every count:

- pinned artifacts are never pruned;
- the ``min_latest`` newest artifacts are never pruned (safety floor, default 1),
  even when every retention count is zero;
- an artifact outside every retained bucket is pruned.

Timestamps must be timezone-aware; they are normalised to UTC.  Naive
datetimes raise ``ValueError`` rather than being guessed at.  The plan carries
the total bytes that pruning would reclaim, and ``verify_plan`` re-checks that
no protected artifact is marked for deletion.
"""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass, field
from datetime import datetime, timezone

__all__ = [
    "Artifact",
    "RetentionPolicy",
    "RetentionPlan",
    "plan_retention",
    "verify_plan",
]


@dataclass(frozen=True)
class Artifact:
    """A timestamped build artifact.

    ``created_at`` must be timezone-aware; it is stored normalised to UTC.
    """

    name: str
    created_at: datetime
    size_bytes: int = 0
    pinned: bool = False

    def __post_init__(self) -> None:
        if not isinstance(self.name, str) or not self.name:
            raise ValueError("artifact name must be a non-empty string")
        if not isinstance(self.created_at, datetime):
            raise ValueError(f"artifact {self.name!r}: created_at must be a datetime")
        if self.created_at.tzinfo is None or self.created_at.utcoffset() is None:
            raise ValueError(f"artifact {self.name!r}: created_at must be timezone-aware")
        if isinstance(self.size_bytes, bool) or not isinstance(self.size_bytes, int):
            raise ValueError(f"artifact {self.name!r}: size_bytes must be an int")
        if self.size_bytes < 0:
            raise ValueError(f"artifact {self.name!r}: size_bytes must be >= 0")
        object.__setattr__(self, "created_at", self.created_at.astimezone(timezone.utc))


@dataclass(frozen=True)
class RetentionPolicy:
    """How many hourly/daily/weekly/monthly buckets to keep, and the safety floor."""

    hourly: int = 0
    daily: int = 0
    weekly: int = 0
    monthly: int = 0
    min_latest: int = 1

    def __post_init__(self) -> None:
        for name in ("hourly", "daily", "weekly", "monthly", "min_latest"):
            value = getattr(self, name)
            if isinstance(value, bool) or not isinstance(value, int):
                raise ValueError(f"{name} must be an int")
            if value < 0:
                raise ValueError(f"{name} must be >= 0")


@dataclass(frozen=True)
class RetentionPlan:
    """Result of ``plan_retention``.

    ``keep`` and ``prune`` are sorted newest first.  ``protected`` holds the
    names kept for a pin or the safety floor; ``reclaimed_bytes`` is the sum of
    ``size_bytes`` over ``prune``.
    """

    keep: tuple[Artifact, ...]
    prune: tuple[Artifact, ...]
    protected: frozenset[str] = field(default_factory=frozenset)
    reclaimed_bytes: int = 0


def _hour_key(ts: datetime) -> tuple[int, ...]:
    return (ts.year, ts.month, ts.day, ts.hour)


def _day_key(ts: datetime) -> tuple[int, ...]:
    return (ts.year, ts.month, ts.day)


def _week_key(ts: datetime) -> tuple[int, ...]:
    iso_year, iso_week, _ = ts.isocalendar()
    return (iso_year, iso_week)


def _month_key(ts: datetime) -> tuple[int, ...]:
    return (ts.year, ts.month)


def _bucket_keep(
    ordered: list[Artifact],
    key_fn: Callable[[datetime], tuple[int, ...]],
    count: int,
    selected: set[int],
) -> None:
    """Select the newest artifact in each of the ``count`` most recent buckets.

    ``ordered`` is sorted newest first, so the first artifact seen for a bucket
    is that bucket's newest.  Selected indices are added to ``selected``.
    """
    if count <= 0:
        return
    seen: dict[tuple[int, ...], int] = {}
    for index, artifact in enumerate(ordered):
        key = key_fn(artifact.created_at)
        if key not in seen:
            seen[key] = index
    # Bucket recency follows the index of its newest artifact (lower = newer).
    for index in sorted(seen.values())[:count]:
        selected.add(index)


def plan_retention(
    artifacts: list[Artifact] | tuple[Artifact, ...],
    policy: RetentionPolicy | None = None,
) -> RetentionPlan:
    """Classify ``artifacts`` into keep and prune sets under ``policy``.

    Artifact names must be unique.  Ties on timestamp are broken by name so the
    result is deterministic.
    """
    policy = policy or RetentionPolicy()
    names = [a.name for a in artifacts]
    if len(set(names)) != len(names):
        raise ValueError("artifact names must be unique")

    ordered = sorted(artifacts, key=lambda a: (a.created_at, a.name), reverse=True)

    selected: set[int] = set()
    protected: set[str] = set()

    for index, artifact in enumerate(ordered):
        if artifact.pinned or index < policy.min_latest:
            selected.add(index)
            protected.add(artifact.name)

    _bucket_keep(ordered, _hour_key, policy.hourly, selected)
    _bucket_keep(ordered, _day_key, policy.daily, selected)
    _bucket_keep(ordered, _week_key, policy.weekly, selected)
    _bucket_keep(ordered, _month_key, policy.monthly, selected)

    keep = tuple(ordered[i] for i in sorted(selected))
    prune = tuple(a for i, a in enumerate(ordered) if i not in selected)
    plan = RetentionPlan(
        keep=keep,
        prune=prune,
        protected=frozenset(protected),
        reclaimed_bytes=sum(a.size_bytes for a in prune),
    )
    verify_plan(plan)
    return plan


def verify_plan(plan: RetentionPlan) -> None:
    """Raise ``ValueError`` if any pinned or protected artifact is marked for pruning.

    Also checks that ``reclaimed_bytes`` equals the sum of pruned sizes and that
    keep and prune are disjoint.
    """
    prune_names = {a.name for a in plan.prune}
    keep_names = {a.name for a in plan.keep}
    if prune_names & keep_names:
        raise ValueError("an artifact is both kept and pruned")
    for artifact in plan.prune:
        if artifact.pinned:
            raise ValueError(f"pinned artifact {artifact.name!r} marked for pruning")
        if artifact.name in plan.protected:
            raise ValueError(f"protected artifact {artifact.name!r} marked for pruning")
    if plan.reclaimed_bytes != sum(a.size_bytes for a in plan.prune):
        raise ValueError("reclaimed_bytes does not match pruned artifact sizes")
