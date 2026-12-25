"""Plan grandfather-father-son (GFS) retention for timestamped build artifacts.

``plan_retention`` takes a sequence of :class:`Artifact` records and a
:class:`RetentionPolicy` and splits the artifacts into ``keep`` and ``prune``
sets.  Timestamps must be timezone-aware; they are normalised to UTC before
bucketing so the same instant always lands in the same bucket regardless of
the offset it was recorded with.

For each granularity (hourly, daily, weekly, monthly) the newest artifact of
each of the ``N`` most recent non-empty buckets is kept.  Buckets are UTC
calendar hours, UTC calendar days, ISO weeks (Monday start) and calendar
months.  Independently of those counts, two protections always apply:

- pinned artifacts are never pruned;
- the ``keep_latest`` newest artifacts form a safety floor that is kept even
  when every GFS count is zero.

The resulting :class:`RetentionPlan` reports the bytes reclaimed by pruning
and is checked with :func:`verify_plan` before it is returned, so a plan that
would delete a pinned or protected artifact is never handed to the caller.
"""

from __future__ import annotations

from collections.abc import Callable, Hashable, Sequence
from dataclasses import dataclass, field
from datetime import datetime, timezone

__all__ = [
    "Artifact",
    "RetentionPlan",
    "RetentionPolicy",
    "plan_retention",
    "verify_plan",
]


@dataclass(frozen=True)
class Artifact:
    """A build artifact identified by a unique ``name``."""

    name: str
    created_at: datetime
    size_bytes: int
    pinned: bool = False

    def __post_init__(self) -> None:
        if self.created_at.tzinfo is None or self.created_at.utcoffset() is None:
            raise ValueError(f"artifact {self.name!r} has a naive timestamp; use an aware datetime")
        if self.size_bytes < 0:
            raise ValueError(f"artifact {self.name!r} has a negative size")


@dataclass(frozen=True)
class RetentionPolicy:
    """How many hourly, daily, weekly and monthly buckets to keep."""

    hourly: int = 0
    daily: int = 0
    weekly: int = 0
    monthly: int = 0
    keep_latest: int = 1

    def __post_init__(self) -> None:
        for name in ("hourly", "daily", "weekly", "monthly", "keep_latest"):
            if getattr(self, name) < 0:
                raise ValueError(f"{name} must be non-negative")


@dataclass(frozen=True)
class RetentionPlan:
    """The outcome of :func:`plan_retention`, newest artifacts first."""

    keep: tuple[Artifact, ...]
    prune: tuple[Artifact, ...]
    reasons: dict[str, tuple[str, ...]] = field(default_factory=dict)
    protected: frozenset[str] = frozenset()

    @property
    def reclaimed_bytes(self) -> int:
        return sum(artifact.size_bytes for artifact in self.prune)


def _utc(artifact: Artifact) -> datetime:
    return artifact.created_at.astimezone(timezone.utc)


def _hour_bucket(moment: datetime) -> Hashable:
    return (moment.year, moment.month, moment.day, moment.hour)


def _day_bucket(moment: datetime) -> Hashable:
    return moment.date()


def _week_bucket(moment: datetime) -> Hashable:
    iso = moment.isocalendar()
    return (iso[0], iso[1])


def _month_bucket(moment: datetime) -> Hashable:
    return (moment.year, moment.month)


_GRANULARITIES: tuple[tuple[str, Callable[[datetime], Hashable]], ...] = (
    ("hourly", _hour_bucket),
    ("daily", _day_bucket),
    ("weekly", _week_bucket),
    ("monthly", _month_bucket),
)


def verify_plan(plan: RetentionPlan) -> None:
    """Raise ``RuntimeError`` if the plan prunes a pinned or protected artifact."""
    for artifact in plan.prune:
        if artifact.pinned or artifact.name in plan.protected:
            raise RuntimeError(f"plan would delete protected artifact {artifact.name!r}")
    kept = {artifact.name for artifact in plan.keep}
    missing = sorted(plan.protected - kept)
    if missing:
        raise RuntimeError(f"protected artifacts missing from keep set: {missing}")


def plan_retention(artifacts: Sequence[Artifact], policy: RetentionPolicy) -> RetentionPlan:
    """Split ``artifacts`` into keep and prune sets according to ``policy``."""
    names = [artifact.name for artifact in artifacts]
    if len(set(names)) != len(names):
        raise ValueError("artifact names must be unique")

    # Newest first; ties broken by name so the plan is deterministic.
    ordered = sorted(artifacts, key=lambda a: a.name)
    ordered.sort(key=_utc, reverse=True)

    reasons: dict[str, list[str]] = {artifact.name: [] for artifact in ordered}
    for artifact in ordered:
        if artifact.pinned:
            reasons[artifact.name].append("pinned")
    for artifact in ordered[: policy.keep_latest]:
        reasons[artifact.name].append("latest")
    protected = frozenset(name for name, why in reasons.items() if why)

    for label, bucket_of in _GRANULARITIES:
        limit = getattr(policy, label)
        seen: set[Hashable] = set()
        for artifact in ordered:
            if len(seen) >= limit:
                break
            bucket = bucket_of(_utc(artifact))
            if bucket not in seen:
                seen.add(bucket)
                reasons[artifact.name].append(label)

    plan = RetentionPlan(
        keep=tuple(a for a in ordered if reasons[a.name]),
        prune=tuple(a for a in ordered if not reasons[a.name]),
        reasons={name: tuple(why) for name, why in reasons.items() if why},
        protected=protected,
    )
    verify_plan(plan)
    return plan
