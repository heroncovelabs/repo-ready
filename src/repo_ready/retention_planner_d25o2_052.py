"""Plan grandfather-father-son (GFS) retention for timestamped build artifacts.

``plan_retention`` takes a sequence of :class:`Artifact` records and a
:class:`RetentionPolicy` and splits the artifacts into ``keep`` and ``prune``
sets.  Timestamps must be timezone-aware; they are normalised to UTC before
bucketing so the plan does not depend on the offset an artifact was recorded
with.

Each GFS tier (hourly, daily, weekly, monthly) walks the artifacts newest
first and keeps the newest artifact of each of its ``N`` most recent
buckets.  Buckets are UTC calendar hours, UTC calendar days, ISO weeks and
calendar months.  A tier with a count of zero keeps nothing.

Two safety rules apply on top of the tiers and cannot be disabled by setting
the counts to zero:

- pinned artifacts are always kept;
- the ``keep_latest`` newest artifacts are always kept (the safety floor).

Before a plan is returned it is verified: if a pinned or protected artifact
ever ended up in ``prune`` a :class:`RetentionSafetyError` is raised instead.
"""

from __future__ import annotations

from collections.abc import Callable, Hashable, Sequence
from dataclasses import dataclass, field
from datetime import datetime, timezone

__all__ = [
    "Artifact",
    "RetentionPlan",
    "RetentionPolicy",
    "RetentionSafetyError",
    "plan_retention",
    "verify_plan",
]

REASON_PINNED = "pinned"
REASON_LATEST = "latest"


class RetentionSafetyError(RuntimeError):
    """Raised when a plan would delete a pinned or protected artifact."""


@dataclass(frozen=True)
class Artifact:
    name: str
    created_at: datetime
    size_bytes: int
    pinned: bool = False

    def __post_init__(self) -> None:
        if self.created_at.tzinfo is None or self.created_at.utcoffset() is None:
            raise ValueError(f"artifact {self.name!r} has a naive timestamp; use a timezone-aware datetime")
        if self.size_bytes < 0:
            raise ValueError(f"artifact {self.name!r} has a negative size")

    @property
    def created_at_utc(self) -> datetime:
        return self.created_at.astimezone(timezone.utc)


@dataclass(frozen=True)
class RetentionPolicy:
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
    keep: tuple[Artifact, ...]
    prune: tuple[Artifact, ...]
    # Artifact name -> reasons it is kept (e.g. "pinned", "latest", "daily").
    reasons: dict[str, tuple[str, ...]] = field(default_factory=dict)
    # Names of artifacts kept by the safety rules (pinned or latest-N).
    protected: frozenset[str] = frozenset()

    @property
    def reclaimed_bytes(self) -> int:
        return sum(artifact.size_bytes for artifact in self.prune)

    @property
    def kept_bytes(self) -> int:
        return sum(artifact.size_bytes for artifact in self.keep)


def _hour_bucket(moment: datetime) -> Hashable:
    return (moment.year, moment.month, moment.day, moment.hour)


def _day_bucket(moment: datetime) -> Hashable:
    return moment.date()


def _week_bucket(moment: datetime) -> Hashable:
    iso = moment.isocalendar()
    return (iso.year, iso.week)


def _month_bucket(moment: datetime) -> Hashable:
    return (moment.year, moment.month)


_TIERS: tuple[tuple[str, Callable[[datetime], Hashable]], ...] = (
    ("hourly", _hour_bucket),
    ("daily", _day_bucket),
    ("weekly", _week_bucket),
    ("monthly", _month_bucket),
)


def plan_retention(artifacts: Sequence[Artifact], policy: RetentionPolicy) -> RetentionPlan:
    names = [artifact.name for artifact in artifacts]
    if len(set(names)) != len(names):
        raise ValueError("artifact names must be unique")

    newest_first = sorted(artifacts, key=lambda a: (a.created_at_utc, a.name), reverse=True)
    reasons: dict[str, list[str]] = {}

    def mark(artifact: Artifact, reason: str) -> None:
        reasons.setdefault(artifact.name, []).append(reason)

    for artifact in newest_first:
        if artifact.pinned:
            mark(artifact, REASON_PINNED)
    for artifact in newest_first[: policy.keep_latest]:
        mark(artifact, REASON_LATEST)
    protected = frozenset(reasons)

    for tier, bucket_of in _TIERS:
        remaining = getattr(policy, tier)
        last_bucket: Hashable = None
        for artifact in newest_first:
            if remaining == 0:
                break
            bucket = bucket_of(artifact.created_at_utc)
            if bucket != last_bucket:
                mark(artifact, tier)
                last_bucket = bucket
                remaining -= 1

    plan = RetentionPlan(
        keep=tuple(a for a in newest_first if a.name in reasons),
        prune=tuple(a for a in newest_first if a.name not in reasons),
        reasons={name: tuple(why) for name, why in reasons.items()},
        protected=protected,
    )
    verify_plan(plan, artifacts, policy)
    return plan


def verify_plan(plan: RetentionPlan, artifacts: Sequence[Artifact], policy: RetentionPolicy) -> None:
    """Raise :class:`RetentionSafetyError` if ``plan`` would delete a protected artifact."""
    newest_first = sorted(artifacts, key=lambda a: (a.created_at_utc, a.name), reverse=True)
    must_keep = {a.name for a in newest_first[: policy.keep_latest]}
    must_keep.update(a.name for a in artifacts if a.pinned)
    must_keep.update(plan.protected)

    doomed = sorted(a.name for a in plan.prune if a.name in must_keep or a.pinned)
    if doomed:
        raise RetentionSafetyError(f"plan would delete protected artifacts: {', '.join(doomed)}")

    planned = [a.name for a in plan.keep] + [a.name for a in plan.prune]
    if sorted(planned) != sorted(a.name for a in artifacts):
        raise RetentionSafetyError("plan must classify every artifact exactly once")
