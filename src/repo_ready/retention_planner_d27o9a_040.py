"""Plan grandfather-father-son (GFS) retention for timestamped build artifacts.

``plan_retention`` takes a sequence of :class:`Artifact` records and a
:class:`RetentionPolicy` and splits the artifacts into ``keep`` and ``prune``
sets.  Timestamps must be timezone-aware; they are normalised to UTC before
bucketing so the same instant always lands in the same bucket.

For every period (hourly, daily, weekly, monthly) artifacts are walked newest
first and the newest artifact of each distinct bucket is kept until the
configured number of buckets has been filled.  Buckets are UTC calendar hours,
UTC calendar days, ISO weeks (Monday start) and UTC calendar months.

Two safety rules apply regardless of the counts, even when all are zero:

- pinned artifacts are always kept;
- the newest ``keep_latest`` artifacts are always kept (the safety floor).

Pinned and floor artifacts form the plan's ``protected`` set.  Every plan is
checked by :func:`verify_plan` before it is returned, so a plan that would
delete a protected artifact is never produced.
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
    name: str
    created_at: datetime
    size_bytes: int
    pinned: bool = False

    def __post_init__(self) -> None:
        if self.created_at.tzinfo is None or self.created_at.utcoffset() is None:
            raise ValueError(f"artifact {self.name!r} has a naive timestamp")
        if self.size_bytes < 0:
            raise ValueError(f"artifact {self.name!r} has a negative size")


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
    protected: frozenset[str]
    reasons: dict[str, tuple[str, ...]] = field(default_factory=dict)

    @property
    def reclaimed_bytes(self) -> int:
        return sum(artifact.size_bytes for artifact in self.prune)


def _utc(artifact: Artifact) -> datetime:
    return artifact.created_at.astimezone(timezone.utc)


def _hour_key(moment: datetime) -> Hashable:
    return (moment.year, moment.month, moment.day, moment.hour)


def _day_key(moment: datetime) -> Hashable:
    return moment.date()


def _week_key(moment: datetime) -> Hashable:
    iso = moment.isocalendar()
    return (iso.year, iso.week)


def _month_key(moment: datetime) -> Hashable:
    return (moment.year, moment.month)


_PERIODS: tuple[tuple[str, Callable[[datetime], Hashable]], ...] = (
    ("hourly", _hour_key),
    ("daily", _day_key),
    ("weekly", _week_key),
    ("monthly", _month_key),
)


def plan_retention(artifacts: Sequence[Artifact], policy: RetentionPolicy) -> RetentionPlan:
    """Classify ``artifacts`` into keep and prune sets according to ``policy``."""
    names = [artifact.name for artifact in artifacts]
    if len(set(names)) != len(names):
        raise ValueError("artifact names must be unique")

    newest_first = sorted(artifacts, key=lambda a: (_utc(a), a.name), reverse=True)
    reasons: dict[str, list[str]] = {}

    def mark(artifact: Artifact, reason: str) -> None:
        reasons.setdefault(artifact.name, []).append(reason)

    for artifact in newest_first[: policy.keep_latest]:
        mark(artifact, "latest")
    for artifact in newest_first:
        if artifact.pinned:
            mark(artifact, "pinned")
    protected = frozenset(reasons)

    for period, bucket_key in _PERIODS:
        limit = getattr(policy, period)
        seen: set[Hashable] = set()
        for artifact in newest_first:
            if len(seen) >= limit:
                break
            key = bucket_key(_utc(artifact))
            if key not in seen:
                seen.add(key)
                mark(artifact, period)

    plan = RetentionPlan(
        keep=tuple(a for a in newest_first if a.name in reasons),
        prune=tuple(a for a in newest_first if a.name not in reasons),
        protected=protected,
        reasons={name: tuple(why) for name, why in reasons.items()},
    )
    verify_plan(plan)
    return plan


def verify_plan(plan: RetentionPlan) -> None:
    """Raise ``ValueError`` if the plan would delete a pinned or protected artifact."""
    unsafe = sorted(a.name for a in plan.prune if a.pinned or a.name in plan.protected)
    if unsafe:
        raise ValueError(f"plan prunes protected artifacts: {', '.join(unsafe)}")
