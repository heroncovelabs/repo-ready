"""Plan grandfather-father-son (GFS) retention for timestamped build artifacts.

``plan_retention`` takes a sequence of :class:`Artifact` records and a
:class:`RetentionPolicy` and splits the artifacts into ``keep`` and ``prune``
sets.  Timestamps must be timezone-aware; they are normalised to UTC before
bucketing so the same instant always lands in the same bucket.

For each period (hourly, daily, weekly, monthly) artifacts are walked newest
first and the newest artifact in each distinct bucket is kept until the
configured number of buckets is filled.  Weekly buckets use ISO weeks.

Two safety rules apply regardless of the period counts, even when they are all
zero:

- pinned artifacts are always kept;
- the ``keep_latest`` newest artifacts are always kept (the safety floor).

Every plan is checked by :func:`verify_plan` before it is returned, so a plan
that would delete a pinned or protected artifact raises instead of being
handed to a caller.
"""

from __future__ import annotations

from collections.abc import Callable, Hashable, Sequence
from dataclasses import dataclass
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


@dataclass(frozen=True)
class RetentionPolicy:
    hourly: int = 0
    daily: int = 0
    weekly: int = 0
    monthly: int = 0
    keep_latest: int = 1

    def __post_init__(self) -> None:
        for field_name in ("hourly", "daily", "weekly", "monthly", "keep_latest"):
            if getattr(self, field_name) < 0:
                raise ValueError(f"{field_name} must be non-negative")


@dataclass(frozen=True)
class RetentionPlan:
    keep: tuple[Artifact, ...]
    prune: tuple[Artifact, ...]
    reasons: dict[str, tuple[str, ...]]
    protected: frozenset[str]

    @property
    def reclaimed_bytes(self) -> int:
        return sum(artifact.size_bytes for artifact in self.prune)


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


def _validate(artifacts: Sequence[Artifact]) -> None:
    seen: set[str] = set()
    for artifact in artifacts:
        if artifact.created_at.utcoffset() is None:
            raise ValueError(f"artifact {artifact.name!r} has a naive timestamp")
        if artifact.size_bytes < 0:
            raise ValueError(f"artifact {artifact.name!r} has a negative size")
        if artifact.name in seen:
            raise ValueError(f"duplicate artifact name {artifact.name!r}")
        seen.add(artifact.name)


def plan_retention(artifacts: Sequence[Artifact], policy: RetentionPolicy) -> RetentionPlan:
    """Classify ``artifacts`` into keep and prune sets under ``policy``."""
    _validate(artifacts)
    newest_first = sorted(
        artifacts,
        key=lambda artifact: (artifact.created_at.astimezone(timezone.utc), artifact.name),
        reverse=True,
    )
    reasons: dict[str, list[str]] = {artifact.name: [] for artifact in newest_first}

    protected: set[str] = set()
    for artifact in newest_first:
        if artifact.pinned:
            reasons[artifact.name].append("pinned")
            protected.add(artifact.name)
    for artifact in newest_first[: policy.keep_latest]:
        reasons[artifact.name].append("latest")
        protected.add(artifact.name)

    for period, bucket_key in _PERIODS:
        limit = getattr(policy, period)
        buckets: set[Hashable] = set()
        for artifact in newest_first:
            if len(buckets) >= limit:
                break
            key = bucket_key(artifact.created_at.astimezone(timezone.utc))
            if key not in buckets:
                buckets.add(key)
                reasons[artifact.name].append(period)

    plan = RetentionPlan(
        keep=tuple(artifact for artifact in newest_first if reasons[artifact.name]),
        prune=tuple(artifact for artifact in newest_first if not reasons[artifact.name]),
        reasons={name: tuple(why) for name, why in reasons.items() if why},
        protected=frozenset(protected),
    )
    verify_plan(plan)
    return plan


def verify_plan(plan: RetentionPlan) -> None:
    """Raise ``ValueError`` if ``plan`` would delete a pinned or protected artifact."""
    for artifact in plan.prune:
        if artifact.pinned or artifact.name in plan.protected:
            raise ValueError(f"plan would delete protected artifact {artifact.name!r}")
