"""GFS (grandfather-father-son) retention planner for build artifacts.

Artifacts are classified into keep and prune sets using hourly, daily, weekly
and monthly retention counts.  For each tier the newest artifact in each of
the most recent ``N`` occupied buckets is kept.  Buckets are computed in UTC:
hours, calendar days, ISO weeks (Monday start) and calendar months.

Two safety rules always override the tier counts, even when every count is
zero: pinned artifacts are never pruned, and the newest ``keep_latest``
artifacts form a safety floor.  :func:`verify_plan` re-checks these rules and
:func:`plan_retention` refuses to return a plan that violates them.
"""

from __future__ import annotations

from collections.abc import Callable, Hashable, Iterable
from dataclasses import dataclass, field
from datetime import datetime, timezone

PINNED = "pinned"
LATEST = "latest"
HOURLY = "hourly"
DAILY = "daily"
WEEKLY = "weekly"
MONTHLY = "monthly"


class RetentionSafetyError(RuntimeError):
    """Raised when a plan would delete a pinned or protected artifact."""


@dataclass(frozen=True)
class Artifact:
    """A build artifact with a timezone-aware creation time and size."""

    name: str
    created_at: datetime
    size_bytes: int
    pinned: bool = False

    def __post_init__(self) -> None:
        if not self.name:
            raise ValueError("artifact name must be non-empty")
        if self.created_at.tzinfo is None or self.created_at.utcoffset() is None:
            raise ValueError(f"artifact {self.name!r} has a naive created_at timestamp")
        if self.size_bytes < 0:
            raise ValueError(f"artifact {self.name!r} has a negative size_bytes")


@dataclass(frozen=True)
class RetentionPolicy:
    """Number of buckets to keep per tier, plus the latest-N safety floor."""

    hourly: int = 0
    daily: int = 0
    weekly: int = 0
    monthly: int = 0
    keep_latest: int = 1

    def __post_init__(self) -> None:
        for name in (HOURLY, DAILY, WEEKLY, MONTHLY, "keep_latest"):
            if getattr(self, name) < 0:
                raise ValueError(f"retention count {name!r} must be non-negative")


@dataclass(frozen=True)
class RetentionPlan:
    """Result of planning: artifacts to keep and prune, newest first."""

    keep: tuple[Artifact, ...]
    prune: tuple[Artifact, ...]
    protected: frozenset[str]
    reasons: dict[str, tuple[str, ...]] = field(default_factory=dict)

    @property
    def reclaimed_bytes(self) -> int:
        """Total bytes freed by deleting every artifact in ``prune``."""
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


_TIERS: tuple[tuple[str, Callable[[datetime], Hashable]], ...] = (
    (HOURLY, _hour_key),
    (DAILY, _day_key),
    (WEEKLY, _week_key),
    (MONTHLY, _month_key),
)


def plan_retention(artifacts: Iterable[Artifact], policy: RetentionPolicy) -> RetentionPlan:
    """Classify ``artifacts`` into keep and prune sets according to ``policy``.

    Raises ``ValueError`` on duplicate artifact names and
    :class:`RetentionSafetyError` if the resulting plan is unsafe.
    """
    ordered = sorted(
        artifacts,
        key=lambda artifact: (artifact.created_at, artifact.name),
        reverse=True,
    )
    names = [artifact.name for artifact in ordered]
    if len(set(names)) != len(names):
        raise ValueError("artifact names must be unique")

    reasons: dict[str, list[str]] = {name: [] for name in names}
    for artifact in ordered:
        if artifact.pinned:
            reasons[artifact.name].append(PINNED)
    for artifact in ordered[: policy.keep_latest]:
        reasons[artifact.name].append(LATEST)
    protected = frozenset(name for name, why in reasons.items() if why)

    for tier, bucket_key in _TIERS:
        limit = getattr(policy, tier)
        seen: set[Hashable] = set()
        for artifact in ordered:
            if len(seen) >= limit:
                break
            key = bucket_key(artifact.created_at.astimezone(timezone.utc))
            if key not in seen:
                seen.add(key)
                reasons[artifact.name].append(tier)

    plan = RetentionPlan(
        keep=tuple(artifact for artifact in ordered if reasons[artifact.name]),
        prune=tuple(artifact for artifact in ordered if not reasons[artifact.name]),
        protected=protected,
        reasons={name: tuple(why) for name, why in reasons.items() if why},
    )
    verify_plan(plan)
    return plan


def verify_plan(plan: RetentionPlan) -> None:
    """Raise :class:`RetentionSafetyError` if ``plan`` prunes a protected artifact."""
    unsafe = sorted(
        artifact.name
        for artifact in plan.prune
        if artifact.pinned or artifact.name in plan.protected
    )
    if unsafe:
        raise RetentionSafetyError(f"plan would delete protected artifacts: {', '.join(unsafe)}")
    kept = {artifact.name for artifact in plan.keep}
    pruned = {artifact.name for artifact in plan.prune}
    if kept & pruned:
        raise RetentionSafetyError("plan marks the same artifact as both keep and prune")
