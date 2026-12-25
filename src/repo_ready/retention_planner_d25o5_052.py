"""GFS (grandfather-father-son) retention planner for timestamped build artifacts.

Artifacts are classified into *keep* and *prune* sets.  For each rule
(hourly, daily, weekly, monthly) the timeline is split into UTC buckets and
the newest artifact of each of the ``count`` most recent non-empty buckets is
kept.  Weekly buckets use ISO weeks (Monday start).

Two safety mechanisms override the counts:

* pinned artifacts are always kept;
* the ``keep_latest`` newest artifacts form a safety floor that is kept even
  when every retention count is zero.

Before a plan is returned it is verified that no pinned or protected artifact
was marked for deletion; a violation raises :class:`RetentionSafetyError`.
"""

from __future__ import annotations

from collections.abc import Callable, Hashable, Iterable
from dataclasses import dataclass, field
from datetime import datetime, timezone

REASON_PINNED = "pinned"
REASON_LATEST = "latest"
REASON_HOURLY = "hourly"
REASON_DAILY = "daily"
REASON_WEEKLY = "weekly"
REASON_MONTHLY = "monthly"


class RetentionSafetyError(RuntimeError):
    """Raised when a plan would delete a pinned or protected artifact."""


@dataclass(frozen=True)
class Artifact:
    """A build artifact; ``created_at`` must be timezone-aware."""

    name: str
    created_at: datetime
    size_bytes: int
    pinned: bool = False


@dataclass(frozen=True)
class RetentionPolicy:
    """Number of buckets kept per granularity plus the latest-N safety floor."""

    hourly: int = 0
    daily: int = 0
    weekly: int = 0
    monthly: int = 0
    keep_latest: int = 1

    def __post_init__(self) -> None:
        for name in ("hourly", "daily", "weekly", "monthly", "keep_latest"):
            value = getattr(self, name)
            if isinstance(value, bool) or not isinstance(value, int) or value < 0:
                raise ValueError(f"{name} must be a non-negative integer")


@dataclass(frozen=True)
class RetentionPlan:
    """Result of :func:`plan_retention`; artifacts are ordered newest first."""

    keep: tuple[Artifact, ...]
    prune: tuple[Artifact, ...]
    reasons: dict[str, tuple[str, ...]] = field(default_factory=dict)
    protected: frozenset[str] = frozenset()

    @property
    def reclaimed_bytes(self) -> int:
        return sum(artifact.size_bytes for artifact in self.prune)


def _utc(artifact: Artifact) -> datetime:
    return artifact.created_at.astimezone(timezone.utc)


def _hour_key(moment: datetime) -> Hashable:
    return (moment.year, moment.month, moment.day, moment.hour)


def _day_key(moment: datetime) -> Hashable:
    return (moment.year, moment.month, moment.day)


def _week_key(moment: datetime) -> Hashable:
    iso = moment.isocalendar()
    return (iso.year, iso.week)


def _month_key(moment: datetime) -> Hashable:
    return (moment.year, moment.month)


_RULES: tuple[tuple[str, str, Callable[[datetime], Hashable]], ...] = (
    (REASON_HOURLY, "hourly", _hour_key),
    (REASON_DAILY, "daily", _day_key),
    (REASON_WEEKLY, "weekly", _week_key),
    (REASON_MONTHLY, "monthly", _month_key),
)


def _validate(artifacts: list[Artifact]) -> None:
    seen: set[str] = set()
    for artifact in artifacts:
        if not artifact.name:
            raise ValueError("artifact name must be non-empty")
        if artifact.name in seen:
            raise ValueError(f"duplicate artifact name: {artifact.name}")
        seen.add(artifact.name)
        if artifact.created_at.utcoffset() is None:
            raise ValueError(f"artifact {artifact.name} has a naive timestamp")
        if isinstance(artifact.size_bytes, bool) or not isinstance(artifact.size_bytes, int):
            raise ValueError(f"artifact {artifact.name} size_bytes must be an integer")
        if artifact.size_bytes < 0:
            raise ValueError(f"artifact {artifact.name} size_bytes must be non-negative")


def verify_plan(plan: RetentionPlan) -> None:
    """Raise :class:`RetentionSafetyError` if a pinned or protected artifact is pruned."""
    for artifact in plan.prune:
        if artifact.pinned or artifact.name in plan.protected:
            raise RetentionSafetyError(f"protected artifact marked for deletion: {artifact.name}")


def plan_retention(artifacts: Iterable[Artifact], policy: RetentionPolicy) -> RetentionPlan:
    """Classify ``artifacts`` into keep and prune sets according to ``policy``."""
    ordered = list(artifacts)
    _validate(ordered)
    ordered.sort(key=lambda artifact: (_utc(artifact), artifact.name), reverse=True)

    reasons: dict[str, list[str]] = {artifact.name: [] for artifact in ordered}
    for artifact in ordered:
        if artifact.pinned:
            reasons[artifact.name].append(REASON_PINNED)
    for artifact in ordered[: policy.keep_latest]:
        reasons[artifact.name].append(REASON_LATEST)

    for reason, attribute, bucket_key in _RULES:
        count = getattr(policy, attribute)
        buckets: set[Hashable] = set()
        for artifact in ordered:
            if len(buckets) >= count:
                break
            key = bucket_key(_utc(artifact))
            if key not in buckets:
                buckets.add(key)
                reasons[artifact.name].append(reason)

    protected = frozenset(
        name
        for name, why in reasons.items()
        if REASON_PINNED in why or REASON_LATEST in why
    )
    plan = RetentionPlan(
        keep=tuple(artifact for artifact in ordered if reasons[artifact.name]),
        prune=tuple(artifact for artifact in ordered if not reasons[artifact.name]),
        reasons={name: tuple(why) for name, why in reasons.items() if why},
        protected=protected,
    )
    verify_plan(plan)
    return plan
