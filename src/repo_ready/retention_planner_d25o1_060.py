"""GFS (grandfather-father-son) retention planner for timestamped build artifacts.

Artifacts are classified into *keep* and *prune* sets.  For each of the
hourly, daily, weekly and monthly tiers the newest artifact of each distinct
UTC bucket is kept, newest bucket first, until that tier's configured count is
reached.  Buckets are computed in UTC: hours and days by calendar, weeks by ISO
year/week (Monday start), months by calendar year/month.

Two safety rules always apply, even when every tier count is zero:

* pinned artifacts are never pruned;
* the newest ``keep_latest`` artifacts are never pruned (the safety floor).

After planning, :func:`verify_plan` independently re-derives the protected set
and raises :class:`RetentionSafetyError` if any protected artifact would be
deleted, so a planner bug cannot silently remove something that must stay.
"""

from __future__ import annotations

from collections.abc import Callable, Hashable, Iterable, Mapping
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
    """A build artifact identified by ``name`` and created at ``created_at``.

    ``created_at`` must be timezone-aware; it is normalized to UTC.
    """

    name: str
    created_at: datetime
    size_bytes: int
    pinned: bool = False

    def __post_init__(self) -> None:
        if not self.name:
            raise ValueError("artifact name must be non-empty")
        if self.created_at.tzinfo is None or self.created_at.utcoffset() is None:
            raise ValueError(f"artifact {self.name!r} has a naive timestamp")
        if self.size_bytes < 0:
            raise ValueError(f"artifact {self.name!r} has a negative size")
        object.__setattr__(self, "created_at", self.created_at.astimezone(timezone.utc))


@dataclass(frozen=True)
class RetentionPolicy:
    """Number of buckets to keep per tier plus the latest-N safety floor."""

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
    """Outcome of planning: kept and pruned artifacts, newest first."""

    keep: tuple[Artifact, ...]
    prune: tuple[Artifact, ...]
    reasons: Mapping[str, tuple[str, ...]] = field(default_factory=dict)

    @property
    def reclaimed_bytes(self) -> int:
        """Total size of the artifacts marked for deletion."""
        return sum(artifact.size_bytes for artifact in self.prune)


def _hour_key(moment: datetime) -> Hashable:
    return (moment.year, moment.month, moment.day, moment.hour)


def _day_key(moment: datetime) -> Hashable:
    return moment.date()


def _week_key(moment: datetime) -> Hashable:
    iso = moment.isocalendar()
    return (iso[0], iso[1])


def _month_key(moment: datetime) -> Hashable:
    return (moment.year, moment.month)


_TIERS: tuple[tuple[str, Callable[[datetime], Hashable]], ...] = (
    (REASON_HOURLY, _hour_key),
    (REASON_DAILY, _day_key),
    (REASON_WEEKLY, _week_key),
    (REASON_MONTHLY, _month_key),
)


def _newest_first(artifacts: Iterable[Artifact]) -> list[Artifact]:
    ordered = sorted(artifacts, key=lambda a: (a.created_at, a.name), reverse=True)
    seen: set[str] = set()
    for artifact in ordered:
        if artifact.name in seen:
            raise ValueError(f"duplicate artifact name {artifact.name!r}")
        seen.add(artifact.name)
    return ordered


def _protected_names(ordered: list[Artifact], policy: RetentionPolicy) -> set[str]:
    protected = {artifact.name for artifact in ordered if artifact.pinned}
    protected.update(artifact.name for artifact in ordered[: policy.keep_latest])
    return protected


def plan_retention(
    artifacts: Iterable[Artifact], policy: RetentionPolicy
) -> RetentionPlan:
    """Classify ``artifacts`` into keep and prune sets according to ``policy``.

    Raises ``ValueError`` on duplicate artifact names and
    :class:`RetentionSafetyError` if the resulting plan fails verification.
    """
    ordered = _newest_first(artifacts)
    reasons: dict[str, list[str]] = {artifact.name: [] for artifact in ordered}

    for artifact in ordered:
        if artifact.pinned:
            reasons[artifact.name].append(REASON_PINNED)
    for artifact in ordered[: policy.keep_latest]:
        reasons[artifact.name].append(REASON_LATEST)

    for tier, bucket_key in _TIERS:
        limit = getattr(policy, tier)
        buckets: set[Hashable] = set()
        for artifact in ordered:
            if len(buckets) >= limit:
                break
            key = bucket_key(artifact.created_at)
            if key not in buckets:
                buckets.add(key)
                reasons[artifact.name].append(tier)

    plan = RetentionPlan(
        keep=tuple(a for a in ordered if reasons[a.name]),
        prune=tuple(a for a in ordered if not reasons[a.name]),
        reasons={name: tuple(why) for name, why in reasons.items() if why},
    )
    verify_plan(plan, ordered, policy)
    return plan


def verify_plan(
    plan: RetentionPlan, artifacts: Iterable[Artifact], policy: RetentionPolicy
) -> None:
    """Raise :class:`RetentionSafetyError` if ``plan`` is unsafe.

    A plan is unsafe when it does not partition ``artifacts`` exactly into
    keep and prune, or when any pinned or latest-N protected artifact is in
    the prune set.
    """
    ordered = _newest_first(artifacts)
    kept = {artifact.name for artifact in plan.keep}
    pruned = {artifact.name for artifact in plan.prune}
    if kept & pruned or kept | pruned != {artifact.name for artifact in ordered}:
        raise RetentionSafetyError("plan does not partition the artifacts")
    endangered = sorted(_protected_names(ordered, policy) & pruned)
    if endangered:
        raise RetentionSafetyError(
            f"plan would delete protected artifacts: {', '.join(endangered)}"
        )
