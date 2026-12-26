"""GFS (grandfather-father-son) retention planner for timestamped build artifacts.

Artifacts are classified into keep and prune sets.  For each tier (hourly,
daily, weekly, monthly) the newest artifact of each of the most recent N
distinct buckets is kept, where buckets are UTC calendar hours, UTC dates,
ISO weeks and calendar months respectively.

Two protections apply regardless of the tier counts, even when all are zero:

* pinned artifacts are always kept;
* the newest ``keep_latest`` artifacts (the safety floor) are always kept.

Every plan is checked by :func:`verify_plan` before it is returned, so a plan
that would delete a pinned or protected artifact can never be produced.
"""

from __future__ import annotations

from collections.abc import Callable, Hashable, Iterable
from dataclasses import dataclass
from datetime import datetime, timezone

REASON_PINNED = "pinned"
REASON_LATEST = "latest"
PROTECTED_REASONS = frozenset({REASON_PINNED, REASON_LATEST})


class RetentionSafetyError(Exception):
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
    """How many buckets to keep per tier, plus the latest-N safety floor."""

    hourly: int = 0
    daily: int = 0
    weekly: int = 0
    monthly: int = 0
    keep_latest: int = 1

    def __post_init__(self) -> None:
        for field in ("hourly", "daily", "weekly", "monthly", "keep_latest"):
            value = getattr(self, field)
            if isinstance(value, bool) or not isinstance(value, int) or value < 0:
                raise ValueError(f"{field} must be a non-negative integer")


@dataclass(frozen=True)
class RetentionPlan:
    """Result of planning: kept and pruned artifacts, newest first."""

    keep: tuple[Artifact, ...]
    prune: tuple[Artifact, ...]
    reasons: dict[str, tuple[str, ...]]

    @property
    def reclaimed_bytes(self) -> int:
        return sum(artifact.size_bytes for artifact in self.prune)

    def is_protected(self, artifact: Artifact) -> bool:
        return artifact.pinned or bool(PROTECTED_REASONS & set(self.reasons.get(artifact.name, ())))


def _utc(artifact: Artifact) -> datetime:
    return artifact.created_at.astimezone(timezone.utc)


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


def _validate(artifacts: list[Artifact]) -> None:
    seen: set[str] = set()
    for artifact in artifacts:
        if not artifact.name:
            raise ValueError("artifact name must be non-empty")
        if artifact.name in seen:
            raise ValueError(f"duplicate artifact name: {artifact.name}")
        seen.add(artifact.name)
        if artifact.created_at.tzinfo is None or artifact.created_at.utcoffset() is None:
            raise ValueError(f"artifact {artifact.name} has a naive timestamp")
        size = artifact.size_bytes
        if isinstance(size, bool) or not isinstance(size, int) or size < 0:
            raise ValueError(f"artifact {artifact.name} size_bytes must be a non-negative integer")


def plan_retention(artifacts: Iterable[Artifact], policy: RetentionPolicy) -> RetentionPlan:
    """Split ``artifacts`` into keep and prune sets according to ``policy``."""
    items = list(artifacts)
    _validate(items)
    ordered = sorted(items, key=lambda artifact: (_utc(artifact), artifact.name), reverse=True)

    reasons: dict[str, list[str]] = {artifact.name: [] for artifact in ordered}
    for artifact in ordered:
        if artifact.pinned:
            reasons[artifact.name].append(REASON_PINNED)
    for artifact in ordered[: policy.keep_latest]:
        reasons[artifact.name].append(REASON_LATEST)

    for tier, bucket_of in _TIERS:
        limit = getattr(policy, tier)
        buckets: set[Hashable] = set()
        for artifact in ordered:
            if len(buckets) >= limit:
                break
            bucket = bucket_of(_utc(artifact))
            if bucket not in buckets:
                buckets.add(bucket)
                reasons[artifact.name].append(tier)

    plan = RetentionPlan(
        keep=tuple(artifact for artifact in ordered if reasons[artifact.name]),
        prune=tuple(artifact for artifact in ordered if not reasons[artifact.name]),
        reasons={name: tuple(tags) for name, tags in reasons.items() if tags},
    )
    verify_plan(plan, policy)
    return plan


def verify_plan(plan: RetentionPlan, policy: RetentionPolicy) -> None:
    """Raise :class:`RetentionSafetyError` if ``plan`` deletes anything protected."""
    kept = {artifact.name for artifact in plan.keep}
    for artifact in plan.prune:
        if artifact.name in kept:
            raise RetentionSafetyError(f"artifact {artifact.name} is both kept and pruned")
        if plan.is_protected(artifact):
            raise RetentionSafetyError(f"protected artifact {artifact.name} marked for deletion")
    newest = sorted(plan.keep + plan.prune, key=lambda artifact: (_utc(artifact), artifact.name), reverse=True)
    for artifact in newest[: policy.keep_latest]:
        if artifact.name not in kept:
            raise RetentionSafetyError(f"latest artifact {artifact.name} marked for deletion")
