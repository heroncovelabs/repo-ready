"""Plan grandfather-father-son (GFS) retention for timestamped build artifacts.

``plan_retention`` splits a collection of :class:`Artifact` records into keep
and prune sets according to a :class:`RetentionPolicy`:

- ``hourly``, ``daily``, ``weekly`` and ``monthly`` each keep the newest
  artifact of the N most recent UTC hours, days, ISO weeks and months that
  contain at least one artifact;
- ``keep_latest`` is a safety floor: the N newest artifacts are always kept,
  even when every GFS count is zero;
- pinned artifacts are always kept.

Timestamps must be timezone-aware; they are normalised to UTC before
bucketing, so the same instant expressed in different offsets lands in the
same bucket.  Every plan is checked by :func:`verify_plan` before it is
returned, guaranteeing that no pinned or protected artifact is pruned.
"""

from __future__ import annotations

from collections.abc import Callable, Hashable, Iterable
from dataclasses import dataclass
from datetime import datetime, timezone

__all__ = [
    "Artifact",
    "RetentionPlan",
    "RetentionPolicy",
    "RetentionSafetyError",
    "plan_retention",
    "verify_plan",
]

PINNED = "pinned"
LATEST = "latest"
PROTECTED_REASONS = frozenset({PINNED, LATEST})


class RetentionSafetyError(RuntimeError):
    """Raised when a plan would delete a pinned or protected artifact."""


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
        for field in ("hourly", "daily", "weekly", "monthly", "keep_latest"):
            value = getattr(self, field)
            if not isinstance(value, int) or isinstance(value, bool) or value < 0:
                raise ValueError(f"{field} must be a non-negative integer, got {value!r}")


@dataclass(frozen=True)
class RetentionPlan:
    keep: tuple[Artifact, ...]
    prune: tuple[Artifact, ...]
    reasons: dict[str, tuple[str, ...]]

    @property
    def reclaimed_bytes(self) -> int:
        return sum(artifact.size_bytes for artifact in self.prune)

    @property
    def protected(self) -> frozenset[str]:
        return frozenset(
            name for name, why in self.reasons.items() if PROTECTED_REASONS.intersection(why)
        )


def _utc(artifact: Artifact) -> datetime:
    return artifact.created_at.astimezone(timezone.utc)


def _newest_first(artifacts: Iterable[Artifact]) -> list[Artifact]:
    return sorted(artifacts, key=lambda a: (_utc(a), a.name), reverse=True)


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
    ("hourly", _hour_key),
    ("daily", _day_key),
    ("weekly", _week_key),
    ("monthly", _month_key),
)


def _validate(artifacts: list[Artifact]) -> None:
    seen: set[str] = set()
    for artifact in artifacts:
        if artifact.name in seen:
            raise ValueError(f"duplicate artifact name: {artifact.name!r}")
        seen.add(artifact.name)
        moment = artifact.created_at
        if moment.tzinfo is None or moment.utcoffset() is None:
            raise ValueError(f"artifact {artifact.name!r} has a naive timestamp")
        if artifact.size_bytes < 0:
            raise ValueError(f"artifact {artifact.name!r} has a negative size")


def plan_retention(artifacts: Iterable[Artifact], policy: RetentionPolicy) -> RetentionPlan:
    """Classify ``artifacts`` into keep and prune sets under ``policy``."""
    items = list(artifacts)
    _validate(items)
    newest_first = _newest_first(items)

    reasons: dict[str, list[str]] = {artifact.name: [] for artifact in newest_first}
    for artifact in newest_first:
        if artifact.pinned:
            reasons[artifact.name].append(PINNED)
    for artifact in newest_first[: policy.keep_latest]:
        reasons[artifact.name].append(LATEST)

    for tier, bucket_of in _TIERS:
        limit = getattr(policy, tier)
        buckets: set[Hashable] = set()
        for artifact in newest_first:
            if len(buckets) >= limit:
                break
            bucket = bucket_of(_utc(artifact))
            if bucket not in buckets:
                buckets.add(bucket)
                reasons[artifact.name].append(tier)

    plan = RetentionPlan(
        keep=tuple(a for a in newest_first if reasons[a.name]),
        prune=tuple(a for a in newest_first if not reasons[a.name]),
        reasons={name: tuple(why) for name, why in reasons.items() if why},
    )
    verify_plan(plan, newest_first, policy)
    return plan


def verify_plan(
    plan: RetentionPlan, artifacts: Iterable[Artifact], policy: RetentionPolicy
) -> None:
    """Raise :class:`RetentionSafetyError` if ``plan`` prunes a protected artifact.

    Protection is recomputed independently from ``artifacts`` and ``policy``
    rather than trusted from the plan's own reasons.
    """
    newest_first = _newest_first(artifacts)
    protected = {a.name for a in newest_first if a.pinned}
    protected.update(a.name for a in newest_first[: policy.keep_latest])
    pruned = {a.name for a in plan.prune}
    violations = sorted(protected & pruned)
    if violations:
        raise RetentionSafetyError(f"plan prunes protected artifacts: {', '.join(violations)}")
    kept = {a.name for a in plan.keep}
    if kept & pruned:
        raise RetentionSafetyError("artifacts appear in both keep and prune sets")
