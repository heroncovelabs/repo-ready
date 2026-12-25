"""Plan grandfather-father-son (GFS) retention for timestamped build artifacts.

``plan_retention`` splits artifacts into keep and prune sets.  Each GFS tier
(hourly, daily, weekly, monthly) walks the artifacts newest first and keeps the
newest artifact of each of its ``N`` most recent non-empty buckets, where the
buckets are UTC calendar hours, UTC days, ISO weeks and UTC months.  Tiers are
independent, so one artifact may be kept by several of them.

Two safety rules override the tiers:

- pinned artifacts are always kept;
- the ``keep_latest`` newest artifacts are always kept (default 1), even when
  every tier count is zero.

Timestamps must be timezone-aware; they are normalised to UTC before bucketing.
Every plan is checked by ``verify_plan`` before it is returned, so a plan that
would delete a pinned or protected artifact is never produced.
"""

from __future__ import annotations

from collections.abc import Callable, Hashable, Iterable
from dataclasses import dataclass, field
from datetime import datetime, timezone

__all__ = ["Artifact", "RetentionPlan", "RetentionPolicy", "plan_retention", "verify_plan"]

PINNED = "pinned"
LATEST = "latest"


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
        for name in ("hourly", "daily", "weekly", "monthly", "keep_latest"):
            value = getattr(self, name)
            if isinstance(value, bool) or not isinstance(value, int) or value < 0:
                raise ValueError(f"{name} must be a non-negative integer, got {value!r}")


@dataclass(frozen=True)
class RetentionPlan:
    keep: tuple[Artifact, ...]
    prune: tuple[Artifact, ...]
    reasons: dict[str, tuple[str, ...]] = field(default_factory=dict)
    protected: frozenset[str] = frozenset()

    @property
    def reclaimed_bytes(self) -> int:
        return sum(artifact.size_bytes for artifact in self.prune)

    @property
    def retained_bytes(self) -> int:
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


def _validated(artifacts: Iterable[Artifact]) -> list[Artifact]:
    """Return artifacts with UTC timestamps, newest first, after sanity checks."""
    result: list[Artifact] = []
    seen: set[str] = set()
    for artifact in artifacts:
        moment = artifact.created_at
        if moment.tzinfo is None or moment.utcoffset() is None:
            raise ValueError(f"artifact {artifact.name!r} has a naive timestamp")
        if isinstance(artifact.size_bytes, bool) or not isinstance(artifact.size_bytes, int):
            raise ValueError(f"artifact {artifact.name!r} size must be an integer")
        if artifact.size_bytes < 0:
            raise ValueError(f"artifact {artifact.name!r} has a negative size")
        if artifact.name in seen:
            raise ValueError(f"duplicate artifact name {artifact.name!r}")
        seen.add(artifact.name)
        result.append(
            Artifact(artifact.name, moment.astimezone(timezone.utc), artifact.size_bytes, artifact.pinned)
        )
    result.sort(key=lambda item: (item.created_at, item.name), reverse=True)
    return result


def plan_retention(artifacts: Iterable[Artifact], policy: RetentionPolicy) -> RetentionPlan:
    """Classify ``artifacts`` into keep and prune sets according to ``policy``."""
    ordered = _validated(artifacts)
    reasons: dict[str, list[str]] = {artifact.name: [] for artifact in ordered}

    for artifact in ordered[: policy.keep_latest]:
        reasons[artifact.name].append(LATEST)
    for artifact in ordered:
        if artifact.pinned:
            reasons[artifact.name].append(PINNED)
    protected = frozenset(name for name, why in reasons.items() if why)

    for tier, bucket_of in _TIERS:
        limit = getattr(policy, tier)
        buckets: set[Hashable] = set()
        for artifact in ordered:
            if len(buckets) >= limit:
                break
            bucket = bucket_of(artifact.created_at)
            if bucket not in buckets:
                buckets.add(bucket)
                reasons[artifact.name].append(tier)

    plan = RetentionPlan(
        keep=tuple(artifact for artifact in ordered if reasons[artifact.name]),
        prune=tuple(artifact for artifact in ordered if not reasons[artifact.name]),
        reasons={name: tuple(why) for name, why in reasons.items() if why},
        protected=protected,
    )
    verify_plan(plan)
    return plan


def verify_plan(plan: RetentionPlan) -> None:
    """Raise ``ValueError`` if ``plan`` would delete a pinned or protected artifact."""
    kept = {artifact.name for artifact in plan.keep}
    for artifact in plan.prune:
        if artifact.pinned:
            raise ValueError(f"pinned artifact {artifact.name!r} is marked for deletion")
        if artifact.name in plan.protected:
            raise ValueError(f"protected artifact {artifact.name!r} is marked for deletion")
        if artifact.name in kept:
            raise ValueError(f"artifact {artifact.name!r} is both kept and pruned")
    missing = plan.protected - kept
    if missing:
        raise ValueError(f"protected artifacts missing from keep set: {sorted(missing)}")
