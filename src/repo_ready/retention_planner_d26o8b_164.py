"""GFS (grandfather-father-son) retention planner for timestamped build artifacts.

Artifacts are split into *keep* and *prune* sets.  For each GFS tier
(hourly, daily, weekly, monthly) the newest artifact in each of the most
recent ``N`` distinct buckets is kept.  Buckets are computed in UTC: hourly
buckets are calendar hours, daily buckets are calendar days, weekly buckets
are ISO weeks (Monday to Sunday) and monthly buckets are calendar months.

Two safety rules apply regardless of the tier counts, even when all of them
are zero: pinned artifacts are always kept, and the newest ``keep_latest``
artifacts form a protected floor that is never pruned.  Every plan is
checked with :func:`verify_plan` before it is returned.
"""

from __future__ import annotations

from collections.abc import Callable, Hashable, Iterable
from dataclasses import dataclass
from datetime import datetime, timezone

PINNED = "pinned"
LATEST = "latest"
HOURLY = "hourly"
DAILY = "daily"
WEEKLY = "weekly"
MONTHLY = "monthly"


@dataclass(frozen=True)
class Artifact:
    """A build artifact; ``created_at`` must be timezone-aware."""

    name: str
    created_at: datetime
    size_bytes: int
    pinned: bool = False


@dataclass(frozen=True)
class RetentionPolicy:
    """Number of buckets kept per GFS tier plus the latest-N safety floor."""

    hourly: int = 0
    daily: int = 0
    weekly: int = 0
    monthly: int = 0
    keep_latest: int = 1

    def __post_init__(self) -> None:
        for field in (HOURLY, DAILY, WEEKLY, MONTHLY, "keep_latest"):
            value = getattr(self, field)
            if isinstance(value, bool) or not isinstance(value, int) or value < 0:
                raise ValueError(f"{field} must be a non-negative integer")


@dataclass(frozen=True)
class RetentionPlan:
    """Result of :func:`plan_retention`; artifact tuples are newest first."""

    keep: tuple[Artifact, ...]
    prune: tuple[Artifact, ...]
    protected: frozenset[str]
    reasons: dict[str, tuple[str, ...]]

    @property
    def reclaimed_bytes(self) -> int:
        return sum(artifact.size_bytes for artifact in self.prune)


_TIER_KEYS: tuple[tuple[str, Callable[[datetime], Hashable]], ...] = (
    (HOURLY, lambda ts: (ts.year, ts.month, ts.day, ts.hour)),
    (DAILY, lambda ts: ts.date()),
    (WEEKLY, lambda ts: ts.isocalendar()[:2]),
    (MONTHLY, lambda ts: (ts.year, ts.month)),
)


def plan_retention(artifacts: Iterable[Artifact], policy: RetentionPolicy) -> RetentionPlan:
    """Classify ``artifacts`` into keep and prune sets according to ``policy``.

    Raises ``ValueError`` for naive timestamps, negative sizes or duplicate
    artifact names.
    """
    ordered = sorted(_validated(artifacts), key=_sort_key, reverse=True)
    reasons: dict[str, list[str]] = {artifact.name: [] for artifact in ordered}

    for artifact in ordered:
        if artifact.pinned:
            reasons[artifact.name].append(PINNED)

    protected = frozenset(artifact.name for artifact in ordered[: policy.keep_latest])
    for name in protected:
        reasons[name].append(LATEST)

    for tier, bucket_of in _TIER_KEYS:
        limit = getattr(policy, tier)
        seen: set[Hashable] = set()
        for artifact in ordered:
            if len(seen) >= limit:
                break
            bucket = bucket_of(artifact.created_at.astimezone(timezone.utc))
            if bucket not in seen:
                seen.add(bucket)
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
    """Raise ``ValueError`` if ``plan`` would delete a pinned or protected artifact."""
    kept_names = {artifact.name for artifact in plan.keep}
    for artifact in plan.prune:
        if artifact.pinned:
            raise ValueError(f"pinned artifact {artifact.name!r} is marked for deletion")
        if artifact.name in plan.protected:
            raise ValueError(f"protected artifact {artifact.name!r} is marked for deletion")
        if artifact.name in kept_names:
            raise ValueError(f"artifact {artifact.name!r} is both kept and pruned")


def _validated(artifacts: Iterable[Artifact]) -> list[Artifact]:
    result: list[Artifact] = []
    names: set[str] = set()
    for artifact in artifacts:
        ts = artifact.created_at
        if ts.tzinfo is None or ts.utcoffset() is None:
            raise ValueError(f"artifact {artifact.name!r} has a naive timestamp")
        if artifact.size_bytes < 0:
            raise ValueError(f"artifact {artifact.name!r} has a negative size")
        if artifact.name in names:
            raise ValueError(f"duplicate artifact name {artifact.name!r}")
        names.add(artifact.name)
        result.append(artifact)
    return result


def _sort_key(artifact: Artifact) -> tuple[datetime, str]:
    return (artifact.created_at.astimezone(timezone.utc), artifact.name)
