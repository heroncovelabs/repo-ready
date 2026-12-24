"""GFS (grandfather-father-son) retention planner for timestamped build artifacts.

``plan_retention`` splits artifacts into keep and prune sets.  Each tier
(hourly, daily, weekly, monthly) keeps the newest artifact of each of its
``N`` most recent non-empty buckets.  Buckets are computed in UTC: hours and
days on the calendar, weeks by ISO week (Monday start), months by calendar
month.  Tiers are independent, so one artifact may satisfy several of them.

Two safety rules apply regardless of the tier counts, even when all are zero:
pinned artifacts are always kept, and the ``keep_latest`` newest artifacts
form a floor that is never pruned.  ``verify_plan`` checks that no pinned or
protected artifact ended up in the prune set; ``plan_retention`` runs it
before returning.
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


@dataclass(frozen=True)
class Artifact:
    """A build artifact; ``created_at`` must be timezone-aware."""

    name: str
    created_at: datetime
    size_bytes: int
    pinned: bool = False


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
            value = getattr(self, name)
            if isinstance(value, bool) or not isinstance(value, int):
                raise TypeError(f"{name} must be an int")
            if value < 0:
                raise ValueError(f"{name} must be non-negative")


@dataclass(frozen=True)
class RetentionPlan:
    """Result of planning: artifacts are ordered newest first."""

    keep: tuple[Artifact, ...]
    prune: tuple[Artifact, ...]
    reasons: dict[str, tuple[str, ...]] = field(default_factory=dict)
    protected: frozenset[str] = frozenset()

    @property
    def reclaimed_bytes(self) -> int:
        return sum(artifact.size_bytes for artifact in self.prune)


_BUCKET_KEYS: dict[str, Callable[[datetime], Hashable]] = {
    HOURLY: lambda ts: (ts.year, ts.month, ts.day, ts.hour),
    DAILY: lambda ts: ts.date(),
    WEEKLY: lambda ts: ts.isocalendar()[:2],
    MONTHLY: lambda ts: (ts.year, ts.month),
}


def plan_retention(artifacts: Iterable[Artifact], policy: RetentionPolicy) -> RetentionPlan:
    """Classify ``artifacts`` into keep and prune sets according to ``policy``.

    Raises ``ValueError`` for naive timestamps, negative sizes, or duplicate
    names, and ``TypeError`` for non-integer sizes.
    """
    ordered = _validated_newest_first(artifacts)
    reasons: dict[str, list[str]] = {artifact.name: [] for artifact in ordered}

    for artifact in ordered:
        if artifact.pinned:
            reasons[artifact.name].append(PINNED)
    for artifact in ordered[: policy.keep_latest]:
        reasons[artifact.name].append(LATEST)

    for tier, bucket_key in _BUCKET_KEYS.items():
        count = getattr(policy, tier)
        seen: set[Hashable] = set()
        for artifact in ordered:
            if len(seen) >= count:
                break
            key = bucket_key(artifact.created_at.astimezone(timezone.utc))
            if key not in seen:
                seen.add(key)
                reasons[artifact.name].append(tier)

    protected = frozenset(
        name for name, why in reasons.items() if PINNED in why or LATEST in why
    )
    plan = RetentionPlan(
        keep=tuple(a for a in ordered if reasons[a.name]),
        prune=tuple(a for a in ordered if not reasons[a.name]),
        reasons={name: tuple(why) for name, why in reasons.items() if why},
        protected=protected,
    )
    verify_plan(plan)
    return plan


def verify_plan(plan: RetentionPlan) -> None:
    """Raise ``ValueError`` if a pinned or protected artifact is marked for deletion."""
    for artifact in plan.prune:
        if artifact.pinned or artifact.name in plan.protected:
            raise ValueError(f"protected artifact {artifact.name!r} marked for deletion")


def _validated_newest_first(artifacts: Iterable[Artifact]) -> list[Artifact]:
    names: set[str] = set()
    result = []
    for artifact in artifacts:
        if artifact.created_at.tzinfo is None or artifact.created_at.utcoffset() is None:
            raise ValueError(f"artifact {artifact.name!r} has a naive timestamp")
        if isinstance(artifact.size_bytes, bool) or not isinstance(artifact.size_bytes, int):
            raise TypeError(f"artifact {artifact.name!r} size_bytes must be an int")
        if artifact.size_bytes < 0:
            raise ValueError(f"artifact {artifact.name!r} has a negative size")
        if artifact.name in names:
            raise ValueError(f"duplicate artifact name {artifact.name!r}")
        names.add(artifact.name)
        result.append(artifact)
    result.sort(key=lambda a: (a.created_at, a.name), reverse=True)
    return result
