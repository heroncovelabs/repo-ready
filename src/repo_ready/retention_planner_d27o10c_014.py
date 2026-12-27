"""GFS retention planner: decide which build artifacts to keep or prune.

Artifacts are classified with grandfather-father-son (GFS) rules.  For each
tier (hourly, daily, weekly, monthly) the newest artifact in each of the most
recent ``count`` non-empty UTC buckets is kept.  Buckets are UTC calendar
hours, UTC calendar days, ISO weeks, and UTC calendar months.

Two safety rules apply regardless of the tier counts, even when all are zero:

* pinned artifacts are always kept;
* the newest ``keep_latest`` artifacts are always kept (the safety floor).

Every plan is verified before it is returned so a pinned or protected artifact
can never appear in the prune set.
"""

from __future__ import annotations

from collections.abc import Callable, Hashable, Iterable
from dataclasses import dataclass, field
from datetime import datetime, timezone

_BucketKey = Callable[[datetime], Hashable]

_TIERS: tuple[tuple[str, _BucketKey], ...] = (
    ("hourly", lambda ts: (ts.year, ts.month, ts.day, ts.hour)),
    ("daily", lambda ts: (ts.year, ts.month, ts.day)),
    ("weekly", lambda ts: ts.isocalendar()[:2]),
    ("monthly", lambda ts: (ts.year, ts.month)),
)


@dataclass(frozen=True)
class Artifact:
    """A timestamped build artifact.  ``created_at`` must be timezone-aware."""

    name: str
    created_at: datetime
    size_bytes: int
    pinned: bool = False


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
            value = getattr(self, name)
            if isinstance(value, bool) or not isinstance(value, int) or value < 0:
                raise ValueError(f"{name} must be a non-negative integer")


@dataclass(frozen=True)
class RetentionPlan:
    """Result of planning: kept and pruned artifacts, newest first."""

    keep: tuple[Artifact, ...]
    prune: tuple[Artifact, ...]
    reasons: dict[str, tuple[str, ...]] = field(default_factory=dict)
    protected: frozenset[str] = frozenset()

    @property
    def reclaimed_bytes(self) -> int:
        """Total size of the artifacts marked for deletion."""
        return sum(artifact.size_bytes for artifact in self.prune)


def plan_retention(artifacts: Iterable[Artifact], policy: RetentionPolicy) -> RetentionPlan:
    """Classify ``artifacts`` into keep and prune sets according to ``policy``.

    Raises ``ValueError`` for naive timestamps, negative sizes, or duplicate
    artifact names.
    """
    ordered = _validated_newest_first(artifacts)
    reasons: dict[str, list[str]] = {artifact.name: [] for artifact in ordered}

    for artifact in ordered:
        if artifact.pinned:
            reasons[artifact.name].append("pinned")
    for artifact in ordered[: policy.keep_latest]:
        reasons[artifact.name].append("latest")
    protected = frozenset(name for name, why in reasons.items() if why)

    for tier, bucket_key in _TIERS:
        count = getattr(policy, tier)
        seen: set[Hashable] = set()
        for artifact in ordered:
            if len(seen) >= count:
                break
            bucket = bucket_key(artifact.created_at.astimezone(timezone.utc))
            if bucket not in seen:
                seen.add(bucket)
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
    """Raise ``AssertionError`` if a pinned or protected artifact would be pruned."""
    for artifact in plan.prune:
        if artifact.pinned or artifact.name in plan.protected:
            raise AssertionError(f"protected artifact marked for deletion: {artifact.name}")


def _validated_newest_first(artifacts: Iterable[Artifact]) -> list[Artifact]:
    names: set[str] = set()
    items = list(artifacts)
    for artifact in items:
        if artifact.created_at.utcoffset() is None:
            raise ValueError(f"artifact {artifact.name} has a naive timestamp")
        if artifact.size_bytes < 0:
            raise ValueError(f"artifact {artifact.name} has a negative size")
        if artifact.name in names:
            raise ValueError(f"duplicate artifact name: {artifact.name}")
        names.add(artifact.name)
    return sorted(items, key=lambda a: (a.created_at, a.name), reverse=True)
