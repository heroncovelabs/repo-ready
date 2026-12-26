"""Plan grandfather-father-son (GFS) retention for timestamped build artifacts.

``plan_retention`` splits artifacts into keep and prune sets.  Timestamps must
be timezone-aware; they are normalised to UTC before bucketing so the same
instant always lands in the same bucket regardless of its original offset.

For each tier (hourly, daily, weekly, monthly) artifacts are walked newest
first and the newest artifact of each distinct UTC bucket is kept until the
tier's count of buckets is reached.  Weekly buckets use ISO weeks (Monday
start).  On top of the tiers, two safety rules always apply, even when every
tier count is zero:

- pinned artifacts are never pruned;
- the ``keep_latest`` newest artifacts are never pruned.

``verify_plan`` re-checks a finished plan against those rules and raises if a
pinned or protected artifact was marked for deletion.
"""

from __future__ import annotations

from collections.abc import Callable, Hashable, Iterable, Mapping
from dataclasses import dataclass, field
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
    """A build artifact identified by ``name`` and created at ``created_at``."""

    name: str
    created_at: datetime
    size_bytes: int = 0
    pinned: bool = False

    def __post_init__(self) -> None:
        if not self.name:
            raise ValueError("artifact name must be non-empty")
        if self.created_at.tzinfo is None or self.created_at.utcoffset() is None:
            raise ValueError(f"artifact {self.name!r} has a naive timestamp")
        if self.size_bytes < 0:
            raise ValueError(f"artifact {self.name!r} has negative size")

    @property
    def created_at_utc(self) -> datetime:
        return self.created_at.astimezone(timezone.utc)


@dataclass(frozen=True)
class RetentionPolicy:
    """How many buckets to keep per tier, plus a latest-N safety floor."""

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
    """Outcome of ``plan_retention``; names are ordered newest first."""

    keep: tuple[str, ...]
    prune: tuple[str, ...]
    protected: frozenset[str]
    reasons: Mapping[str, tuple[str, ...]] = field(default_factory=dict)
    reclaimed_bytes: int = 0


_TIERS: tuple[tuple[str, Callable[[datetime], Hashable]], ...] = (
    ("hourly", lambda ts: (ts.year, ts.month, ts.day, ts.hour)),
    ("daily", lambda ts: ts.date()),
    ("weekly", lambda ts: ts.isocalendar()[:2]),
    ("monthly", lambda ts: (ts.year, ts.month)),
)


def plan_retention(artifacts: Iterable[Artifact], policy: RetentionPolicy) -> RetentionPlan:
    """Classify ``artifacts`` into keep and prune sets under ``policy``."""
    ordered = sorted(artifacts, key=lambda a: (a.created_at_utc, a.name), reverse=True)
    names = [a.name for a in ordered]
    if len(set(names)) != len(names):
        raise ValueError("artifact names must be unique")

    reasons: dict[str, list[str]] = {name: [] for name in names}
    for artifact in ordered:
        if artifact.pinned:
            reasons[artifact.name].append("pinned")
    for artifact in ordered[: policy.keep_latest]:
        reasons[artifact.name].append("latest")
    protected = frozenset(name for name, why in reasons.items() if why)

    for tier, bucket_of in _TIERS:
        limit = getattr(policy, tier)
        seen: set[Hashable] = set()
        for artifact in ordered:
            if len(seen) >= limit:
                break
            bucket = bucket_of(artifact.created_at_utc)
            if bucket not in seen:
                seen.add(bucket)
                reasons[artifact.name].append(tier)

    keep = tuple(name for name in names if reasons[name])
    prune = tuple(name for name in names if not reasons[name])
    pruned = set(prune)
    plan = RetentionPlan(
        keep=keep,
        prune=prune,
        protected=protected,
        reasons={name: tuple(why) for name, why in reasons.items() if why},
        reclaimed_bytes=sum(a.size_bytes for a in ordered if a.name in pruned),
    )
    verify_plan(plan, ordered, policy)
    return plan


def verify_plan(plan: RetentionPlan, artifacts: Iterable[Artifact], policy: RetentionPolicy) -> None:
    """Raise ``ValueError`` if ``plan`` would delete a pinned or protected artifact."""
    ordered = sorted(artifacts, key=lambda a: (a.created_at_utc, a.name), reverse=True)
    must_keep = {a.name for a in ordered if a.pinned}
    must_keep.update(a.name for a in ordered[: policy.keep_latest])
    must_keep.update(plan.protected)
    violations = sorted(must_keep.intersection(plan.prune))
    if violations:
        raise ValueError(f"plan prunes protected artifacts: {', '.join(violations)}")
    if set(plan.keep) & set(plan.prune):
        raise ValueError("plan marks artifacts as both keep and prune")
