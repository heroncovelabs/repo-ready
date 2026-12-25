"""Plan grandfather-father-son (GFS) retention for timestamped build artifacts.

Artifacts are ranked newest first and each retention tier keeps the newest
artifact of each of its most recent ``N`` distinct calendar buckets:

* ``hourly``: UTC calendar hour;
* ``daily``: UTC calendar day;
* ``weekly``: ISO 8601 week (Monday to Sunday, UTC);
* ``monthly``: UTC calendar month.

Buckets that contain no artifact do not count towards ``N``.  Independently
of the tiers, two safety rules always apply, even when every tier count is
zero:

* pinned artifacts are never pruned;
* the ``keep_latest`` newest artifacts are never pruned.

Timestamps must be timezone-aware; they are normalised to UTC before
bucketing so artifacts recorded with different offsets compare correctly.
"""

from __future__ import annotations

from collections.abc import Callable, Hashable, Iterable
from dataclasses import dataclass, field
from datetime import datetime, timezone

__all__ = [
    "Artifact",
    "RetentionPlan",
    "RetentionPolicy",
    "RetentionSafetyError",
    "plan_retention",
    "verify_plan",
]

_BUCKETS: dict[str, Callable[[datetime], Hashable]] = {
    "hourly": lambda ts: (ts.year, ts.month, ts.day, ts.hour),
    "daily": lambda ts: ts.date(),
    "weekly": lambda ts: ts.isocalendar()[:2],
    "monthly": lambda ts: (ts.year, ts.month),
}


class RetentionSafetyError(RuntimeError):
    """Raised when a plan would delete a pinned or protected artifact."""


@dataclass(frozen=True)
class Artifact:
    """A build artifact identified by ``name`` and created at ``created_at``."""

    name: str
    created_at: datetime
    size_bytes: int
    pinned: bool = False

    def __post_init__(self) -> None:
        if self.created_at.utcoffset() is None:
            raise ValueError(f"artifact {self.name!r} has a naive timestamp")
        if self.size_bytes < 0:
            raise ValueError(f"artifact {self.name!r} has a negative size")


@dataclass(frozen=True)
class RetentionPolicy:
    """Number of buckets kept per tier plus the latest-N safety floor."""

    hourly: int = 0
    daily: int = 0
    weekly: int = 0
    monthly: int = 0
    keep_latest: int = 1

    def __post_init__(self) -> None:
        for tier in (*_BUCKETS, "keep_latest"):
            if getattr(self, tier) < 0:
                raise ValueError(f"{tier} must be non-negative")


@dataclass(frozen=True)
class RetentionPlan:
    """Outcome of :func:`plan_retention`; both sets are ordered newest first."""

    keep: tuple[Artifact, ...] = ()
    prune: tuple[Artifact, ...] = ()
    protected: frozenset[str] = frozenset()
    reasons: dict[str, tuple[str, ...]] = field(default_factory=dict)

    @property
    def reclaimed_bytes(self) -> int:
        return sum(artifact.size_bytes for artifact in self.prune)


def plan_retention(artifacts: Iterable[Artifact], policy: RetentionPolicy) -> RetentionPlan:
    """Split ``artifacts`` into keep and prune sets according to ``policy``."""
    ranked = sorted(artifacts, key=lambda a: (a.created_at, a.name), reverse=True)
    names = [artifact.name for artifact in ranked]
    if len(set(names)) != len(names):
        raise ValueError("artifact names must be unique")

    reasons: dict[str, list[str]] = {name: [] for name in names}
    for artifact in ranked:
        if artifact.pinned:
            reasons[artifact.name].append("pinned")
    for artifact in ranked[: policy.keep_latest]:
        reasons[artifact.name].append("latest")
    protected = frozenset(name for name, why in reasons.items() if why)

    for tier, bucket_of in _BUCKETS.items():
        limit = getattr(policy, tier)
        seen: set[Hashable] = set()
        for artifact in ranked:
            if len(seen) >= limit:
                break
            bucket = bucket_of(artifact.created_at.astimezone(timezone.utc))
            if bucket not in seen:
                seen.add(bucket)
                reasons[artifact.name].append(tier)

    plan = RetentionPlan(
        keep=tuple(a for a in ranked if reasons[a.name]),
        prune=tuple(a for a in ranked if not reasons[a.name]),
        protected=protected,
        reasons={name: tuple(why) for name, why in reasons.items() if why},
    )
    verify_plan(plan)
    return plan


def verify_plan(plan: RetentionPlan) -> None:
    """Raise :class:`RetentionSafetyError` if ``plan`` prunes a protected artifact."""
    kept = {artifact.name for artifact in plan.keep}
    for artifact in plan.prune:
        if artifact.pinned or artifact.name in plan.protected:
            raise RetentionSafetyError(f"protected artifact {artifact.name!r} marked for deletion")
        if artifact.name in kept:
            raise RetentionSafetyError(f"artifact {artifact.name!r} is both kept and pruned")
