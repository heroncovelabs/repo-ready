"""Grandfather-father-son (GFS) retention planning for timestamped build artifacts.

Artifacts are bucketed by their UTC timestamp into hourly, daily, ISO-weekly and
monthly buckets.  For each tier the newest artifact of each of the ``N`` most
recent buckets is kept.  Independently of the tier counts, pinned artifacts and
the ``keep_latest`` newest artifacts are *protected*: they are always kept, even
when every tier count is zero.  Everything else is pruned and its size counted
towards the reclaimed bytes.

``verify_plan`` re-checks a plan and raises if a pinned or protected artifact
was ever marked for deletion.
"""

from __future__ import annotations

from collections.abc import Callable, Hashable, Iterable
from dataclasses import dataclass, field
from datetime import datetime, timezone

_TIERS: tuple[tuple[str, Callable[[datetime], Hashable]], ...] = (
    ("hourly", lambda ts: (ts.year, ts.month, ts.day, ts.hour)),
    ("daily", lambda ts: ts.date()),
    ("weekly", lambda ts: ts.isocalendar()[:2]),
    ("monthly", lambda ts: (ts.year, ts.month)),
)


@dataclass(frozen=True)
class Artifact:
    """A build artifact with a timezone-aware creation time and size."""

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
            if getattr(self, name) < 0:
                raise ValueError(f"{name} must be non-negative")


@dataclass(frozen=True)
class RetentionPlan:
    """Result of planning: artifacts to keep and prune, newest first."""

    keep: tuple[Artifact, ...]
    prune: tuple[Artifact, ...]
    protected: frozenset[str]
    reasons: dict[str, tuple[str, ...]] = field(default_factory=dict)

    @property
    def reclaimed_bytes(self) -> int:
        return sum(artifact.size_bytes for artifact in self.prune)


class RetentionViolation(AssertionError):
    """Raised when a plan would delete a pinned or protected artifact."""


def _utc(ts: datetime) -> datetime:
    if ts.tzinfo is None or ts.utcoffset() is None:
        raise ValueError(f"timestamp {ts.isoformat()} must be timezone-aware")
    return ts.astimezone(timezone.utc)


def plan_retention(
    artifacts: Iterable[Artifact], policy: RetentionPolicy
) -> RetentionPlan:
    """Classify ``artifacts`` into keep and prune sets according to ``policy``."""
    items = list(artifacts)
    names = [artifact.name for artifact in items]
    if len(set(names)) != len(names):
        raise ValueError("artifact names must be unique")
    for artifact in items:
        if artifact.size_bytes < 0:
            raise ValueError(f"{artifact.name}: size_bytes must be non-negative")

    ordered = sorted(
        items, key=lambda artifact: (_utc(artifact.created_at), artifact.name),
        reverse=True,
    )
    reasons: dict[str, list[str]] = {artifact.name: [] for artifact in ordered}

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
            bucket = bucket_of(_utc(artifact.created_at))
            if bucket not in seen:
                seen.add(bucket)
                reasons[artifact.name].append(tier)

    plan = RetentionPlan(
        keep=tuple(a for a in ordered if reasons[a.name]),
        prune=tuple(a for a in ordered if not reasons[a.name]),
        protected=protected,
        reasons={name: tuple(why) for name, why in reasons.items() if why},
    )
    verify_plan(plan)
    return plan


def verify_plan(plan: RetentionPlan) -> None:
    """Raise :class:`RetentionViolation` if the plan deletes a protected artifact."""
    kept = {artifact.name for artifact in plan.keep}
    for artifact in plan.prune:
        if artifact.pinned:
            raise RetentionViolation(f"pinned artifact {artifact.name} marked for deletion")
        if artifact.name in plan.protected:
            raise RetentionViolation(
                f"protected artifact {artifact.name} marked for deletion"
            )
        if artifact.name in kept:
            raise RetentionViolation(f"artifact {artifact.name} both kept and pruned")
