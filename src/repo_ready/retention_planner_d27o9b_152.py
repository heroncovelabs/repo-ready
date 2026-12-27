"""Plan grandfather-father-son (GFS) retention for timestamped build artifacts.

``plan_retention`` takes a sequence of :class:`Artifact` records and a
:class:`RetentionPolicy` and splits the artifacts into a keep set and a prune
set.  For each tier (hourly, daily, weekly, monthly) the newest artifact in
each of the ``N`` most recent populated buckets is kept.  Buckets are computed
in UTC: hours, calendar days, ISO weeks (Monday start) and calendar months.

Two safety rules apply regardless of the tier counts, even when all are zero:

- pinned artifacts are always kept;
- the ``keep_latest`` newest artifacts are always kept (the safety floor).

The returned :class:`RetentionPlan` reports why each kept artifact survived,
the bytes reclaimed by pruning, and is checked by :func:`verify_plan` so that
no pinned or protected artifact can ever end up in the prune set.
"""

from __future__ import annotations

from collections.abc import Callable, Hashable, Sequence
from dataclasses import dataclass, field
from datetime import datetime, timezone

__all__ = ["Artifact", "RetentionPlan", "RetentionPolicy", "plan_retention", "verify_plan"]

_BUCKET_KEYS: dict[str, Callable[[datetime], Hashable]] = {
    "hourly": lambda ts: (ts.year, ts.month, ts.day, ts.hour),
    "daily": lambda ts: ts.date(),
    "weekly": lambda ts: ts.isocalendar()[:2],
    "monthly": lambda ts: (ts.year, ts.month),
}


@dataclass(frozen=True)
class Artifact:
    """A build artifact with a timezone-aware creation time and a size."""

    name: str
    created_at: datetime
    size_bytes: int
    pinned: bool = False

    def __post_init__(self) -> None:
        if self.created_at.tzinfo is None or self.created_at.utcoffset() is None:
            raise ValueError(f"artifact {self.name!r} has a naive timestamp; use an aware datetime")
        if self.size_bytes < 0:
            raise ValueError(f"artifact {self.name!r} has a negative size")
        object.__setattr__(self, "created_at", self.created_at.astimezone(timezone.utc))


@dataclass(frozen=True)
class RetentionPolicy:
    """How many buckets to keep per tier, plus the latest-N safety floor."""

    hourly: int = 0
    daily: int = 0
    weekly: int = 0
    monthly: int = 0
    keep_latest: int = 1

    def __post_init__(self) -> None:
        for name in ("hourly", "daily", "weekly", "monthly", "keep_latest"):
            if getattr(self, name) < 0:
                raise ValueError(f"retention count {name!r} must be non-negative")


@dataclass(frozen=True)
class RetentionPlan:
    """The outcome of a retention run; artifacts are ordered newest first."""

    keep: tuple[Artifact, ...]
    prune: tuple[Artifact, ...]
    reasons: dict[str, tuple[str, ...]] = field(default_factory=dict)
    protected: frozenset[str] = frozenset()

    @property
    def reclaimed_bytes(self) -> int:
        return sum(artifact.size_bytes for artifact in self.prune)


def plan_retention(artifacts: Sequence[Artifact], policy: RetentionPolicy) -> RetentionPlan:
    """Classify ``artifacts`` into keep and prune sets according to ``policy``."""
    names = [artifact.name for artifact in artifacts]
    if len(set(names)) != len(names):
        raise ValueError("artifact names must be unique")

    ordered = sorted(artifacts, key=lambda a: (a.created_at, a.name), reverse=True)
    reasons: dict[str, list[str]] = {}

    def mark(artifact: Artifact, reason: str) -> None:
        reasons.setdefault(artifact.name, []).append(reason)

    for artifact in ordered:
        if artifact.pinned:
            mark(artifact, "pinned")
    for artifact in ordered[: policy.keep_latest]:
        mark(artifact, "latest")
    protected = frozenset(reasons)

    for tier, bucket_key in _BUCKET_KEYS.items():
        limit = getattr(policy, tier)
        seen: set[Hashable] = set()
        for artifact in ordered:
            if len(seen) >= limit:
                break
            key = bucket_key(artifact.created_at)
            if key not in seen:
                seen.add(key)
                mark(artifact, tier)

    plan = RetentionPlan(
        keep=tuple(a for a in ordered if a.name in reasons),
        prune=tuple(a for a in ordered if a.name not in reasons),
        reasons={name: tuple(why) for name, why in reasons.items()},
        protected=protected,
    )
    verify_plan(plan)
    return plan


def verify_plan(plan: RetentionPlan) -> None:
    """Raise ``AssertionError`` if the plan would delete a pinned or protected artifact."""
    keep_names = {artifact.name for artifact in plan.keep}
    for artifact in plan.prune:
        if artifact.pinned or artifact.name in plan.protected:
            raise AssertionError(f"protected artifact {artifact.name!r} marked for deletion")
        if artifact.name in keep_names:
            raise AssertionError(f"artifact {artifact.name!r} is in both keep and prune sets")
