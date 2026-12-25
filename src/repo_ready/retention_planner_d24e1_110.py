"""Plan grandfather-father-son (GFS) retention for timestamped build artifacts.

``plan_retention`` splits a collection of :class:`Artifact` records into keep
and prune sets according to a :class:`RetentionPolicy`:

- ``hourly``, ``daily``, ``weekly`` and ``monthly`` keep the newest artifact of
  each of the most recent N distinct UTC hours, days, ISO weeks and months
  that contain at least one artifact;
- ``keep_latest`` is a safety floor: the newest N artifacts are always kept,
  even when every period count is zero;
- pinned artifacts are always kept, whatever their age.

Timestamps must be timezone-aware; they are converted to UTC before
bucketing so the same instant always lands in the same bucket regardless of
the offset it was recorded with.  The resulting :class:`RetentionPlan` records
why each artifact is kept and how many bytes pruning would reclaim, and is
checked by :func:`verify_plan` so no pinned or protected artifact can ever be
marked for deletion.
"""

from __future__ import annotations

from collections.abc import Callable, Hashable, Iterable
from dataclasses import dataclass, field
from datetime import datetime, timezone

__all__ = ["Artifact", "RetentionPlan", "RetentionPolicy", "plan_retention", "verify_plan"]

PINNED = "pinned"
LATEST = "latest"

# Period name -> function mapping a UTC timestamp to its bucket key.
_PERIODS: dict[str, Callable[[datetime], Hashable]] = {
    "hourly": lambda ts: (ts.year, ts.month, ts.day, ts.hour),
    "daily": lambda ts: ts.date(),
    "weekly": lambda ts: ts.isocalendar()[:2],
    "monthly": lambda ts: (ts.year, ts.month),
}


@dataclass(frozen=True)
class Artifact:
    name: str
    created_at: datetime
    size_bytes: int
    pinned: bool = False

    def __post_init__(self) -> None:
        if self.created_at.tzinfo is None or self.created_at.utcoffset() is None:
            raise ValueError(f"artifact {self.name!r} has a naive timestamp; use a timezone-aware datetime")
        if self.size_bytes < 0:
            raise ValueError(f"artifact {self.name!r} has a negative size")

    @property
    def created_at_utc(self) -> datetime:
        return self.created_at.astimezone(timezone.utc)


@dataclass(frozen=True)
class RetentionPolicy:
    hourly: int = 0
    daily: int = 0
    weekly: int = 0
    monthly: int = 0
    keep_latest: int = 1

    def __post_init__(self) -> None:
        for name in (*_PERIODS, "keep_latest"):
            if getattr(self, name) < 0:
                raise ValueError(f"{name} must be non-negative")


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


def plan_retention(artifacts: Iterable[Artifact], policy: RetentionPolicy) -> RetentionPlan:
    """Classify ``artifacts`` into keep and prune sets under ``policy``.

    Both sets are ordered newest first; ties are broken by name so identical
    input always yields an identical plan.
    """
    ordered = sorted(artifacts, key=lambda a: a.name)
    ordered.sort(key=lambda a: a.created_at_utc, reverse=True)
    names = [artifact.name for artifact in ordered]
    if len(set(names)) != len(names):
        raise ValueError("artifact names must be unique")

    reasons: dict[str, list[str]] = {name: [] for name in names}
    for artifact in ordered:
        if artifact.pinned:
            reasons[artifact.name].append(PINNED)
    for artifact in ordered[: policy.keep_latest]:
        reasons[artifact.name].append(LATEST)
    protected = frozenset(name for name, why in reasons.items() if why)

    for period, bucket_of in _PERIODS.items():
        limit = getattr(policy, period)
        seen: set[Hashable] = set()
        for artifact in ordered:
            if len(seen) >= limit:
                break
            bucket = bucket_of(artifact.created_at_utc)
            if bucket not in seen:
                seen.add(bucket)
                reasons[artifact.name].append(period)

    plan = RetentionPlan(
        keep=tuple(a for a in ordered if reasons[a.name]),
        prune=tuple(a for a in ordered if not reasons[a.name]),
        reasons={name: tuple(why) for name, why in reasons.items() if why},
        protected=protected,
    )
    verify_plan(plan)
    return plan


def verify_plan(plan: RetentionPlan) -> None:
    """Raise ``ValueError`` if ``plan`` would delete a pinned or protected artifact."""
    unsafe = sorted(a.name for a in plan.prune if a.pinned or a.name in plan.protected)
    if unsafe:
        raise ValueError(f"plan prunes pinned or protected artifacts: {', '.join(unsafe)}")
    overlap = {a.name for a in plan.keep} & {a.name for a in plan.prune}
    if overlap:
        raise ValueError(f"artifacts both kept and pruned: {', '.join(sorted(overlap))}")
