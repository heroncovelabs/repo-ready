"""Plan which build artifacts to keep or prune under a GFS retention policy.

Pure standard library.  :func:`plan_retention` takes timestamped
:class:`Artifact` records and a :class:`RetentionPolicy` and returns a
:class:`RetentionPlan` splitting them into ``keep`` and ``prune`` sets.

Grandfather-father-son rules are applied per granularity.  Artifacts are
walked newest first and each one is placed in a UTC bucket: the calendar hour,
the calendar day, the ISO week (Monday to Sunday) or the calendar month.  The
newest artifact of each bucket is kept until the policy's count for that
granularity is reached, so ``daily=7`` keeps the newest artifact of each of
the seven most recent days that have artifacts.  One artifact may satisfy
several rules at once.

Two safety rules apply regardless of the counts, even when every count is
zero: pinned artifacts are always kept, and the newest ``keep_latest``
artifacts (at least :data:`MIN_KEEP_LATEST`) are always kept.  Both sets are
*protected*; the finished plan is checked by :func:`verify_plan`, which raises
:class:`RetentionSafetyError` if a protected artifact would be pruned.

Timestamps must be timezone-aware; they are converted to UTC before
bucketing, so artifacts written with different offsets bucket consistently.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from datetime import datetime, timezone
from typing import Callable, Hashable, Iterable

MIN_KEEP_LATEST = 1

REASON_PINNED = "pinned"
REASON_LATEST = "latest"
GRANULARITIES = ("hourly", "daily", "weekly", "monthly")


class RetentionSafetyError(RuntimeError):
    """Raised when a plan would delete a pinned or protected artifact."""


@dataclass(frozen=True)
class Artifact:
    """A build artifact with a creation time and a size in bytes."""

    name: str
    created_at: datetime
    size_bytes: int
    pinned: bool = False

    def __post_init__(self) -> None:
        if not self.name:
            raise ValueError("artifact name must be non-empty")
        if self.created_at.tzinfo is None or self.created_at.utcoffset() is None:
            raise ValueError(f"artifact {self.name!r} has a naive timestamp; use a timezone-aware datetime")
        if self.size_bytes < 0:
            raise ValueError(f"artifact {self.name!r} has a negative size")

    @property
    def created_at_utc(self) -> datetime:
        return self.created_at.astimezone(timezone.utc)


@dataclass(frozen=True)
class RetentionPolicy:
    """How many hourly, daily, weekly and monthly buckets to retain."""

    hourly: int = 0
    daily: int = 0
    weekly: int = 0
    monthly: int = 0
    keep_latest: int = MIN_KEEP_LATEST

    def __post_init__(self) -> None:
        for granularity in GRANULARITIES:
            if getattr(self, granularity) < 0:
                raise ValueError(f"{granularity} count must be non-negative")
        if self.keep_latest < MIN_KEEP_LATEST:
            raise ValueError(f"keep_latest must be at least {MIN_KEEP_LATEST}")


@dataclass(frozen=True)
class RetentionPlan:
    """The outcome of planning: artifacts to keep and to prune, newest first."""

    keep: tuple[Artifact, ...]
    prune: tuple[Artifact, ...]
    protected: frozenset[str]
    reasons: dict[str, tuple[str, ...]] = field(default_factory=dict)

    @property
    def reclaimed_bytes(self) -> int:
        return sum(artifact.size_bytes for artifact in self.prune)

    @property
    def retained_bytes(self) -> int:
        return sum(artifact.size_bytes for artifact in self.keep)


_BUCKET_KEYS: dict[str, Callable[[datetime], Hashable]] = {
    "hourly": lambda ts: (ts.year, ts.month, ts.day, ts.hour),
    "daily": lambda ts: ts.date(),
    "weekly": lambda ts: ts.isocalendar()[:2],
    "monthly": lambda ts: (ts.year, ts.month),
}


def plan_retention(artifacts: Iterable[Artifact], policy: RetentionPolicy) -> RetentionPlan:
    """Split ``artifacts`` into keep and prune sets according to ``policy``."""
    ordered = sorted(artifacts, key=lambda a: (a.created_at_utc, a.name), reverse=True)
    names = [artifact.name for artifact in ordered]
    if len(set(names)) != len(names):
        raise ValueError("artifact names must be unique")

    reasons: dict[str, list[str]] = {name: [] for name in names}
    for artifact in ordered:
        if artifact.pinned:
            reasons[artifact.name].append(REASON_PINNED)
    for artifact in ordered[: policy.keep_latest]:
        reasons[artifact.name].append(REASON_LATEST)
    protected = frozenset(name for name, why in reasons.items() if why)

    for granularity in GRANULARITIES:
        limit = getattr(policy, granularity)
        bucket_key = _BUCKET_KEYS[granularity]
        seen: set[Hashable] = set()
        for artifact in ordered:
            if len(seen) >= limit:
                break
            key = bucket_key(artifact.created_at_utc)
            if key not in seen:
                seen.add(key)
                reasons[artifact.name].append(granularity)

    plan = RetentionPlan(
        keep=tuple(a for a in ordered if reasons[a.name]),
        prune=tuple(a for a in ordered if not reasons[a.name]),
        protected=protected,
        reasons={name: tuple(why) for name, why in reasons.items() if why},
    )
    verify_plan(plan)
    return plan


def verify_plan(plan: RetentionPlan) -> None:
    """Raise :class:`RetentionSafetyError` if a pinned or protected artifact is pruned."""
    unsafe = sorted(a.name for a in plan.prune if a.pinned or a.name in plan.protected)
    if unsafe:
        raise RetentionSafetyError(f"plan would prune protected artifacts: {', '.join(unsafe)}")
