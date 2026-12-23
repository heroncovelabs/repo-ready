"""Grandfather-father-son (GFS) retention planner for timestamped build artifacts.

``plan_retention`` splits artifacts into keep and prune sets. Artifacts are
walked newest first and, for each period (hourly, daily, weekly, monthly), the
newest artifact of each distinct UTC bucket is kept until the configured
number of buckets is filled. Buckets are calendar based in UTC: hours are clock
hours, days start at midnight, weeks are ISO weeks (Monday to Sunday) and
months are calendar months.

Two safety rules always apply, even when every count is zero:

- pinned artifacts are kept;
- the ``keep_latest`` newest artifacts are kept (the safety floor).

Before a plan is returned, ``verify_plan`` checks that no pinned or protected
artifact is marked for deletion and raises ``RetentionSafetyError`` otherwise.
Timestamps must be timezone-aware; they are normalised to UTC before bucketing.
"""

from __future__ import annotations

from collections.abc import Callable, Hashable, Iterable
from dataclasses import dataclass, field
from datetime import datetime, timezone

HOURLY = "hourly"
DAILY = "daily"
WEEKLY = "weekly"
MONTHLY = "monthly"
PINNED = "pinned"
LATEST = "latest"

BUCKET_KEYS: dict[str, Callable[[datetime], Hashable]] = {
    HOURLY: lambda ts: (ts.year, ts.month, ts.day, ts.hour),
    DAILY: lambda ts: ts.date(),
    WEEKLY: lambda ts: ts.isocalendar()[:2],
    MONTHLY: lambda ts: (ts.year, ts.month),
}


class RetentionSafetyError(RuntimeError):
    """Raised when a plan would delete a pinned or protected artifact."""


@dataclass(frozen=True)
class Artifact:
    name: str
    created_at: datetime
    size_bytes: int
    pinned: bool = False

    def __post_init__(self) -> None:
        if self.created_at.tzinfo is None or self.created_at.utcoffset() is None:
            raise ValueError(f"artifact {self.name!r} has a naive timestamp")
        if self.size_bytes < 0:
            raise ValueError(f"artifact {self.name!r} has a negative size")
        object.__setattr__(self, "created_at", self.created_at.astimezone(timezone.utc))


@dataclass(frozen=True)
class RetentionPolicy:
    hourly: int = 0
    daily: int = 0
    weekly: int = 0
    monthly: int = 0
    keep_latest: int = 1

    def __post_init__(self) -> None:
        for name in (HOURLY, DAILY, WEEKLY, MONTHLY, "keep_latest"):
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


def _newest_first(artifacts: Iterable[Artifact]) -> list[Artifact]:
    ordered = sorted(artifacts, key=lambda a: a.name)
    ordered.sort(key=lambda a: a.created_at, reverse=True)
    return ordered


def verify_plan(plan: RetentionPlan) -> None:
    """Raise ``RetentionSafetyError`` if a pinned or protected artifact is pruned."""
    unsafe = sorted(
        artifact.name
        for artifact in plan.prune
        if artifact.pinned or artifact.name in plan.protected
    )
    if unsafe:
        raise RetentionSafetyError(f"plan would delete protected artifacts: {unsafe}")


def plan_retention(artifacts: Iterable[Artifact], policy: RetentionPolicy) -> RetentionPlan:
    ordered = _newest_first(artifacts)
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

    for period, bucket_key in BUCKET_KEYS.items():
        limit = getattr(policy, period)
        seen: set[Hashable] = set()
        for artifact in ordered:
            if len(seen) >= limit:
                break
            bucket = bucket_key(artifact.created_at)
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
