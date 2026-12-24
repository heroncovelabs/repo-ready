"""GFS (grandfather-father-son) retention planner for timestamped build artifacts.

``plan_retention`` classifies artifacts into keep and prune sets.  For each
granularity (hourly, daily, weekly, monthly) the newest artifact in each of the
most recent ``N`` distinct UTC buckets is kept, where ``N`` is the configured
count.  Buckets are calendar-aligned in UTC: hours, days, ISO weeks (Monday
start) and calendar months.

Two safety rules apply regardless of the counts, even when all are zero:

* pinned artifacts are never pruned;
* the newest ``keep_latest`` artifacts form a safety floor and are never pruned.

``verify_plan`` re-checks a plan and raises if any pinned or protected artifact
was marked for deletion, so callers can assert safety before deleting anything.
"""

from __future__ import annotations

from collections.abc import Callable, Hashable, Iterable
from dataclasses import dataclass, field
from datetime import datetime, timezone

_REASON_PINNED = "pinned"
_REASON_LATEST = "latest"


class RetentionSafetyError(RuntimeError):
    """Raised when a plan would delete a pinned or protected artifact."""


@dataclass(frozen=True)
class Artifact:
    """A build artifact identified by a unique ``name``."""

    name: str
    created_at: datetime
    size_bytes: int
    pinned: bool = False

    def __post_init__(self) -> None:
        if not self.name:
            raise ValueError("artifact name must be non-empty")
        if self.created_at.tzinfo is None or self.created_at.utcoffset() is None:
            raise ValueError(f"artifact {self.name!r}: created_at must be timezone-aware")
        if isinstance(self.size_bytes, bool) or not isinstance(self.size_bytes, int):
            raise TypeError(f"artifact {self.name!r}: size_bytes must be an int")
        if self.size_bytes < 0:
            raise ValueError(f"artifact {self.name!r}: size_bytes must be non-negative")

    @property
    def created_utc(self) -> datetime:
        return self.created_at.astimezone(timezone.utc)


@dataclass(frozen=True)
class RetentionPolicy:
    """Number of buckets to retain per granularity plus the latest-N safety floor."""

    hourly: int = 0
    daily: int = 0
    weekly: int = 0
    monthly: int = 0
    keep_latest: int = 1

    def __post_init__(self) -> None:
        for name in ("hourly", "daily", "weekly", "monthly", "keep_latest"):
            value = getattr(self, name)
            if isinstance(value, bool) or not isinstance(value, int):
                raise TypeError(f"{name} must be an int")
            if value < 0:
                raise ValueError(f"{name} must be non-negative")


@dataclass(frozen=True)
class RetentionPlan:
    """Result of ``plan_retention``; ``keep`` and ``prune`` are newest first."""

    keep: tuple[Artifact, ...]
    prune: tuple[Artifact, ...]
    reasons: dict[str, tuple[str, ...]] = field(default_factory=dict)
    protected: frozenset[str] = frozenset()

    @property
    def reclaimed_bytes(self) -> int:
        return sum(artifact.size_bytes for artifact in self.prune)


def _hour_key(ts: datetime) -> Hashable:
    return (ts.year, ts.month, ts.day, ts.hour)


def _day_key(ts: datetime) -> Hashable:
    return ts.date()


def _week_key(ts: datetime) -> Hashable:
    iso = ts.isocalendar()
    return (iso[0], iso[1])


def _month_key(ts: datetime) -> Hashable:
    return (ts.year, ts.month)


_GRANULARITIES: tuple[tuple[str, Callable[[datetime], Hashable]], ...] = (
    ("hourly", _hour_key),
    ("daily", _day_key),
    ("weekly", _week_key),
    ("monthly", _month_key),
)


def plan_retention(artifacts: Iterable[Artifact], policy: RetentionPolicy) -> RetentionPlan:
    """Classify ``artifacts`` into keep and prune sets according to ``policy``.

    Raises ``ValueError`` when two artifacts share a name.
    """
    ordered = sorted(artifacts, key=lambda a: (a.created_utc, a.name), reverse=True)
    seen: set[str] = set()
    for artifact in ordered:
        if artifact.name in seen:
            raise ValueError(f"duplicate artifact name: {artifact.name!r}")
        seen.add(artifact.name)

    reasons: dict[str, list[str]] = {a.name: [] for a in ordered}
    for artifact in ordered:
        if artifact.pinned:
            reasons[artifact.name].append(_REASON_PINNED)
    for artifact in ordered[: policy.keep_latest]:
        reasons[artifact.name].append(_REASON_LATEST)
    protected = frozenset(name for name, why in reasons.items() if why)

    for label, bucket_key in _GRANULARITIES:
        count = getattr(policy, label)
        buckets: set[Hashable] = set()
        for artifact in ordered:
            if len(buckets) >= count:
                break
            key = bucket_key(artifact.created_utc)
            if key not in buckets:
                buckets.add(key)
                reasons[artifact.name].append(label)

    plan = RetentionPlan(
        keep=tuple(a for a in ordered if reasons[a.name]),
        prune=tuple(a for a in ordered if not reasons[a.name]),
        reasons={name: tuple(why) for name, why in reasons.items() if why},
        protected=protected,
    )
    verify_plan(plan)
    return plan


def verify_plan(plan: RetentionPlan) -> None:
    """Raise ``RetentionSafetyError`` if ``plan`` would delete a pinned or protected artifact."""
    keep_names = {a.name for a in plan.keep}
    for artifact in plan.prune:
        if artifact.pinned or artifact.name in plan.protected:
            raise RetentionSafetyError(f"protected artifact marked for deletion: {artifact.name!r}")
        if artifact.name in keep_names:
            raise RetentionSafetyError(f"artifact in both keep and prune: {artifact.name!r}")
