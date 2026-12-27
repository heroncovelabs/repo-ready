"""GFS (grandfather-father-son) retention planner for timestamped build artifacts.

:func:`plan_retention` splits artifacts into keep and prune sets.  Timestamps
must be timezone-aware and are bucketed in UTC.  For each granularity of a
:class:`RetentionPolicy` (hourly, daily, weekly, monthly) the artifacts are
walked newest first and the newest artifact of each distinct bucket is kept
until that granularity's count of buckets is filled.  Weekly buckets are ISO
weeks (Monday to Sunday).

Two safety rules apply regardless of the counts, even when all are zero:
pinned artifacts are always kept, and the newest ``keep_latest`` artifacts are
always kept.  Both are *protected*; :func:`verify_plan` raises
:class:`RetentionSafetyError` if a plan would prune any of them, and
:func:`plan_retention` runs that check before returning.
"""

from __future__ import annotations

from collections.abc import Callable, Iterable
from dataclasses import dataclass
from datetime import datetime, timezone

BucketKey = tuple[int, ...]

_GRANULARITIES: tuple[tuple[str, Callable[[datetime], BucketKey]], ...] = (
    ("hourly", lambda ts: (ts.year, ts.month, ts.day, ts.hour)),
    ("daily", lambda ts: (ts.year, ts.month, ts.day)),
    ("weekly", lambda ts: tuple(ts.isocalendar())[:2]),
    ("monthly", lambda ts: (ts.year, ts.month)),
)

REASON_PINNED = "pinned"
REASON_LATEST = "latest"


class RetentionError(ValueError):
    """Raised for invalid artifacts or policies."""


class RetentionSafetyError(RetentionError):
    """Raised when a plan would prune a pinned or protected artifact."""


@dataclass(frozen=True)
class Artifact:
    """A build artifact with a timezone-aware creation time and size."""

    name: str
    created_at: datetime
    size_bytes: int
    pinned: bool = False

    def __post_init__(self) -> None:
        if not isinstance(self.name, str) or not self.name.strip():
            raise RetentionError("artifact name must be a non-empty string")
        if self.created_at.tzinfo is None or self.created_at.utcoffset() is None:
            raise RetentionError(f"artifact {self.name!r}: created_at must be timezone-aware")
        if isinstance(self.size_bytes, bool) or not isinstance(self.size_bytes, int):
            raise RetentionError(f"artifact {self.name!r}: size_bytes must be an integer")
        if self.size_bytes < 0:
            raise RetentionError(f"artifact {self.name!r}: size_bytes must be non-negative")

    @property
    def created_at_utc(self) -> datetime:
        return self.created_at.astimezone(timezone.utc)


@dataclass(frozen=True)
class RetentionPolicy:
    """Number of hourly/daily/weekly/monthly buckets to keep, plus a latest-N floor."""

    hourly: int = 0
    daily: int = 0
    weekly: int = 0
    monthly: int = 0
    keep_latest: int = 1

    def __post_init__(self) -> None:
        for field in ("hourly", "daily", "weekly", "monthly", "keep_latest"):
            value = getattr(self, field)
            if isinstance(value, bool) or not isinstance(value, int) or value < 0:
                raise RetentionError(f"{field} must be a non-negative integer")


@dataclass(frozen=True)
class RetentionPlan:
    """Result of :func:`plan_retention`; ``keep`` and ``prune`` are newest first.

    ``reasons`` maps each kept artifact name to why it is kept, e.g.
    ``("pinned", "daily")``.  ``protected`` names the pinned and latest-N
    artifacts that must never be pruned.
    """

    keep: tuple[Artifact, ...]
    prune: tuple[Artifact, ...]
    reasons: dict[str, tuple[str, ...]]
    protected: frozenset[str]

    @property
    def reclaimed_bytes(self) -> int:
        return sum(artifact.size_bytes for artifact in self.prune)

    @property
    def retained_bytes(self) -> int:
        return sum(artifact.size_bytes for artifact in self.keep)


def plan_retention(artifacts: Iterable[Artifact], policy: RetentionPolicy) -> RetentionPlan:
    """Classify ``artifacts`` into keep and prune sets according to ``policy``."""
    ordered = sorted(artifacts, key=lambda a: (a.created_at_utc, a.name), reverse=True)
    names = [artifact.name for artifact in ordered]
    if len(set(names)) != len(names):
        raise RetentionError("artifact names must be unique")

    reasons: dict[str, list[str]] = {name: [] for name in names}
    for artifact in ordered:
        if artifact.pinned:
            reasons[artifact.name].append(REASON_PINNED)
    for artifact in ordered[: policy.keep_latest]:
        reasons[artifact.name].append(REASON_LATEST)
    protected = frozenset(name for name, why in reasons.items() if why)

    for granularity, bucket_of in _GRANULARITIES:
        limit = getattr(policy, granularity)
        seen: set[BucketKey] = set()
        for artifact in ordered:
            if len(seen) >= limit:
                break
            bucket = bucket_of(artifact.created_at_utc)
            if bucket not in seen:
                seen.add(bucket)
                reasons[artifact.name].append(granularity)

    plan = RetentionPlan(
        keep=tuple(a for a in ordered if reasons[a.name]),
        prune=tuple(a for a in ordered if not reasons[a.name]),
        reasons={name: tuple(why) for name, why in reasons.items() if why},
        protected=protected,
    )
    verify_plan(plan)
    return plan


def verify_plan(plan: RetentionPlan) -> None:
    """Raise :class:`RetentionSafetyError` if ``plan`` prunes a pinned or protected artifact."""
    unsafe = sorted(a.name for a in plan.prune if a.pinned or a.name in plan.protected)
    if unsafe:
        raise RetentionSafetyError(f"plan would prune protected artifact(s): {', '.join(unsafe)}")
