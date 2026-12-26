"""Plan grandfather-father-son (GFS) retention for timestamped build artifacts.

``plan_retention`` splits artifacts into keep and prune sets.  For each GFS
period (hourly, daily, weekly, monthly) the newest artifact in each of the
``N`` most recent non-empty buckets is kept, where buckets are UTC calendar
hours, days, ISO weeks and months.  An artifact may satisfy several periods at
once; every bucket it represents still counts toward that period's limit.

Two safety rules apply regardless of the configured counts, even when all of
them are zero:

- pinned artifacts are always kept;
- the ``keep_latest`` newest artifacts are always kept (the safety floor).

Pinned and floor artifacts are *protected*.  Every plan is checked with
``verify_plan`` before it is returned, so a protected artifact can never be
marked for deletion.  ``RetentionPlan.reclaimed_bytes`` is the total size of
the prune set.

Timestamps must be timezone-aware; they are normalised to UTC before
bucketing so the same instant always lands in the same bucket.
"""

from __future__ import annotations

from collections.abc import Callable, Hashable, Iterable
from dataclasses import dataclass
from datetime import datetime, timezone

__all__ = [
    "Artifact",
    "RetentionPlan",
    "RetentionPolicy",
    "plan_retention",
    "verify_plan",
]

REASON_PINNED = "pinned"
REASON_LATEST = "latest"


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
            raise ValueError(f"artifact {self.name!r} has negative size {self.size_bytes}")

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
        for field in ("hourly", "daily", "weekly", "monthly", "keep_latest"):
            value = getattr(self, field)
            if isinstance(value, bool) or not isinstance(value, int) or value < 0:
                raise ValueError(f"{field} must be a non-negative integer, got {value!r}")


@dataclass(frozen=True)
class RetentionPlan:
    keep: tuple[Artifact, ...]
    prune: tuple[Artifact, ...]
    protected: frozenset[str]
    reasons: dict[str, tuple[str, ...]]

    @property
    def reclaimed_bytes(self) -> int:
        return sum(artifact.size_bytes for artifact in self.prune)


def _hour_key(ts: datetime) -> Hashable:
    return (ts.year, ts.month, ts.day, ts.hour)


def _day_key(ts: datetime) -> Hashable:
    return ts.date()


def _week_key(ts: datetime) -> Hashable:
    iso = ts.isocalendar()
    return (iso.year, iso.week)


def _month_key(ts: datetime) -> Hashable:
    return (ts.year, ts.month)


_PERIODS: tuple[tuple[str, Callable[[datetime], Hashable]], ...] = (
    ("hourly", _hour_key),
    ("daily", _day_key),
    ("weekly", _week_key),
    ("monthly", _month_key),
)


def plan_retention(artifacts: Iterable[Artifact], policy: RetentionPolicy) -> RetentionPlan:
    """Classify ``artifacts`` into keep and prune sets according to ``policy``."""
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

    for period, bucket_key in _PERIODS:
        limit = getattr(policy, period)
        seen: set[Hashable] = set()
        for artifact in ordered:
            if len(seen) >= limit:
                break
            key = bucket_key(artifact.created_at_utc)
            if key not in seen:
                seen.add(key)
                reasons[artifact.name].append(period)

    plan = RetentionPlan(
        keep=tuple(a for a in ordered if reasons[a.name]),
        prune=tuple(a for a in ordered if not reasons[a.name]),
        protected=protected,
        reasons={name: tuple(why) for name, why in reasons.items() if why},
    )
    verify_plan(plan)
    return plan


def verify_plan(plan: RetentionPlan) -> None:
    """Raise ``ValueError`` if ``plan`` would delete a pinned or protected artifact."""
    unsafe = sorted(a.name for a in plan.prune if a.pinned or a.name in plan.protected)
    if unsafe:
        raise ValueError(f"plan would delete protected artifacts: {', '.join(unsafe)}")
    overlap = {a.name for a in plan.keep} & {a.name for a in plan.prune}
    if overlap:
        raise ValueError(f"artifacts are both kept and pruned: {', '.join(sorted(overlap))}")
