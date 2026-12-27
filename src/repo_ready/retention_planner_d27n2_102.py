"""GFS (grandfather-father-son) retention planner for timestamped build artifacts.

``plan_retention`` splits artifacts into keep and prune sets.  For each of the
hourly, daily, weekly and monthly periods the newest artifact in each of the
most recent ``N`` distinct buckets is kept.  Buckets are computed in UTC:
hours and days by calendar, weeks by ISO week, months by calendar month.

Two safety rules always apply, even when every period count is zero:

* pinned artifacts are never pruned;
* the newest ``keep_latest`` artifacts are never pruned.

Every plan is checked with ``verify_plan`` before it is returned, so a plan
that would delete a pinned or protected artifact can never escape.
"""

from __future__ import annotations

from collections.abc import Callable, Hashable, Iterable
from dataclasses import dataclass, field
from datetime import datetime, timezone

REASON_PINNED = "pinned"
REASON_LATEST = "latest"
REASON_HOURLY = "hourly"
REASON_DAILY = "daily"
REASON_WEEKLY = "weekly"
REASON_MONTHLY = "monthly"


@dataclass(frozen=True)
class Artifact:
    """A build artifact; ``created_at`` must be timezone-aware."""

    name: str
    created_at: datetime
    size_bytes: int
    pinned: bool = False


@dataclass(frozen=True)
class RetentionPolicy:
    """Number of buckets to keep per period plus the latest-N safety floor."""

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
    """Result of planning; artifacts in each set are ordered newest first."""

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
    (REASON_HOURLY, _hour_key),
    (REASON_DAILY, _day_key),
    (REASON_WEEKLY, _week_key),
    (REASON_MONTHLY, _month_key),
)


def _validate(artifacts: Iterable[Artifact]) -> list[Artifact]:
    items = list(artifacts)
    seen: set[str] = set()
    for artifact in items:
        if artifact.name in seen:
            raise ValueError(f"duplicate artifact name: {artifact.name}")
        seen.add(artifact.name)
        if artifact.created_at.utcoffset() is None:
            raise ValueError(f"artifact {artifact.name} has a naive timestamp")
        size = artifact.size_bytes
        if isinstance(size, bool) or not isinstance(size, int) or size < 0:
            raise ValueError(f"artifact {artifact.name} has an invalid size")
    return items


def plan_retention(artifacts: Iterable[Artifact], policy: RetentionPolicy) -> RetentionPlan:
    """Classify ``artifacts`` into keep and prune sets according to ``policy``.

    Raises ``ValueError`` for duplicate names, naive timestamps or negative
    sizes.
    """
    items = _validate(artifacts)
    newest_first = sorted(
        items,
        key=lambda a: (a.created_at.astimezone(timezone.utc), a.name),
        reverse=True,
    )
    reasons: dict[str, list[str]] = {a.name: [] for a in newest_first}

    for artifact in newest_first:
        if artifact.pinned:
            reasons[artifact.name].append(REASON_PINNED)
    for artifact in newest_first[: policy.keep_latest]:
        reasons[artifact.name].append(REASON_LATEST)
    protected = frozenset(name for name, why in reasons.items() if why)

    for reason, bucket_of in _PERIODS:
        limit = getattr(policy, reason)
        buckets: set[Hashable] = set()
        for artifact in newest_first:
            if len(buckets) >= limit:
                break
            bucket = bucket_of(artifact.created_at.astimezone(timezone.utc))
            if bucket not in buckets:
                buckets.add(bucket)
                reasons[artifact.name].append(reason)

    plan = RetentionPlan(
        keep=tuple(a for a in newest_first if reasons[a.name]),
        prune=tuple(a for a in newest_first if not reasons[a.name]),
        reasons={name: tuple(why) for name, why in reasons.items() if why},
        protected=protected,
    )
    verify_plan(plan)
    return plan


def verify_plan(plan: RetentionPlan) -> None:
    """Raise ``RuntimeError`` if ``plan`` prunes a pinned or protected artifact."""
    for artifact in plan.prune:
        if artifact.pinned or artifact.name in plan.protected:
            raise RuntimeError(f"plan would delete protected artifact {artifact.name}")
