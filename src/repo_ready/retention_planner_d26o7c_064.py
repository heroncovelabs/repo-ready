"""GFS (grandfather-father-son) retention planner for timestamped build artifacts.

Artifacts are classified into keep and prune sets.  For each granularity
(hourly, daily, weekly, monthly) the newest artifact of each of the most recent
N buckets is kept, where N is the configured count for that granularity.
Buckets are computed in UTC: hours and days by calendar, weeks by ISO week and
months by calendar month.

Two safety rules apply regardless of the counts, even when all are zero:

* pinned artifacts are always kept;
* the newest ``keep_latest`` artifacts (the safety floor) are always kept.

The resulting plan reports the bytes reclaimed by pruning and is verified so
that no pinned or protected artifact is ever marked for deletion.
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
    """A build artifact identified by ``name`` with a timezone-aware timestamp."""

    name: str
    created_at: datetime
    size_bytes: int
    pinned: bool = False


@dataclass(frozen=True)
class RetentionPolicy:
    """How many buckets to keep per granularity, plus the latest-N safety floor."""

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
    """Outcome of planning: kept and pruned artifacts, newest first."""

    keep: tuple[Artifact, ...]
    prune: tuple[Artifact, ...]
    reasons: dict[str, tuple[str, ...]] = field(default_factory=dict)
    protected: frozenset[str] = frozenset()

    @property
    def reclaimed_bytes(self) -> int:
        return sum(artifact.size_bytes for artifact in self.prune)


def _hour_key(moment: datetime) -> Hashable:
    return (moment.year, moment.month, moment.day, moment.hour)


def _day_key(moment: datetime) -> Hashable:
    return moment.date()


def _week_key(moment: datetime) -> Hashable:
    iso = moment.isocalendar()
    return (iso.year, iso.week)


def _month_key(moment: datetime) -> Hashable:
    return (moment.year, moment.month)


_GRANULARITIES: tuple[tuple[str, Callable[[datetime], Hashable]], ...] = (
    (REASON_HOURLY, _hour_key),
    (REASON_DAILY, _day_key),
    (REASON_WEEKLY, _week_key),
    (REASON_MONTHLY, _month_key),
)


def plan_retention(artifacts: Iterable[Artifact], policy: RetentionPolicy) -> RetentionPlan:
    """Classify ``artifacts`` into keep and prune sets according to ``policy``.

    Raises ``ValueError`` for naive timestamps, negative sizes or duplicate
    names.  Ties between equal timestamps are broken by name for determinism.
    """
    ordered = _validated_newest_first(artifacts)
    utc_times = {artifact.name: artifact.created_at.astimezone(timezone.utc) for artifact in ordered}
    reasons: dict[str, list[str]] = {artifact.name: [] for artifact in ordered}

    for artifact in ordered:
        if artifact.pinned:
            reasons[artifact.name].append(REASON_PINNED)
    for artifact in ordered[: policy.keep_latest]:
        reasons[artifact.name].append(REASON_LATEST)
    protected = frozenset(name for name, why in reasons.items() if why)

    for reason, bucket_key in _GRANULARITIES:
        limit = getattr(policy, reason)
        seen: set[Hashable] = set()
        for artifact in ordered:
            if len(seen) >= limit:
                break
            key = bucket_key(utc_times[artifact.name])
            if key not in seen:
                seen.add(key)
                reasons[artifact.name].append(reason)

    plan = RetentionPlan(
        keep=tuple(artifact for artifact in ordered if reasons[artifact.name]),
        prune=tuple(artifact for artifact in ordered if not reasons[artifact.name]),
        reasons={name: tuple(why) for name, why in reasons.items() if why},
        protected=protected,
    )
    verify_plan(plan)
    return plan


def verify_plan(plan: RetentionPlan) -> None:
    """Raise ``RuntimeError`` if a pinned or protected artifact is marked for pruning."""
    for artifact in plan.prune:
        if artifact.pinned or artifact.name in plan.protected:
            raise RuntimeError(f"protected artifact {artifact.name!r} marked for deletion")


def _validated_newest_first(artifacts: Iterable[Artifact]) -> list[Artifact]:
    items = list(artifacts)
    names: set[str] = set()
    for artifact in items:
        if artifact.created_at.utcoffset() is None:
            raise ValueError(f"artifact {artifact.name!r} has a naive timestamp")
        if artifact.size_bytes < 0:
            raise ValueError(f"artifact {artifact.name!r} has a negative size")
        if artifact.name in names:
            raise ValueError(f"duplicate artifact name {artifact.name!r}")
        names.add(artifact.name)
    items.sort(key=lambda artifact: artifact.name)
    items.sort(key=lambda artifact: artifact.created_at, reverse=True)
    return items
