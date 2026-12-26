"""GFS (grandfather-father-son) retention planner for build artifacts.

Artifacts are classified into *keep* and *prune* sets using configurable
hourly, daily, weekly and monthly counts.  For each granularity the artifacts
are walked newest first and the newest artifact of each distinct UTC bucket is
kept until that granularity's count is used up.  Buckets are UTC calendar
hours, UTC calendar days, ISO weeks (Monday start) and UTC calendar months.

Two safety rules override the counts:

* pinned artifacts are always kept;
* the newest ``keep_latest`` artifacts form a safety floor and are always kept,
  even when every retention count is zero.

Timestamps must be timezone-aware; they are normalised to UTC before
bucketing.  Every plan is verified so that no pinned or protected artifact is
ever marked for deletion.
"""

from __future__ import annotations

from collections.abc import Callable, Hashable, Iterable
from dataclasses import dataclass
from datetime import datetime, timezone

REASON_PINNED = "pinned"
REASON_LATEST = "latest"
REASON_HOURLY = "hourly"
REASON_DAILY = "daily"
REASON_WEEKLY = "weekly"
REASON_MONTHLY = "monthly"


@dataclass(frozen=True)
class Artifact:
    """A timestamped build artifact."""

    name: str
    created_at: datetime
    size_bytes: int
    pinned: bool = False

    def __post_init__(self) -> None:
        if not self.name:
            raise ValueError("artifact name must be non-empty")
        if self.created_at.tzinfo is None or self.created_at.utcoffset() is None:
            raise ValueError(f"artifact {self.name!r} has a naive timestamp")
        if isinstance(self.size_bytes, bool) or not isinstance(self.size_bytes, int):
            raise TypeError(f"artifact {self.name!r} size_bytes must be an int")
        if self.size_bytes < 0:
            raise ValueError(f"artifact {self.name!r} size_bytes must be >= 0")

    @property
    def created_utc(self) -> datetime:
        return self.created_at.astimezone(timezone.utc)


@dataclass(frozen=True)
class RetentionPolicy:
    """How many buckets to keep per granularity, plus the latest-N floor."""

    hourly: int = 0
    daily: int = 0
    weekly: int = 0
    monthly: int = 0
    keep_latest: int = 1

    def __post_init__(self) -> None:
        for field in ("hourly", "daily", "weekly", "monthly", "keep_latest"):
            value = getattr(self, field)
            if isinstance(value, bool) or not isinstance(value, int):
                raise TypeError(f"{field} must be an int")
            if value < 0:
                raise ValueError(f"{field} must be >= 0")


@dataclass(frozen=True)
class RetentionPlan:
    """Result of planning: which artifacts to keep and which to prune."""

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


def _hour_key(moment: datetime) -> Hashable:
    return (moment.year, moment.month, moment.day, moment.hour)


def _day_key(moment: datetime) -> Hashable:
    return moment.date()


def _week_key(moment: datetime) -> Hashable:
    iso = moment.isocalendar()
    return (iso.year, iso.week)


def _month_key(moment: datetime) -> Hashable:
    return (moment.year, moment.month)


_GRANULARITIES: tuple[tuple[str, str, Callable[[datetime], Hashable]], ...] = (
    ("hourly", REASON_HOURLY, _hour_key),
    ("daily", REASON_DAILY, _day_key),
    ("weekly", REASON_WEEKLY, _week_key),
    ("monthly", REASON_MONTHLY, _month_key),
)


def plan_retention(artifacts: Iterable[Artifact], policy: RetentionPolicy) -> RetentionPlan:
    """Classify ``artifacts`` into keep and prune sets according to ``policy``.

    Raises ``ValueError`` when two artifacts share a name.  Both result sets
    are ordered newest first (ties broken by name).
    """
    ordered = sorted(artifacts, key=lambda a: a.name)
    ordered.sort(key=lambda a: a.created_utc, reverse=True)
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

    for field, reason, bucket_key in _GRANULARITIES:
        remaining = getattr(policy, field)
        seen: set[Hashable] = set()
        for artifact in ordered:
            if remaining == 0:
                break
            key = bucket_key(artifact.created_utc)
            if key in seen:
                continue
            seen.add(key)
            reasons[artifact.name].append(reason)
            remaining -= 1

    plan = RetentionPlan(
        keep=tuple(a for a in ordered if reasons[a.name]),
        prune=tuple(a for a in ordered if not reasons[a.name]),
        reasons={name: tuple(why) for name, why in reasons.items() if why},
        protected=protected,
    )
    verify_plan(plan)
    return plan


def verify_plan(plan: RetentionPlan) -> None:
    """Raise ``RuntimeError`` if a pinned or protected artifact would be pruned."""
    kept = {artifact.name for artifact in plan.keep}
    for artifact in plan.prune:
        if artifact.pinned or artifact.name in plan.protected or artifact.name in kept:
            raise RuntimeError(f"artifact {artifact.name!r} is protected but marked for deletion")
