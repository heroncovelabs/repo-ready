"""GFS (grandfather-father-son) retention planner for timestamped build artifacts.

Artifacts are bucketed by their UTC creation time into hourly, daily, ISO-weekly
and monthly buckets.  For each granularity the newest artifact of each of the
``N`` most recent buckets is kept.  Independently of those counts, pinned
artifacts and the ``keep_latest`` newest artifacts (the safety floor) are always
kept.  Everything else is planned for pruning, and the plan reports how many
bytes the prune set would reclaim.

Timestamps must be timezone-aware; they are normalized to UTC before bucketing
so that the same instant always lands in the same bucket regardless of the
offset it was recorded with.
"""

from __future__ import annotations

from collections.abc import Callable, Hashable, Iterable, Mapping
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
    """A build artifact identified by a unique ``name``."""

    name: str
    created_at: datetime
    size_bytes: int
    pinned: bool = False

    def __post_init__(self) -> None:
        if not self.name:
            raise ValueError("artifact name must be non-empty")
        if self.created_at.tzinfo is None or self.created_at.utcoffset() is None:
            raise ValueError(f"artifact {self.name!r} has a naive timestamp")
        if self.size_bytes < 0:
            raise ValueError(f"artifact {self.name!r} has a negative size")


@dataclass(frozen=True)
class RetentionPolicy:
    """How many buckets of each granularity to keep, plus the latest-N floor."""

    hourly: int = 0
    daily: int = 0
    weekly: int = 0
    monthly: int = 0
    keep_latest: int = 1

    def __post_init__(self) -> None:
        for field_name in ("hourly", "daily", "weekly", "monthly", "keep_latest"):
            if getattr(self, field_name) < 0:
                raise ValueError(f"{field_name} must be non-negative")


@dataclass(frozen=True)
class RetentionPlan:
    """Result of planning: kept and pruned artifacts, newest first."""

    keep: tuple[Artifact, ...]
    prune: tuple[Artifact, ...]
    reasons: Mapping[str, tuple[str, ...]]

    @property
    def reclaimed_bytes(self) -> int:
        return sum(artifact.size_bytes for artifact in self.prune)


def _utc(artifact: Artifact) -> datetime:
    return artifact.created_at.astimezone(timezone.utc)


def _hour_key(moment: datetime) -> Hashable:
    return (moment.year, moment.month, moment.day, moment.hour)


def _day_key(moment: datetime) -> Hashable:
    return moment.date()


def _week_key(moment: datetime) -> Hashable:
    iso = moment.isocalendar()
    return (iso[0], iso[1])


def _month_key(moment: datetime) -> Hashable:
    return (moment.year, moment.month)


# Each reason doubles as the name of the matching RetentionPolicy count field.
_BUCKETS: tuple[tuple[str, Callable[[datetime], Hashable]], ...] = (
    (REASON_HOURLY, _hour_key),
    (REASON_DAILY, _day_key),
    (REASON_WEEKLY, _week_key),
    (REASON_MONTHLY, _month_key),
)


def plan_retention(artifacts: Iterable[Artifact], policy: RetentionPolicy) -> RetentionPlan:
    """Classify ``artifacts`` into keep and prune sets according to ``policy``.

    Raises ``ValueError`` when two artifacts share a name.
    """
    ordered = sorted(artifacts, key=lambda a: (_utc(a), a.name), reverse=True)
    names = [artifact.name for artifact in ordered]
    if len(set(names)) != len(names):
        raise ValueError("artifact names must be unique")

    reasons: dict[str, list[str]] = {name: [] for name in names}
    for artifact in ordered:
        if artifact.pinned:
            reasons[artifact.name].append(REASON_PINNED)
    for artifact in ordered[: policy.keep_latest]:
        reasons[artifact.name].append(REASON_LATEST)

    for reason, bucket_key in _BUCKETS:
        limit = getattr(policy, reason)
        seen: set[Hashable] = set()
        for artifact in ordered:
            if len(seen) >= limit:
                break
            key = bucket_key(_utc(artifact))
            if key not in seen:
                seen.add(key)
                reasons[artifact.name].append(reason)

    plan = RetentionPlan(
        keep=tuple(a for a in ordered if reasons[a.name]),
        prune=tuple(a for a in ordered if not reasons[a.name]),
        reasons={name: tuple(why) for name, why in reasons.items() if why},
    )
    verify_plan(plan, ordered, policy)
    return plan


def verify_plan(plan: RetentionPlan, artifacts: Iterable[Artifact], policy: RetentionPolicy) -> None:
    """Raise ``AssertionError`` if ``plan`` would delete a pinned or protected artifact."""
    ordered = sorted(artifacts, key=lambda a: (_utc(a), a.name), reverse=True)
    protected = {a.name for a in ordered if a.pinned}
    protected.update(a.name for a in ordered[: policy.keep_latest])
    doomed = sorted(protected.intersection(a.name for a in plan.prune))
    if doomed:
        raise AssertionError(f"plan prunes protected artifacts: {', '.join(doomed)}")
