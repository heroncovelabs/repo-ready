"""GFS (grandfather-father-son) retention planning for timestamped build artifacts.

Artifacts are bucketed by UTC hour, day, ISO week, and month. For each
granularity the newest artifact of each of the most recent N buckets is kept.
Pinned artifacts and the latest-N safety floor are always kept, regardless of
the bucket counts. The planner is pure: it never deletes anything, it only
returns a plan whose safety invariants have been verified.
"""

from __future__ import annotations

from collections.abc import Callable, Hashable, Iterable
from dataclasses import dataclass, field
from datetime import UTC, datetime

REASON_PINNED = "pinned"
REASON_LATEST = "latest"
REASON_HOURLY = "hourly"
REASON_DAILY = "daily"
REASON_WEEKLY = "weekly"
REASON_MONTHLY = "monthly"

PROTECTED_REASONS = frozenset({REASON_PINNED, REASON_LATEST})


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

    @property
    def created_at_utc(self) -> datetime:
        return self.created_at.astimezone(UTC)


@dataclass(frozen=True)
class RetentionPolicy:
    hourly: int = 0
    daily: int = 0
    weekly: int = 0
    monthly: int = 0
    keep_latest: int = 1

    def __post_init__(self) -> None:
        for name in ("hourly", "daily", "weekly", "monthly", "keep_latest"):
            if getattr(self, name) < 0:
                raise ValueError(f"{name} must be non-negative")


@dataclass(frozen=True)
class RetentionPlan:
    keep: tuple[Artifact, ...]
    prune: tuple[Artifact, ...]
    reasons: dict[str, frozenset[str]] = field(default_factory=dict)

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


_GRANULARITIES: tuple[tuple[str, Callable[[datetime], Hashable]], ...] = (
    (REASON_HOURLY, _hour_key),
    (REASON_DAILY, _day_key),
    (REASON_WEEKLY, _week_key),
    (REASON_MONTHLY, _month_key),
)


def _newest_per_bucket(
    newest_first: list[Artifact], key: Callable[[datetime], Hashable], count: int
) -> list[Artifact]:
    selected: list[Artifact] = []
    seen: set[Hashable] = set()
    for artifact in newest_first:
        if len(selected) >= count:
            break
        bucket = key(artifact.created_at_utc)
        if bucket not in seen:
            seen.add(bucket)
            selected.append(artifact)
    return selected


def plan_retention(artifacts: Iterable[Artifact], policy: RetentionPolicy) -> RetentionPlan:
    """Split ``artifacts`` into keep and prune sets according to ``policy``."""
    items = list(artifacts)
    names = [artifact.name for artifact in items]
    if len(set(names)) != len(names):
        raise ValueError("artifact names must be unique")

    newest_first = sorted(items, key=lambda a: (a.created_at_utc, a.name), reverse=True)
    reasons: dict[str, set[str]] = {}

    def mark(artifact: Artifact, reason: str) -> None:
        reasons.setdefault(artifact.name, set()).add(reason)

    for artifact in newest_first:
        if artifact.pinned:
            mark(artifact, REASON_PINNED)
    for artifact in newest_first[: policy.keep_latest]:
        mark(artifact, REASON_LATEST)
    for reason, key in _GRANULARITIES:
        for artifact in _newest_per_bucket(newest_first, key, getattr(policy, reason)):
            mark(artifact, reason)

    plan = RetentionPlan(
        keep=tuple(a for a in newest_first if a.name in reasons),
        prune=tuple(a for a in newest_first if a.name not in reasons),
        reasons={name: frozenset(why) for name, why in reasons.items()},
    )
    verify_plan(plan, policy)
    return plan


def verify_plan(plan: RetentionPlan, policy: RetentionPolicy) -> None:
    """Raise ``ValueError`` if the plan would delete a pinned or protected artifact."""
    pruned = {artifact.name for artifact in plan.prune}
    kept = {artifact.name for artifact in plan.keep}
    if pruned & kept:
        raise ValueError(f"artifacts both kept and pruned: {sorted(pruned & kept)}")
    for artifact in plan.prune:
        if artifact.pinned:
            raise ValueError(f"pinned artifact {artifact.name!r} marked for deletion")
        if PROTECTED_REASONS & plan.reasons.get(artifact.name, frozenset()):
            raise ValueError(f"protected artifact {artifact.name!r} marked for deletion")
    everything = sorted(
        (*plan.keep, *plan.prune), key=lambda a: (a.created_at_utc, a.name), reverse=True
    )
    for artifact in everything[: policy.keep_latest]:
        if artifact.name in pruned:
            raise ValueError(f"latest artifact {artifact.name!r} marked for deletion")
