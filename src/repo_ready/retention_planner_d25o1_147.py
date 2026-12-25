"""GFS retention planner for timestamped build artifacts.

Artifacts are classified into keep and prune sets using a
grandfather-father-son scheme: for each tier (hourly, daily, weekly, monthly)
the newest artifact in each of the most recent ``N`` distinct UTC buckets is
kept.  Buckets are UTC calendar hours, UTC calendar days, ISO weeks (Monday
start) and UTC calendar months.

Two safety rules always apply regardless of the tier counts:

* pinned artifacts are never pruned;
* the newest ``keep_latest`` artifacts are always kept (the safety floor).

Every plan is checked by :func:`verify_plan` before it is returned, so a plan
that would delete a pinned or protected artifact is never produced.
"""

from __future__ import annotations

from collections.abc import Callable, Iterable
from dataclasses import dataclass
from datetime import datetime, timezone

_BucketKey = tuple[int, ...]


@dataclass(frozen=True)
class Artifact:
    """A build artifact identified by ``name`` with a timezone-aware timestamp."""

    name: str
    created_at: datetime
    size_bytes: int
    pinned: bool = False


@dataclass(frozen=True)
class RetentionPolicy:
    """Number of buckets to keep per tier plus the latest-N safety floor."""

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
                raise ValueError(f"{field} must not be negative")


@dataclass(frozen=True)
class RetentionPlan:
    """Result of planning: kept and pruned artifacts, newest first."""

    keep: tuple[Artifact, ...]
    prune: tuple[Artifact, ...]
    reasons: dict[str, tuple[str, ...]]
    protected: frozenset[str]

    @property
    def reclaimed_bytes(self) -> int:
        """Total size of the artifacts marked for deletion."""
        return sum(artifact.size_bytes for artifact in self.prune)


def _hour_key(moment: datetime) -> _BucketKey:
    return (moment.year, moment.month, moment.day, moment.hour)


def _day_key(moment: datetime) -> _BucketKey:
    return (moment.year, moment.month, moment.day)


def _week_key(moment: datetime) -> _BucketKey:
    iso = moment.isocalendar()
    return (iso.year, iso.week)


def _month_key(moment: datetime) -> _BucketKey:
    return (moment.year, moment.month)


_TIERS: tuple[tuple[str, Callable[[datetime], _BucketKey]], ...] = (
    ("hourly", _hour_key),
    ("daily", _day_key),
    ("weekly", _week_key),
    ("monthly", _month_key),
)


def _to_utc(artifact: Artifact) -> datetime:
    moment = artifact.created_at
    if moment.tzinfo is None or moment.utcoffset() is None:
        raise ValueError(f"artifact {artifact.name!r} has a naive timestamp")
    return moment.astimezone(timezone.utc)


def _validate(artifacts: Iterable[Artifact]) -> list[Artifact]:
    items = list(artifacts)
    seen: set[str] = set()
    for artifact in items:
        if artifact.name in seen:
            raise ValueError(f"duplicate artifact name {artifact.name!r}")
        seen.add(artifact.name)
        if isinstance(artifact.size_bytes, bool) or not isinstance(artifact.size_bytes, int):
            raise TypeError(f"artifact {artifact.name!r} size_bytes must be an int")
        if artifact.size_bytes < 0:
            raise ValueError(f"artifact {artifact.name!r} has negative size_bytes")
    return items


def plan_retention(artifacts: Iterable[Artifact], policy: RetentionPolicy) -> RetentionPlan:
    """Classify ``artifacts`` into keep and prune sets according to ``policy``.

    Raises ``ValueError`` for naive timestamps, duplicate names or negative
    sizes.  Ties on timestamp are broken by name so the plan is deterministic.
    """
    items = _validate(artifacts)
    ordered = sorted(items, key=lambda a: (_to_utc(a), a.name), reverse=True)
    reasons: dict[str, list[str]] = {a.name: [] for a in ordered}

    for artifact in ordered:
        if artifact.pinned:
            reasons[artifact.name].append("pinned")
    for artifact in ordered[: policy.keep_latest]:
        reasons[artifact.name].append("latest")
    protected = frozenset(name for name, why in reasons.items() if why)

    for tier, bucket_of in _TIERS:
        limit = getattr(policy, tier)
        buckets: set[_BucketKey] = set()
        for artifact in ordered:
            if len(buckets) >= limit:
                break
            key = bucket_of(_to_utc(artifact))
            if key not in buckets:
                buckets.add(key)
                reasons[artifact.name].append(tier)

    plan = RetentionPlan(
        keep=tuple(a for a in ordered if reasons[a.name]),
        prune=tuple(a for a in ordered if not reasons[a.name]),
        reasons={name: tuple(why) for name, why in reasons.items() if why},
        protected=protected,
    )
    verify_plan(plan)
    return plan


def verify_plan(plan: RetentionPlan) -> None:
    """Raise ``ValueError`` if ``plan`` would delete a pinned or protected artifact."""
    for artifact in plan.prune:
        if artifact.pinned or artifact.name in plan.protected:
            raise ValueError(f"artifact {artifact.name!r} is protected but marked for deletion")
    kept = {artifact.name for artifact in plan.keep}
    pruned = {artifact.name for artifact in plan.prune}
    if kept & pruned:
        raise ValueError("an artifact is marked both keep and prune")
