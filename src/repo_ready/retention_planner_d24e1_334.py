"""GFS (grandfather-father-son) retention planner for timestamped build artifacts.

Artifacts are grouped into hourly, daily, ISO-weekly and monthly buckets in
UTC.  For each tier the newest artifact of each of the ``N`` most recent
buckets is kept.  Independently of those counts, pinned artifacts and the
``keep_latest`` newest artifacts (the safety floor) are always kept, even when
every tier count is zero.  Everything else is planned for pruning, and the
plan reports how many bytes pruning would reclaim.

Timestamps must be timezone-aware; they are normalized to UTC before
bucketing so artifacts recorded with different offsets compare correctly.
"""

from __future__ import annotations

from collections.abc import Callable, Hashable, Iterable
from dataclasses import dataclass, field
from datetime import datetime, timezone

TIER_NAMES = ("hourly", "daily", "weekly", "monthly")
PINNED_REASON = "pinned"
LATEST_REASON = "latest"


@dataclass(frozen=True)
class Artifact:
    """A build artifact with a unique name, creation time and size."""

    name: str
    created_at: datetime
    size_bytes: int
    pinned: bool = False


@dataclass(frozen=True)
class RetentionPolicy:
    """How many buckets of each tier to keep, plus a latest-N safety floor."""

    hourly: int = 0
    daily: int = 0
    weekly: int = 0
    monthly: int = 0
    keep_latest: int = 1

    def __post_init__(self) -> None:
        for name in (*TIER_NAMES, "keep_latest"):
            value = getattr(self, name)
            if isinstance(value, bool) or not isinstance(value, int) or value < 0:
                raise ValueError(f"{name} must be a non-negative integer")


@dataclass(frozen=True)
class RetentionPlan:
    """Result of planning: artifacts to keep and prune, newest first."""

    keep: tuple[Artifact, ...]
    prune: tuple[Artifact, ...]
    reasons: dict[str, tuple[str, ...]] = field(default_factory=dict)
    protected: frozenset[str] = frozenset()

    @property
    def reclaimed_bytes(self) -> int:
        """Total size of the artifacts planned for pruning."""
        return sum(artifact.size_bytes for artifact in self.prune)


class RetentionSafetyError(RuntimeError):
    """Raised when a plan would delete a pinned or protected artifact."""


def _hour_key(moment: datetime) -> Hashable:
    return (moment.year, moment.month, moment.day, moment.hour)


def _day_key(moment: datetime) -> Hashable:
    return moment.date()


def _week_key(moment: datetime) -> Hashable:
    iso = moment.isocalendar()
    return (iso[0], iso[1])


def _month_key(moment: datetime) -> Hashable:
    return (moment.year, moment.month)


_BUCKET_KEYS: dict[str, Callable[[datetime], Hashable]] = {
    "hourly": _hour_key,
    "daily": _day_key,
    "weekly": _week_key,
    "monthly": _month_key,
}


def to_utc(moment: datetime) -> datetime:
    """Return ``moment`` in UTC; naive datetimes are rejected."""
    if moment.tzinfo is None or moment.utcoffset() is None:
        raise ValueError("artifact timestamps must be timezone-aware")
    return moment.astimezone(timezone.utc)


def _validate(artifacts: Iterable[Artifact]) -> list[Artifact]:
    items = list(artifacts)
    seen: set[str] = set()
    for artifact in items:
        if artifact.name in seen:
            raise ValueError(f"duplicate artifact name: {artifact.name}")
        seen.add(artifact.name)
        if isinstance(artifact.size_bytes, bool) or not isinstance(artifact.size_bytes, int):
            raise ValueError(f"size_bytes of {artifact.name} must be an integer")
        if artifact.size_bytes < 0:
            raise ValueError(f"size_bytes of {artifact.name} must be non-negative")
        to_utc(artifact.created_at)
    return items


def plan_retention(artifacts: Iterable[Artifact], policy: RetentionPolicy) -> RetentionPlan:
    """Classify ``artifacts`` into keep and prune sets according to ``policy``.

    Raises ``ValueError`` for naive timestamps, duplicate names or invalid
    sizes, and :class:`RetentionSafetyError` if the resulting plan would
    prune a protected artifact.
    """
    items = _validate(artifacts)
    newest_first = sorted(
        items, key=lambda artifact: (to_utc(artifact.created_at), artifact.name), reverse=True
    )
    reasons: dict[str, list[str]] = {artifact.name: [] for artifact in newest_first}

    for artifact in newest_first[: policy.keep_latest]:
        reasons[artifact.name].append(LATEST_REASON)
    for artifact in newest_first:
        if artifact.pinned:
            reasons[artifact.name].append(PINNED_REASON)
    protected = frozenset(name for name, why in reasons.items() if why)

    for tier in TIER_NAMES:
        limit = getattr(policy, tier)
        bucket_key = _BUCKET_KEYS[tier]
        buckets: set[Hashable] = set()
        for artifact in newest_first:
            if len(buckets) >= limit:
                break
            key = bucket_key(to_utc(artifact.created_at))
            if key not in buckets:
                buckets.add(key)
                reasons[artifact.name].append(tier)

    plan = RetentionPlan(
        keep=tuple(artifact for artifact in newest_first if reasons[artifact.name]),
        prune=tuple(artifact for artifact in newest_first if not reasons[artifact.name]),
        reasons={name: tuple(why) for name, why in reasons.items() if why},
        protected=protected,
    )
    verify_plan(plan)
    return plan


def verify_plan(plan: RetentionPlan) -> None:
    """Raise :class:`RetentionSafetyError` if a pinned or protected artifact is pruned."""
    unsafe = sorted(
        artifact.name
        for artifact in plan.prune
        if artifact.pinned or artifact.name in plan.protected
    )
    if unsafe:
        raise RetentionSafetyError(f"plan prunes protected artifacts: {', '.join(unsafe)}")
