"""Plan grandfather-father-son (GFS) retention for timestamped build artifacts.

``plan_retention`` splits artifacts into keep and prune sets.  Each GFS tier
(hourly, daily, weekly, monthly) keeps the newest artifact of each of its
``N`` most recent non-empty buckets, where buckets are UTC calendar hours,
days, ISO weeks and months.  Tiers are evaluated independently, so one
artifact may satisfy several tiers at once.

Two safety rules apply regardless of the tier counts, even when all are zero:

- pinned artifacts are always kept;
- the ``keep_latest`` newest artifacts form a safety floor and are always kept.

Timestamps must be timezone-aware; they are normalised to UTC before
bucketing so that equivalent instants in different zones land in the same
bucket.  The finished plan is verified before it is returned: if a pinned or
protected artifact were ever marked for pruning, ``RetentionSafetyError`` is
raised instead of returning a destructive plan.
"""

from __future__ import annotations

from collections.abc import Callable, Hashable, Iterable
from dataclasses import dataclass, field
from datetime import datetime, timezone

__all__ = [
    "Artifact",
    "RetentionPlan",
    "RetentionPolicy",
    "RetentionSafetyError",
    "plan_retention",
]


class RetentionSafetyError(RuntimeError):
    """Raised when a plan would delete a pinned or protected artifact."""


@dataclass(frozen=True)
class Artifact:
    name: str
    created_at: datetime
    size_bytes: int
    pinned: bool = False


@dataclass(frozen=True)
class RetentionPolicy:
    hourly: int = 0
    daily: int = 0
    weekly: int = 0
    monthly: int = 0
    keep_latest: int = 1

    def __post_init__(self) -> None:
        for name in ("hourly", "daily", "weekly", "monthly", "keep_latest"):
            value = getattr(self, name)
            if isinstance(value, bool) or not isinstance(value, int) or value < 0:
                raise ValueError(f"{name} must be a non-negative integer, got {value!r}")


@dataclass(frozen=True)
class RetentionPlan:
    keep: tuple[Artifact, ...]
    prune: tuple[Artifact, ...]
    reasons: dict[str, tuple[str, ...]] = field(default_factory=dict)

    @property
    def reclaimed_bytes(self) -> int:
        return sum(artifact.size_bytes for artifact in self.prune)


def _hour_bucket(moment: datetime) -> Hashable:
    return (moment.year, moment.month, moment.day, moment.hour)


def _day_bucket(moment: datetime) -> Hashable:
    return moment.date()


def _week_bucket(moment: datetime) -> Hashable:
    iso = moment.isocalendar()
    return (iso.year, iso.week)


def _month_bucket(moment: datetime) -> Hashable:
    return (moment.year, moment.month)


_TIERS: tuple[tuple[str, Callable[[datetime], Hashable]], ...] = (
    ("hourly", _hour_bucket),
    ("daily", _day_bucket),
    ("weekly", _week_bucket),
    ("monthly", _month_bucket),
)


def _to_utc(artifact: Artifact) -> datetime:
    moment = artifact.created_at
    if moment.tzinfo is None or moment.utcoffset() is None:
        raise ValueError(f"artifact {artifact.name!r} has a naive timestamp; use timezone-aware datetimes")
    return moment.astimezone(timezone.utc)


def _validate(artifacts: list[Artifact]) -> None:
    seen: set[str] = set()
    for artifact in artifacts:
        if artifact.name in seen:
            raise ValueError(f"duplicate artifact name {artifact.name!r}")
        seen.add(artifact.name)
        if isinstance(artifact.size_bytes, bool) or not isinstance(artifact.size_bytes, int) or artifact.size_bytes < 0:
            raise ValueError(f"artifact {artifact.name!r} has invalid size {artifact.size_bytes!r}")


def _verify(artifacts: list[Artifact], plan: RetentionPlan, protected: set[str]) -> None:
    keep_names = {artifact.name for artifact in plan.keep}
    prune_names = {artifact.name for artifact in plan.prune}
    if keep_names & prune_names or len(keep_names) + len(prune_names) != len(artifacts):
        raise RetentionSafetyError("keep and prune sets must partition the input artifacts")
    unsafe = sorted(protected & prune_names)
    if unsafe:
        raise RetentionSafetyError(f"plan would prune protected artifacts: {', '.join(unsafe)}")


def plan_retention(artifacts: Iterable[Artifact], policy: RetentionPolicy) -> RetentionPlan:
    """Return a verified keep/prune plan for ``artifacts`` under ``policy``.

    Both sets are ordered newest first; ties on timestamp are broken by name so
    identical input always yields an identical plan.
    """
    items = list(artifacts)
    _validate(items)
    stamps = {artifact.name: _to_utc(artifact) for artifact in items}
    ordered = sorted(items, key=lambda a: a.name)
    ordered.sort(key=lambda a: stamps[a.name], reverse=True)

    reasons: dict[str, list[str]] = {artifact.name: [] for artifact in ordered}
    for artifact in ordered:
        if artifact.pinned:
            reasons[artifact.name].append("pinned")
    for artifact in ordered[: policy.keep_latest]:
        reasons[artifact.name].append("latest")

    for tier, bucket_of in _TIERS:
        limit = getattr(policy, tier)
        seen: set[Hashable] = set()
        for artifact in ordered:
            if len(seen) >= limit:
                break
            bucket = bucket_of(stamps[artifact.name])
            if bucket not in seen:
                seen.add(bucket)
                reasons[artifact.name].append(tier)

    protected = {name for name, why in reasons.items() if "pinned" in why or "latest" in why}
    plan = RetentionPlan(
        keep=tuple(a for a in ordered if reasons[a.name]),
        prune=tuple(a for a in ordered if not reasons[a.name]),
        reasons={name: tuple(why) for name, why in reasons.items() if why},
    )
    _verify(items, plan, protected)
    return plan
