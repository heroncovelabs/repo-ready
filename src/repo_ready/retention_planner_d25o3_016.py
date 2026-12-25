"""Plan grandfather-father-son (GFS) retention for timestamped build artifacts.

``plan_retention`` splits a collection of :class:`Artifact` records into keep
and prune sets according to a :class:`RetentionPolicy`:

- ``hourly``, ``daily``, ``weekly`` and ``monthly`` give the number of most
  recent UTC buckets of each period that keep their newest artifact.  Weeks
  are ISO weeks (Monday start); every bucket boundary is evaluated in UTC, so
  artifacts stamped in other timezones are normalised first.
- ``keep_latest`` is a safety floor: the newest N artifacts are always kept,
  even when every period count is zero.
- Pinned artifacts are always kept regardless of the policy.

Timestamps must be timezone-aware; naive datetimes are rejected because their
bucket would be ambiguous.  Ties on timestamp are broken by name so identical
input always yields an identical plan.  Every plan is checked with
:func:`verify_plan` before it is returned, so a pinned or protected artifact
can never appear in the prune set.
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
        for field in ("hourly", "daily", "weekly", "monthly", "keep_latest"):
            value = getattr(self, field)
            if not isinstance(value, int) or isinstance(value, bool) or value < 0:
                raise ValueError(f"{field} must be a non-negative integer, got {value!r}")


@dataclass(frozen=True)
class RetentionPlan:
    keep: tuple[Artifact, ...]
    prune: tuple[Artifact, ...]
    reasons: dict[str, tuple[str, ...]]
    protected: frozenset[str]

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


_PERIODS: tuple[tuple[str, Callable[[datetime], Hashable]], ...] = (
    ("hourly", _hour_bucket),
    ("daily", _day_bucket),
    ("weekly", _week_bucket),
    ("monthly", _month_bucket),
)


def _utc(artifact: Artifact) -> datetime:
    moment = artifact.created_at
    if moment.tzinfo is None or moment.utcoffset() is None:
        raise ValueError(f"artifact {artifact.name!r} has a naive timestamp; use an aware datetime")
    return moment.astimezone(timezone.utc)


def _validate(artifacts: Iterable[Artifact]) -> list[Artifact]:
    items = list(artifacts)
    seen: set[str] = set()
    for artifact in items:
        if artifact.name in seen:
            raise ValueError(f"duplicate artifact name {artifact.name!r}")
        seen.add(artifact.name)
        if not isinstance(artifact.size_bytes, int) or artifact.size_bytes < 0:
            raise ValueError(f"artifact {artifact.name!r} has invalid size {artifact.size_bytes!r}")
    return items


def plan_retention(artifacts: Iterable[Artifact], policy: RetentionPolicy) -> RetentionPlan:
    """Classify ``artifacts`` into keep and prune sets under ``policy``."""
    items = _validate(artifacts)
    stamps = {artifact.name: _utc(artifact) for artifact in items}
    newest_first = sorted(items, key=lambda a: (stamps[a.name], a.name), reverse=True)

    reasons: dict[str, list[str]] = {artifact.name: [] for artifact in items}
    for artifact in newest_first[: policy.keep_latest]:
        reasons[artifact.name].append("latest")
    for artifact in items:
        if artifact.pinned:
            reasons[artifact.name].append("pinned")
    protected = frozenset(name for name, why in reasons.items() if why)

    for period, bucket_of in _PERIODS:
        limit = getattr(policy, period)
        filled: set[Hashable] = set()
        for artifact in newest_first:
            if len(filled) >= limit:
                break
            bucket = bucket_of(stamps[artifact.name])
            if bucket not in filled:
                filled.add(bucket)
                reasons[artifact.name].append(period)

    plan = RetentionPlan(
        keep=tuple(a for a in newest_first if reasons[a.name]),
        prune=tuple(a for a in newest_first if not reasons[a.name]),
        reasons={name: tuple(why) for name, why in reasons.items() if why},
        protected=protected,
    )
    verify_plan(plan)
    return plan


def verify_plan(plan: RetentionPlan) -> None:
    """Raise ``ValueError`` if a pinned or protected artifact is marked for deletion."""
    violations = sorted(a.name for a in plan.prune if a.pinned or a.name in plan.protected)
    if violations:
        raise ValueError(f"protected artifacts marked for deletion: {', '.join(violations)}")
