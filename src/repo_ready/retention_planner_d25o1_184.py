"""Plan grandfather-father-son (GFS) retention for timestamped build artifacts.

Pure standard library.  :func:`plan_retention` takes the artifacts the caller
already listed and a :class:`RetentionPolicy`, and returns a
:class:`RetentionPlan` that splits them into keep and prune sets.  Nothing is
deleted here; the plan only says what would be.

Tiers
-----
Every timestamp must be timezone-aware and is normalised to UTC before it is
bucketed, so the same instant always lands in the same bucket whatever offset
it was recorded with.  The buckets are:

``hourly``   UTC calendar hour (``YYYY-MM-DD HH``)
``daily``    UTC calendar date
``weekly``   ISO 8601 week (Monday start, ISO year)
``monthly``  UTC calendar month

For a tier with count ``N`` the newest artifact of each of the ``N`` newest
buckets that hold any artifact is kept.  Tiers are evaluated independently,
so one artifact may be kept for several reasons.

Safety
------
Pinned artifacts and the ``keep_latest`` newest artifacts are protected: they
are kept even when every tier count is zero.  Before the plan is returned it
is checked that no protected artifact is in the prune set and that keep and
prune partition the input; a violation raises :class:`RetentionSafetyError`.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from datetime import datetime, timezone
from typing import Callable, Hashable, Iterable, Mapping

__all__ = [
    "Artifact",
    "RetentionPlan",
    "RetentionPolicy",
    "RetentionSafetyError",
    "plan_retention",
    "verify_plan",
]

REASON_PINNED = "pinned"
REASON_LATEST = "latest"


class RetentionSafetyError(RuntimeError):
    """Raised when a plan would delete a protected artifact."""


@dataclass(frozen=True)
class Artifact:
    name: str
    created_at: datetime
    size_bytes: int
    pinned: bool = False

    def __post_init__(self) -> None:
        if not isinstance(self.name, str) or not self.name:
            raise ValueError("artifact name must be a non-empty string")
        if not isinstance(self.created_at, datetime):
            raise TypeError(f"{self.name}: created_at must be a datetime")
        if self.created_at.utcoffset() is None:
            raise ValueError(f"{self.name}: created_at must be timezone-aware")
        if (
            isinstance(self.size_bytes, bool)
            or not isinstance(self.size_bytes, int)
            or self.size_bytes < 0
        ):
            raise ValueError(f"{self.name}: size_bytes must be a non-negative int")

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
        for name in ("hourly", "daily", "weekly", "monthly", "keep_latest"):
            value = getattr(self, name)
            if isinstance(value, bool) or not isinstance(value, int) or value < 0:
                raise ValueError(f"{name} must be a non-negative int")


@dataclass(frozen=True)
class RetentionPlan:
    keep: tuple[Artifact, ...]
    prune: tuple[Artifact, ...]
    protected: frozenset[str]
    reasons: Mapping[str, tuple[str, ...]] = field(default_factory=dict)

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


_TIERS: tuple[tuple[str, Callable[[datetime], Hashable]], ...] = (
    ("hourly", _hour_key),
    ("daily", _day_key),
    ("weekly", _week_key),
    ("monthly", _month_key),
)


def _newest_per_bucket(
    newest_first: list[Artifact],
    bucket_key: Callable[[datetime], Hashable],
    count: int,
) -> list[Artifact]:
    chosen: list[Artifact] = []
    seen: set[Hashable] = set()
    for artifact in newest_first:
        if len(chosen) >= count:
            break
        key = bucket_key(artifact.created_at_utc)
        if key not in seen:
            seen.add(key)
            chosen.append(artifact)
    return chosen


def verify_plan(plan: RetentionPlan, artifacts: Iterable[Artifact]) -> None:
    """Raise :class:`RetentionSafetyError` unless ``plan`` is safe for ``artifacts``."""
    expected = {artifact.name for artifact in artifacts}
    keep_names = {artifact.name for artifact in plan.keep}
    prune_names = {artifact.name for artifact in plan.prune}
    if keep_names & prune_names:
        raise RetentionSafetyError(
            f"artifacts both kept and pruned: {sorted(keep_names & prune_names)}"
        )
    if keep_names | prune_names != expected:
        raise RetentionSafetyError("plan does not cover exactly the given artifacts")
    unsafe = sorted(
        artifact.name
        for artifact in plan.prune
        if artifact.pinned or artifact.name in plan.protected
    )
    if unsafe:
        raise RetentionSafetyError(f"protected artifacts marked for deletion: {unsafe}")


def plan_retention(
    artifacts: Iterable[Artifact], policy: RetentionPolicy
) -> RetentionPlan:
    """Split ``artifacts`` into keep and prune sets according to ``policy``.

    Both result tuples are ordered newest first; ties on timestamp are broken
    by name so the plan is deterministic.
    """
    items = list(artifacts)
    names = [artifact.name for artifact in items]
    duplicates = sorted({name for name in names if names.count(name) > 1})
    if duplicates:
        raise ValueError(f"duplicate artifact names: {duplicates}")

    newest_first = sorted(
        items, key=lambda a: (a.created_at_utc, a.name), reverse=True
    )

    reasons: dict[str, list[str]] = {artifact.name: [] for artifact in newest_first}
    for artifact in newest_first:
        if artifact.pinned:
            reasons[artifact.name].append(REASON_PINNED)
    for artifact in newest_first[: policy.keep_latest]:
        reasons[artifact.name].append(REASON_LATEST)
    protected = frozenset(name for name, why in reasons.items() if why)

    for tier, bucket_key in _TIERS:
        for artifact in _newest_per_bucket(newest_first, bucket_key, getattr(policy, tier)):
            reasons[artifact.name].append(tier)

    plan = RetentionPlan(
        keep=tuple(a for a in newest_first if reasons[a.name]),
        prune=tuple(a for a in newest_first if not reasons[a.name]),
        protected=protected,
        reasons={name: tuple(why) for name, why in reasons.items() if why},
    )
    verify_plan(plan, items)
    return plan
