"""Grandfather-father-son (GFS) retention planner for timestamped build artifacts.

:func:`plan_retention` splits artifacts into keep and prune sets.  For each
granularity (hourly, daily, weekly, monthly) the policy count ``N`` keeps the
newest artifact of each of the ``N`` most recent buckets that contain an
artifact.  Buckets are computed in UTC: hours and days are calendar
hours/days, weeks are ISO weeks (Monday start) and months are calendar months.

Two safety rules apply regardless of the counts, even when they are all zero:

* pinned artifacts are always kept;
* the ``keep_latest`` newest artifacts are always kept (the safety floor).

The resulting :class:`RetentionPlan` reports the bytes reclaimed by pruning,
and :func:`verify_plan` raises :class:`RetentionSafetyError` if any pinned or
protected artifact was marked for deletion.  :func:`plan_retention` runs that
verification before returning.
"""

from __future__ import annotations

from collections.abc import Callable, Hashable, Iterable
from dataclasses import dataclass, field
from datetime import datetime, timezone


class RetentionError(ValueError):
    """Raised for malformed artifacts or policies."""


class RetentionSafetyError(RetentionError):
    """Raised when a plan would delete a pinned or protected artifact."""


@dataclass(frozen=True)
class Artifact:
    """A build artifact with a timezone-aware creation time."""

    name: str
    created_at: datetime
    size_bytes: int
    pinned: bool = False

    def __post_init__(self) -> None:
        if not isinstance(self.name, str) or not self.name.strip():
            raise RetentionError("artifact name must be a non-empty string")
        if not isinstance(self.created_at, datetime):
            raise RetentionError(f"{self.name}: created_at must be a datetime")
        if self.created_at.utcoffset() is None:
            raise RetentionError(f"{self.name}: created_at must be timezone-aware")
        if isinstance(self.size_bytes, bool) or not isinstance(self.size_bytes, int):
            raise RetentionError(f"{self.name}: size_bytes must be an integer")
        if self.size_bytes < 0:
            raise RetentionError(f"{self.name}: size_bytes must be non-negative")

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
        for name in ("hourly", "daily", "weekly", "monthly", "keep_latest"):
            value = getattr(self, name)
            if isinstance(value, bool) or not isinstance(value, int) or value < 0:
                raise RetentionError(f"{name} must be a non-negative integer")


@dataclass(frozen=True)
class RetentionPlan:
    """Keep/prune split, newest first, with the reasons each artifact is kept."""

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


_BUCKETS: tuple[tuple[str, Callable[[datetime], Hashable]], ...] = (
    ("hourly", _hour_key),
    ("daily", _day_key),
    ("weekly", _week_key),
    ("monthly", _month_key),
)


def plan_retention(
    artifacts: Iterable[Artifact], policy: RetentionPolicy
) -> RetentionPlan:
    """Classify ``artifacts`` into keep and prune sets under ``policy``."""
    ordered = sorted(artifacts, key=lambda a: (a.created_utc, a.name), reverse=True)
    names = [artifact.name for artifact in ordered]
    if len(set(names)) != len(names):
        raise RetentionError("artifact names must be unique")

    reasons: dict[str, list[str]] = {name: [] for name in names}
    for artifact in ordered:
        if artifact.pinned:
            reasons[artifact.name].append("pinned")
    for artifact in ordered[: policy.keep_latest]:
        reasons[artifact.name].append("latest")

    for label, bucket_key in _BUCKETS:
        count = getattr(policy, label)
        seen: set[Hashable] = set()
        for artifact in ordered:
            if len(seen) >= count:
                break
            key = bucket_key(artifact.created_utc)
            if key not in seen:
                seen.add(key)
                reasons[artifact.name].append(label)

    protected = frozenset(
        name for name, why in reasons.items() if "pinned" in why or "latest" in why
    )
    plan = RetentionPlan(
        keep=tuple(a for a in ordered if reasons[a.name]),
        prune=tuple(a for a in ordered if not reasons[a.name]),
        reasons={name: tuple(why) for name, why in reasons.items() if why},
        protected=protected,
    )
    verify_plan(plan)
    return plan


def verify_plan(plan: RetentionPlan) -> None:
    """Raise :class:`RetentionSafetyError` if a pinned/protected artifact is pruned."""
    unsafe = sorted(
        artifact.name
        for artifact in plan.prune
        if artifact.pinned or artifact.name in plan.protected
    )
    if unsafe:
        raise RetentionSafetyError(
            "plan would delete pinned or protected artifacts: " + ", ".join(unsafe)
        )
