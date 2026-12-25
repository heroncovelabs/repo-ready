"""Plan grandfather-father-son (GFS) retention for timestamped build artifacts.

Pure standard library.  :func:`plan_retention` decides which artifacts to keep
and which to prune; it never deletes anything itself.

Rules
-----
- Timestamps must be timezone-aware; they are normalised to UTC before
  bucketing, so the same instant always lands in the same bucket whatever
  offset it was recorded with.
- Artifacts are ordered newest first (ties broken by name).  For each of the
  hourly, daily, weekly (ISO week) and monthly periods the newest artifact of
  each of the ``N`` most recent non-empty buckets is kept, where ``N`` is the
  configured count for that period.
- Pinned artifacts are always kept.
- The ``keep_latest`` newest artifacts form a safety floor and are always kept,
  even when every period count is zero.
- Before the plan is returned it is verified that no pinned or protected
  artifact is marked for pruning; a violation raises
  :class:`RetentionSafetyError`.
"""

from __future__ import annotations

from collections.abc import Callable, Hashable, Iterable
from dataclasses import dataclass
from datetime import datetime, timezone

__all__ = [
    "Artifact",
    "RetentionPlan",
    "RetentionPolicy",
    "RetentionSafetyError",
    "plan_retention",
    "verify_plan",
]


class RetentionSafetyError(RuntimeError):
    """Raised when a plan would prune a pinned or protected artifact."""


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
        return self.created_at.astimezone(timezone.utc)


@dataclass(frozen=True)
class RetentionPolicy:
    hourly: int = 0
    daily: int = 0
    weekly: int = 0
    monthly: int = 0
    keep_latest: int = 1

    def __post_init__(self) -> None:
        for field in ("hourly", "daily", "weekly", "monthly", "keep_latest"):
            if getattr(self, field) < 0:
                raise ValueError(f"{field} must not be negative")


@dataclass(frozen=True)
class RetentionPlan:
    keep: tuple[Artifact, ...]
    prune: tuple[Artifact, ...]
    protected: frozenset[str]
    reasons: dict[str, tuple[str, ...]]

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


_PERIODS: tuple[tuple[str, Callable[[datetime], Hashable]], ...] = (
    ("hourly", _hour_key),
    ("daily", _day_key),
    ("weekly", _week_key),
    ("monthly", _month_key),
)


def _bucket_representatives(
    ordered: list[Artifact], key: Callable[[datetime], Hashable], count: int
) -> list[Artifact]:
    """Return the newest artifact of each of the ``count`` newest buckets."""
    chosen: list[Artifact] = []
    seen: set[Hashable] = set()
    for artifact in ordered:
        if len(chosen) >= count:
            break
        bucket = key(artifact.created_at_utc)
        if bucket not in seen:
            seen.add(bucket)
            chosen.append(artifact)
    return chosen


def verify_plan(plan: RetentionPlan) -> None:
    """Raise :class:`RetentionSafetyError` if a pinned or protected artifact is pruned."""
    for artifact in plan.prune:
        if artifact.pinned or artifact.name in plan.protected:
            raise RetentionSafetyError(
                f"artifact {artifact.name!r} is protected but marked for pruning"
            )


def plan_retention(
    artifacts: Iterable[Artifact], policy: RetentionPolicy
) -> RetentionPlan:
    """Split ``artifacts`` into keep and prune sets according to ``policy``."""
    ordered = sorted(
        artifacts, key=lambda a: (a.created_at_utc, a.name), reverse=True
    )
    names = [artifact.name for artifact in ordered]
    if len(set(names)) != len(names):
        raise ValueError("artifact names must be unique")

    reasons: dict[str, list[str]] = {}

    def mark(artifact: Artifact, reason: str) -> None:
        reasons.setdefault(artifact.name, []).append(reason)

    for artifact in ordered:
        if artifact.pinned:
            mark(artifact, "pinned")
    for artifact in ordered[: policy.keep_latest]:
        mark(artifact, "latest")
    protected = frozenset(reasons)

    for period, key in _PERIODS:
        for artifact in _bucket_representatives(ordered, key, getattr(policy, period)):
            mark(artifact, period)

    plan = RetentionPlan(
        keep=tuple(a for a in ordered if a.name in reasons),
        prune=tuple(a for a in ordered if a.name not in reasons),
        protected=protected,
        reasons={name: tuple(why) for name, why in reasons.items()},
    )
    verify_plan(plan)
    return plan
