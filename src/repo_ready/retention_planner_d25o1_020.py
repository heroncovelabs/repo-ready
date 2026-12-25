"""Grandfather-father-son (GFS) retention planner for timestamped build artifacts.

:func:`plan_retention` splits artifacts into keep and prune sets.  Every
timestamp must be timezone-aware and is bucketed in UTC.  For each period
(hourly, daily, ISO weekly, monthly) the newest artifact of each of the
``N`` most recent non-empty buckets is kept, where ``N`` is the policy count
for that period.

Two safety rules apply regardless of the counts, even when all are zero:

* pinned artifacts are always kept;
* the ``keep_latest`` newest artifacts are always kept (at least one).

Before a plan is returned, :func:`verify_plan` re-checks that no pinned or
protected artifact is marked for deletion and raises
:class:`RetentionSafetyError` otherwise.
"""

from __future__ import annotations

from collections.abc import Callable, Hashable, Iterable
from dataclasses import dataclass
from datetime import datetime, timezone

REASON_PINNED = "pinned"
REASON_LATEST = "latest"


class RetentionError(ValueError):
    """Raised for malformed artifacts or policies."""


class RetentionSafetyError(RuntimeError):
    """Raised when a plan would delete a pinned or protected artifact."""


@dataclass(frozen=True)
class Artifact:
    """A build artifact with its creation time and size on disk."""

    name: str
    created_at: datetime
    size_bytes: int
    pinned: bool = False

    def __post_init__(self) -> None:
        if not self.name:
            raise RetentionError("artifact name must not be empty")
        if self.created_at.tzinfo is None or self.created_at.utcoffset() is None:
            raise RetentionError(f"artifact {self.name!r} has a naive timestamp")
        if self.size_bytes < 0:
            raise RetentionError(f"artifact {self.name!r} has negative size")

    @property
    def created_utc(self) -> datetime:
        return self.created_at.astimezone(timezone.utc)


@dataclass(frozen=True)
class RetentionPolicy:
    """How many buckets to keep per period, plus the latest-N safety floor."""

    hourly: int = 0
    daily: int = 0
    weekly: int = 0
    monthly: int = 0
    keep_latest: int = 1

    def __post_init__(self) -> None:
        for field in ("hourly", "daily", "weekly", "monthly"):
            if getattr(self, field) < 0:
                raise RetentionError(f"{field} must not be negative")
        if self.keep_latest < 1:
            raise RetentionError("keep_latest must be at least 1")


@dataclass(frozen=True)
class RetentionPlan:
    """Result of :func:`plan_retention`; artifacts are ordered newest first."""

    keep: tuple[Artifact, ...]
    prune: tuple[Artifact, ...]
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
    return (iso[0], iso[1])


def _month_key(moment: datetime) -> Hashable:
    return (moment.year, moment.month)


_PERIODS: tuple[tuple[str, Callable[[datetime], Hashable]], ...] = (
    ("hourly", _hour_key),
    ("daily", _day_key),
    ("weekly", _week_key),
    ("monthly", _month_key),
)


def _select_buckets(
    newest_first: list[Artifact], bucket_key: Callable[[datetime], Hashable], count: int
) -> list[Artifact]:
    """Return the newest artifact from each of the ``count`` newest buckets."""
    selected: list[Artifact] = []
    seen: set[Hashable] = set()
    for artifact in newest_first:
        if len(selected) >= count:
            break
        key = bucket_key(artifact.created_utc)
        if key not in seen:
            seen.add(key)
            selected.append(artifact)
    return selected


def plan_retention(artifacts: Iterable[Artifact], policy: RetentionPolicy) -> RetentionPlan:
    """Classify ``artifacts`` into keep and prune sets according to ``policy``."""
    items = list(artifacts)
    names = [artifact.name for artifact in items]
    if len(set(names)) != len(names):
        raise RetentionError("artifact names must be unique")

    newest_first = sorted(items, key=lambda a: (a.created_utc, a.name), reverse=True)
    reasons: dict[str, list[str]] = {}

    def mark(artifact: Artifact, reason: str) -> None:
        reasons.setdefault(artifact.name, []).append(reason)

    for artifact in newest_first:
        if artifact.pinned:
            mark(artifact, REASON_PINNED)
    for artifact in newest_first[: policy.keep_latest]:
        mark(artifact, REASON_LATEST)
    for period, bucket_key in _PERIODS:
        for artifact in _select_buckets(newest_first, bucket_key, getattr(policy, period)):
            mark(artifact, period)

    plan = RetentionPlan(
        keep=tuple(a for a in newest_first if a.name in reasons),
        prune=tuple(a for a in newest_first if a.name not in reasons),
        reasons={name: tuple(why) for name, why in reasons.items()},
    )
    verify_plan(plan, policy)
    return plan


def verify_plan(plan: RetentionPlan, policy: RetentionPolicy) -> None:
    """Raise :class:`RetentionSafetyError` if ``plan`` prunes a protected artifact."""
    everything = sorted(plan.keep + plan.prune, key=lambda a: (a.created_utc, a.name), reverse=True)
    protected = {a.name for a in everything[: policy.keep_latest]}
    kept = {a.name for a in plan.keep}
    for artifact in plan.prune:
        if artifact.name in kept:
            raise RetentionSafetyError(f"artifact {artifact.name!r} is both kept and pruned")
        if artifact.pinned:
            raise RetentionSafetyError(f"pinned artifact {artifact.name!r} marked for deletion")
        if artifact.name in protected:
            raise RetentionSafetyError(f"protected artifact {artifact.name!r} marked for deletion")
