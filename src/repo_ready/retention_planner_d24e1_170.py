"""GFS (grandfather-father-son) retention planner for timestamped build artifacts.

:func:`plan_retention` splits artifacts into keep and prune sets using a
:class:`RetentionPolicy` with hourly, daily, weekly and monthly counts.  For
each period the newest artifact of each of the N most recent distinct buckets
is kept.  Buckets are computed in UTC: hours and days by calendar, weeks by ISO
week (Monday start) and months by calendar month.

Two safety rules override the counts: pinned artifacts are never pruned, and
the newest ``keep_latest`` artifacts are always kept, even when every period
count is zero.  :func:`verify_plan` re-checks a plan and raises
:class:`RetentionSafetyError` if a pinned or protected artifact would be
deleted.  :attr:`RetentionPlan.reclaimed_bytes` totals the prune set.
"""

from __future__ import annotations

from collections.abc import Callable, Hashable, Iterable
from dataclasses import dataclass, field
from datetime import datetime, timezone


class RetentionError(ValueError):
    """Raised for malformed artifacts or policies."""


class RetentionSafetyError(RetentionError):
    """Raised by :func:`verify_plan` when a plan would delete protected data."""


@dataclass(frozen=True)
class Artifact:
    """A build artifact; ``created_at`` must be timezone-aware."""

    name: str
    created_at: datetime
    size_bytes: int
    pinned: bool = False

    def __post_init__(self) -> None:
        if not isinstance(self.name, str) or not self.name:
            raise RetentionError("artifact name must be a non-empty string")
        if self.created_at.utcoffset() is None:
            raise RetentionError(f"artifact {self.name!r} has a naive timestamp")
        if isinstance(self.size_bytes, bool) or not isinstance(self.size_bytes, int):
            raise RetentionError(f"artifact {self.name!r} size must be an int")
        if self.size_bytes < 0:
            raise RetentionError(f"artifact {self.name!r} size must be >= 0")

    @property
    def created_utc(self) -> datetime:
        return self.created_at.astimezone(timezone.utc)


@dataclass(frozen=True)
class RetentionPolicy:
    """How many hourly/daily/weekly/monthly buckets to keep, plus a latest-N floor."""

    hourly: int = 0
    daily: int = 0
    weekly: int = 0
    monthly: int = 0
    keep_latest: int = 1

    def __post_init__(self) -> None:
        for name in ("hourly", "daily", "weekly", "monthly", "keep_latest"):
            value = getattr(self, name)
            if isinstance(value, bool) or not isinstance(value, int) or value < 0:
                raise RetentionError(f"{name} must be a non-negative int")


@dataclass(frozen=True)
class RetentionPlan:
    """Result of :func:`plan_retention`; artifacts are ordered newest first."""

    keep: tuple[Artifact, ...]
    prune: tuple[Artifact, ...]
    protected: frozenset[str]
    reasons: dict[str, tuple[str, ...]] = field(default_factory=dict)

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


def plan_retention(
    artifacts: Iterable[Artifact], policy: RetentionPolicy
) -> RetentionPlan:
    """Classify ``artifacts`` into keep and prune sets according to ``policy``."""
    ordered = sorted(
        artifacts, key=lambda artifact: (artifact.created_utc, artifact.name), reverse=True
    )
    names = [artifact.name for artifact in ordered]
    if len(set(names)) != len(names):
        raise RetentionError("artifact names must be unique")

    reasons: dict[str, list[str]] = {name: [] for name in names}
    for artifact in ordered[: policy.keep_latest]:
        reasons[artifact.name].append("latest")
    for artifact in ordered:
        if artifact.pinned:
            reasons[artifact.name].append("pinned")
    protected = frozenset(name for name, why in reasons.items() if why)

    for period, bucket_key in _PERIODS:
        limit = getattr(policy, period)
        seen: set[Hashable] = set()
        for artifact in ordered:
            if len(seen) >= limit:
                break
            key = bucket_key(artifact.created_utc)
            if key not in seen:
                seen.add(key)
                reasons[artifact.name].append(period)

    return RetentionPlan(
        keep=tuple(artifact for artifact in ordered if reasons[artifact.name]),
        prune=tuple(artifact for artifact in ordered if not reasons[artifact.name]),
        protected=protected,
        reasons={name: tuple(why) for name, why in reasons.items() if why},
    )


def verify_plan(plan: RetentionPlan) -> None:
    """Raise :class:`RetentionSafetyError` if ``plan`` would delete protected data."""
    for artifact in plan.prune:
        if artifact.pinned:
            raise RetentionSafetyError(f"pinned artifact {artifact.name!r} marked for deletion")
        if artifact.name in plan.protected:
            raise RetentionSafetyError(
                f"protected artifact {artifact.name!r} marked for deletion"
            )
    kept = {artifact.name for artifact in plan.keep}
    pruned = {artifact.name for artifact in plan.prune}
    if kept & pruned:
        raise RetentionSafetyError(
            f"artifacts both kept and pruned: {sorted(kept & pruned)}"
        )
    missing = plan.protected - kept
    if missing:
        raise RetentionSafetyError(f"protected artifacts not kept: {sorted(missing)}")
