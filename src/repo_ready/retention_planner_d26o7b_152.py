"""Plan GFS (hourly/daily/weekly/monthly) retention for timestamped build artifacts.

``plan_retention`` classifies artifacts into a keep set and a prune set:

- Artifacts are bucketed by UTC period.  For each of the hourly, daily, weekly
  and monthly rules, the newest artifact of each of the most recent N distinct
  periods is kept (ISO weeks start on Monday).
- Protected artifacts are never pruned: every pinned artifact, plus the
  ``min_keep_latest`` newest artifacts (a safety floor that applies even when
  all GFS counts are zero).
- Timestamps must be timezone-aware; they are normalised to UTC before
  bucketing.  Naive datetimes are rejected rather than guessed at.

The returned ``RetentionPlan`` reports reclaimed bytes (the total size of the
prune set).  ``verify_plan`` re-checks that no pinned or protected artifact is
marked for deletion.  Nothing is deleted from disk by this module.
"""

from __future__ import annotations

from collections.abc import Callable, Hashable, Iterable
from dataclasses import dataclass, field
from datetime import datetime, timezone

__all__ = [
    "Artifact",
    "RetentionPolicy",
    "RetentionPlan",
    "plan_retention",
    "verify_plan",
]


@dataclass(frozen=True)
class Artifact:
    """A timestamped build artifact.

    ``created_at`` must be timezone-aware.  ``pinned`` artifacts are never pruned.
    """

    name: str
    created_at: datetime
    size_bytes: int
    pinned: bool = False

    def __post_init__(self) -> None:
        if not self.name:
            raise ValueError("artifact name must be non-empty")
        if self.created_at.tzinfo is None or self.created_at.utcoffset() is None:
            raise ValueError(f"artifact {self.name!r}: created_at must be timezone-aware")
        if isinstance(self.size_bytes, bool) or not isinstance(self.size_bytes, int):
            raise ValueError(f"artifact {self.name!r}: size_bytes must be an int")
        if self.size_bytes < 0:
            raise ValueError(f"artifact {self.name!r}: size_bytes must be >= 0")


@dataclass(frozen=True)
class RetentionPolicy:
    """How many periods of each granularity to keep, plus the latest-N floor."""

    hourly: int = 24
    daily: int = 7
    weekly: int = 4
    monthly: int = 6
    min_keep_latest: int = 1

    def __post_init__(self) -> None:
        for field_name in ("hourly", "daily", "weekly", "monthly", "min_keep_latest"):
            value = getattr(self, field_name)
            if isinstance(value, bool) or not isinstance(value, int) or value < 0:
                raise ValueError(f"{field_name} must be a non-negative int")


@dataclass(frozen=True)
class RetentionPlan:
    """Result of planning. ``keep`` and ``prune`` partition the input artifacts."""

    keep: tuple[Artifact, ...]
    prune: tuple[Artifact, ...]
    protected: frozenset[str] = field(default_factory=frozenset)

    @property
    def reclaimed_bytes(self) -> int:
        return sum(a.size_bytes for a in self.prune)

    @property
    def kept_bytes(self) -> int:
        return sum(a.size_bytes for a in self.keep)


def _utc(ts: datetime) -> datetime:
    return ts.astimezone(timezone.utc)


def _hour_key(ts: datetime) -> Hashable:
    u = _utc(ts)
    return (u.year, u.month, u.day, u.hour)


def _day_key(ts: datetime) -> Hashable:
    u = _utc(ts)
    return (u.year, u.month, u.day)


def _week_key(ts: datetime) -> Hashable:
    iso = _utc(ts).isocalendar()
    return (iso[0], iso[1])


def _month_key(ts: datetime) -> Hashable:
    u = _utc(ts)
    return (u.year, u.month)


def _select_by_period(
    newest_first: list[Artifact],
    key: Callable[[datetime], Hashable],
    count: int,
) -> set[str]:
    """Keep the newest artifact of each of the ``count`` most recent periods."""
    if count <= 0:
        return set()
    selected: set[str] = set()
    seen_periods: dict[Hashable, None] = {}
    for artifact in newest_first:
        period = key(artifact.created_at)
        if period in seen_periods:
            continue
        if len(seen_periods) >= count:
            break
        seen_periods[period] = None
        selected.add(artifact.name)
    return selected


def _check_unique_names(artifacts: Iterable[Artifact]) -> list[Artifact]:
    items = list(artifacts)
    names: set[str] = set()
    for a in items:
        if a.name in names:
            raise ValueError(f"duplicate artifact name: {a.name!r}")
        names.add(a.name)
    return items


def plan_retention(artifacts: Iterable[Artifact], policy: RetentionPolicy) -> RetentionPlan:
    """Classify ``artifacts`` into keep and prune sets under ``policy``."""
    items = _check_unique_names(artifacts)
    # Newest first; ties broken by name so the result is deterministic.
    newest_first = sorted(items, key=lambda a: (_utc(a.created_at), a.name), reverse=True)

    protected = {a.name for a in items if a.pinned}
    protected.update(a.name for a in newest_first[: policy.min_keep_latest])

    gfs: set[str] = set()
    gfs |= _select_by_period(newest_first, _hour_key, policy.hourly)
    gfs |= _select_by_period(newest_first, _day_key, policy.daily)
    gfs |= _select_by_period(newest_first, _week_key, policy.weekly)
    gfs |= _select_by_period(newest_first, _month_key, policy.monthly)

    keep_names = protected | gfs
    keep = tuple(a for a in newest_first if a.name in keep_names)
    prune = tuple(a for a in newest_first if a.name not in keep_names)
    plan = RetentionPlan(keep=keep, prune=prune, protected=frozenset(protected))
    verify_plan(plan)
    return plan


def verify_plan(plan: RetentionPlan) -> None:
    """Raise ``RuntimeError`` if any pinned or protected artifact is marked for pruning."""
    for a in plan.prune:
        if a.pinned or a.name in plan.protected:
            raise RuntimeError(f"protected artifact marked for deletion: {a.name!r}")
    kept_names = {a.name for a in plan.keep}
    for a in plan.prune:
        if a.name in kept_names:
            raise RuntimeError(f"artifact in both keep and prune sets: {a.name!r}")
