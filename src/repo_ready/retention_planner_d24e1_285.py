"""Plan which timestamped build artifacts to keep under GFS retention rules.

``plan_retention`` classifies artifacts into a keep set and a prune set using
grandfather-father-son buckets evaluated in UTC:

- ``hourly``: the newest artifact in each of the ``hourly`` most recent hours;
- ``daily``: the newest artifact in each of the ``daily`` most recent days;
- ``weekly``: the newest artifact in each of the ``weekly`` most recent ISO weeks;
- ``monthly``: the newest artifact in each of the ``monthly`` most recent months.

Independently of those counts, artifacts are protected and never pruned when
they are pinned or when they are among the ``min_latest`` newest artifacts.
Nothing is deleted here; the plan only names artifacts and the bytes that
pruning would reclaim.  Timestamps must be timezone-aware.
"""

from __future__ import annotations

from collections.abc import Callable, Iterable
from dataclasses import dataclass, field
from datetime import datetime, timezone

__all__ = ["Artifact", "RetentionPolicy", "RetentionPlan", "plan_retention"]


@dataclass(frozen=True)
class Artifact:
    """A build artifact identified by ``name`` and created at ``created_at``."""

    name: str
    created_at: datetime
    size_bytes: int = 0
    pinned: bool = False

    def __post_init__(self) -> None:
        if not isinstance(self.created_at, datetime) or self.created_at.tzinfo is None:
            raise ValueError(f"artifact {self.name!r}: created_at must be timezone-aware")
        if self.size_bytes < 0:
            raise ValueError(f"artifact {self.name!r}: size_bytes must be non-negative")


@dataclass(frozen=True)
class RetentionPolicy:
    """How many hourly, daily, weekly and monthly buckets to keep.

    ``min_latest`` is a safety floor: that many newest artifacts are always kept.
    """

    hourly: int = 0
    daily: int = 0
    weekly: int = 0
    monthly: int = 0
    min_latest: int = 1

    def __post_init__(self) -> None:
        for field_name in ("hourly", "daily", "weekly", "monthly", "min_latest"):
            if getattr(self, field_name) < 0:
                raise ValueError(f"{field_name} must be non-negative")


@dataclass(frozen=True)
class RetentionPlan:
    """Result of ``plan_retention``; ``keep`` and ``prune`` are sorted names."""

    keep: tuple[str, ...] = field(default_factory=tuple)
    prune: tuple[str, ...] = field(default_factory=tuple)
    reclaimed_bytes: int = 0


def _hour_key(ts: datetime) -> tuple[int, int, int, int]:
    return (ts.year, ts.month, ts.day, ts.hour)


def _day_key(ts: datetime) -> tuple[int, int, int]:
    return (ts.year, ts.month, ts.day)


def _week_key(ts: datetime) -> tuple[int, int]:
    iso = ts.isocalendar()
    return (iso[0], iso[1])


def _month_key(ts: datetime) -> tuple[int, int]:
    return (ts.year, ts.month)


def _select_buckets(
    newest_first: list[Artifact],
    count: int,
    bucket: Callable[[datetime], tuple[int, ...]],
) -> set[str]:
    """Return names of the newest artifact in each of the ``count`` most recent buckets."""
    chosen: set[str] = set()
    if count <= 0:
        return chosen
    seen: set[tuple[int, ...]] = set()
    for artifact in newest_first:
        key = bucket(artifact.created_at.astimezone(timezone.utc))
        if key in seen:
            continue
        if len(seen) >= count:
            break
        seen.add(key)
        chosen.add(artifact.name)
    return chosen


def plan_retention(artifacts: Iterable[Artifact], policy: RetentionPolicy) -> RetentionPlan:
    """Classify ``artifacts`` into keep and prune sets according to ``policy``."""
    items = list(artifacts)
    names = [a.name for a in items]
    if len(set(names)) != len(names):
        raise ValueError("artifact names must be unique")

    # Newest first (in UTC); ties broken by name so the result is deterministic.
    newest_first = sorted(
        items,
        key=lambda a: (a.created_at.astimezone(timezone.utc), a.name),
        reverse=True,
    )

    protected = {a.name for a in newest_first if a.pinned}
    protected.update(a.name for a in newest_first[: policy.min_latest])

    keep = set(protected)
    keep |= _select_buckets(newest_first, policy.hourly, _hour_key)
    keep |= _select_buckets(newest_first, policy.daily, _day_key)
    keep |= _select_buckets(newest_first, policy.weekly, _week_key)
    keep |= _select_buckets(newest_first, policy.monthly, _month_key)

    prune = [a for a in newest_first if a.name not in keep]
    # Invariant: protected artifacts are never marked for deletion.
    assert not any(a.name in protected for a in prune)

    return RetentionPlan(
        keep=tuple(sorted(keep)),
        prune=tuple(sorted(a.name for a in prune)),
        reclaimed_bytes=sum(a.size_bytes for a in prune),
    )
