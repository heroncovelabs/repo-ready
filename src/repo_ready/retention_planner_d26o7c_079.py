"""Plan which timestamped build artifacts to keep and which to prune.

``plan_retention`` applies grandfather-father-son (GFS) retention: for each of
the hourly, daily, weekly and monthly tiers it keeps the newest artifact in each
of the ``N`` most recent distinct UTC buckets.  On top of that it always keeps

- every artifact marked ``pinned``, and
- the ``min_latest`` newest artifacts (a safety floor, even when all tier counts
  are zero).

Everything else is marked for pruning.  The returned ``RetentionPlan`` reports
the reclaimed byte total for the prune set.  Timestamps must be timezone-aware;
buckets are computed in UTC.  Inputs are never mutated and the result is
deterministic for a given input.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from datetime import datetime, timezone
from typing import Callable, Hashable, Iterable, Sequence

__all__ = ["Artifact", "RetentionPlan", "plan_retention"]


@dataclass(frozen=True)
class Artifact:
    """A build artifact identified by ``name`` and created at ``created_at``."""

    name: str
    created_at: datetime
    size_bytes: int = 0
    pinned: bool = False


@dataclass(frozen=True)
class RetentionPlan:
    """Result of a retention plan.

    ``keep`` and ``prune`` are sorted newest first.  ``reclaimed_bytes`` is the
    sum of ``size_bytes`` over ``prune``.
    """

    keep: tuple[Artifact, ...] = ()
    prune: tuple[Artifact, ...] = ()
    reclaimed_bytes: int = 0
    protected: frozenset[str] = field(default_factory=frozenset)


def _hour_key(ts: datetime) -> Hashable:
    return (ts.year, ts.month, ts.day, ts.hour)


def _day_key(ts: datetime) -> Hashable:
    return (ts.year, ts.month, ts.day)


def _week_key(ts: datetime) -> Hashable:
    iso = ts.isocalendar()
    return (iso[0], iso[1])


def _month_key(ts: datetime) -> Hashable:
    return (ts.year, ts.month)


_TIERS: tuple[tuple[str, Callable[[datetime], Hashable]], ...] = (
    ("hourly", _hour_key),
    ("daily", _day_key),
    ("weekly", _week_key),
    ("monthly", _month_key),
)


def _tier_keep(
    ordered: Sequence[Artifact], count: int, key: Callable[[datetime], Hashable]
) -> set[str]:
    """Names of the newest artifact in each of the ``count`` newest buckets."""
    kept: set[str] = set()
    if count <= 0:
        return kept
    seen: set[Hashable] = set()
    for artifact in ordered:
        bucket = key(artifact.created_at.astimezone(timezone.utc))
        if bucket in seen:
            continue
        if len(seen) >= count:
            break
        seen.add(bucket)
        kept.add(artifact.name)
    return kept


def plan_retention(
    artifacts: Iterable[Artifact],
    *,
    hourly: int = 0,
    daily: int = 0,
    weekly: int = 0,
    monthly: int = 0,
    min_latest: int = 1,
) -> RetentionPlan:
    """Classify ``artifacts`` into keep and prune sets.

    Raises ``ValueError`` for a naive (not timezone-aware) timestamp, a negative
    tier count or ``min_latest``, a negative ``size_bytes``, or duplicate names.
    """
    counts = {"hourly": hourly, "daily": daily, "weekly": weekly, "monthly": monthly}
    for label, value in counts.items():
        if value < 0:
            raise ValueError(f"{label} must be >= 0, got {value}")
    if min_latest < 0:
        raise ValueError(f"min_latest must be >= 0, got {min_latest}")

    items = list(artifacts)
    names: set[str] = set()
    for artifact in items:
        if artifact.created_at.tzinfo is None or artifact.created_at.utcoffset() is None:
            raise ValueError(f"created_at for {artifact.name!r} must be timezone-aware")
        if artifact.size_bytes < 0:
            raise ValueError(f"size_bytes for {artifact.name!r} must be >= 0")
        if artifact.name in names:
            raise ValueError(f"duplicate artifact name {artifact.name!r}")
        names.add(artifact.name)

    # Newest first; name breaks ties so the output is deterministic.
    ordered = sorted(items, key=lambda a: (a.created_at, a.name), reverse=True)

    protected: set[str] = {a.name for a in ordered if a.pinned}
    protected.update(a.name for a in ordered[:min_latest])

    for label, key in _TIERS:
        protected.update(_tier_keep(ordered, counts[label], key))

    keep = tuple(a for a in ordered if a.name in protected)
    prune = tuple(a for a in ordered if a.name not in protected)

    # Safety invariant: no pinned artifact may ever end up in the prune set.
    if any(a.pinned for a in prune):  # pragma: no cover - defensive
        raise RuntimeError("planner attempted to prune a pinned artifact")

    return RetentionPlan(
        keep=keep,
        prune=prune,
        reclaimed_bytes=sum(a.size_bytes for a in prune),
        protected=frozenset(protected),
    )
